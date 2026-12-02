"""Programmed NCA fusion backbone.

Paper mapping: Method / Programmed NCA Fusion Backbone and Supplement /
Details of the Action-Specific Residual Head. Implements source-guided state
embedding, ACFC, action-specific residual heads, DRB, bounded Euler updates,
and source-guided refinement, including all reported ablation switches.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    return nn.GroupNorm(1, channels)


class ConvNormAct(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, groups: int = 1):
        padding = kernel // 2
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, padding=padding, groups=groups, bias=False),
            _group_norm(out_ch),
            nn.SiLU(inplace=True),
        )


class ContextEncoder(nn.Module):
    """Shared local context encoder ``phi_ctx`` in the manuscript."""

    def __init__(self, state_ch: int, hidden_ch: int, use_state: bool = True):
        super().__init__()
        self.use_state = bool(use_state)
        # Full model: X_t = Cat(S_t, F_t, I_ir, I_vis).
        # w/o S_t:     X_t = Cat(F_t, I_ir, I_vis).
        in_ch = state_ch + 3 if self.use_state else 3
        self.net = nn.Sequential(
            ConvNormAct(in_ch, hidden_ch, 3),
            ConvNormAct(hidden_ch, hidden_ch, 3, groups=hidden_ch),
            nn.Conv2d(hidden_ch, hidden_ch, 1, bias=False),
            _group_norm(hidden_ch),
            nn.SiLU(inplace=True),
        )

    def forward(
        self,
        state: Optional[torch.Tensor],
        fused: torch.Tensor,
        ir: torch.Tensor,
        vis: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_state:
            if state is None:
                raise ValueError("The full context encoder requires an evolving state tensor.")
            inputs = [state, fused, ir, vis]
        else:
            inputs = [fused, ir, vis]
        return self.net(torch.cat(inputs, dim=1))


class ActionConditionedFeatureCalibration(nn.Module):
    """``H* = H * (1 + tanh(g_k)) + tanh(b_k)``."""

    def __init__(self, emb_dim: int, hidden_ch: int):
        super().__init__()
        self.to_scale_bias = nn.Sequential(
            nn.Linear(emb_dim, 512),
            nn.SiLU(inplace=True),
            nn.Linear(512, 2 * hidden_ch),
        )
        nn.init.zeros_(self.to_scale_bias[-1].bias)
        nn.init.normal_(self.to_scale_bias[-1].weight, std=1e-3)

    def forward(self, feature: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        scale, bias = self.to_scale_bias(embedding).chunk(2, dim=-1)
        return feature * (1.0 + torch.tanh(scale)[:, :, None, None]) + torch.tanh(bias)[:, :, None, None]


class ActionSpecificResidualHead(nn.Module):
    """Action-specific adapter, direct residuals, and Dynamic Residual Basis branch."""

    def __init__(
        self,
        hidden_ch: int,
        state_ch: int,
        emb_dim: int,
        num_bases: int,
        *,
        use_state_residual: bool = True,
        use_drb: bool = True,
        uniform_basis_weights: bool = False,
        use_spatial_gate: bool = True,
        use_basis_action_embedding: bool = True,
    ) -> None:
        super().__init__()
        self.state_ch = int(state_ch)
        self.num_bases = int(num_bases)
        self.use_state_residual = bool(use_state_residual)
        self.use_drb = bool(use_drb)
        self.uniform_basis_weights = bool(uniform_basis_weights)
        self.use_spatial_gate = bool(use_spatial_gate)
        self.use_basis_action_embedding = bool(use_basis_action_embedding)

        self.adapter = nn.Sequential(
            nn.Conv2d(hidden_ch, hidden_ch, 3, padding=1, groups=hidden_ch, bias=False),
            nn.Conv2d(hidden_ch, hidden_ch, 1, bias=False),
            _group_norm(hidden_ch),
            nn.SiLU(inplace=True),
        )
        self.state_head = nn.Conv2d(hidden_ch, state_ch, 1) if self.use_state_residual else None
        self.fused_head = nn.Conv2d(hidden_ch, 1, 1)

        if self.use_drb:
            self.basis_generator = nn.Sequential(
                ConvNormAct(hidden_ch, hidden_ch, 3, groups=hidden_ch),
                nn.Conv2d(hidden_ch, self.num_bases, 1),
            )
            if self.uniform_basis_weights:
                self.weight_predictor = None
            else:
                predictor_in = 2 * hidden_ch + (emb_dim if self.use_basis_action_embedding else 0)
                self.weight_predictor = nn.Sequential(
                    nn.Linear(predictor_in, 260),
                    nn.SiLU(inplace=True),
                    nn.Linear(260, 260),
                    nn.SiLU(inplace=True),
                    nn.Linear(260, self.num_bases),
                )
            self.spatial_gate = nn.Conv2d(hidden_ch, self.num_bases, 1) if self.use_spatial_gate else None
        else:
            self.basis_generator = None
            self.weight_predictor = None
            self.spatial_gate = None

        init_layers: list[nn.Module] = [self.fused_head]
        if self.state_head is not None:
            init_layers.append(self.state_head)
        if self.basis_generator is not None:
            init_layers.append(self.basis_generator[-1])
        if self.spatial_gate is not None:
            init_layers.append(self.spatial_gate)
        for layer in init_layers:
            assert isinstance(layer, nn.Conv2d)
            nn.init.normal_(layer.weight, std=1e-3)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(
        self,
        calibrated: torch.Tensor,
        embedding: torch.Tensor,
        return_info: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Optional[torch.Tensor]]]]:
        adapted = self.adapter(calibrated)
        if self.state_head is None:
            delta_state = adapted.new_zeros(adapted.shape[0], self.state_ch, adapted.shape[2], adapted.shape[3])
        else:
            delta_state = self.state_head(adapted)
        delta_fused_direct = self.fused_head(adapted)

        alpha: Optional[torch.Tensor] = None
        bases: Optional[torch.Tensor] = None
        gate: Optional[torch.Tensor] = None
        drb_correction = torch.zeros_like(delta_fused_direct)

        if self.use_drb:
            assert self.basis_generator is not None
            bases = self.basis_generator(adapted)
            if self.uniform_basis_weights:
                alpha = adapted.new_full((adapted.shape[0], self.num_bases), 1.0 / self.num_bases)
            else:
                gap = F.adaptive_avg_pool2d(adapted, 1).flatten(1)
                gmp = F.adaptive_max_pool2d(adapted, 1).flatten(1)
                predictor_inputs = [gap, gmp]
                if self.use_basis_action_embedding:
                    predictor_inputs.append(embedding)
                assert self.weight_predictor is not None
                alpha = torch.softmax(self.weight_predictor(torch.cat(predictor_inputs, dim=1)), dim=1)
            if self.use_spatial_gate:
                assert self.spatial_gate is not None
                gate = 1.0 + torch.tanh(self.spatial_gate(adapted))
            else:
                gate = torch.ones_like(bases)
            drb_correction = torch.sum(alpha[:, :, None, None] * gate * bases, dim=1, keepdim=True)

        delta_fused = delta_fused_direct + drb_correction

        info = None
        if return_info:
            info = {
                "alpha": alpha,
                "bases": bases,
                "gate": gate,
                "delta_state": delta_state,
                "delta_fused": delta_fused,
                "delta_fused_direct": delta_fused_direct,
                "drb_correction": drb_correction,
                # Backward-compatible alias used by earlier analysis scripts.
                "prompt": drb_correction,
            }
        return delta_state, delta_fused, info


@dataclass(frozen=True)
class PNCAConfig:
    state_ch: int = 32
    hidden_ch: int = 64
    action_emb_dim: int = 24
    num_actions: int = 6
    program_length: int = 8
    num_bases: int = 4
    clamp_output: bool = True
    use_state: bool = True
    use_acfc: bool = True
    shared_asrh: bool = False
    use_sgr: bool = True
    use_drb: bool = True
    uniform_basis_weights: bool = False
    use_spatial_gate: bool = True
    use_basis_action_embedding: bool = True


class ProgrammedNCAFusion(nn.Module):
    """Program-controlled multi-step NCA fusion backbone described in the manuscript."""

    def __init__(
        self,
        state_ch: int = 32,
        hidden_ch: int = 64,
        action_emb_dim: int = 24,
        num_actions: int = 6,
        program_length: int = 8,
        num_bases: int = 4,
        clamp_output: bool = True,
        use_state: bool = True,
        use_acfc: bool = True,
        shared_asrh: bool = False,
        use_sgr: bool = True,
        use_drb: bool = True,
        uniform_basis_weights: bool = False,
        use_spatial_gate: bool = True,
        use_basis_action_embedding: bool = True,
        # Backward-compatible aliases used by the supplied scripts.
        K: Optional[int] = None,
        T: Optional[int] = None,
        hidden: Optional[int] = None,
        emb_dim: Optional[int] = None,
        num_prompt_basis: Optional[int] = None,
        disable_state: Optional[bool] = None,
        disable_acfc: Optional[bool] = None,
        disable_sgr: Optional[bool] = None,
        disable_drb: Optional[bool] = None,
        disable_spatial_gate: Optional[bool] = None,
        disable_basis_action_embedding: Optional[bool] = None,
        **_: object,
    ) -> None:
        super().__init__()
        if K is not None:
            num_actions = K
        if T is not None:
            program_length = T
        if hidden is not None:
            hidden_ch = hidden
        if emb_dim is not None:
            action_emb_dim = emb_dim
        if num_prompt_basis is not None:
            num_bases = num_prompt_basis
        if disable_state is not None:
            use_state = not disable_state
        if disable_acfc is not None:
            use_acfc = not disable_acfc
        if disable_sgr is not None:
            use_sgr = not disable_sgr
        if disable_drb is not None:
            use_drb = not disable_drb
        if disable_spatial_gate is not None:
            use_spatial_gate = not disable_spatial_gate
        if disable_basis_action_embedding is not None:
            use_basis_action_embedding = not disable_basis_action_embedding

        self.state_ch = int(state_ch)
        self.hidden_ch = int(hidden_ch)
        self.action_emb_dim = int(action_emb_dim)
        self.K = self.num_actions = int(num_actions)
        self.T = self.program_length = int(program_length)
        self.M = self.num_bases = int(num_bases)
        self.clamp_output = bool(clamp_output)

        self.use_state = bool(use_state)
        self.use_acfc = bool(use_acfc)
        self.shared_asrh = bool(shared_asrh)
        self.use_sgr = bool(use_sgr)
        self.use_drb = bool(use_drb)
        self.uniform_basis_weights = bool(uniform_basis_weights)
        self.use_spatial_gate = bool(use_spatial_gate)
        self.use_basis_action_embedding = bool(use_basis_action_embedding)

        if self.use_state:
            self.state_initializer = nn.Sequential(
                ConvNormAct(2, self.state_ch, 3),
                nn.Conv2d(self.state_ch, self.state_ch, 3, padding=1),
            )
        else:
            self.state_initializer = None

        self.context_encoder = ContextEncoder(self.state_ch, self.hidden_ch, use_state=self.use_state)
        self.action_embeddings = nn.Parameter(torch.randn(self.K, self.action_emb_dim) * 0.02)
        self.acfc = (
            ActionConditionedFeatureCalibration(self.action_emb_dim, self.hidden_ch)
            if self.use_acfc else None
        )

        head_kwargs = dict(
            hidden_ch=self.hidden_ch,
            state_ch=self.state_ch,
            emb_dim=self.action_emb_dim,
            num_bases=self.M,
            use_state_residual=self.use_state,
            use_drb=self.use_drb,
            uniform_basis_weights=self.uniform_basis_weights,
            use_spatial_gate=self.use_spatial_gate,
            use_basis_action_embedding=self.use_basis_action_embedding,
        )
        if self.shared_asrh:
            self.shared_residual_head = ActionSpecificResidualHead(**head_kwargs)
            self.residual_heads = nn.ModuleList()
        else:
            self.shared_residual_head = None
            self.residual_heads = nn.ModuleList([
                ActionSpecificResidualHead(**head_kwargs) for _ in range(self.K)
            ])

        if self.use_sgr:
            refinement_in = self.state_ch + 2 if self.use_state else 3
            self.refinement = nn.Sequential(
                ConvNormAct(refinement_in, self.hidden_ch, 1),
                ConvNormAct(self.hidden_ch, self.hidden_ch, 3, groups=self.hidden_ch),
                nn.Conv2d(self.hidden_ch, 1, 1),
            )
            nn.init.normal_(self.refinement[-1].weight, std=1e-3)
            nn.init.zeros_(self.refinement[-1].bias)
        else:
            self.refinement = None

    def architecture_config(self) -> dict:
        return {
            "state_ch": self.state_ch,
            "hidden_ch": self.hidden_ch,
            "action_emb_dim": self.action_emb_dim,
            "K": self.K,
            "T": self.T,
            "M": self.M,
            "clamp_output": self.clamp_output,
            "use_state": self.use_state,
            "use_acfc": self.use_acfc,
            "shared_asrh": self.shared_asrh,
            "use_sgr": self.use_sgr,
            "use_drb": self.use_drb,
            "uniform_basis_weights": self.uniform_basis_weights,
            "use_spatial_gate": self.use_spatial_gate,
            "use_basis_action_embedding": self.use_basis_action_embedding,
        }

    def _head_for_action(self, action: int) -> ActionSpecificResidualHead:
        if self.shared_asrh:
            assert self.shared_residual_head is not None
            return self.shared_residual_head
        return self.residual_heads[action]

    def _calibrate(self, shared: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        if self.acfc is None:
            return shared
        return self.acfc(shared, embedding)

    def _all_action_updates(
        self,
        shared: torch.Tensor,
        return_info: bool = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[Optional[Dict[str, Optional[torch.Tensor]]]]]:
        batch = shared.shape[0]
        delta_states, delta_fused, infos = [], [], []
        for k in range(self.K):
            head = self._head_for_action(k)
            emb = self.action_embeddings[k].unsqueeze(0).expand(batch, -1)
            calibrated = self._calibrate(shared, emb)
            ds, df, info = head(calibrated, emb, return_info=return_info)
            delta_states.append(ds)
            delta_fused.append(df)
            infos.append(info)
        return delta_states, delta_fused, infos

    def action_updates(
        self,
        state: Optional[torch.Tensor],
        fused: torch.Tensor,
        ir: torch.Tensor,
        vis: torch.Tensor,
        return_info: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, list[Optional[Dict[str, Optional[torch.Tensor]]]]]:
        """Evaluate every action under the same state for analysis only."""
        shared = self.context_encoder(state, fused, ir, vis)
        ds, df, infos = self._all_action_updates(shared, return_info=return_info)
        return torch.stack(ds, dim=1), torch.stack(df, dim=1), infos

    def forward(
        self,
        ir: torch.Tensor,
        vis: torch.Tensor,
        program: Optional[torch.Tensor] = None,
        program_probs: Optional[torch.Tensor] = None,
        return_trace: bool = False,
    ):
        if ir.shape != vis.shape or ir.ndim != 4 or ir.shape[1] != 1:
            raise ValueError("IR and VIS must both have shape [B,1,H,W].")
        if program is not None and program_probs is not None:
            raise ValueError("Provide either a hard program or soft program probabilities, not both.")

        batch = ir.shape[0]
        state: Optional[torch.Tensor]
        if self.use_state:
            assert self.state_initializer is not None
            state = torch.tanh(self.state_initializer(torch.cat([ir, vis], dim=1)))
        else:
            state = None
        fused = 0.5 * (ir + vis)

        if program is None and program_probs is None:
            program = torch.zeros((batch, self.T), dtype=torch.long, device=ir.device)
        if program is not None:
            if program.ndim == 1:
                program = program.unsqueeze(0).expand(batch, -1)
            if tuple(program.shape) != (batch, self.T):
                raise ValueError(f"Hard program must have shape [B,{self.T}] or [{self.T}].")
            program = program.long()
        if program_probs is not None:
            if program_probs.ndim == 2:
                program_probs = program_probs.unsqueeze(0).expand(batch, -1, -1)
            if tuple(program_probs.shape) != (batch, self.T, self.K):
                raise ValueError(f"Soft program must have shape [B,{self.T},{self.K}] or [{self.T},{self.K}].")
            program_probs = program_probs / program_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        trace: dict = {"steps": [], "config": self.architecture_config()}
        for t in range(self.T):
            shared = self.context_encoder(state, fused, ir, vis)

            if program_probs is not None:
                # Soft pretraining executes all actions and forms the weighted aggregation.
                all_ds, all_df, infos = self._all_action_updates(shared, return_info=return_trace)
                weights = program_probs[:, t]
                delta_state = sum(weights[:, k, None, None, None] * all_ds[k] for k in range(self.K))
                delta_fused = sum(weights[:, k, None, None, None] * all_df[k] for k in range(self.K))
                chosen = torch.argmax(weights, dim=1)
            else:
                assert program is not None
                chosen = program[:, t]
                if return_trace:
                    # Analysis additionally evaluates all K heads under the same state,
                    # without altering the actual hard-program trajectory.
                    all_ds, all_df, infos = self._all_action_updates(shared, return_info=True)
                    ds_stack = torch.stack(all_ds, dim=1)
                    df_stack = torch.stack(all_df, dim=1)
                    gather_state = chosen[:, None, None, None, None].expand(
                        -1, 1, self.state_ch, ir.shape[2], ir.shape[3]
                    )
                    gather_fused = chosen[:, None, None, None, None].expand(
                        -1, 1, 1, ir.shape[2], ir.shape[3]
                    )
                    delta_state = torch.gather(ds_stack, 1, gather_state).squeeze(1)
                    delta_fused = torch.gather(df_stack, 1, gather_fused).squeeze(1)
                else:
                    # Normal EPE/inference executes only the selected action operator.
                    delta_state = ir.new_zeros(batch, self.state_ch, ir.shape[2], ir.shape[3])
                    delta_fused = torch.zeros_like(fused)
                    all_df, infos = None, None
                    for k in range(self.K):
                        indices = torch.nonzero(chosen == k, as_tuple=False).flatten()
                        if indices.numel() == 0:
                            continue
                        head = self._head_for_action(k)
                        embedding = self.action_embeddings[k].unsqueeze(0).expand(indices.numel(), -1)
                        calibrated = self._calibrate(shared[indices], embedding)
                        ds, df, _ = head(calibrated, embedding, return_info=False)
                        delta_state[indices] = ds
                        delta_fused[indices] = df

            if self.use_state:
                assert state is not None
                state = state + torch.tanh(delta_state)
            preliminary = fused + torch.tanh(delta_fused)

            if self.refinement is not None:
                refinement_anchor = state if self.use_state else preliminary
                assert refinement_anchor is not None
                correction = torch.tanh(self.refinement(torch.cat([refinement_anchor, ir, vis], dim=1)))
                fused = preliminary + correction
            else:
                fused = preliminary

            if self.clamp_output:
                fused = fused.clamp(0.0, 1.0)

            if return_trace:
                assert all_df is not None and infos is not None
                action_info = []
                for info in infos:
                    assert info is not None
                    action_info.append({
                        key: (value.detach().cpu() if value is not None else None)
                        for key, value in {
                            "alpha": info["alpha"],
                            "bases": info["bases"],
                            "gate": info["gate"],
                        }.items()
                    })
                trace["steps"].append({
                    "t": t,
                    "actions": chosen.detach().cpu(),
                    "all_delta_fused": torch.stack(all_df, dim=1).detach().cpu(),
                    "selected_delta_fused": delta_fused.detach().cpu(),
                    "action_info": action_info,
                })

        return (fused, trace) if return_trace else fused
