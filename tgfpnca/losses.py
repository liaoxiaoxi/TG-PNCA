from __future__ import annotations

import torch
import torch.nn.functional as F


def sobel_magnitude(x: torch.Tensor) -> torch.Tensor:
    kx = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3)
    ky = x.new_tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).view(1, 1, 3, 3)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx.square() + gy.square() + 1e-8)


def total_variation(x: torch.Tensor) -> torch.Tensor:
    dx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
    dy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
    return dx + dy


def _gaussian_window(size: int, sigma: float, device, dtype) -> torch.Tensor:
    coord = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(coord.square()) / (2 * sigma * sigma))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).view(1, 1, size, size)


def ssim(x: torch.Tensor, y: torch.Tensor, window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    window = _gaussian_window(window_size, sigma, x.device, x.dtype)
    pad = window_size // 2
    mu_x = F.conv2d(x, window, padding=pad)
    mu_y = F.conv2d(y, window, padding=pad)
    sigma_x = F.conv2d(x * x, window, padding=pad) - mu_x.square()
    sigma_y = F.conv2d(y * y, window, padding=pad) - mu_y.square()
    sigma_xy = F.conv2d(x * y, window, padding=pad) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    value = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2) + 1e-8
    )
    return value.mean()


def fusion_loss(
    ir: torch.Tensor,
    vis: torch.Tensor,
    fused: torch.Tensor,
    intensity_weight: float = 1.0,
    gradient_weight: float = 1.0,
    ssim_weight: float = 0.2,
    tv_weight: float = 0.02,
) -> tuple[torch.Tensor, dict[str, float]]:
    l_int = F.l1_loss(fused, torch.maximum(ir, vis))
    l_grad = F.l1_loss(sobel_magnitude(fused), torch.maximum(sobel_magnitude(ir), sobel_magnitude(vis)))
    l_ssim = 0.5 * (1.0 - ssim(fused, ir)) + 0.5 * (1.0 - ssim(fused, vis))
    l_tv = total_variation(fused)
    total = intensity_weight * l_int + gradient_weight * l_grad + ssim_weight * l_ssim + tv_weight * l_tv
    return total, {
        "intensity": float(l_int.detach()),
        "gradient": float(l_grad.detach()),
        "ssim": float(l_ssim.detach()),
        "tv": float(l_tv.detach()),
    }
