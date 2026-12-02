# TGF-PNCA Reproducibility Package

This repository contains the source code, experiment entry points, data-split files, evaluator configurations, and analysis utilities for **Task-Guided Infrared and Visible Image Fusion with Programmed Neural Cellular Automata**.

The implementation follows the three-stage pipeline described in the paper:

1. **Task-agnostic PNCA pretraining** with a learned soft base program.
2. **Evaluator-Guided Program Exploration (EPE)** on each target training pair with frozen downstream evaluators.
3. **Program Policy Learning (PPL)** to predict an image-conditioned hard program without online search or downstream evaluators at inference.

The package is anonymized. Public datasets and pretrained evaluator weights are not redistributed; they must be obtained from their original sources and prepared using the scripts described below.

## 1. Repository Structure

```text
TGF-PNCA_AAAI_Code/
├── tgfpnca/                         # Reusable model, policy, loss, reward, search, and data code
├── configs/
│   ├── paper_defaults.yaml          # Final model and experiment settings
│   ├── hyperparameter_selection.yaml
│   ├── experiment_run_counts.yaml
│   ├── evaluator_specs/final/       # Frozen evaluator manifests
│   ├── evaluator_runs/final/        # Evaluator-training settings
│   ├── mmseg/final/                 # SegFormer, DeepLabV3+, and Mask2Former configs
│   └── label_maps/                  # RGB-palette to class-ID mappings
├── data_splits/final/               # Deterministic 90/10 development splits
├── environment/                     # Exact environment report and package versions
├── prepare_irvis_dataset.py         # Generic public-dataset conversion script
├── prepare_visible_evaluator_data.py# Visible-only downstream-evaluator data preparation
├── stage0_pretrain_nca.py      # Stage 0: task-agnostic PNCA pretraining
├── stage1_collect_programs.py  # Stage 1: EPE
├── stage2_train_policy_prog_fixed.py # Stage 2: PPL
├── oneshot_eval_prog.py        # Base/fixed/PPL fusion inference
├── evaluate_detection.py
├── evaluate_segmentation.py
├── evaluate_fusion.py
├── evaluate_cross_evaluator.py
├── analyze_actions.py
├── analyze_program_diversity.py
├── perturbation_robustness.py
├── plot_action_behavior.py
├── plot_image_conditioned_programs.py
├── plot_epe_convergence.py
├── compute_efficiency.py
└── run_aaai_experiments.sh          # Compact example pipeline
```

Root-level scripts are the recommended entry points. The corresponding files under `scripts/` provide the same functionality for users who prefer a package-style layout.

## 2. Computing Environment

The reported experiments were conducted on:

- Ubuntu 22.04.4 LTS
- Intel Xeon Platinum 8481C CPU, 25 visible logical cores
- 90 GB system memory
- NVIDIA GeForce RTX 4090, 24 GB
- Python 3.10.13
- PyTorch 2.1.2 with CUDA 11.8
- cuDNN 8.9.7
- Ultralytics 8.2.103
- MMSegmentation 1.2.2
- MMEngine 0.10.5
- MMCV 2.1.0

The complete package list is stored in `environment/requirements_exact.txt`, and the main dependencies are listed in `requirements.txt`.

### Recommended installation

```bash
conda create -n tgfpnca python=3.10.13 -y
conda activate tgfpnca

pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

If the MMCV wheel is not resolved automatically, install the OpenMMLab packages with OpenMIM and then install the remaining requirements:

```bash
pip install -U openmim
mim install "mmengine==0.10.5"
mim install "mmcv==2.1.0"
pip install "mmsegmentation==1.2.2"
pip install -r requirements.txt
```

A CUDA-enabled PyTorch installation is required for reproducing the reported training times. CPU execution is supported for basic inspection and small tests but is substantially slower.

## 3. Public Datasets and Unified Layout

The experiments use the public MSRS, M3FD, LLVIP, Multispectral, and FMB datasets. Download each dataset from its official project page and comply with its original license and terms of use.

All training and evaluation scripts use the following unified layout:

```text
data/<dataset>/<split>/
├── ir/
│   ├── 000001.png
│   └── ...
├── vis/
│   ├── 000001.png
│   └── ...
├── labels/                 # Detection datasets only
│   ├── 000001.txt
│   └── ...
└── masks/                  # Segmentation datasets only
    ├── 000001.png
    └── ...
```

IR and VIS images must share the same filename stem. Detection labels are stored in normalized YOLO format:

```text
<class_id> <center_x> <center_y> <width> <height>
```

All coordinates are normalized to `[0, 1]`. Segmentation masks are single-channel class-ID PNG files; the ignore index is `255`.

### 3.1 Convert a detection dataset

The generic conversion script copies or symlinks paired images and converts `yolo_norm`, `xyxy_pixel`, or `cxcywh_pixel` labels to normalized YOLO format.

```bash
python prepare_irvis_dataset.py \
  --ir_dir /path/to/raw_dataset/infrared \
  --vis_dir /path/to/raw_dataset/visible \
  --labels_dir /path/to/raw_dataset/labels \
  --task detection \
  --label_format yolo_norm \
  --output_root data/m3fd/train \
  --mode symlink
```

For pixel-coordinate labels, change `--label_format` to `xyxy_pixel` or `cxcywh_pixel`.

### 3.2 Convert a segmentation dataset

For class-ID masks:

```bash
python prepare_irvis_dataset.py \
  --ir_dir /path/to/raw_dataset/infrared \
  --vis_dir /path/to/raw_dataset/visible \
  --masks_dir /path/to/raw_dataset/masks \
  --task segmentation \
  --output_root data/msrs/train \
  --mode symlink
```

For RGB palette masks, provide the corresponding palette file:

```bash
python prepare_irvis_dataset.py \
  --ir_dir /path/to/FMB/infrared \
  --vis_dir /path/to/FMB/visible \
  --masks_dir /path/to/FMB/masks \
  --task segmentation \
  --mask_palette_json configs/label_maps/fmb_palette_to_id.json \
  --output_root data/fmb/train \
  --mode symlink
```

The converter writes `dataset_manifest.json`, which records the source paths, sample count, label format, mask IDs, and any intentional size mismatches.

### 3.3 Development split

The supplied `data_splits/final/*.json` files contain the deterministic development split used for hyperparameter selection. Each file has:

- `development_train`: 90% of the original training split
- `development_val`: 10% of the original training split
- `full_train`: the complete original training split
- seed `123`

To regenerate a split for a newly prepared root:

```bash
python make_validation_split.py \
  --data_root data/m3fd/train \
  --output data_splits/final/m3fd_det_90_10.json \
  --val_fraction 0.10 \
  --seed 123
```

Official test sets are kept separate and are used only for final evaluation.

## 4. Frozen Downstream Evaluators

The frozen-network protocol trains downstream evaluators on the visible images of the corresponding target training split. The same checkpoint, preprocessing, confidence threshold, and evaluation protocol are then used for all fusion methods.

### 4.1 Prepare visible-only detection data

```bash
python prepare_visible_evaluator_data.py \
  --data_root data/llvip/train \
  --split_file data_splits/final/llvip_det_90_10.json \
  --output_root prepared/llvip_visible_yolo \
  --task detection \
  --num_classes 1 \
  --class_names person \
  --mode symlink
```

This command creates `images/train`, `images/val`, `labels/train`, `labels/val`, and `data.yaml`.

### 4.2 Train YOLOv8 or RT-DETR

```bash
python train_yolo_evaluator.py \
  --family yolo \
  --data_yaml prepared/llvip_visible_yolo/data.yaml \
  --model yolov8n.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 16 \
  --device 0 \
  --project outputs/evaluators \
  --name llvip_yolov8_visible \
  --seed 123
```

Use `--family rtdetr` with an RT-DETR initial checkpoint for the unseen detection evaluator.

### 4.3 Train YOLOv5

The evaluator specifications assume the official YOLOv5 repository is placed at `third_party/yolov5`. The package is compatible with the official `v7.0` release. Record the exact commit used in any rerun.

```bash
git clone --branch v7.0 https://github.com/ultralytics/yolov5.git third_party/yolov5

bash scripts/train_yolov5_evaluator.sh \
  third_party/yolov5 \
  prepared/llvip_visible_yolo/data.yaml \
  yolov5s.pt \
  --epochs 100 --batch-size 16 --img 640 --device 0 --seed 123
```

Update the `weight` fields in `configs/evaluator_specs/final/*.json` if the output location differs.

### 4.4 Prepare and train segmentation evaluators

```bash
python prepare_visible_evaluator_data.py \
  --data_root data/fmb/train \
  --split_file data_splits/final/fmb_seg_90_10.json \
  --output_root prepared/fmb_visible_mmseg \
  --task segmentation \
  --mask_palette_json configs/label_maps/fmb_palette_to_id.json \
  --mode symlink
```

Train SegFormer, DeepLabV3+, or Mask2Former with the supplied MMSegmentation configuration:

```bash
bash scripts/train_mmseg_evaluator.sh \
  configs/mmseg/final/segformer_fmb.py \
  outputs/evaluators/fmb_segformer_visible
```

The final evaluator paths are recorded in `configs/evaluator_specs/final/` for detection and in the command-line arguments for segmentation.

## 5. Stage 0: Task-Agnostic PNCA Pretraining

The paper pretrains the PNCA fusion backbone once on the MSRS and M3FD training pairs using generic fusion objectives.

### Development run

```bash
python stage0_pretrain_nca.py \
  --train_roots data/msrs/train data/m3fd/train \
  --split_files \
    data_splits/final/msrs_seg_90_10.json \
    data_splits/final/m3fd_det_90_10.json \
  --phase development \
  --output_dir outputs/stage0_development \
  --K 6 --T 8 --M 4 \
  --batch_size 16 \
  --warmup_epochs 10 \
  --training_epochs 220 \
  --seed 123 \
  --amp
```

### Final full-training run

```bash
python stage0_pretrain_nca.py \
  --train_roots data/msrs/train data/m3fd/train \
  --phase full \
  --output_dir outputs/stage0_full \
  --K 6 --T 8 --M 4 \
  --batch_size 16 \
  --warmup_epochs 10 \
  --training_epochs 220 \
  --seed 123 \
  --amp
```

Important outputs:

```text
outputs/stage0_full/stage0_final.pt
outputs/stage0_full/base_program_final.json
outputs/stage0_full/train_config.json
```

## 6. Stage 1: Evaluator-Guided Program Exploration

EPE is run independently for each target training pair. The example below uses the YOLOv8 and YOLOv5 ensemble for LLVIP detection.

```bash
python stage1_collect_programs.py \
  --task detection \
  --data_root data/llvip/train \
  --split_file data_splits/final/llvip_det_90_10.json \
  --split_name full_train \
  --fusion_checkpoint outputs/stage0_full/stage0_final.pt \
  --base_program outputs/stage0_full/base_program_final.json \
  --evaluator_specs \
    configs/evaluator_specs/final/llvip_yolov8.json \
    configs/evaluator_specs/final/llvip_yolov5.json \
  --output outputs/llvip/epe_records.json \
  --iterations 11 \
  --candidates 300 \
  --candidate_batch_size 32 \
  --elite_fraction 0.2 \
  --archive_size 60 \
  --search_mode bigram \
  --disagreement_weight 0.05 \
  --seed 123 \
  --amp
```

For segmentation, replace the evaluator arguments with matching MMSegmentation configurations and checkpoints:

```bash
python stage1_collect_programs.py \
  --task segmentation \
  --data_root data/fmb/train \
  --split_file data_splits/final/fmb_seg_90_10.json \
  --split_name full_train \
  --fusion_checkpoint outputs/stage0_full/stage0_final.pt \
  --base_program outputs/stage0_full/base_program_final.json \
  --seg_configs \
    configs/mmseg/final/segformer_fmb.py \
    configs/mmseg/final/deeplabv3plus_fmb.py \
  --seg_checkpoints \
    outputs/evaluators/fmb_segformer_visible/best_mIoU_iter_*.pth \
    outputs/evaluators/fmb_deeplabv3plus_visible/best_mIoU_iter_*.pth \
  --output outputs/fmb/epe_records.json \
  --iterations 11 --candidates 300 --elite_fraction 0.2 \
  --archive_size 60 --search_mode bigram \
  --disagreement_weight 0.05 --seed 123 --amp
```

Replace wildcard checkpoint names with the exact produced paths before running.

## 7. Stage 2: Program Policy Learning

```bash
python stage2_train_policy_prog_fixed.py \
  --data_root data/llvip/train \
  --epe_json outputs/llvip/epe_records.json \
  --phase full \
  --output_dir outputs/llvip/ppl \
  --epochs 1000 \
  --batch_size 16 \
  --base_channels 48 \
  --lr 0.0003 \
  --weight_decay 0.0001 \
  --archive_size 60 \
  --lambda_soft 1.0 \
  --lambda_best 0.5 \
  --lambda_ent 0.01 \
  --seed 123
```

Important outputs:

```text
outputs/llvip/ppl/ppl_final.pt
outputs/llvip/ppl/train_config.json
```

## 8. Fusion Inference

### Image-conditioned PPL program

```bash
python oneshot_eval_prog.py \
  --data_root data/llvip/test \
  --fusion_checkpoint outputs/stage0_full/stage0_final.pt \
  --mode ppl \
  --ppl_checkpoint outputs/llvip/ppl/ppl_final.pt \
  --output_dir outputs/llvip/fused_ppl \
  --batch_size 16 \
  --seed 123
```

### Task-agnostic base program

```bash
python oneshot_eval_prog.py \
  --data_root data/llvip/test \
  --fusion_checkpoint outputs/stage0_full/stage0_final.pt \
  --mode base \
  --program_json outputs/stage0_full/base_program_final.json \
  --output_dir outputs/llvip/fused_base
```

### Shuffled program-order ablation

```bash
python oneshot_eval_prog.py \
  --data_root data/llvip/test \
  --fusion_checkpoint outputs/stage0_full/stage0_final.pt \
  --mode ppl \
  --ppl_checkpoint outputs/llvip/ppl/ppl_final.pt \
  --shuffle_program \
  --output_dir outputs/llvip/fused_shuffled \
  --seed 123
```

## 9. Evaluation

### Detection

```bash
python evaluate_detection.py \
  --data_root data/llvip/test \
  --fused_dir outputs/llvip/fused_ppl \
  --detector_spec configs/evaluator_specs/final/llvip_yolov8.json \
  --label_format yolo_norm \
  --output outputs/llvip/detection_metrics.json
```

The script reports class-wise AP at IoU 0.5 and overall mAP over IoU thresholds 0.50:0.05:0.95 with 101-point interpolation.

### Segmentation

```bash
python evaluate_segmentation.py \
  --data_root data/fmb/test \
  --fused_dir outputs/fmb/fused_ppl \
  --config configs/mmseg/final/segformer_fmb.py \
  --checkpoint /path/to/frozen_segformer_checkpoint.pth \
  --num_classes 14 \
  --output outputs/fmb/segmentation_metrics.json
```

### Fusion quality

```bash
python evaluate_fusion.py \
  --data_root data/llvip/test \
  --fused_dir outputs/llvip/fused_ppl \
  --output outputs/llvip/fusion_metrics.json
```

The implemented fusion metrics include EN, SD, SF, MI, Qabf, and SSIM.

### Cross-evaluator generalization

Create or edit a variants JSON mapping method names to fused-image directories, then run:

```bash
python evaluate_cross_evaluator.py \
  --variants configs/cross_evaluator_variants.json \
  --data_root data/llvip/test \
  --task detection \
  --detector_spec configs/evaluator_specs/final/llvip_rtdetr.json \
  --output outputs/llvip/cross_evaluator_rtdetr.json
```

RT-DETR and Mask2Former are used only as unseen test evaluators in the corresponding cross-evaluator experiments.

## 10. Ablations and Analysis

The model-component ablations use the same training and evaluation commands with one of the following flags:

| Paper variant | Command-line flag |
|---|---|
| w/o evolving state | `--disable_state` |
| w/o ACFC | `--disable_acfc` |
| Shared ASRH | `--shared_asrh` |
| w/o SGR | `--disable_sgr` |
| w/o DRB | `--disable_drb` |
| Uniform basis weights | `--uniform_basis_weights` |
| w/o spatial gate | `--disable_spatial_gate` |
| w/o basis action embedding | `--disable_basis_action_embedding` |

Program-exploration variants are selected with:

```text
--search_mode uniform
--search_mode independent
--search_mode bigram
```

The main analysis utilities are:

```bash
python analyze_actions.py --help
python analyze_program_diversity.py --help
python plot_action_behavior.py --help
python plot_image_conditioned_programs.py --help
python plot_epe_convergence.py --help
python perturbation_robustness.py --help
python statistical_significance.py --help
```

`analyze_actions.py` produces single-action rollouts, task-dependent action usage, dynamic-basis preferences, pairwise residual cosine similarities, and residual-magnitude distributions. `analyze_program_diversity.py` reports UPR, MNHD, and DPR over the full test set.

## 11. Efficiency Measurement

Run:

```bash
python compute_efficiency.py \
  --resolution 256 \
  --K 6 --T 8 --M 4 \
  --output outputs/efficiency.json
```

The manuscript reports approximately **20.6 GFLOPs** for one PPL prediction plus one `T=8` PNCA execution at `256 x 256` resolution. The released profiler uses the convention that one multiply-accumulate is counted as one reported FLOP. It counts `Conv2d` and `Linear` arithmetic and excludes normalization, activation, pooling, softmax, indexing, and other element-wise operations. The JSON additionally provides a two-operations-per-MAC reference value to make the convention explicit.

The frozen PNCA backbone contains approximately 0.82M parameters, and the complete online model contains approximately 2.67M parameters. Parameter counts are computed directly from the instantiated models.

## 12. Seeds and Number of Runs

The reporting protocol in the current manuscript is recorded in `configs/experiment_run_counts.yaml`. This file documents the protocol; it does not automatically launch repeated experiments.

- All dataset-level quantitative performance results are means over **15 independently seeded runs per experimental setting**, including main comparisons, component ablations, parameter sensitivity, program dependency/order, cross-evaluator experiments, perturbation robustness, and adaptation-data-size comparisons. Each comparator or ablation follows its own training or adaptation procedure.
- For the full TGF-PNCA method, each run repeats EPE, trains PPL anew, and evaluates the resulting model on the same fixed test split. The pretrained PNCA backbone and evaluator checkpoints remain frozen across runs.
- The M3FD EPE convergence study also uses **15 independent runs**, but repeats **EPE only**, without PPL. In each run, one program is selected by its highest mean reward over the target training split and is applied to all test images. The convergence sweep extends to 15 iterations; the selected adaptation setting is 11 iterations, with 300 candidate programs per training pair per iteration.
- Metrics are computed separately within each run and then averaged. Entries with `mean +/- SD` use the sample standard deviation across runs (`ddof=1`); other performance entries report the mean alone. Full-test-set program statistics and archive-agreement statistics are also computed within each run before averaging across the 15 runs.
- The LLVIP controller results in supplementary Table S11 reuse the **same 15 runs per controller** reported in main-paper Table 9; they are not an additional set of experiments.
- Representative qualitative figures show individual outputs, not averages of fused images. The development split remains fixed with seed `123`, and official test sets are not used for program exploration, checkpoint selection, or hyperparameter tuning.

The `--seed 123` commands in this README and the minimal shell pipeline are **single-run examples**, not the reported number of repetitions. To follow the manuscript protocol, execute the relevant procedure with 15 distinct run seeds, keep separate output paths for each run, and aggregate the resulting per-run metrics. Keep the pretrained backbone, evaluator checkpoints, development split, and final test split fixed where specified above.

The package does not include the complete list of seeds used for the reported 15 runs, so `reported_run_seeds` is left `null` in the protocol file. Recover that list from the original run records for an exact seed-matched reproduction; no replacement seed list is inferred here. EPE writes its arguments to `<output>.config.json`, and PPL writes `train_config.json`, including the run seed. Supply the 15 corresponding EPE log files to `plot_epe_convergence.py --inputs` when plotting the reported convergence protocol; the plotting code computes statistics over the supplied runs.

## 13. Hyperparameter Selection and Final Settings

The tested ranges and selection protocol are stored in `configs/hyperparameter_selection.yaml`. The final settings are stored in `configs/paper_defaults.yaml`:

- action-space size `K = 6`
- program length `T = 8`
- dynamic residual bases `M = 4`
- EPE iterations `11`
- candidate programs per iteration `300`
- elite fraction `0.2`
- archive size `60`
- PPL epochs `1000`
- detection confidence threshold `0.25`
- evaluator-disagreement coefficient `0.05`

During development, 10% of each original training split is held out. After the settings are fixed, EPE and PPL are rerun on the complete original training split, and the official test set is evaluated only for the final report.

## 14. Minimal End-to-End Example

After editing all paths, the compact example pipeline can be run with:

```bash
export MSRS_TRAIN=data/msrs/train
export M3FD_TRAIN=data/m3fd/train
export TARGET_TRAIN=data/llvip/train
export TARGET_TEST=data/llvip/test
export YOLOV8_SPEC=configs/evaluator_specs/final/llvip_yolov8.json
export YOLOV5_SPEC=configs/evaluator_specs/final/llvip_yolov5.json

bash run_aaai_experiments.sh
```

The shell script is intentionally minimal and executes one example run. Follow Section 12 for the manuscript's repeated-run protocol. The explicit commands in this README should be used when reproducing development splits, evaluator training, segmentation experiments, ablations, or analysis figures.

## 15. Expected User-Supplied Files

Before a full reproduction, the following external resources must be supplied locally:

1. Public dataset files in the unified IR/VIS layout.
2. Initial detector weights such as `yolov8n.pt`, `yolov5s.pt`, or an RT-DETR checkpoint.
3. The official YOLOv5 repository at `third_party/yolov5` for YOLOv5 evaluator experiments.
4. Trained visible-image evaluator checkpoints, produced with the supplied configurations.
5. Dataset-specific class names and class counts when generating YOLO `data.yaml` files.

Paths in the supplied evaluator JSON files are relative examples matching the repository layout. Update only the local weight path or repository path when necessary; keep the evaluator architecture, input size, confidence threshold, and training protocol unchanged for paper-aligned reproduction.

This package includes the PNCA, EPE, and PPL implementations and the experiment utilities listed above. It does not include dedicated training entry points for the continuous-mixture and direct-discrete controller baselines in main-paper Table 9 and supplementary Table S11. Their protocol is described in supplementary Section S3.7; including their run counts in the reporting manifest does not indicate that those baseline implementations are bundled.

## Dataset Download

The five datasets used in this work are publicly available. Their original release pages are listed below.

### MSRS

MSRS provides paired infrared and visible road-scene images with semantic annotations for image fusion and downstream perception.

- [MSRS GitHub](https://github.com/Linfeng-Tang/MSRS)

### M3FD

M3FD provides infrared and visible images from diverse scenarios, together with object detection annotations.

- [M3FD / TarDAL GitHub](https://github.com/JinyuanLiu-CV/TarDAL)

### LLVIP

LLVIP is a visible-infrared paired dataset for low-light vision, including pedestrian detection and image fusion.

- [LLVIP GitHub](https://github.com/bupt-ai-cz/LLVIP)

### FMB

FMB is a full-time multimodal benchmark for infrared-visible image fusion and semantic segmentation.

- [FMB / SegMiF GitHub](https://github.com/JinyuanLiu-CV/SegMiF)

### Multispectral

The Multispectral Object Detection dataset provides multispectral traffic-scene images and object annotations for autonomous driving research.

- [Multispectral Object Detection Dataset](https://www.mi.t.u-tokyo.ac.jp/projects/mil_multispectral/index.html)

## Contact

Contact [2481177956@qq.com](mailto:2481177956@qq.com) if you have any questions.

