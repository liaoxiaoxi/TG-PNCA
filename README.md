# TGF-PNCA: Task-Guided Infrared and Visible Image Fusion with Programmed Neural Cellular Automata

By Xiaoxi Liao, Yongdong Xu\*  
\*Corresponding author.

This repository provides the implementation of TGF-PNCA, a task-guided infrared and visible image fusion framework. TGF-PNCA adapts a frozen fusion backbone through evaluator-guided program exploration and image-conditioned program prediction.
<img width="1606" height="786" alt="tu2" src="https://github.com/user-attachments/assets/8663db6b-6c1c-42c6-b877-2f2edbe2d47c" />
<img width="1646" height="780" alt="actionspecific" src="https://github.com/user-attachments/assets/b7ae733d-4463-4efe-bd1b-0088d148e62b" />
<br><br>

## Requirements

The core experimental environment is:

- Python 3.10.13
- PyTorch 2.1.2
- CUDA 11.8
- cuDNN 8.9.7
- Ultralytics 8.2.103
- MMSegmentation 1.2.2
- MMEngine 0.10.5
- MMCV 2.1.0

Experiments were conducted on Ubuntu 22.04.4 LTS with an NVIDIA GeForce RTX 4090 GPU.

You can install PyTorch and the matching torchvision version for CUDA 11.8 with:

```bash
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
```

The detection and segmentation experiments additionally use the Ultralytics and OpenMMLab packages listed above.

## To test

Set the input image paths and the PNCA and PPL checkpoint paths before running:

```bash
python test.py
```

Inference predicts an image-conditioned action program and executes it with the frozen PNCA backbone. No online program search or downstream task evaluator is required at inference.

## To train

Set the dataset paths and training settings before running:

```bash
python train.py
```

The training and adaptation procedure consists of the following stages:

1. Pretrain the task-agnostic PNCA fusion backbone and then freeze it.
2. Train downstream evaluators on labeled target-domain visible images and then freeze them.
3. Perform Evaluator-Guided Program Exploration (EPE) on labeled target image pairs.
4. Train the Program Policy Learning (PPL) predictor using the resulting program archives and rewards.

Target adaptation requires labeled target training data. The PNCA backbone remains frozen during EPE and PPL.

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


