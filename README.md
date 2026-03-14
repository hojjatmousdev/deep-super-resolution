# Deep Super Resolution (DSR)

![Computer Vision](https://img.shields.io/badge/Domain-Computer%20Vision-blue.svg)
![Deep Learning](https://img.shields.io/badge/Field-Deep%20Learning-orange.svg)
![Super Resolution](https://img.shields.io/badge/Task-Super%20Resolution-green.svg)

A high-performance research framework for Single Image Super Resolution (SISR). This project focuses on utilizing Convolutional Neural Networks (CNNs) to reconstruct high-resolution images from their low-resolution counterparts, significantly improving visual quality and detail preservation.

## 🌟 Key Features

- **CNN-Based Architectures**: Implementation of state-of-the-art super-resolution models (e.g., SRCNN, VDSR).
- **Automated Pipeline**: End-to-end training and evaluation workflow for consistent experimentation.
- **Advanced Preprocessing**: Optimized data loading and bicubic downsampling pipelines for robust model training.
- **Quality Metrics**: Integrated evaluation using Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index (SSIM).

## 🏗️ System Architecture

The SISR process involves:
1.  **Low-Res Generation**: Preprocessing high-resolution ground truth data through downsampling and interpolation.
2.  **Feature Extraction**: Applying deep convolutional layers to learn non-linear mappings between LR and HR patches.
3.  **Image Reconstruction**: Re-assembling the high-frequency components to produce the final upscaled output.

## 📂 Repository Structure

- `datasets/`: Scripts for dataset loading and image augmentation.
- `models/`: CNN architecture definitions for super-resolution tasks.
- `training/`: Orchestration logic for model training and checkpointing.
- `evaluation/`: Implementation of image quality assessment metrics.
- `inference/`: Deployment scripts for enhancing new images.

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Enhancement Inference
```bash
python inference/super_resolve_image.py --input sample_lr.jpg --model weights/dsr_model.pth
```

---
*Developed by Hojjat Seyed Mousavi | AI/ML R&D Manager*
