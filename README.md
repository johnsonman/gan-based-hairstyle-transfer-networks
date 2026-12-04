# GAN-based Hairstyle Transfer Networks

<div align="center">

  [English](README.md) | [中文](README.zh-CN.md)

</div>

> Interactive hair style transfer based on **StyleGAN2 latent space editing**. Implementation of *Barbershop: Getting Your Haircut via Self-Supervised Learning* (ICCV 2021).

[![Python](https://img.shields.io/badge/python-3.7-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/pytorch-1.7.1-orange.svg)]()
[![CUDA](https://img.shields.io/badge/cuda-11.0-green.svg)]()
[![License](https://img.shields.io/badge/license-MIT-lightgrey.svg)]()

---

## Table of Contents

- [Overview](#overview)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Key Components](#key-components)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Metrics](#metrics)
- [References](#references)

---

## Overview

This project implements a **non-local hair transfer** framework that decouples hairstyle editing into two independent attributes — **structure** (hair shape / layout) and **appearance** (hair color / texture). Given three images — an **identity portrait**, a **hairstyle reference**, and a **hair-color reference** — the network synthesizes a new portrait that preserves the subject's facial identity while transferring the desired hair structure and appearance.

Unlike GAN inversion baselines that suffer from identity drift or entangled editing, Barbershop achieves *faithful identity preservation* and *free hairstyle combination* by mixing latents across different layers of a pre-trained StyleGAN2 generator in **W+** and **F-S** latent spaces.

### What it can do

| Capability | Description |
| --- | --- |
| **Identity preservation** | Keeps the subject's face untouched while editing only hair regions |
| **Structure transfer** | Copies haircut length, curls, volume, and parting from a reference |
| **Color transfer** | Applies any hair tone — blonde, brunette, silver, red, gradient — from a reference |
| **Multi-attribute mix** | Mix structure from image A with color from image B in one shot |
| **Smooth blending** | Seamless transition across hair-skin boundary via dilated/eroded hair masks |

---

## Model Architecture

The pipeline is a **three-stage optimization** built on top of a frozen StyleGAN2-FFHQ generator.

```
 ┌──────────────────────────────────────────────────────────────────┐
 │                       Three-Stage Pipeline                        │
 │                                                                    │
 │  Stage 1 · Embedding                                              │
 │  ┌────────────┐   ┌────────────┐   ┌────────────┐                │
 │  │ Identity   │   │ Hairstyle  │   │ Hair Color │                │
 │  │    img     │   │    img     │   │    img     │                │
 │  └─────┬──────┘   └─────┬──────┘   └─────┬──────┘                │
 │        ▼                ▼                ▼                         │
 │   W+ latent          W+ latent         W+ latent                  │
 │   + F latent         + F latent        + F latent                 │
 │   (inversion)        (inversion)       (inversion)                │
 │        │                │                │                         │
 │  Stage 2 · Alignment                                               │
 │  ┌────────────────────────────────────────────┐                   │
 │  │  BiSeNet face parsing → 16-class seg mask   │                   │
 │  │  Optimize latent to match target hair region │                  │
 │  └────────────────────────────────────────────┘                   │
 │        │                │                                          │
 │  Stage 3 · Blending                                                │
 │  ┌────────────────────────────────────────────┐                   │
 │  │  Interpolate latents → smooth identity×color │                  │
 │  │  LPIPS + VGG-Style + Face-hair region loss   │                  │
 │  └────────────────────────────────────────────┘                   │
 │        │                                                           │
 │        ▼                                                           │
 │  Final 1024×1024 portrait                                          │
 └──────────────────────────────────────────────────────────────────┘
```

### Latent space design

| Space | Layers | Controls |
| --- | --- | --- |
| **Z** | — | Gaussian noise (not used directly) |
| **W** | 1 | Global style (mapped via 8-layer MLP) |
| **W+** | 18 | Per-layer style code — *first 6 layers* control coarse hair structure |
| **F** | 64×64 feature | Intermediate feature map at layer 3 |
| **S** | Per-layer style | Residual style refinement for fine-grained control |

### Loss functions

| Loss | Where | Formula / Purpose |
| --- | --- | --- |
| **L₂ + LPIPS** | Embedding | Pixel-level + perceptual reconstruction |
| **P-norm regularizer** | Embedding | Keeps latents in StyleGAN2's image manifold |
| **L_F** | Embedding | L1 penalty on intermediate F drift |
| **Cross-entropy** | Alignment | Matches generated segmentation to target mask |
| **VGG-Style (Gram)** | Alignment | Matches texture of source hair region |
| **LPIPS (face / hair)** | Blending | Keeps face untouched, blends hair appearance |

---

## Results

All samples below are produced by this implementation on 1024×1024 faces.

### 1. Structure + color transfer

Identity from **92**, hairstyle from **90**, color from **90**.

| Identity | Hairstyle Ref | Result |
| --- | --- | --- |
| ![](assets/results/sample1_identity.png) | ![](assets/results/sample1_hairstyle.png) | ![](assets/results/sample1_result.png) |

> Subject's facial features (eyes, brows, nose, mouth) are preserved; hair length, curls, and blonde tone match the hairstyle reference.

---

### 2. Male hair + warm red dye

Identity from **32**, hairstyle from **8007**, color from **3007**.

| Identity | Hairstyle Ref | Color Ref | Result |
| --- | --- | --- | --- |
| ![](assets/results/sample2_identity.png) | ![](assets/results/sample2_hairstyle.jpg) | ![](assets/results/sample2_color.jpg) | ![](assets/results/sample2_result.png) |

---

### 3. Multi-haircolor palette on one identity

Same subject (**02359**), three different target color/style combinations:

| Blonde | Brown | Silver |
| --- | --- | --- |
| ![](assets/results/sample3_blonde.png) | ![](assets/results/sample3_brown.png) | ![](assets/results/sample3_silver.png) |

---

### 4. Metrics

Evaluation scripts in `Evaluation/` cover Fréchet Inception Distance (FID), Perceptual Similarity (PSNR / SSIM), and TTUR-converged GAN baselines (DCGAN, BEGAN, WGAN-GP).

| Metric | Lower is better | Scope |
| --- | --- | --- |
| **FID** | ✅ | Generator realism vs. FFHQ |
| **PSNR / SSIM** | ❌ | Hair region fidelity |
| **LPIPS** | ✅ | Identity preservation (face area) |

---

## Repository Structure

```
.
├── models/
│   ├── stylegan2/           # StyleGAN2 Generator (ported from NVlabs)
│   ├── face_parsing/        # BiSeNet (ResNet18 backbone, 16 classes)
│   ├── Embedding.py         # Stage 1: W+ / F-S latent inversion
│   ├── Alignment.py         # Stage 2: hair structure alignment
│   ├── Blending.py          # Stage 3: latent interpolation
│   └── Net.py               # Generator wrapper + PCA regularizer
├── losses/
│   ├── vgg_loss.py          # VGG-19 perceptual loss
│   ├── lpips/               # AlexNet / SqueezeNet / VGG-16 LPIPS
│   ├── style/               # Gram-matrix style loss
│   ├── align_loss.py        # Segmentation cross-entropy + style
│   ├── blend_loss.py        # Face-hair split LPIPS
│   └── embedding_loss.py    # L2 + LPIPS + P-norm + L_F
├── utils/                   # Bicubic downsample, shape predictor, model downloader
├── datasets/                # ImagesDataset wrapper
├── Evaluation/              # FID (TTUR), PSNR, SSIM scripts
├── align_face.py            # FFHQ-style face alignment (dlib 68 landmarks)
├── new hairstyle generation.py   # Demo entry point
├── environment/             # Conda environment file
├── assets/results/          # Showcase images used in README
└── pretrained_models/       # Auto-downloaded at first run:
    ├── ffhq.pt              # StyleGAN2 FFHQ 1024×1024 (EMA)
    └── seg.pth              # BiSeNet segmentation weights
```

---

## Key Components

### 1. StyleGAN2 Generator
**File**: `models/stylegan2/model.py`

The backbone generator operates at 1024×1024 resolution. It uses modulated convolutions with weight demodulation (StyleGAN v2), constant input, and a mapping network that produces 18 layer-specific style codes from a 512-dim W vector.

```python
class Generator(nn.Module):
    def __init__(self, size=1024, style_dim=512, n_mlp=8, channel_multiplier=2)
```

### 2. BiSeNet Face Parsing
**File**: `models/face_parsing/model.py`

Dual-path semantic segmentation with a ResNet-18 context path and an attention refinement module. Produces **16-class masks** (hair = class 10), used to localize hair regions during alignment and blending.

### 3. Stage 1 — Embedding
**File**: `models/Embedding.py`

Projects each portrait into W+ (18×512) + F (64×64×512) latent codes. W+ inversion optimizes all 18 layers jointly; F-S refinement freezes coarse layers (0–S_index) and optimizes style/feature latents of fine layers with LPIPS + P-norm regularization.

### 4. Stage 2 — Alignment
**File**: `models/Alignment.py`

Optimizes the first 6 style layers of the identity latent so that generated hair segmentation matches the hairstyle reference's hair region. A style loss on the hair-skin boundary ensures the aligned structure is plausible under a fixed appearance.

### 5. Stage 3 — Blending
**File**: `models/Blending.py`

Interpolates between identity and color latents in W+ space. The interpolation weight is per-layer and gated by the dilated hair mask, giving a smooth identity↔color transition without bleeding into the face.

---

## Installation

### Requirements

- Python 3.7
- PyTorch 1.7.1 + CUDA 11.0
- dlib 19.22.1 (for face alignment)

```bash
conda env create -f environment/environment.yml
conda activate Barbershop
```

### Pretrained weights

Weights are downloaded automatically on first run from Google Drive:

| File | Purpose |
| --- | --- |
| `pretrained_models/ffhq.pt` | StyleGAN2 generator (EMA, 1024×1024 FFHQ) |
| `pretrained_models/seg.pth` | BiSeNet face parsing |
| `cache/shape_predictor_68_face_landmarks.dat` | dlib landmark detector |

---

## Quick Start

```bash
# 1. Align input portraits to 1024×1024
python align_face.py -unprocessed_dir unprocessed -output_dir input/face

# 2. Run the full pipeline (Embedding → Alignment → Blending)
python "new hairstyle generation.py" \
    --sign realistic \
    --smooth 5 \
    --learning_rate 0.01 \
    --W_steps 1100 \
    --FS_steps 30
```

### Configuration via CLI

| Flag | Default | Meaning |
| --- | --- | --- |
| `--sign` | `realistic` | `realistic` = preserve identity; `fidelity` = match target hair exactly |
| `--size` | `1024` | StyleGAN2 output resolution |
| `--learning_rate` | `0.01` | PGD optimizer learning rate |
| `--W_steps` | `1100` | Embedding W-space optimization steps |
| `--FS_steps` | `30` | Embedding F-S refinement steps |
| `--align_steps1` / `--align_steps2` | `150` / `30` | Alignment optimization steps |
| `--blend_steps` | `200` | Blending optimization steps |
| `--p_norm_lambda` | `0.001` | W+ latent P-norm regularizer |
| `--l_F_lambda` | `0.1` | Intermediate F drift penalty |
| `--ce_lambda` | `1.0` | Segmentation cross-entropy weight |
| `--style_lambda` | `4e4` | Style loss (Gram matrix) weight |

### Outputs

All generated results go to `output/`:

```
output/
├── W+/                  # Per-image W+ latents + inversion visualizations
├── FS/                  # Per-image F (64×64) + S latents
├── Align_realistic/     # Aligned latent mixes + preview images
├── Blend_realistic/     # Final blended latents + preview images
└── <ID1>_<ID2>_<ID3>_realistic.png   # Final 1024×1024 portraits
```

---

## References

**Paper**
- **Barbershop: Getting Your Haircut via Self-Supervised Learning**, Yang et al., ICCV 2021. [arXiv:2106.07461](https://arxiv.org/abs/2106.07461)

**Pretrained models used**
- **StyleGAN2** — Karras et al., *Analyzing and Improving the Image Quality of StyleGAN*, CVPR 2020.
- **BiSeNet** — Yu et al., *BiSeNet V2: Bilateral Network with Guided Aggregation for Real-time Semantic Segmentation*, T-IP 2021.
- **LPIPS** — Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*, CVPR 2018.
- **FFHQ** — Karras et al., *A Style-Based Generator Architecture for Generative Adversarial Networks*, CVPR 2019.

**Related work**
- II2S (Zhu et al., ECCV 2022) — latent inversion for attribute editing.
- StyleAlign (Yang et al., ECCV 2022) — identity-preserving editing via style-code manipulation.
- HairCLIP (Wei et al., CVPR 2022) — text-guided hair editing with CLIP.

---

## License

MIT License. See [LICENSE](LICENSE) for details.

Note: pretrained weights (`ffhq.pt`, `seg.pth`, shape predictor) are redistributed under their original licenses — see upstream repositories for terms.

---

## Contributors

Original implementation by the Barbershop authors. Refactored and documented for this repository. Pull requests welcome!
