# 基于 GAN 的发型迁移网络

<div align="center">

  [English](README.md) | [中文](README.zh-CN.md)

</div>

> 基于 **StyleGAN2 隐空间编辑**的交互式发型迁移。本仓库是论文 *Barbershop: Getting Your Haircut via Self-Supervised Learning* (ICCV 2021) 的实现。

[![Python](https://img.shields.io/badge/python-3.7-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/pytorch-1.7.1-orange.svg)]()
[![CUDA](https://img.shields.io/badge/cuda-11.0-green.svg)]()
[![License](https://img.shields.io/badge/license-MIT-lightgrey.svg)]()

---

## 目录

- [项目概述](#项目概述)
- [模型架构](#模型架构)
- [结果展示](#结果展示)
- [仓库结构](#仓库结构)
- [核心组件](#核心组件)
- [环境安装](#环境安装)
- [快速上手](#快速上手)
- [评估指标](#评估指标)
- [参考文献](#参考文献)

---

## 项目概述

本项目实现了一个**非局部发型迁移**框架，将发型编辑解耦为两个独立属性 —— **结构**（发型形状 / 轮廓）和 **外观**（发色 / 纹理）。给定三张图像 —— 一张**身份人像**、一张**发型参考**、一张**发色参考** —— 网络会在保留被摄者面部身份的同时，合成一张具有目标发型结构和外观的新人像。

不同于存在身份漂移或属性纠缠问题的 GAN 反演基线，Barbershop 通过在预训练 StyleGAN2 生成器的 **W+** 和 **F-S** 隐空间不同层级上混合 latent，实现了 *忠实的身份保持* 和 *自由的发型组合*。

### 能力一览

| 功能 | 说明 |
| --- | --- |
| **身份保持** | 在仅编辑头发区域的同时，被摄者面部特征完全保留 |
| **结构迁移** | 从参考图拷贝发型长度、卷曲、蓬松度和分缝 |
| **发色迁移** | 可自由应用任意发色 —— 金色、棕色、银发、红色、渐变色 —— 从参考图提取 |
| **多属性混合** | 一次前向即可混合 A 图结构 + B 图发色 |
| **平滑融合** | 通过膨胀/腐蚀后的头发遮罩在发根处实现无缝过渡 |

---

## 模型架构

整个流水线是一个建立在冻结的 StyleGAN2-FFHQ 生成器之上的**三阶段优化过程**。

```
 ┌──────────────────────────────────────────────────────────────────┐
 │                        三阶段流水线                              │
 │                                                                    │
 │  阶段 1 · Embedding（嵌入反演）                                    │
 │  ┌────────────┐   ┌────────────┐   ┌────────────┐                │
 │  │ 身份人像    │   │ 发型参考    │   │ 发色参考    │                │
 │  └─────┬──────┘   └─────┬──────┘   └─────┬──────┘                │
 │        ▼                ▼                ▼                         │
 │   W+ latent          W+ latent         W+ latent                  │
 │   + F latent         + F latent        + F latent                 │
 │   （反演）             （反演）          （反演）                   │
 │        │                │                │                         │
 │  阶段 2 · Alignment（对齐）                                       │
 │  ┌────────────────────────────────────────────┐                   │
 │  │  BiSeNet 人脸解析 → 16 类语义分割遮罩       │                   │
 │  │  优化 latent 使生成头发区域匹配目标          │                   │
 │  └────────────────────────────────────────────┘                   │
 │        │                │                                          │
 │  阶段 3 · Blending（融合）                                        │
 │  ┌────────────────────────────────────────────┐                   │
 │  │  隐空间插值 → 身份 × 发色 平滑融合          │                   │
 │  │  LPIPS + VGG-Style + 脸/发区域感知损失       │                   │
 │  └────────────────────────────────────────────┘                   │
 │        │                                                           │
 │        ▼                                                           │
 │  输出 1024×1024 最终人像                                           │
 └──────────────────────────────────────────────────────────────────┘
```

### 隐空间设计

| 空间 | 作用层数 | 控制范围 |
| --- | --- | --- |
| **Z** | — | 高斯噪声（不直接使用） |
| **W** | 1 层 | 全局风格（经 8 层 MLP 映射） |
| **W+** | 18 层 | 逐层风格码 —— *前 6 层* 控制粗粒度发型结构 |
| **F** | 64×64 特征图 | 第 3 层的中间特征图 |
| **S** | 逐层风格 | 残差风格修正，用于细粒度控制 |

### 损失函数

| 损失 | 阶段 | 公式 / 用途 |
| --- | --- | --- |
| **L₂ + LPIPS** | Embedding | 像素级 + 感知级重建 |
| **P-norm 正则化** | Embedding | 约束 latent 保持在 StyleGAN2 图像流形内 |
| **L_F** | Embedding | 中间 F 特征漂移的 L1 惩罚 |
| **交叉熵** | Alignment | 匹配生成分割与目标遮罩 |
| **VGG-Style (Gram)** | Alignment | 匹配参考头发区域的纹理 |
| **LPIPS (脸 / 发)** | Blending | 保持脸部不变、融合头发外观 |

---

## 结果展示

以下样例均由本仓库代码在 1024×1024 分辨率下生成。

### 1. 结构 + 发色联合迁移

身份来自 **92**，发型参考 **90**，发色参考 **90**。

| 身份 | 发型参考 | 结果 |
| --- | --- | --- |
| ![](assets/results/sample1_identity.png) | ![](assets/results/sample1_hairstyle.png) | ![](assets/results/sample1_result.png) |

> 被摄者面部特征（眼睛、眉毛、鼻子、嘴）完整保留；发型长度、卷曲与金发色调与参考图一致。

---

### 2. 男性短发 + 温暖红色染发

身份来自 **32**，发型参考 **8007**，发色参考 **3007**。

| 身份 | 发型参考 | 发色参考 | 结果 |
| --- | --- | --- | --- |
| ![](assets/results/sample2_identity.png) | ![](assets/results/sample2_hairstyle.jpg) | ![](assets/results/sample2_color.jpg) | ![](assets/results/sample2_result.png) |

---

### 3. 同一身份 × 多种发色调色板

同一人物（**02359**），三种不同目标颜色 / 发型组合：

| 金发 | 棕发 | 银发 |
| --- | --- | --- |
| ![](assets/results/sample3_blonde.png) | ![](assets/results/sample3_brown.png) | ![](assets/results/sample3_silver.png) |

---

### 4. 评估指标

`Evaluation/` 目录下包含 Fréchet Inception Distance (FID)、感知相似度 (PSNR / SSIM)、TTUR 收敛的 GAN 基线（DCGAN、BEGAN、WGAN-GP）评估脚本。

| 指标 | 越低越好 | 适用范围 |
| --- | --- | --- |
| **FID** | ✅ | 生成器逼真度 vs. FFHQ |
| **PSNR / SSIM** | ❌ | 头发区域保真度 |
| **LPIPS** | ✅ | 身份保持（脸部区域） |

---

## 仓库结构

```
.
├── models/
│   ├── stylegan2/           # StyleGAN2 生成器（移植自 NVlabs）
│   ├── face_parsing/        # BiSeNet（ResNet18 backbone，16 类）
│   ├── Embedding.py         # 阶段 1：W+ / F-S 隐空间反演
│   ├── Alignment.py         # 阶段 2：发型结构对齐
│   ├── Blending.py          # 阶段 3：隐空间插值融合
│   └── Net.py               # 生成器封装 + PCA 正则化
├── losses/
│   ├── vgg_loss.py          # VGG-19 感知损失
│   ├── lpips/               # AlexNet / SqueezeNet / VGG-16 LPIPS
│   ├── style/               # Gram 矩阵风格损失
│   ├── align_loss.py        # 分割交叉熵 + 风格损失
│   ├── blend_loss.py        # 脸/发分离 LPIPS
│   └── embedding_loss.py    # L2 + LPIPS + P-norm + L_F
├── utils/                   # 双三次下采样、人脸关键点、模型下载
├── datasets/                # ImagesDataset 数据封装
├── Evaluation/              # FID (TTUR)、PSNR、SSIM 评估脚本
├── align_face.py            # FFHQ 风格人脸对齐（dlib 68 点）
├── new hairstyle generation.py   # Demo 入口脚本
├── environment/             # Conda 环境文件
├── assets/results/          # README 使用的结果展示图
└── pretrained_models/       # 首次运行自动下载：
    ├── ffhq.pt              # StyleGAN2 FFHQ 1024×1024 (EMA)
    └── seg.pth              # BiSeNet 分割权重
```

---

## 核心组件

### 1. StyleGAN2 生成器
**文件**: `models/stylegan2/model.py`

骨干生成器在 1024×1024 分辨率下工作。采用带权重解调的调制卷积（StyleGAN v2）、常量输入以及 8 层 MLP 映射网络，从 512 维 W 向量产生 18 个逐层风格码。

```python
class Generator(nn.Module):
    def __init__(self, size=1024, style_dim=512, n_mlp=8, channel_multiplier=2)
```

### 2. BiSeNet 人脸解析
**文件**: `models/face_parsing/model.py`

双路径语义分割网络，使用 ResNet-18 上下文路径和注意力细化模块。输出 **16 类遮罩**（头发 = 类 10），用于在对齐与融合阶段定位头发区域。

### 3. 阶段 1 — Embedding
**文件**: `models/Embedding.py`

将每张人像投影到 W+ (18×512) + F (64×64×512) 隐空间。W+ 反演联合优化全部 18 层；F-S 细化冻结粗层（0–S_index），对细层的风格 / 特征 latent 使用 LPIPS + P-norm 正则进行优化。

### 4. 阶段 2 — Alignment
**文件**: `models/Alignment.py`

优化身份 latent 的前 6 层风格码，使生成图像的头发分割与发型参考的头发区域匹配。头发-皮肤边界的风格损失保证对齐后的结构在固定外观下依然自然合理。

### 5. 阶段 3 — Blending
**文件**: `models/Blending.py`

在 W+ 空间对身份 latent 与发色 latent 进行插值。插值权重逐层生效并由膨胀后的头发遮罩门控，实现身份 ↔ 发色之间的平滑过渡且不污染脸部。

---

## 环境安装

### 依赖要求

- Python 3.7
- PyTorch 1.7.1 + CUDA 11.0
- dlib 19.22.1（人脸对齐用）

```bash
conda env create -f environment/environment.yml
conda activate Barbershop
```

### 预训练权重

首次运行时会从 Google Drive 自动下载：

| 文件 | 用途 |
| --- | --- |
| `pretrained_models/ffhq.pt` | StyleGAN2 生成器（EMA，1024×1024 FFHQ） |
| `pretrained_models/seg.pth` | BiSeNet 人脸分割 |
| `cache/shape_predictor_68_face_landmarks.dat` | dlib 68 点关键点检测 |

---

## 快速上手

```bash
# 1. 将未对齐人像对齐到 1024×1024
python align_face.py -unprocessed_dir unprocessed -output_dir input/face

# 2. 运行完整流水线（Embedding → Alignment → Blending）
python "new hairstyle generation.py" \
    --sign realistic \
    --smooth 5 \
    --learning_rate 0.01 \
    --W_steps 1100 \
    --FS_steps 30
```

### CLI 参数说明

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--sign` | `realistic` | `realistic` = 保持身份；`fidelity` = 完全匹配目标发型 |
| `--size` | `1024` | StyleGAN2 输出分辨率 |
| `--learning_rate` | `0.01` | PGD 优化器学习率 |
| `--W_steps` | `1100` | Embedding W 空间优化步数 |
| `--FS_steps` | `30` | Embedding F-S 细化步数 |
| `--align_steps1` / `--align_steps2` | `150` / `30` | Alignment 优化步数 |
| `--blend_steps` | `200` | Blending 优化步数 |
| `--p_norm_lambda` | `0.001` | W+ latent P-norm 正则系数 |
| `--l_F_lambda` | `0.1` | 中间 F 特征漂移惩罚系数 |
| `--ce_lambda` | `1.0` | 分割交叉熵权重 |
| `--style_lambda` | `4e4` | 风格损失（Gram 矩阵）权重 |

### 输出目录

所有生成结果保存在 `output/`：

```
output/
├── W+/                  # 每张图的 W+ latent + 反演可视化
├── FS/                  # 每张图的 F (64×64) + S latent
├── Align_realistic/     # 对齐后的 latent 混合 + 预览图
├── Blend_realistic/     # 最终融合 latent + 预览图
└── <ID1>_<ID2>_<ID3>_realistic.png   # 最终 1024×1024 人像
```

---

## 参考文献

**论文**
- **Barbershop: Getting Your Haircut via Self-Supervised Learning**，Yang 等，ICCV 2021。[arXiv:2106.07461](https://arxiv.org/abs/2106.07461)

**使用的预训练模型**
- **StyleGAN2** — Karras 等，*Analyzing and Improving the Image Quality of StyleGAN*，CVPR 2020。
- **BiSeNet** — Yu 等，*BiSeNet V2: Bilateral Network with Guided Aggregation for Real-time Semantic Segmentation*，T-IP 2021。
- **LPIPS** — Zhang 等，*The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*，CVPR 2018。
- **FFHQ** — Karras 等，*A Style-Based Generator Architecture for Generative Adversarial Networks*，CVPR 2019。

**相关工作**
- II2S (Zhu 等，ECCV 2022) — 隐空间反演用于属性编辑。
- StyleAlign (Yang 等，ECCV 2022) — 通过 style-code 操作进行身份保持编辑。
- HairCLIP (Wei 等，CVPR 2022) — 基于 CLIP 的文本引导发型编辑。

---

## 许可证

MIT License。详见 [LICENSE](LICENSE)。

注意：预训练权重（`ffhq.pt`、`seg.pth`、人脸关键点模型）遵循其原始上游许可证 —— 请参阅对应上游仓库。

---

## 贡献

原始实现来自 Barbershop 论文作者。本仓库在此基础上进行了重构和文档化。欢迎提交 Pull Request！
