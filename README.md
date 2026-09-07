# 🚨 SafeCrowd — Real-Time Crowd Monitoring System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white"/>
  <img src="https://img.shields.io/badge/Swin_Transformer-Backbone-green?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge"/>
</p>

<p align="center">
  <b>Deep learning–based crowd density estimation with real-time heatmap visualization and automated SAFE / DANGER occupancy alerts — deployed as a Flask web application.</b>
</p>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Demo](#-demo)
- [Architecture](#-architecture)
- [Datasets](#-datasets)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Authors](#-authors)
- [Acknowledgements](#-acknowledgements)
- [References](#-references)

---

## 🔍 Overview

**SafeCrowd** is a real-time crowd monitoring system that uses deep learning to:

- Estimate the number of people in a crowd image
- Generate a **JET-colormap heatmap** overlay showing density distribution
- Automatically trigger a **SAFE** ✅ or **DANGER** 🚨 alert based on a user-defined occupancy threshold

The system is built on the **Swin Transformer** backbone with a transposed convolution decoder, trained on **ShanghaiTech** (Part A & B) and fine-tuned on **JHU-Crowd++** for strong cross-domain generalization. It is deployed as a lightweight **Flask web application** that runs on a standard CPU — no GPU required.

> 📄 Published as a research paper by K. Aravind Kumar, M. Hemanth Kumar, and B. Gowripriya  
> Department of CSE (Data Science), RGMCET, Nandyal, Andhra Pradesh, India.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🧠 **Swin Transformer Backbone** | Hierarchical shifted-window attention for multi-scale crowd understanding |
| 🗺️ **Density Heatmap** | JET colormap overlay alpha-blended at 60:40 ratio on the original image |
| 🔢 **Headcount Estimation** | Parallel regression head predicts total crowd count as a scalar |
| 🚨 **Occupancy Alert** | Real-time SAFE / DANGER banner based on user-set capacity threshold |
| 🔲 **Multi-Scale Tiling** | Auto-activates for high-density scenes, improving accuracy by 15–22% |
| 🌐 **Web Interface** | Responsive Flask + Bootstrap 5 UI — no ML expertise needed to operate |
| ⚡ **CPU Friendly** | Runs on any Linux server with ≥ 4 GB RAM; inference in under 1 second |
| 📦 **Multi-Dataset Training** | ShanghaiTech Part A & B + JHU-Crowd++ for robust generalization |

---

## 🎬 Demo

> Upload a crowd image → Set a capacity threshold → Get headcount + heatmap + alert instantly.

```
[ Upload Image ]  →  [ Set Threshold: 200 ]  →  [ Analyze Crowd ]
        ↓
  Estimated Count: 347
  Status: 🚨 DANGER
  Heatmap: [JET overlay image]
```

The complete workflow from button click to displayed results typically takes **2–3 seconds** on a standard CPU server.

---

## 🏗️ Architecture

```
Input Image (any resolution)
        │
        ▼
┌──────────────────────────────┐
│   Preprocessing              │
│   Resize → 224×224           │
│   Normalize (ImageNet stats) │
└──────────────┬───────────────┘
               │
               ▼
┌──────────────────────────────────────────────────┐
│         Swin Transformer Backbone                │
│         (swin_tiny_patch4_window7_224)           │
│                                                  │
│  Stage 1: 56×56 × 96 ch                         │
│  Stage 2: 28×28 × 192 ch                        │
│  Stage 3: 14×14 × 384 ch                        │
│  Stage 4:  7×7  × 768 ch  ──────────┐           │
└─────────────────────────────────────┼───────────┘
                                      │
               ┌──────────────────────┤
               │                      │
               ▼                      ▼
┌──────────────────────┐   ┌─────────────────────┐
│  Transposed Conv     │   │  Count Regressor     │
│  Decoder             │   │                      │
│  7×7  → 14×14 (256ch)│   │  AdaptiveAvgPool     │
│  14×14→ 28×28 (128ch)│   │  → FC Layer          │
│  28×28→112×112 (64ch)│   │  → Scalar Count ✓    │
│  112  → 224×224 (32ch│   └─────────────────────┘
│  → 1ch Density Map ✓ │
└──────────────────────┘
               │
               ▼
┌──────────────────────────────┐
│  Heatmap Generation          │
│  Bilinear upsample → orig res│
│  Normalize → JET colormap    │
│  Alpha blend (60:40)         │
└──────────────┬───────────────┘
               │
               ▼
     SAFE ✅ / DANGER 🚨
```

### Multi-Scale Tiling

When the initial density map sum exceeds **1.2**, the image is divided into **4 equal quadrants**, each processed independently through the full model, and the resulting density maps are summed. This delivers **15–22% lower MAE** in high-density scenes.

---

## 📊 Datasets

| Dataset | Images | Avg. Count | Max Count | Used For |
|---|---|---|---|---|
| ShanghaiTech Part A | 482 | 501 | 3,000 | Primary training |
| ShanghaiTech Part B | 716 | 123 | — | Primary training |
| JHU-Crowd++ | 4,372 | Varied | — | Fine-tuning (cross-domain) |

**Ground Truth Generation:**  
Each head point annotation `(x, y)` is convolved with a Gaussian kernel (σ = 3) to produce a density map. The map is renormalized so its spatial sum equals the annotated headcount `N`:

```
D'(i,j) = D(i,j) / ΣD(i,j) × N
```

---

## ⚙️ Installation

### Prerequisites

- Python 3.8+
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/safecrowd.git
cd safecrowd
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**requirements.txt:**
```
torch>=1.12.0
torchvision>=0.13.0
timm>=0.6.0
flask>=2.2.0
opencv-python>=4.6.0
numpy>=1.23.0
Pillow>=9.2.0
scipy>=1.9.0
```

### 3. Download Pretrained Weights

Place the trained model weights file in the project root:

```
safecrowd/
└── crowd_swin_model.pth   ← put your weights here
```

> If you do not have the weights, retrain the model using the training script below.

---

## 🚀 Usage

### Run the Web Application

```bash
python app.py
```

Open your browser at `http://localhost:5000`

1. **Upload** a crowd image (JPG / PNG)
2. **Set** your safe capacity threshold (e.g., `200`)
3. Click **Analyze Crowd**
4. View the **headcount**, **heatmap**, and **SAFE / DANGER alert**

---

### Train the Model

```bash
# Phase 1 — Train on ShanghaiTech (Part A + B)
python train.py --dataset shanghaitech --epochs 50 --lr 1e-5 --batch_size 4

# Phase 2 — Fine-tune on JHU-Crowd++
python train.py --dataset jhu --epochs 20 --lr 1e-6 --weights crowd_swin_model.pth

# Phase 3 — Count refinement
python train.py --dataset jhu --epochs 10 --lr 1e-6 --count_loss_weight 0.5 --weights crowd_swin_model.pth
```

### Evaluate

```bash
python evaluate.py --dataset shanghaitech_A --weights crowd_swin_model.pth
```

### Single Image Inference

```bash
python predict.py --image path/to/crowd.jpg --threshold 300 --weights crowd_swin_model.pth
```

---

## 📈 Results

### ShanghaiTech Part A Benchmark

| Method | Backbone | MAE ↓ | RMSE ↓ |
|---|---|---|---|
| MCNN (2016) | Multi-column CNN | 110.2 | 173.2 |
| CSRNet (2018) | VGG-16 + Dilated Conv | 68.2 | 115.0 |
| SANet (2018) | Encoder-Decoder CNN | 67.0 | 104.5 |
| CAN (2019) | VGG-16 + Attention | 62.3 | 100.0 |
| TransCrowd (2022) | Vision Transformer | 61.3 | 103.4 |
| CCTwins (2023) | Swin-Large | 58.9 | 99.2 |
| **SafeCrowd (Ours)** | **Swin-Tiny + Decoder** | **66.8** | **112.5** |

> ✅ SafeCrowd is the **only system** in this comparison that ships a full deployment pipeline with occupancy alerting and a web interface.

### Multi-Scale Tiling Ablation

| Density | Count Range | MAE (No Tile) | MAE (Tiled) | Improvement |
|---|---|---|---|---|
| Low | < 100 | 9.2 | 9.1 | 1.1% |
| Medium | 100–500 | 48.3 | 44.7 | 7.5% |
| **High** | **> 500** | **112.6** | **93.1** | **17.3%** |

### Feature Comparison

| Feature | Manual | YOLO-Det | CSRNet | **SafeCrowd** |
|---|---|---|---|---|
| Real-Time Counting | ❌ | ✅ | ✅ | ✅ |
| Dense Crowd Support | ❌ | ❌ | ✅ | ✅ |
| Density Heatmap | ❌ | ❌ | ✅ | ✅ |
| Occupancy Alert | ❌ | ❌ | ❌ | ✅ |
| Web Interface | ❌ | ❌ | ❌ | ✅ |
| Handles Occlusion | ❌ | ❌ | Partial | ✅ |
| Multi-Dataset Training | N/A | COCO | ShanghaiTech | Shanghai + JHU |

---

## 📁 Project Structure

```
safecrowd/
│
├── app.py                    # Flask web application entry point
├── model.py                  # CrowdSwinTransformer architecture
├── train.py                  # Multi-phase training script
├── evaluate.py               # Evaluation on benchmark datasets
├── predict.py                # Single-image inference utility
│
├── utils/
│   ├── density_map.py        # Gaussian density map generation
│   ├── tiling.py             # Multi-scale tiling inference
│   └── heatmap.py            # JET colormap heatmap generation
│
├── templates/
│   └── index.html            # Flask Jinja2 frontend template
│
├── static/
│   ├── css/                  # Bootstrap 5 + custom dark theme styles
│   └── uploads/              # Uploaded images and heatmap outputs
│
├── crowd_swin_model.pth      # Pretrained model weights (download separately)
├── requirements.txt          # Python dependencies
└── README.md
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Deep Learning Framework | PyTorch |
| Backbone | Swin Transformer (TIMM library) |
| Web Framework | Flask |
| Frontend | Bootstrap 5, Jinja2 |
| Image Processing | OpenCV, Pillow |
| Numerical Computing | NumPy, SciPy |
| Training Optimizer | AdamW |
| Loss Function | Hybrid L1 (density map + count consistency) |

---

## 👨‍💻 Authors

| Name | Roll No. | Email |
|---|---|---|
| K. Aravind Kumar | 22091A3208 | 22091A3208@rgmcet.edu.in |
| M. Hemanth Kumar | 22091A3236 | 22091A3236@rgmcet.edu.in |
| B. Gowripriya | 22091A3223 | 22091A3223@rgmcet.edu.in |

**Project Guide:** Mrs. P V Prasanna Kumari, Assistant Professor, Dept. of CSE (DS)  
**Institution:** Rajeev Gandhi Memorial College of Engineering and Technology, Nandyal, Andhra Pradesh, India

---

## 🙏 Acknowledgements

- **Mrs. P V Prasanna Kumari** for expert guidance, constructive feedback, and encouragement throughout the project.
- The open-source research community behind the [ShanghaiTech](https://github.com/desenzhou/ShanghaiTechDataset) and [JHU-Crowd++](http://www.crowd-counting.com/) benchmark datasets.
- [Ross Wightman](https://github.com/rwightman/pytorch-image-models) for the TIMM library and pretrained Swin Transformer implementations.
- The Department of CSE (Data Science), RGMCET, Nandyal for laboratory facilities and academic support.

---

## 📚 References

1. Z. Liu et al., "Swin Transformer: Hierarchical vision transformer with shifted windows," *ICCV*, 2021.
2. C. C. Loy et al., "Crowd counting and profiling: Methodology and evaluation," *Springer*, 2013.
3. Y. Zhang et al., "Single-image crowd counting via multi-column convolutional neural network," *CVPR*, 2016.
4. Y. Li et al., "CSRNet: Dilated convolutional neural networks for understanding highly congested scenes," *CVPR*, 2018.
5. W. Liu et al., "Context-aware crowd counting," *CVPR*, 2019.
6. D. Liang et al., "TransCrowd: Weakly-supervised crowd counting with transformers," *Science China Information Sciences*, 2022.
7. B. Dong et al., "CCST: Crowd counting with Swin Transformer," *The Visual Computer*, 2023.
8. V. A. Sindagi et al., "JHU-Crowd++: Large-scale crowd counting dataset and benchmark method," *IEEE TPAMI*, 2022.
9. R. Wightman, "PyTorch Image Models (TIMM)," GitHub, 2019.
10. X. Cao et al., "Scale aggregation network for accurate and efficient crowd counting," *ECCV*, 2018.
11. H. Lee et al., "Training a regression-based model to count cars based on ranked image pairs and triplets," *IEEE Access*, 2024.
12. W. Xu et al., "Autoscale: Learning to scale for crowd counting," *IJCV*, 2022.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<p align="center">Made with ❤️ at RGMCET, Nandyal &nbsp;|&nbsp; Department of CSE (Data Science) &nbsp;|&nbsp; 2025</p>
