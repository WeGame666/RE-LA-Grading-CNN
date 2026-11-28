<div align="center">

# Endoscopic Los Angeles (LA) Grading of Reflux Esophagitis

**Official PyTorch Implementation for Five-Class Endoscopic Severity Grading**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Task](https://img.shields.io/badge/Task-5--Class%20LA%20Grading-117A65)](#overview)
[![Validation](https://img.shields.io/badge/Protocol-5--Fold%20CV%20%C3%97%206%20Seeds-1B4F72)](#experimental-setup)
[![License: MIT](https://img.shields.io/badge/License-MIT-F39C12.svg)](LICENSE)

[Overview](#overview) · [Quick Start](#quick-start) · [Results](#experimental-results) · [Loss Curves](#training--validation-loss-curves) · [Confusion Matrices](#aggregated-confusion-matrices) · [Dataset](#dataset-structure)

</div>

---

## Overview

This repository provides the reproducible PyTorch codebase for automated endoscopic grading of **reflux esophagitis** into five categories based on the **Los Angeles (LA) classification**:

`Normal (0)` · `LA A (1)` · `LA B (2)` · `LA C (3)` · `LA D (4)`

We benchmark **six ImageNet-pretrained CNN backbones** (`EfficientNet-B0`, `ResNet-34`, `MobileNetV3-Large`, `DenseNet-121`, `ResNet-18`, and `ResNet-50`) under a unified stratified **5-fold cross-validation** protocol (`40` training / `10` validation images per class per fold) across **six random seeds** (`42, 52, 62, 72, 82, 92`).

---

## Quick Start

### 1. Install Dependencies
```bash
git clone <your-repo-url>
cd LA_Classification
pip install -r requirements.txt
```
> **Note:** Install `torch` and `torchvision` matching your local CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/) if needed.

### 2. Place Dataset
Put the five class folders under `./2026-10-28 RE LA-A+B+C+D+normal/` (see [`data/README.md`](data/README.md)). Fixed 5-fold splits and fold-specific RGB normalization stats are already included in `data/splits/`.

### 3. Run in One Command

**Reproduce the best-performing model (`EfficientNet-B0`, Seed 92, 5 folds):**
```bash
python run_shared_validation.py --models efficientnet_b0 --tasks classification --seeds 92 --gpu 0
```

**Reproduce all 6 models × 6 seeds × 5 folds:**
```bash
python run_shared_validation.py --tasks classification --gpu 0
```

<details>
<summary><b>Advanced Usage (Multi-GPU, Single Fold, Custom Stats & Unit Tests)</b></summary>

<br>

- **Multi-GPU execution (e.g., 2 GPUs):**
  ```bash
  python run_shared_validation.py --tasks classification --gpus 0 1
  ```
- **Sequential single-GPU execution (lower VRAM):**
  ```bash
  python run_shared_validation.py --tasks classification --parallel 1 --gpu 0
  ```
- **Train & evaluate a single fold:**
  ```bash
  python scripts/train.py --config configs/train40_shared_validation_5fold.yaml --model efficientnet_b0 --task-type classification --fold 1 --seed 92 --gpu 0
  python scripts/test.py  --config configs/train40_shared_validation_5fold.yaml --model efficientnet_b0 --task-type classification --fold 1 --seed 92 --gpu 0
  ```
- **Recompute fold-specific RGB normalization stats (for custom data):**
  ```bash
  for fold in 1 2 3 4 5; do python compute_stats.py --config configs/train40_shared_validation_5fold.yaml --fold "$fold"; done
  ```
- **Run syntax check & unit tests:**
  ```bash
  python -m compileall -q .
  python -m unittest discover -s tests -v
  ```

</details>

---

## Experimental Results

### Overall Five-Fold Cross-Validation Performance (Best Seed per Model)

| Model | Best Seed | Accuracy (%) | Precision (%) | F1 Score (%) | AUROC (%) | AP (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0** | **92** | **79.20 ± 2.28** | **80.90 ± 2.57** | **79.00 ± 2.26** | **94.53 ± 2.27** | **85.11 ± 3.40** |
| **ResNet-34** | 72 | 78.00 ± 5.10 | 78.90 ± 5.43 | 77.75 ± 5.23 | 92.62 ± 1.69 | 79.78 ± 4.44 |
| **MobileNetV3-Large** | 72 | 77.60 ± 2.61 | 78.56 ± 3.02 | 77.50 ± 2.84 | 92.85 ± 1.46 | 80.20 ± 5.36 |
| **DenseNet-121** | 72 | 77.20 ± 3.35 | 78.69 ± 3.69 | 77.03 ± 3.74 | 91.85 ± 2.11 | 79.46 ± 5.13 |
| **ResNet-18** | 42 | 76.40 ± 4.10 | 77.35 ± 4.88 | 76.15 ± 4.72 | 93.06 ± 2.10 | 80.62 ± 5.16 |
| **ResNet-50** | 62 | 75.60 ± 5.73 | 77.22 ± 6.28 | 75.31 ± 5.67 | 93.02 ± 2.14 | 80.65 ± 6.01 |

> *Note: Best seed is selected by highest 5-fold mean accuracy (macro F1 as tie-breaker). Values are mean ± SD across 5 folds. Bold indicates the best mean performance per metric.*

<details>
<summary><b>Click to expand Class-wise Five-Fold Performance (Table 2: Normal / LA A / LA B / LA C / LA D)</b></summary>

<br>

| Model (Best Seed) | LA Grade | Precision (%) | Recall (%) | Specificity (%) | F1 Score (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0** (`92`) | Normal | 84.37 ± 5.62 | 94.00 ± 8.94 | 95.50 ± 2.09 | 88.61 ± 4.46 |
|  | LA A | 82.83 ± 12.18 | 74.00 ± 8.94 | 95.50 ± 3.71 | 77.10 ± 3.19 |
|  | LA B | 81.44 ± 13.94 | 66.00 ± 11.40 | 95.50 ± 4.11 | 71.63 ± 6.67 |
|  | LA C | 65.61 ± 7.17 | 74.00 ± 13.42 | 90.00 ± 3.54 | 68.86 ± 6.92 |
|  | LA D | 90.22 ± 6.06 | 88.00 ± 8.37 | 97.50 ± 1.77 | 88.81 ± 4.56 |
| **ResNet-34** (`72`) | Normal | 82.21 ± 8.13 | 90.00 ± 7.07 | 95.00 ± 2.50 | 85.78 ± 6.51 |
|  | LA A | 79.72 ± 15.45 | 68.00 ± 4.47 | 95.00 ± 4.68 | 72.82 ± 7.72 |
|  | LA B | 75.28 ± 9.22 | 82.00 ± 8.37 | 93.00 ± 3.26 | 78.17 ± 6.96 |
|  | LA C | 74.61 ± 13.20 | 66.00 ± 15.17 | 94.00 ± 3.79 | 69.13 ± 11.42 |
|  | LA D | 82.67 ± 10.31 | 84.00 ± 15.17 | 95.50 ± 2.74 | 82.83 ± 10.92 |
| **MobileNetV3-Large** (`72`) | Normal | 81.17 ± 9.16 | 90.00 ± 7.07 | 94.50 ± 3.26 | 85.05 ± 6.35 |
|  | LA A | 71.15 ± 6.32 | 74.00 ± 8.94 | 92.50 ± 1.77 | 72.44 ± 7.15 |
|  | LA B | 71.68 ± 12.95 | 72.00 ± 10.95 | 92.00 ± 5.42 | 70.80 ± 6.90 |
|  | LA C | 76.89 ± 6.40 | 66.00 ± 11.40 | 95.00 ± 1.77 | 70.63 ± 7.85 |
|  | LA D | 91.92 ± 7.92 | 86.00 ± 8.94 | 98.00 ± 2.09 | 88.60 ± 6.65 |
| **DenseNet-121** (`72`) | Normal | 82.47 ± 12.79 | 84.00 ± 5.48 | 95.00 ± 3.95 | 82.67 ± 6.12 |
|  | LA A | 69.86 ± 8.20 | 74.00 ± 8.94 | 91.50 ± 4.18 | 71.19 ± 4.32 |
|  | LA B | 72.24 ± 5.66 | 68.00 ± 20.49 | 93.50 ± 2.24 | 68.99 ± 11.80 |
|  | LA C | 78.38 ± 14.66 | 72.00 ± 14.83 | 94.00 ± 5.18 | 73.27 ± 7.70 |
|  | LA D | 90.51 ± 11.17 | 88.00 ± 8.37 | 97.50 ± 3.06 | 89.02 ± 8.54 |
| **ResNet-18** (`42`) | Normal | 84.29 ± 14.18 | 90.00 ± 12.25 | 95.50 ± 4.11 | 86.72 ± 11.72 |
|  | LA A | 68.23 ± 11.04 | 70.00 ± 7.07 | 91.50 ± 3.79 | 68.87 ± 8.14 |
|  | LA B | 73.56 ± 19.35 | 62.00 ± 19.24 | 94.50 ± 3.71 | 66.71 ± 18.49 |
|  | LA C | 72.42 ± 8.31 | 78.00 ± 10.95 | 92.00 ± 3.71 | 74.14 ± 2.44 |
|  | LA D | 88.22 ± 7.60 | 82.00 ± 10.95 | 97.00 ± 2.09 | 84.34 ± 4.06 |
| **ResNet-50** (`62`) | Normal | 83.43 ± 11.42 | 92.00 ± 8.37 | 95.00 ± 3.95 | 87.02 ± 7.39 |
|  | LA A | 82.72 ± 6.33 | 74.00 ± 16.73 | 96.00 ± 2.24 | 77.16 ± 10.17 |
|  | LA B | 70.89 ± 6.27 | 68.00 ± 13.04 | 93.00 ± 2.09 | 68.97 ± 8.89 |
|  | LA C | 64.58 ± 16.95 | 70.00 ± 18.71 | 89.00 ± 6.98 | 65.39 ± 11.55 |
|  | LA D | 84.46 ± 14.18 | 74.00 ± 19.49 | 96.50 ± 2.85 | 78.00 ± 14.60 |

</details>

---

## Training & Validation Loss Curves

<p align="center">
  <img src="assets/loss_curves_best_seed.png" alt="Training and Validation Loss Curves Across Six Models" width="96%"/>
</p>

> **Figure 1.** Five-fold mean training and validation cross-entropy loss curves over 50 epochs under each model's best-performing random seed. `EfficientNet-B0 (Seed 92)` achieves the fastest convergence and lowest validation loss (`0.711` at epoch 12, stabilizing at `0.84–0.88`).

---

## Aggregated Confusion Matrices

<p align="center">
  <img src="assets/confusion_matrices_best_seed.png" alt="Aggregated Confusion Matrices of Six Backbone Networks" width="96%"/>
</p>

> **Figure 2.** Five-fold aggregated confusion matrices under each model's best random seed (*n* = 250 validation instances per model; 50 per class). Predictions concentrate strongly on the main diagonal, with errors clustered primarily between adjacent grades (`LA B ↔ LA C`, `LA A → Normal`).

---

## Experimental Setup

All configurations are fixed in [`configs/train40_shared_validation_5fold.yaml`](configs/train40_shared_validation_5fold.yaml):

| Component | Configuration |
| :--- | :--- |
| **Image Size** | `448 × 448` RGB |
| **Split Protocol** | Stratified 5-fold CV (`200` train / `50` val per fold; `40 / 10` per class) |
| **Random Seeds** | `42, 52, 62, 72, 82, 92` |
| **Augmentation** | Horizontal flip (`p=0.5`), rotation (`±180°`), color jitter (`0.5 / 0.5 / 0.5`) |
| **Optimization** | Cross-Entropy Loss, Adam (`lr=2e-4`, `weight_decay=1e-4`, `batch_size=8`, `50` epochs) |
| **LR Scheduler** | `ReduceLROnPlateau` on `val_weighted_f1` (`patience=10`, `factor=0.2`) |
| **Model Selection** | Best validation weighted F1 checkpoint per fold |

---

## Dataset Structure

Due to patient privacy and institutional ethics policies, raw gastroscopic images are not distributed in this repository. Organize your images as follows (details in [`data/README.md`](data/README.md)):

```text
2026-10-28 RE LA-A+B+C+D+normal/
├── 正常食管/              # Class 0: Normal
├── 反流性食管炎LA-A/       # Class 1: LA Grade A
├── 反流性食管炎LA-B/       # Class 2: LA Grade B
├── 反流性食管炎LA-C/       # Class 3: LA Grade C
└── 反流性食管炎LA-D/       # Class 4: LA Grade D
```

---

## Repository Structure

```text
LA_Classification/
├── assets/                     # Paper figures (loss curves & confusion matrices)
├── configs/                    # Fixed YAML experimental configuration
├── data/splits/                # Fixed 5-fold CSV splits & RGB normalization stats
├── scripts/                    # Training, evaluation, and batch execution scripts
├── src/                        # Models, dataset, transforms, trainer, and metrics
├── tests/                      # Unit tests
├── run_shared_validation.py    # One-command 5-fold CV runner
├── requirements.txt            # Python dependencies
└── LICENSE                     # MIT License
```

---

## License

This project is released under the [MIT License](LICENSE).
