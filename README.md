# Endoscopic Los Angeles (LA) Grading of Reflux Esophagitis

Official PyTorch implementation for five-class endoscopic classification of reflux esophagitis severity based on the Los Angeles (LA) classification:
`normal (0)`, `LA_A (1)`, `LA_B (2)`, `LA_C (3)`, and `LA_D (4)`.

This repository reproduces the five-fold cross-validation experiments across six ImageNet-pretrained convolutional neural network backbones (`ResNet-18`, `ResNet-34`, `ResNet-50`, `DenseNet-121`, `MobileNetV3-Large`, and `EfficientNet-B0`) and six random seeds (`42, 52, 62, 72, 82, 92`).

---

## 1. Environment Setup

Python 3.9+ is required (3.10 or 3.11 recommended).

```bash
git clone <your-repo-url>
cd LA_Classification

python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
# Install PyTorch & torchvision matching your CUDA version from https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Verify GPU availability:
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

## 2. Dataset Preparation

Due to patient privacy and institutional ethics policies, raw gastroscopic images are not included in this repository. Please refer to `data/README.md` for the required directory structure.

- Fixed stratified five-fold splits (`fold_1` through `fold_5`, 200 training / 50 validation images per fold; 40 training / 10 validation per class) and fold-specific RGB normalization statistics (`train_stats.json`) are provided under `data/splits/`.
- Place the five class image folders under `./2026-10-28 RE LA-A+B+C+D+normal/` (or update `data.image_root` in `configs/train40_shared_validation_5fold.yaml`).

To recompute fold-specific RGB normalization statistics on custom data:
```bash
for fold in 1 2 3 4 5; do
  python compute_stats.py --config configs/train40_shared_validation_5fold.yaml --fold "$fold"
done
```

---

## 3. Experimental Configuration

All experimental hyperparameters are preserved unchanged in `configs/train40_shared_validation_5fold.yaml`:

| Setting | Value |
| :--- | :--- |
| Input resolution | `448 × 448` RGB |
| Cross-validation | Stratified 5-fold (`40` train / `10` val per class per fold) |
| Random seeds | `42, 52, 62, 72, 82, 92` |
| Backbones | `ResNet-18`, `ResNet-34`, `ResNet-50`, `DenseNet-121`, `MobileNetV3-Large`, `EfficientNet-B0` |
| Training augmentation | Horizontal flip (`p=0.5`), random rotation (`±180°`), color jitter (`brightness=0.5, contrast=0.5, saturation=0.5`) |
| Loss & optimizer | Cross-Entropy Loss, Adam (`lr=0.0002`, `weight_decay=0.0001`, `batch_size=8`) |
| Scheduler | `ReduceLROnPlateau` monitoring `val_weighted_f1` (`patience=10`, `factor=0.2`) |
| Epochs | `50` (classification) |
| Checkpoint selection | Highest validation weighted F1 per fold |

---

## 4. Reproducing the Experiments

### Run all 6 models × 6 seeds × 5 folds (classification)
```bash
# Single GPU (sequential)
python run_shared_validation.py --tasks classification --parallel 1 --gpu 0

# Multi-GPU (e.g., 2 GPUs)
python run_shared_validation.py --tasks classification --gpus 0 1
```

### Run a specific model and seed (e.g., EfficientNet-B0, seed 92)
```bash
python run_shared_validation.py --models efficientnet_b0 --tasks classification --seeds 92 --parallel 1 --gpu 0
```

### Run a single fold directly
```bash
python scripts/train.py --config configs/train40_shared_validation_5fold.yaml --model efficientnet_b0 --task-type classification --fold 1 --seed 92 --gpu 0
python scripts/test.py --config configs/train40_shared_validation_5fold.yaml --model efficientnet_b0 --task-type classification --fold 1 --seed 92 --gpu 0
```

Outputs are written to `outputs_train40_shared_validation_5fold/`, organized by `<model>/classification/fold_<1-5>/seed_<seed>/`, containing `history.csv`, `validation_eval/metrics.json`, `validation_eval/classification_report.csv`, and `validation_eval/confusion_matrix.png`.

---

## 5. Summary of Results (Best Seed per Model, 5-Fold CV)

| Model | Best Seed | Accuracy (%) | Precision (%) | F1 Score (%) | AUROC (%) | AP (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0** | 92 | **79.20 ± 2.28** | **80.90 ± 2.57** | **79.00 ± 2.26** | **94.53 ± 2.27** | **85.11 ± 3.40** |
| ResNet-34 | 72 | 78.00 ± 5.10 | 78.90 ± 5.43 | 77.75 ± 5.23 | 92.62 ± 1.69 | 79.78 ± 4.44 |
| MobileNetV3-Large | 72 | 77.60 ± 2.61 | 78.56 ± 3.02 | 77.50 ± 2.84 | 92.85 ± 1.46 | 80.20 ± 5.36 |
| DenseNet-121 | 72 | 77.20 ± 3.35 | 78.69 ± 3.69 | 77.03 ± 3.74 | 91.85 ± 2.11 | 79.46 ± 5.13 |
| ResNet-18 | 42 | 76.40 ± 4.10 | 77.35 ± 4.88 | 76.15 ± 4.72 | 93.06 ± 2.10 | 80.62 ± 5.16 |
| ResNet-50 | 62 | 75.60 ± 5.73 | 77.22 ± 6.28 | 75.31 ± 5.67 | 93.02 ± 2.14 | 80.65 ± 6.01 |

---

## 6. Code Verification

```bash
python -m compileall -q .
python -m unittest discover -s tests -v
```

---

## 7. License

This project is released under the [MIT License](LICENSE).
