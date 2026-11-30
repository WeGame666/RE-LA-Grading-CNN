# Dataset Directory Structure

Raw gastroscopic images are excluded from this repository to protect patient privacy.
To reproduce the experiments with the dataset (or your own endoscopic dataset), organize the five class folders under the project root as specified in `configs/train40_shared_validation_5fold.yaml`:

```text
2026-10-28 RE LA-A+B+C+D+normal/
├── 正常食管/              # Class 0: Normal esophageal mucosa (50 images)
├── 反流性食管炎LA-A/       # Class 1: LA Grade A (50 images)
├── 反流性食管炎LA-B/       # Class 2: LA Grade B (50 images)
├── 反流性食管炎LA-C/       # Class 3: LA Grade C (50 images)
└── 反流性食管炎LA-D/       # Class 4: LA Grade D (50 images)
```

Each fold CSV (`data/splits/fold_1/train.csv` and `val.csv`, etc.) uses the following columns:
```csv
image_path,label,patient_id,center
正常食管/1-1.bmp,0,normal_1,unknown
```

If you use a different image directory name, update `data.image_root` in `configs/train40_shared_validation_5fold.yaml`.
