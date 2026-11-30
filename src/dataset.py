from __future__ import annotations
from pathlib import Path
from typing import Any
import pandas as pd
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

REQUIRED = {"image_path", "label", "patient_id", "center"}
class EndoscopyDataset(Dataset):
    def __init__(self, csv_path: str | Path, image_root: str | Path = ".", transform: Any = None, check_images: bool = True):
        self.csv_path = Path(csv_path); self.root = Path(image_root); self.transform = transform
        if not self.csv_path.is_file(): raise FileNotFoundError(f"Missing dataset CSV: {self.csv_path}")
        self.frame = pd.read_csv(self.csv_path)
        missing = REQUIRED - set(self.frame.columns)
        if missing: raise ValueError(f"CSV {self.csv_path} missing columns: {sorted(missing)}")
        self.frame["label"] = pd.to_numeric(self.frame.label, errors="raise").astype(int)
        invalid = sorted(set(self.frame.label) - set(range(5)))
        if invalid: raise ValueError(f"Labels must be 0..4; found {invalid}")
        bad = []
        if check_images:
            for p in self.frame.image_path:
                full = self._path(p)
                try:
                    with Image.open(full) as im: im.verify()
                except (OSError, UnidentifiedImageError): bad.append(str(full))
        if bad: raise ValueError(f"Corrupt or missing images ({len(bad)}): {bad[:10]}")
    def _path(self, value: str) -> Path:
        p = Path(str(value)); return p if p.is_absolute() else self.root / p
    def __len__(self) -> int: return len(self.frame)
    def __getitem__(self, index: int) -> tuple[Any, int, str]:
        row = self.frame.iloc[index]; path = self._path(row.image_path)
        with Image.open(path) as im: image = im.convert("RGB")
        if self.transform: image = self.transform(image)
        return image, int(row.label), str(path)

def leakage_report(csv_paths: dict[str, str | Path]) -> dict[str, Any]:
    frames: dict[str, pd.DataFrame] = {}
    for split, path in csv_paths.items():
        p = Path(path)
        if p.exists(): frames[split] = pd.read_csv(p)
    reports: dict[str, Any] = {"checked_splits": list(frames), "patient_overlap": {}, "image_overlap": {}}
    for col, key in (("patient_id", "patient_overlap"), ("image_path", "image_overlap")):
        for i, a in enumerate(frames):
            for b in list(frames)[i+1:]:
                if col in frames[a] and col in frames[b]:
                    sa, sb = set(frames[a][col].dropna().astype(str)), set(frames[b][col].dropna().astype(str))
                    sa = {x for x in sa if x.strip() and x.lower() != "nan"}
                    sb = {x for x in sb if x.strip() and x.lower() != "nan"}
                    overlap = sorted(sa & sb)
                    reports[key][f"{a}_vs_{b}"] = {"count": len(overlap), "examples": overlap[:20]}
    reports["leakage_detected"] = any(v["count"] for section in ("patient_overlap", "image_overlap") for v in reports[section].values())
    return reports
