from typing import Any
import json
from pathlib import Path
from torchvision import transforms

def build_transforms(config: dict[str, Any], train: bool = False) -> transforms.Compose:
    # torchvision Resize expects (height, width), unlike the paper's width × height notation.
    h, w = config["image_size"]
    ops: list[Any] = [transforms.Resize((h, w))]
    if train:
        aug = config["augmentation"]
        ops += [transforms.RandomHorizontalFlip(p=float(aug["horizontal_flip"])), transforms.RandomRotation(degrees=float(aug["rotation_degrees"])), transforms.ColorJitter(brightness=float(aug["brightness"]), contrast=float(aug["contrast"]), saturation=float(aug["saturation"]))]
    norm = config["normalization"]
    mean, std = norm.get("mean"), norm.get("std")
    if mean is None or std is None:
        stats_path = Path(config["data"]["stats_file"])
        if not stats_path.is_absolute():
            stats_path = Path(__file__).resolve().parents[1] / stats_path
        if not stats_path.is_file():
            raise FileNotFoundError(f"Training RGB statistics are missing: {stats_path}. Run python compute_stats.py --fold {config.get('fold', 1)} first.")
        stats = json.loads(stats_path.read_text(encoding="utf-8")); mean, std = stats["mean"], stats["std"]
        norm["mean"], norm["std"] = mean, std
    ops += [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
    return transforms.Compose(ops)
