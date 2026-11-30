from __future__ import annotations
from torch import nn
import hashlib
from pathlib import Path
import torch
from torchvision import models

RESNET_BACKBONES = {
    "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
    "resnet34": (models.resnet34, models.ResNet34_Weights.DEFAULT),
}
MODEL_NAMES = ("efficientnet_b0", "densenet121", "mobilenet_v3_large", *RESNET_BACKBONES)

def _efficientnet_b0_weights() -> dict:
    """Load the official ImageNet weights using torchvision's corrected URL."""
    url = "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth"
    expected = "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"
    path = Path(torch.hub.get_dir()) / "checkpoints" / Path(url).name
    if path.exists():
        with path.open("rb") as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(1024 * 1024), b""): digest.update(chunk)
        if digest.hexdigest() != expected: raise RuntimeError(f"Invalid cached EfficientNet-B0 weights: {path}. Remove this cached file and retry.")
    state = torch.hub.load_state_dict_from_url(url, map_location="cpu", check_hash=True)
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""): digest.update(chunk)
    if digest.hexdigest() != expected: raise RuntimeError(f"Invalid EfficientNet-B0 weights: {path}")
    return state

def build_model(name: str, pretrained: bool = True, num_classes: int = 5, task_type: str = "classification") -> nn.Module:
    if num_classes != 5: raise ValueError("This project requires exactly 5 classes")
    if task_type not in ("classification", "regression"): raise ValueError(f"Unknown task: {task_type}")
    num_classes = 1 if task_type == "regression" else 5
    if name in RESNET_BACKBONES:
        constructor, default_weights = RESNET_BACKBONES[name]
        model = constructor(weights=default_weights if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if name in ("mobilenet_v3_large", "mobilenet"):
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights); model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        model.classifier[2] = nn.Identity()
        return model
    if name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        if pretrained: model.load_state_dict(_efficientnet_b0_weights())
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        model.classifier[0] = nn.Identity()
        return model
    if name == "densenet121":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet121(weights=weights); model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model
    raise ValueError(f"Unknown model: {name}")
