from __future__ import annotations
import json, logging, os, random, platform, sys
from pathlib import Path
from typing import Any
import subprocess
import numpy as np
import torch

LABELS = ["normal", "LA_A", "LA_B", "LA_C", "LA_D"]

def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_config(path: str | Path) -> dict[str, Any]:
    import yaml
    with Path(path).open(encoding="utf-8") as f: return yaml.safe_load(f)

def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"la.{log_path}"); logger.setLevel(logging.INFO); logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    # INFO logs go to stdout; many SSH/IDE terminals color stderr red by default.
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(log_path, encoding="utf-8")):
        h.setFormatter(fmt); logger.addHandler(h)
    return logger

def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

def save_classification_report(metrics: dict[str, Any], path: Path) -> None:
    """Save sklearn's report with per-class and macro specificity."""
    import pandas as pd
    frame = pd.DataFrame(metrics["classification_report"]).T
    values = {label: metrics["class_specificity"][i] for i, label in enumerate(LABELS)}
    values["macro avg"] = metrics["specificity_macro"]
    frame["specificity"] = pd.Series(values, dtype=float)
    frame.to_csv(path)

def format_metrics_table(rows: list[tuple[str, float, dict[str, Any]]]) -> str:
    headers = ("Split", "Loss", "ACC", "Precision", "Recall", "Specificity (macro)", "Macro F1", "Weighted F1", "AUC (OvO macro)", "PR-AUC")
    values = [headers]
    for split, loss, m in rows:
        def fmt(value: Any) -> str:
            return "N/A" if value is None else f"{float(value):.4f}"
        values.append((split, fmt(loss), fmt(m.get("accuracy")), fmt(m.get("precision_macro")), fmt(m.get("recall_macro")), fmt(m.get("specificity_macro")), fmt(m.get("macro_f1")), fmt(m.get("weighted_f1")), fmt(m.get("auc_ovo_macro")), fmt(m.get("pr_auc_macro"))))
    widths = [max(len(str(row[i])) for row in values) for i in range(len(headers))]
    line = "+-" + "-+-".join("-" * width for width in widths) + "-+"
    body = ["| " + " | ".join(str(v).ljust(widths[i]) for i, v in enumerate(row)) + " |" for row in values]
    return "\n".join([line, body[0], line, *body[1:], line])

def format_class_metrics_table(metrics: dict[str, Any]) -> str:
    headers = ("Class", "Precision", "Sensitivity", "Specificity", "F1", "Support")
    names = LABELS
    values = [headers]
    for i, name in enumerate(names):
        values.append((name, *(f"{metrics[key][i]:.4f}" for key in ("class_precision", "class_recall", "class_specificity", "class_f1")), str(metrics["support"][i])))
    widths = [max(len(str(row[i])) for row in values) for i in range(len(headers))]
    line = "+-" + "-+-".join("-" * width for width in widths) + "-+"
    body = ["| " + " | ".join(str(v).ljust(widths[i]) for i, v in enumerate(row)) + " |" for row in values]
    return "\n".join([line, body[0], line, *body[1:], line])

def log_config_table(logger: logging.Logger, config: dict[str, Any], prefix: str = "CONFIGURATION") -> None:
    rows: list[tuple[str, str]] = []
    def walk(value: Any, parent: str = "") -> None:
        if isinstance(value, dict):
            for key, item in value.items(): walk(item, f"{parent}.{key}" if parent else str(key))
        else:
            rows.append((parent, json.dumps(value, ensure_ascii=False, default=str)))
    walk(config)
    width = max([len("Parameter")] + [len(k) for k, _ in rows])
    logger.info("%s\n+-%s-+-%s-+\n| %-*s | %s |\n+-%s-+-%s-+\n%s",
                prefix, "-" * width, "-" * 48, width, "Parameter", "Value", "-" * width, "-" * 48,
                "\n".join(f"| {k.ljust(width)} | {v} |" for k, v in rows))

def environment_info() -> dict[str, str]:
    import torchvision
    return {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__, "cuda": str(torch.version.cuda), "platform": platform.platform()}

def resolve_device(device: str = "auto", gpu: int | None = None) -> torch.device:
    if device == "cpu" or not torch.cuda.is_available(): return torch.device("cpu")
    idx = gpu if gpu is not None else (torch.cuda.current_device() if device in ("auto", "cuda") else int(device.split(":")[-1]))
    torch.cuda.set_device(idx)
    return torch.device(f"cuda:{idx}")

def gpu_status(device: torch.device) -> str:
    try:
        if device.type == "cuda":
            idx = device.index if device.index is not None else torch.cuda.current_device()
            result = subprocess.run(["nvidia-smi", f"--id={idx}", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2, check=True)
            util, used, total = [part.strip() for part in result.stdout.strip().split(",")]
            return f"GPU {util}% util, {used}/{total} MiB memory"
    except Exception: pass
    try:
        if device.type == "cuda":
            free, total = torch.cuda.mem_get_info(device)
            return f"GPU memory {free/2**30:.1f}/{total/2**30:.1f} GiB free (utilization unavailable)"
    except Exception: pass
    return "GPU monitor unavailable"
