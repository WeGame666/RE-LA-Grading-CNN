from pathlib import Path
from typing import Any
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from torch.utils.data import DataLoader
from tqdm import tqdm
from .metrics import calculate_metrics
from .utils import save_json, save_classification_report, LABELS, format_metrics_table, format_class_metrics_table

@torch.no_grad()
def evaluate_model(model: torch.nn.Module, loader: DataLoader, checkpoint: Path, output_dir: Path, device: torch.device, logger: Any = None, split_label: str = "test") -> dict[str, Any]:
    if not loader.dataset: raise ValueError("Evaluation dataset is empty")
    if not checkpoint.is_file(): raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    state=torch.load(checkpoint,map_location=device,weights_only=False); model.load_state_dict(state.get("model",state)); model.to(device).eval()
    ys=[]; probs=[]; loss_sum=0.0; criterion=torch.nn.CrossEntropyLoss()
    for x,y,p in tqdm(loader,desc=f"Final Evaluation [{split_label}]",unit="batch",dynamic_ncols=True,leave=True,colour="green",file=sys.stdout,disable=False):
        x=x.to(device); y_device=y.to(device); logits=model(x); loss_sum+=float(criterion(logits,y_device))*len(y); probs.extend(torch.softmax(logits,dim=1).cpu().numpy()); ys.extend(y.numpy().tolist())
    prob=np.asarray(probs); y=np.asarray(ys); output_dir.mkdir(parents=True,exist_ok=True); metrics=calculate_metrics(y,prob); metrics["loss"]=loss_sum/max(1,len(loader.dataset))
    if split_label != "test": metrics["evaluation_split"]=split_label
    if logger is not None: logger.info("Evaluation split metrics\n%s\nPer-class metrics:\n%s",format_metrics_table([(split_label,metrics["loss"],metrics)]),format_class_metrics_table(metrics))
    save_json(metrics,output_dir/"metrics.json")
    save_classification_report(metrics,output_dir/"classification_report.csv")
    fig,ax=plt.subplots(figsize=(7,6)); ConfusionMatrixDisplay(np.asarray(metrics["confusion_matrix"]),display_labels=LABELS).plot(ax=ax,cmap="Blues",colorbar=False); fig.tight_layout(); fig.savefig(output_dir/"confusion_matrix.png",dpi=160); plt.close(fig)
    return metrics
