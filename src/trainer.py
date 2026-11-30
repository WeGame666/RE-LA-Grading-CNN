from __future__ import annotations
from pathlib import Path
from typing import Any
import csv, time, sys
import numpy as np
import torch
from tqdm import tqdm
from torch import nn
from torch.utils.data import DataLoader
from .metrics import calculate_metrics
from .utils import gpu_status, save_json, environment_info, format_metrics_table, format_class_metrics_table, log_config_table, LABELS

def _run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, optimizer: Any = None, scaler: Any = None, amp: bool = False, progress_desc: str | None = None) -> tuple[float, list[int], np.ndarray]:
    training = optimizer is not None; model.train(training); loss_sum=0.0; ys: list[int]=[]; ps: list[np.ndarray]=[]
    iterator = tqdm(loader, desc=progress_desc, unit="batch", dynamic_ncols=True, leave=True, colour="green", file=sys.stdout, disable=False) if progress_desc else loader
    for images, labels, _ in iterator:
        images=images.to(device, non_blocking=True); labels=labels.to(device, non_blocking=True)
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device_type=device.type, enabled=amp and device.type=="cuda"):
            logits=model(images); loss=criterion(logits,labels)
        if training:
            if scaler is not None and scaler.is_enabled(): scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            else: loss.backward(); optimizer.step()
        # AMP logits may be float16; compute probabilities in float32 so each
        # row sums accurately to 1.0 for sklearn's ROC-AUC validation.
        loss_sum += float(loss.detach())*labels.size(0); ys.extend(labels.detach().cpu().tolist()); ps.append(torch.softmax(logits.detach().float(),dim=1).cpu().numpy())
        if progress_desc:
            iterator.set_postfix(loss=f"{float(loss.detach()):.4f}", avg_loss=f"{loss_sum/max(1,len(ys)):.4f}")
    return loss_sum/max(1,len(loader.dataset)), ys, np.concatenate(ps) if ps else np.empty((0,5))

def create_grad_scaler(enabled: bool) -> Any:
    """Create an AMP scaler compatible with both old and new PyTorch APIs."""
    amp_api = getattr(torch, "amp", None)
    scaler_cls = getattr(amp_api, "GradScaler", None) if amp_api is not None else None
    if scaler_cls is not None:
        try:
            return scaler_cls("cuda", enabled=enabled)
        except TypeError:
            return scaler_cls(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)

def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, config: dict[str, Any], run_dir: Path, device: torch.device, logger: Any, resume: bool = False) -> Path:
    tr=config["training"]; run_dir.mkdir(parents=True,exist_ok=True);
    criterion=nn.CrossEntropyLoss()
    val_criterion=nn.CrossEntropyLoss()
    optimizer=torch.optim.Adam(model.parameters(),lr=float(tr["lr"]),weight_decay=float(tr["weight_decay"]))
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",patience=int(tr["scheduler_patience"]),factor=float(tr["scheduler_factor"]))
    amp=bool(tr["amp"] and device.type=="cuda");
    scaler=create_grad_scaler(amp)
    model.to(device); start=0; best=-1.0; stale=0;
    history=[]; best_epoch=0; best_metrics: dict[str, Any] = {}
    last_path=run_dir/"last.pt"; best_path=run_dir/"best.pt"
    save_json(config, run_dir/"config.json")
    metadata={"environment":environment_info(),"device":str(device),"amp_enabled":amp,"gpu_name":torch.cuda.get_device_name(device) if device.type=="cuda" else None}
    save_json(metadata,run_dir/"run_metadata.json")
    log_config_table(logger, config)
    logger.info("Runtime: %s", metadata)
    if resume:
        if not last_path.exists(): raise FileNotFoundError(f"Cannot resume; checkpoint not found: {last_path}")
        ck=torch.load(last_path,map_location=device,weights_only=False); model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"]); start=int(ck["epoch"])+1; best=float(ck["best"]); stale=int(ck["stale"]); history=ck.get("history",[]); best_epoch=int(ck.get("best_epoch",0)); best_metrics=ck.get("best_metrics",{})
        if not best_metrics and best_path.is_file():
            previous_best=torch.load(best_path,map_location="cpu",weights_only=False); best_metrics=previous_best.get("val_metrics",{}); best_epoch=int(previous_best.get("epoch",best_epoch))
        best_metrics.pop("class_accuracy_ovr",None)
        best_metrics.pop("roc_auc_ovr_macro",None)
        logger.info("Resumed at epoch %d",start+1)
    with (run_dir/"history.csv").open("w",newline="",encoding="utf-8") as f:
        metric_names=("accuracy","precision_macro","recall_macro","specificity_macro","macro_f1","weighted_f1","auc_ovo_macro","pr_auc_macro")
        class_fields=[f"{split}_{label}_{metric}" for split in ("train","val") for label in LABELS for metric in ("precision","recall","specificity","f1","support")]
        fields=["epoch","train_loss",*[f"train_{k}" for k in metric_names],"train_acc","train_auc","val_loss",*[f"val_{k}" for k in metric_names],"val_acc","val_auc",*class_fields,"lr"]
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        if history:
            history=[{key:value for key,value in row.items() if key in fields} for row in history]
            writer.writerows(history); f.flush()
        for epoch in range(start,int(tr["epochs"])):
            tic=time.time(); logger.info("\033[91m========== EPOCH %03d/%03d START ==========\033[0m",epoch+1,int(tr["epochs"]))
            train_loss,train_y,train_p=_run_epoch(model,train_loader,criterion,device,optimizer,scaler,amp,progress_desc=f"Epoch {epoch+1:03d}/{int(tr['epochs']):03d} [Train]")
            train_metrics=calculate_metrics(train_y,train_p)
            val_loss,y,p=_run_epoch(model,val_loader,val_criterion,device,None,None,False,progress_desc=f"Epoch {epoch+1:03d}/{int(tr['epochs']):03d} [Val]"); val_metrics=calculate_metrics(y,p)
            score=float(val_metrics["weighted_f1"]); scheduler.step(score); lr=float(optimizer.param_groups[0]["lr"])
            row={"epoch":epoch+1,"train_loss":train_loss,"val_loss":val_loss,"lr":lr}
            row.update({f"train_{k}":train_metrics[k] for k in metric_names}); row.update({f"val_{k}":val_metrics[k] for k in metric_names})
            row.update({"train_acc":train_metrics["accuracy"],"train_auc":train_metrics["auc_ovo_macro"],"val_acc":val_metrics["accuracy"],"val_auc":val_metrics["auc_ovo_macro"]})
            for prefix, metrics in (("train",train_metrics),("val",val_metrics)):
                for i,label in enumerate(LABELS):
                    for metric,key in (("precision","class_precision"),("recall","class_recall"),("specificity","class_specificity"),("f1","class_f1"),("support","support")):
                        row[f"{prefix}_{label}_{metric}"]=metrics[key][i]
            writer.writerow(row); f.flush(); history.append(row)
            logger.info("Epoch %d/%d | lr=%.3g | %s | device=%s | %.1fs\nTRAIN: loss=%.4f ACC=%.4f AUC(OvO-macro)=%.4f | VAL: loss=%.4f ACC=%.4f AUC(OvO-macro)=%.4f\n%s\nTrain per-class:\n%s\nVal per-class:\n%s",epoch+1,tr["epochs"],lr,gpu_status(device),device,time.time()-tic,train_loss,train_metrics["accuracy"],train_metrics["auc_ovo_macro"] if train_metrics["auc_ovo_macro"] is not None else float("nan"),val_loss,val_metrics["accuracy"],val_metrics["auc_ovo_macro"] if val_metrics["auc_ovo_macro"] is not None else float("nan"),format_metrics_table([("Train",train_loss,train_metrics),("Val",val_loss,val_metrics)]),format_class_metrics_table(train_metrics),format_class_metrics_table(val_metrics))
            if score>best:
                best=score; stale=0; best_epoch=epoch+1;
                best_metrics={**val_metrics,"loss":val_loss}; torch.save({"model":model.state_dict(),"epoch":best_epoch,"score":best,"val_metrics":best_metrics,"config":config,"environment":environment_info()},best_path)
            else: stale+=1
            torch.save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),"epoch":epoch,"best":best,"best_epoch":best_epoch,"best_metrics":best_metrics,"stale":stale,"history":history,"config":config,"environment":environment_info(),"runtime":metadata},last_path)
            logger.info("\033[91m========== EPOCH %03d/%03d COMPLETE | best val weighted F1=%.4f | no-improve=%d ==========\033[0m",epoch+1,int(tr["epochs"]),best,stale)
    if best_metrics:
        logger.info("BEST CHECKPOINT | epoch=%d | loss=%.4f ACC=%.4f AUC(OvO-macro)=%s\n%s\nPer-class best-val metrics:\n%s",best_epoch,best_metrics["loss"],best_metrics["accuracy"],f"{best_metrics['auc_ovo_macro']:.4f}" if best_metrics.get("auc_ovo_macro") is not None else "N/A",format_metrics_table([("Best Val",best_metrics["loss"],best_metrics)]),format_class_metrics_table(best_metrics))
    save_json({"history":history,"best_epoch":best_epoch,"best_val_weighted_f1":best,"best_val_metrics":best_metrics,"environment":environment_info(),"runtime":metadata,"config":config},run_dir/"experiment.json")
    if history:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs=[r["epoch"] for r in history];
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        axes[0].plot(xs,[r["train_loss"] for r in history],label="train");
        axes[0].plot(xs,[r["val_loss"] for r in history],label="validation");
        axes[0].set_title("Loss");
        axes[0].legend()
        axes[1].plot(xs,[r["val_accuracy"] for r in history]);
        axes[1].set_title("Validation accuracy")
        axes[2].plot(xs,[r["val_weighted_f1"] for r in history],label="weighted F1");
        axes[2].plot(xs,[r["val_macro_f1"] for r in history],label="macro F1");
        axes[2].set_title("Validation F1");
        axes[2].legend()
        for ax in axes: ax.set_xlabel("Epoch")
        fig.tight_layout();
        fig.savefig(run_dir/"training_curves.png",dpi=160); plt.close(fig)
    return best_path


def train_model_no_validation(model: nn.Module, train_loader: DataLoader, config: dict[str, Any], run_dir: Path, device: torch.device, logger: Any, resume: bool = False) -> Path:
    """Train for a fixed number of epochs without constructing or using validation data."""
    tr=config["training"]; run_dir.mkdir(parents=True,exist_ok=True)
    criterion=nn.CrossEntropyLoss(); optimizer=torch.optim.Adam(model.parameters(),lr=float(tr["lr"]),weight_decay=float(tr["weight_decay"]))
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",patience=int(tr["scheduler_patience"]),factor=float(tr["scheduler_factor"]))
    amp=bool(tr["amp"] and device.type=="cuda"); scaler=create_grad_scaler(amp); model.to(device)
    start=0; history=[]; last_path=run_dir/"last.pt"; best_path=run_dir/"best.pt"
    save_json(config,run_dir/"config.json"); metadata={"environment":environment_info(),"device":str(device),"amp_enabled":amp,"validation_used":False}; save_json(metadata,run_dir/"run_metadata.json"); log_config_table(logger,config)
    if resume:
        ck=torch.load(last_path,map_location=device,weights_only=False); model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"]); start=int(ck["epoch"])+1; history=ck.get("history",[])
    for epoch in range(start,int(tr["epochs"])):
        train_loss,train_y,train_p=_run_epoch(model,train_loader,criterion,device,optimizer,scaler,amp,progress_desc=f"Epoch {epoch+1:03d}/{int(tr['epochs']):03d} [Train]")
        train_metrics=calculate_metrics(train_y,train_p); score=float(train_metrics["weighted_f1"]); scheduler.step(score); lr=float(optimizer.param_groups[0]["lr"])
        row={"epoch":epoch+1,"train_loss":train_loss,"train_weighted_f1":score,"train_accuracy":train_metrics["accuracy"],"lr":lr}; history.append(row)
        state={"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),"epoch":epoch,"history":history,"config":config,"environment":environment_info(),"validation_used":False}
        torch.save(state,last_path); torch.save({"model":model.state_dict(),"epoch":epoch+1,"score":score,"train_metrics":{**train_metrics,"loss":train_loss},"config":config,"environment":environment_info(),"validation_used":False},best_path)
        logger.info("Epoch %d/%d | lr=%.3g | %s | device=%s\nTRAIN metrics:\n%s\nTrain per-class metrics:\n%s\nTEST RESERVED FOR FINAL EVALUATION",epoch+1,int(tr["epochs"]),lr,gpu_status(device),device,format_metrics_table([("Train",train_loss,train_metrics)]),format_class_metrics_table(train_metrics))
    save_json({"history":history,"validation_used":False,"environment":environment_info(),"config":config},run_dir/"experiment.json")
    return best_path
