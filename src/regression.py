from __future__ import annotations
import csv
import sys
import time
from pathlib import Path
from typing import Any
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             cohen_kappa_score, r2_score, classification_report)
from tqdm import tqdm
from .utils import LABELS, save_json, save_classification_report, log_config_table, environment_info, gpu_status, format_metrics_table, format_class_metrics_table
from .trainer import create_grad_scaler

THRESHOLDS = [0.5, 1.5, 2.5, 3.5]

def regression_to_class(scores: Any) -> np.ndarray:
    return np.searchsorted(THRESHOLDS, np.asarray(scores), side="right")

def regression_metrics(labels: Any, scores: Any) -> dict[str, Any]:
    y=np.asarray(labels,dtype=int).reshape(-1); s=np.asarray(scores,dtype=float).reshape(-1)
    if len(y)==0 or len(y)!=len(s): raise ValueError("Labels and scores must be nonempty and aligned")
    pred=regression_to_class(s); delta=np.abs(pred-y); p,r,f,support=precision_recall_fscore_support(y,pred,labels=list(range(5)),zero_division=0)
    cm=confusion_matrix(y,pred,labels=list(range(5))); specificity=[]
    for i in range(5):
        tp=cm[i,i]; fn=cm[i,:].sum()-tp; fp=cm[:,i].sum()-tp; tn=cm.sum()-tp-fn-fp
        specificity.append(float(tn/(tn+fp)) if tn+fp else 0.0)
    mse=float(np.mean((s-y)**2)); kappa=cohen_kappa_score(y,pred,labels=list(range(5)),weights="quadratic")
    return {"mse":mse,"mae":float(np.mean(np.abs(s-y))),"rmse":float(np.sqrt(mse)),"r2":float(r2_score(y,s)) if len(y)>1 and np.unique(y).size>1 else None,"qwk":float(kappa) if np.isfinite(kappa) else None,"mean_absolute_grade_error":float(delta.mean()),"accuracy":float(accuracy_score(y,pred)),"precision_macro":float(p.mean()),"precision_weighted":float(np.average(p,weights=support)),"recall_macro":float(r.mean()),"recall_weighted":float(np.average(r,weights=support)),"specificity_macro":float(np.mean(specificity)),"macro_f1":float(f.mean()),"weighted_f1":float(np.average(f,weights=support)),"class_precision":p.tolist(),"class_recall":r.tolist(),"class_specificity":specificity,"class_f1":f.tolist(),"class_accuracy":r.tolist(),"support":support.tolist(),"confusion_matrix":cm.tolist(),"exact_ratio":float(np.mean(delta==0)),"one_grade_ratio":float(np.mean(delta==1)),"two_or_more_ratio":float(np.mean(delta>=2)),"three_or_more_ratio":float(np.mean(delta>=3)),"auc_ovo_macro":None,"auc":None,"pr_auc_macro":None,"pr_auc":None,"classification_report":classification_report(y,pred,labels=list(range(5)),target_names=LABELS,output_dict=True,zero_division=0)}

def run_epoch(model: torch.nn.Module, loader: Any, device: torch.device, optimizer: Any=None, scaler: Any=None, amp: bool=False, progress_desc: str | None=None) -> tuple[list[int],np.ndarray,list[str]]:
    train=optimizer is not None; model.train(train); ys=[]; scores=[]; paths=[]
    iterator=tqdm(loader,desc=progress_desc,unit="batch",dynamic_ncols=True,leave=True,colour="green",file=sys.stdout,disable=False) if progress_desc else loader
    for x,y,path in iterator:
        x=x.to(device); target=y.to(device,dtype=torch.float32).reshape(-1)
        if train: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train), torch.autocast(device_type=device.type,enabled=amp and device.type=="cuda"):
            output=model(x).reshape(-1); loss=torch.nn.functional.mse_loss(output.float(),target)
        if train:
            if scaler is not None and scaler.is_enabled(): scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            else: loss.backward(); optimizer.step()
        ys.extend(y.tolist()); scores.extend(output.detach().float().cpu().tolist()); paths.extend(path)
        if progress_desc: iterator.set_postfix(mse=f"{float(loss.detach()):.4f}")
    return ys,np.asarray(scores),paths

def format_regression_details(rows: list[tuple[str,dict[str,Any]]]) -> str:
    keys=("mse","mae","rmse","r2","qwk","mean_absolute_grade_error","exact_ratio","one_grade_ratio","two_or_more_ratio","three_or_more_ratio")
    headers=("Split","MSE","MAE","RMSE","R2","QWK","Grade MAE","Exact","1 grade","2+ grades","3+ grades")
    values=[headers]
    for split,m in rows:
        values.append((split,*("N/A" if m.get(key) is None else f"{float(m[key]):.4f}" for key in keys)))
    widths=[max(len(str(row[i])) for row in values) for i in range(len(headers))]
    line="+-"+"-+-".join("-"*width for width in widths)+"-+"
    body=["| "+" | ".join(str(v).ljust(widths[i]) for i,v in enumerate(row))+" |" for row in values]
    return "\n".join([line,body[0],line,*body[1:],line])

def train_regression(model: torch.nn.Module, train_loader: Any, val_loader: Any, config: dict[str,Any], run_dir: Path, device: torch.device, logger: Any, resume: bool=False) -> Path:
    tr=config["training"]; run_dir.mkdir(parents=True,exist_ok=True); model.to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=float(tr["lr"]),weight_decay=float(tr["weight_decay"]))
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",patience=int(tr["scheduler_patience"]),factor=float(tr["scheduler_factor"]))
    amp=bool(tr["amp"] and device.type=="cuda"); scaler=create_grad_scaler(amp); start=0; best=float("inf"); stale=0; history=[]; best_epoch=0
    meta={"backbone":config["experiment"]["model"],"task_type":"regression","class_names":LABELS,"thresholds":THRESHOLDS}
    save_json(config,run_dir/"config.json"); save_json({"environment":environment_info(),"device":str(device),"amp_enabled":amp},run_dir/"run_metadata.json"); log_config_table(logger,config)
    if resume:
        ck=torch.load(run_dir/"last.pt",map_location=device,weights_only=False)
        if ck.get("task_type")!="regression" or ck.get("backbone")!=meta["backbone"]: raise ValueError("Checkpoint task or backbone mismatch")
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"]); start=ck["epoch"]+1; best=ck["best"]; stale=ck["stale"]; history=ck["history"]; best_epoch=ck["best_epoch"]
    scalar_keys=("mse","mae","rmse","r2","qwk","mean_absolute_grade_error","accuracy","precision_macro","precision_weighted","recall_macro","recall_weighted","specificity_macro","macro_f1","weighted_f1","auc_ovo_macro","pr_auc_macro","exact_ratio","one_grade_ratio","two_or_more_ratio","three_or_more_ratio")
    class_keys=(("precision","class_precision"),("recall","class_recall"),("specificity","class_specificity"),("f1","class_f1"),("support","support"))
    fields=["epoch",*[f"{split}_{key}" for split in ("train","val") for key in scalar_keys],*[f"{split}_{label}_{name}" for split in ("train","val") for label in LABELS for name,_ in class_keys],"lr"]
    for epoch in range(start,int(tr["epochs"])):
        tic=time.time(); logger.info("\033[91m========== EPOCH %03d/%03d START ==========\033[0m",epoch+1,int(tr["epochs"]))
        ty,ts,_=run_epoch(model,train_loader,device,optimizer,scaler,amp,progress_desc=f"Epoch {epoch+1:03d}/{int(tr['epochs']):03d} [Train]"); vy,vs,_=run_epoch(model,val_loader,device,progress_desc=f"Epoch {epoch+1:03d}/{int(tr['epochs']):03d} [Val]")
        tm=regression_metrics(ty,ts); vm=regression_metrics(vy,vs); score=vm["mse"]; scheduler.step(score)
        row={"epoch":epoch+1,"lr":optimizer.param_groups[0]["lr"]}
        for split,m in (("train",tm),("val",vm)):
            row.update({f"{split}_{key}":m[key] if m[key] is not None else "N/A" for key in scalar_keys})
            for i,label in enumerate(LABELS):
                for name,key in class_keys: row[f"{split}_{label}_{name}"]=m[key][i]
        history.append(row)
        logger.info("Epoch %d/%d | lr=%.6g | %s | device=%s | %.1fs\n%s\n%s\nTrain per-class:\n%s\nVal per-class:\n%s",epoch+1,tr["epochs"],row["lr"],gpu_status(device),device,time.time()-tic,format_metrics_table([("Train",tm["mse"],tm),("Val",vm["mse"],vm)]),format_regression_details([("Train",tm),("Val",vm)]),format_class_metrics_table(tm),format_class_metrics_table(vm))
        if score<best:
            best=score; stale=0; best_epoch=epoch+1
            torch.save({**meta,"model":model.state_dict(),"epoch":best_epoch,"score":best,"val_metrics":vm,"config":config},run_dir/"best.pt")
        else: stale+=1
        torch.save({**meta,"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),"epoch":epoch,"best":best,"stale":stale,"best_epoch":best_epoch,"history":history,"config":config},run_dir/"last.pt")
        with (run_dir/"history.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); w.writeheader(); w.writerows(history)
        logger.info("\033[91m========== EPOCH %03d/%03d COMPLETE | best val MSE=%.4f | no-improve=%d ==========\033[0m",epoch+1,int(tr["epochs"]),best,stale)
    best_path=run_dir/"best.pt"
    if best_path.is_file():
        best_metrics=torch.load(best_path,map_location="cpu",weights_only=False).get("val_metrics",{})
        if best_metrics and "class_specificity" in best_metrics:
            logger.info("BEST CHECKPOINT | epoch=%d\n%s\n%s\nPer-class best-val metrics:\n%s",best_epoch,format_metrics_table([("Best Val",best_metrics["mse"],best_metrics)]),format_regression_details([("Best Val",best_metrics)]),format_class_metrics_table(best_metrics))
    save_json({"history":history,"best_epoch":best_epoch,"best_val_mse":best,**meta},run_dir/"experiment.json")
    if history:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(); ax.plot([r["epoch"] for r in history],[r["train_mse"] for r in history],label="train"); ax.plot([r["epoch"] for r in history],[r["val_mse"] for r in history],label="val"); ax.set(xlabel="Epoch",ylabel="MSE"); ax.legend(); fig.tight_layout(); fig.savefig(run_dir/"training_curves.png",dpi=160); plt.close(fig)
    return run_dir/"best.pt"


def train_regression_no_validation(model: torch.nn.Module, train_loader: Any, config: dict[str,Any], run_dir: Path, device: torch.device, logger: Any, resume: bool=False) -> Path:
    """Train regression for fixed epochs using only the training split."""
    tr=config["training"]; run_dir.mkdir(parents=True,exist_ok=True); model.to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=float(tr["lr"]),weight_decay=float(tr["weight_decay"]))
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="min",patience=int(tr["scheduler_patience"]),factor=float(tr["scheduler_factor"]))
    amp=bool(tr["amp"] and device.type=="cuda"); scaler=create_grad_scaler(amp); start=0; history=[]
    save_json(config,run_dir/"config.json"); save_json({"environment":environment_info(),"device":str(device),"amp_enabled":amp,"validation_used":False},run_dir/"run_metadata.json"); log_config_table(logger,config)
    if resume:
        ck=torch.load(run_dir/"last.pt",map_location=device,weights_only=False); model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"]); scheduler.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"]); start=ck["epoch"]+1; history=ck.get("history",[])
    meta={"backbone":config["experiment"]["model"],"task_type":"regression","class_names":LABELS,"thresholds":THRESHOLDS}
    for epoch in range(start,int(tr["epochs"])):
        y,s,_=run_epoch(model,train_loader,device,optimizer,scaler,amp,progress_desc=f"Epoch {epoch+1:03d}/{int(tr['epochs']):03d} [Train]"); metrics=regression_metrics(y,s); scheduler.step(metrics["mse"]); history.append({"epoch":epoch+1,"train_mse":metrics["mse"],"train_mae":metrics["mae"],"lr":optimizer.param_groups[0]["lr"]})
        state={**meta,"model":model.state_dict(),"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),"epoch":epoch,"history":history,"config":config,"validation_used":False}; torch.save(state,run_dir/"last.pt"); torch.save({**meta,"model":model.state_dict(),"epoch":epoch+1,"score":metrics["mse"],"train_metrics":metrics,"config":config,"validation_used":False},run_dir/"best.pt")
        logger.info("Epoch %d/%d | lr=%.6g | %s | device=%s\nTRAIN metrics:\n%s\nTRAIN regression details:\n%s\nTrain per-class metrics:\n%s\nTEST RESERVED FOR FINAL EVALUATION",epoch+1,int(tr["epochs"]),optimizer.param_groups[0]["lr"],gpu_status(device),device,format_metrics_table([("Train",metrics["mse"],metrics)]),format_regression_details([("Train",metrics)]),format_class_metrics_table(metrics))
    save_json({"history":history,"validation_used":False,**meta},run_dir/"experiment.json"); return run_dir/"best.pt"

def evaluate_regression(model: torch.nn.Module, loader: Any, checkpoint: Path, output_dir: Path, device: torch.device, logger: Any=None, split_label: str="test") -> dict[str,Any]:
    state=torch.load(checkpoint,map_location=device,weights_only=False)
    if state.get("task_type")!="regression": raise ValueError("Expected a regression checkpoint")
    model.load_state_dict(state["model"]); model.to(device)
    with torch.no_grad(): y,s,_=run_epoch(model,loader,device,progress_desc=f"Final Evaluation [{split_label}]")
    metrics=regression_metrics(y,s); output_dir.mkdir(parents=True,exist_ok=True); save_json(metrics,output_dir/"metrics.json")
    if split_label != "test":
        metrics["evaluation_split"]=split_label; save_json(metrics,output_dir/"metrics.json")
    if logger: logger.info("%s metrics (loss=MSE)\n%s\n%s\nPer-class:\n%s",split_label,format_metrics_table([(split_label,metrics["mse"],metrics)]),format_regression_details([(split_label,metrics)]),format_class_metrics_table(metrics))
    save_classification_report(metrics,output_dir/"classification_report.csv")
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig,ax=plt.subplots(figsize=(7,6)); ConfusionMatrixDisplay(np.asarray(metrics["confusion_matrix"]),display_labels=LABELS).plot(ax=ax,cmap="Blues",colorbar=False); fig.tight_layout(); fig.savefig(output_dir/"confusion_matrix.png",dpi=160); plt.close(fig)
    return metrics
