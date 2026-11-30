from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import torch
from torch.utils.data import DataLoader
from src.dataset import EndoscopyDataset, leakage_report
from src.models import MODEL_NAMES, build_model
from src.folds import configure_fold
from src.transforms import build_transforms
from src.trainer import train_model, train_model_no_validation
from src.utils import load_config, seed_everything, setup_logger, resolve_device, save_json
def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument("--config",default="configs/classification.yaml"); p.add_argument("--model",choices=MODEL_NAMES,default="resnet50"); p.add_argument("--seed",type=int); p.add_argument("--batch-size",type=int); p.add_argument("--epochs",type=int); p.add_argument("--num-workers",type=int); p.add_argument("--lr",type=float); p.add_argument("--weight-decay",type=float); p.add_argument("--scheduler-patience",type=int); p.add_argument("--scheduler-factor",type=float); p.add_argument("--monitor",choices=["val_weighted_f1","train_weighted_f1"]); p.add_argument("--amp",action=argparse.BooleanOptionalAction,default=None); p.add_argument("--device",default=None); p.add_argument("--gpu",type=int); p.add_argument("--resume",action="store_true"); p.add_argument("--fold",type=int,choices=range(1,6),default=1); p.add_argument("--task-type",choices=["classification","regression"],default="classification"); a=p.parse_args()
    cfg=configure_fold(load_config(ROOT/a.config),a.fold); tr=cfg["training"]
    if a.task_type == "regression": tr["epochs"]=int(tr.get("regression_epochs",tr["epochs"]))
    for arg,key in ((a.seed,"seed"),(a.batch_size,"batch_size"),(a.epochs,"epochs"),(a.num_workers,"num_workers"),(a.lr,"lr"),(a.weight_decay,"weight_decay"),(a.device,"device"),(a.gpu,"gpu")):
        if arg is not None: tr[key]=arg
    for arg,key in ((a.scheduler_patience,"scheduler_patience"),(a.scheduler_factor,"scheduler_factor"),(a.monitor,"monitor"),(a.amp,"amp")):
        if arg is not None: tr[key]=arg
    cfg["experiment"]={"model":a.model,"task_type":a.task_type,"seed":tr["seed"],"resume":a.resume,"output_dir":str(cfg["output_dir"])}
    seed_everything(tr["seed"]); out=ROOT/cfg["output_dir"]/a.model/("regression" if a.task_type=="regression" else "classification")/f"fold_{a.fold}"/f"seed_{tr['seed']}"; logger=setup_logger(out/"train.log")
    no_validation=cfg["data"].get("split_strategy") in ("train40_test10","train40_test10_5fold")
    paths={s:ROOT/cfg["data"][f"{s}_csv"] for s in ("train","test")}
    if not no_validation: paths["val"]=ROOT/cfg["data"]["val_csv"]
    for split,path in paths.items():
        if not path.is_file(): raise FileNotFoundError(f"{split.capitalize()} CSV missing: {path}")
    holdout=cfg["data"].get("split_strategy") in ("holdout_82","holdout_82_5fold","train40_shared_validation_5fold")
    report=leakage_report({s:paths[s] for s in (("train","test") if no_validation else (("train","val") if holdout else ("train","val","test")))})
    report["fold"]=a.fold
    if no_validation: report["evaluation_note"]="Training uses train.csv only; test.csv is evaluated only after training."
    elif holdout: report["evaluation_note"]="Validation is reused for final evaluation; there is no independent test set."
    save_json(report,out/"data_leakage_report.json")
    if no_validation: logger.info("TRAIN ONLY: train.csv is used for optimization; test.csv is reserved for final evaluation")
    elif holdout: logger.info("Validation is reused for final evaluation; no independent test set")
    if report["leakage_detected"]: raise ValueError("Patient/image leakage across splits detected; see data_leakage_report.json")
    if not paths["test"].exists(): raise FileNotFoundError(f"Test CSV missing: {paths['test']}")
    if not paths["train"].exists(): raise FileNotFoundError(f"Training CSV missing: {paths['train']}")
    root=Path(cfg["data"]["image_root"]); root=root if root.is_absolute() else ROOT/root
    train=EndoscopyDataset(paths["train"],root,build_transforms(cfg,True))
    tl=DataLoader(train,batch_size=tr["batch_size"],shuffle=True,num_workers=tr["num_workers"],pin_memory=torch.cuda.is_available())
    if no_validation:
        device=resolve_device(tr.get("device","auto"),tr.get("gpu")); logger.info("device=%s",device)
        model=build_model(a.model,bool(cfg["models"][a.model]["pretrained"]),task_type=a.task_type)
        if a.task_type == "regression":
            from src.regression import train_regression_no_validation
            train_regression_no_validation(model,tl,cfg,out,device,logger,a.resume)
        else: train_model_no_validation(model,tl,cfg,out,device,logger,a.resume)
        return
    val=EndoscopyDataset(paths["val"],root,build_transforms(cfg,False))
    vl=DataLoader(val,batch_size=tr["batch_size"],shuffle=False,num_workers=tr["num_workers"],pin_memory=torch.cuda.is_available())
    device=resolve_device(tr.get("device","auto"),tr.get("gpu")); logger.info("device=%s",device)
    model=build_model(a.model,bool(cfg["models"][a.model]["pretrained"]),task_type=a.task_type)
    if a.task_type == "regression":
        from src.regression import train_regression
        train_regression(model,tl,vl,cfg,out,device,logger,a.resume)
    else: train_model(model,tl,vl,cfg,out,device,logger,a.resume)
if __name__=="__main__": main()
