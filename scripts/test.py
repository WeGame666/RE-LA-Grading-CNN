from __future__ import annotations
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from torch.utils.data import DataLoader
from src.dataset import EndoscopyDataset
from src.models import MODEL_NAMES, build_model
from src.folds import configure_fold
from src.transforms import build_transforms
from src.evaluate import evaluate_model
from src.utils import load_config,resolve_device,setup_logger,log_config_table
def main() -> None:
    p=argparse.ArgumentParser();p.add_argument("--config",default="configs/classification.yaml");p.add_argument("--model",choices=MODEL_NAMES,required=True);p.add_argument("--seed",type=int,default=42);p.add_argument("--checkpoint");p.add_argument("--batch-size",type=int);p.add_argument("--device",default="auto");p.add_argument("--gpu",type=int);p.add_argument("--fold",type=int,choices=range(1,6),default=1);p.add_argument("--task-type",choices=["classification","regression"],default="classification");a=p.parse_args()
    cfg=configure_fold(load_config(ROOT/a.config),a.fold); csv_path=ROOT/cfg["data"]["test_csv"]
    if not csv_path.is_file(): raise FileNotFoundError(f"Test CSV missing: {csv_path}")
    root=Path(cfg["data"]["image_root"]);root=root if root.is_absolute() else ROOT/root
    ds=EndoscopyDataset(csv_path,root,build_transforms(cfg,False)); dl=DataLoader(ds,batch_size=a.batch_size or cfg["training"]["batch_size"],shuffle=False,num_workers=cfg["training"]["num_workers"])
    run=ROOT/cfg["output_dir"]/a.model/("regression" if a.task_type=="regression" else "classification")/f"fold_{a.fold}"/f"seed_{a.seed}"; ck=Path(a.checkpoint) if a.checkpoint else run/"best.pt"
    shared_validation=cfg["data"].get("split_strategy") in ("holdout_82","holdout_82_5fold","train40_shared_validation_5fold")
    result_dir="validation_eval" if shared_validation else "test_eval"
    out=run/result_dir;logger=setup_logger(run/f"{result_dir}.log")
    if cfg["data"].get("split_strategy") == "train40_test10": logger.info("FINAL TEST ONLY: evaluating test.csv after training; no validation metrics are used")
    checkpoint_meta=torch.load(ck,map_location="cpu",weights_only=False)
    checkpoint_config=checkpoint_meta.get("config",{})
    if checkpoint_config.get("fold") != a.fold or checkpoint_config.get("experiment",{}).get("model") != a.model or checkpoint_config.get("experiment",{}).get("task_type","classification") != a.task_type:
        raise ValueError("Checkpoint fold, backbone or task does not match requested evaluation")
    if checkpoint_config.get("data",{}).get("split_strategy","five_fold") != cfg["data"].get("split_strategy","five_fold"):
        raise ValueError("Checkpoint data split strategy does not match requested evaluation")
    log_config_table(logger,cfg,"CONFIGURATION")
    device=resolve_device(a.device,a.gpu)
    split_label="validation (also used for checkpoint selection; no independent test)" if shared_validation else "test"
    eval_config={"evaluation_split":split_label,"model":a.model,"seed":a.seed,"checkpoint":str(ck),"batch_size":a.batch_size or cfg["training"]["batch_size"],"num_workers":cfg["training"]["num_workers"],"requested_device":a.device,"gpu":a.gpu,"resolved_device":str(device),"gpu_name":torch.cuda.get_device_name(device) if device.type=="cuda" else None,"csv":str(csv_path),"image_root":str(root)}
    from src.utils import save_json
    save_json({"config":cfg,"evaluation":eval_config},out/"evaluation_config.json")
    log_config_table(logger,eval_config,"EVALUATION PARAMETERS")
    model=build_model(a.model,False,task_type=a.task_type)
    if a.task_type=="regression":
        from src.regression import evaluate_regression
        metrics=evaluate_regression(model,dl,ck,out,device,logger,split_label=split_label)
    else: metrics=evaluate_model(model,dl,ck,out,device,logger,split_label=split_label)
    print(metrics)
if __name__=="__main__":main()
