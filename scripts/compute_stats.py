from __future__ import annotations
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from src.dataset import EndoscopyDataset
from src.folds import configure_fold
from src.utils import load_config,save_json
def main() -> None:
    p=argparse.ArgumentParser();p.add_argument("--config",default="configs/classification.yaml");p.add_argument("--fold",type=int,choices=range(1,6),required=True);a=p.parse_args();cfg=configure_fold(load_config(ROOT/a.config),a.fold);csv=ROOT/cfg["data"]["train_csv"]
    if not csv.is_file():raise FileNotFoundError(f"Training CSV missing: {csv}")
    root=Path(cfg["data"]["image_root"]);root=root if root.is_absolute() else ROOT/root
    ds=EndoscopyDataset(csv,root,transforms.Compose([transforms.Resize(tuple(cfg["image_size"])),transforms.ToTensor()]));dl=DataLoader(ds,batch_size=32,num_workers=cfg["training"]["num_workers"])
    total=torch.zeros(3,dtype=torch.float64);sq=total.clone();n=0
    for x,_,_ in dl:
        z=x.double().permute(1,0,2,3).reshape(3,-1);total+=z.sum(1);sq+=(z*z).sum(1);n+=z.shape[1]
    mean=total/n;std=(sq/n-mean**2).clamp_min(0).sqrt();result={"mean":mean.tolist(),"std":std.tolist(),"pixels":n};dest=ROOT/cfg["data"]["stats_file"];save_json(result,dest);print(result,"saved",dest)
if __name__=="__main__":main()
