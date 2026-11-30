from __future__ import annotations
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from src.models import MODEL_NAMES, RESNET_BACKBONES, build_model
from src.transforms import build_transforms
from src.gradcam import gradcam
from src.utils import load_config,resolve_device
def main()->None:
    p=argparse.ArgumentParser();p.add_argument("--config",default="configs/classification.yaml");p.add_argument("--model",choices=MODEL_NAMES,required=True);p.add_argument("--image",required=True);p.add_argument("--checkpoint",required=True);p.add_argument("--output",default="outputs/gradcam");a=p.parse_args();cfg=load_config(ROOT/a.config);model=build_model(a.model,False);ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False);model.load_state_dict(ck.get("model",ck));cfg=ck.get("config",cfg);layer=model.layer4[-1] if a.model in RESNET_BACKBONES else model.features[-1];gradcam(model,Path(a.image),layer,build_transforms(cfg),ROOT/a.output,resolve_device())
if __name__=="__main__":main()
