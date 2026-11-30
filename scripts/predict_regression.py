from __future__ import annotations
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from PIL import Image
from src.models import build_model
from src.regression import regression_to_class, THRESHOLDS
from src.transforms import build_transforms
from src.utils import LABELS, load_config, resolve_device

def main() -> None:
    p=argparse.ArgumentParser(description="Predict one continuous regression score and grade")
    p.add_argument('--config',default='configs/classification.yaml'); p.add_argument('--checkpoint',required=True); p.add_argument('--image',required=True); p.add_argument('--device',default='auto'); p.add_argument('--gpu',type=int)
    a=p.parse_args(); device=resolve_device(a.device,a.gpu)
    ck=torch.load(a.checkpoint,map_location=device,weights_only=False)
    if ck.get('task_type')!='regression' or ck.get('class_names')!=LABELS or ck.get('thresholds')!=THRESHOLDS: raise ValueError('Incompatible regression checkpoint metadata')
    model=build_model(ck['backbone'],False,task_type='regression').to(device); model.load_state_dict(ck['model']); model.eval()
    cfg=ck.get('config') or load_config(ROOT/a.config)
    with Image.open(a.image) as image: x=build_transforms(cfg,False)(image.convert('RGB')).unsqueeze(0).to(device)
    with torch.no_grad(): score=float(model(x).reshape(-1)[0].item())
    print(f'score={score:.6f} grade={LABELS[int(regression_to_class(score))]}')

if __name__=='__main__': main()
