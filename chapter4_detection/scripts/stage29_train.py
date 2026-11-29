#!/usr/bin/env python3
"""Stage29 matched B0/Z0/A1 continuation training for any frozen CV fold."""
import argparse, hashlib, json, subprocess
from pathlib import Path
import torch, ultralytics, yaml
from ultralytics import YOLO
from chapter4_detection.models.set_adapter import SETTrainer

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--method',choices=('b0','z0','a1'),required=True)
    p.add_argument('--fold',type=int,choices=(0,1,2),required=True);p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--project',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=10);p.add_argument('--device',default='0');a=p.parse_args()
    name=f'{a.method}_fold{a.fold}_seed42';run=a.project.resolve()/name
    if run.exists(): raise FileExistsError(f'refusing to overwrite {run}')
    run.mkdir(parents=True);common=yaml.safe_load(Path('chapter4_detection/configs/common.yaml').read_text())
    keys=('batch','workers','optimizer','lr0','lrf','momentum','weight_decay','warmup_epochs','warmup_momentum','warmup_bias_lr','box','cls','dfl','hsv_h','hsv_s','hsv_v','translate','scale','fliplr','mosaic','mixup','close_mosaic','amp','deterministic')
    kw={k:common[k] for k in keys};meta={'protocol':'stage29_three_fold_set_api_v1','method':a.method.upper(),'fold':a.fold,'seed':42,'epochs':a.epochs,'imgsz':1536,'api_alpha':1.0 if a.method=='a1' else 0.0,'auxiliary_loss_scale':0.0 if a.method=='b0' else 1.0,'checkpoint_selection':'last.pt','outer_holdout_early_stopping':False,'initialization':str(a.weights.resolve()),'initialization_sha256':sha(a.weights),'data':str(a.data.resolve()),'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'torch':torch.__version__,'ultralytics':ultralytics.__version__}
    (run/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    kw.update(data=str(a.data.resolve()),epochs=a.epochs,imgsz=1536,seed=42,device=a.device,project=str(a.project.resolve()),name=name,exist_ok=True,pretrained=True,val=False,plots=False,patience=0,save=True)
    if a.method=='b0': YOLO(str(a.weights.resolve())).train(**kw)
    else:
        SETTrainer.use_hbs=False;SETTrainer.use_api=a.method=='a1';SETTrainer.reg_factor=1.0;SETTrainer.aux_scale=1.0
        YOLO(str(a.weights.resolve())).train(trainer=SETTrainer,**kw)
    last=run/'weights/last.pt';meta.update(completed=last.exists(),checkpoint_sha256=sha(last) if last.exists() else None);(run/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__': main()
