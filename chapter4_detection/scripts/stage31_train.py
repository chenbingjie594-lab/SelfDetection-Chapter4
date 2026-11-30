#!/usr/bin/env python3
"""Formal Stage31 E3/E4 (or unified E1/E2) training entry point."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import torch,ultralytics,yaml
from ultralytics import YOLO
from chapter4_detection.models.stage31_bn_control import Stage31Trainer
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--method',choices=('e1','e2','e3','e4'),required=True);p.add_argument('--fold',type=int,choices=(0,1,2),required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--epochs',type=int,default=10);p.add_argument('--device',default='0');a=p.parse_args();modes={'e1':'e1_scaled','e2':'e2_dual','e3':'e3_dual_bn1','e4':'e4_scaled_bn2'};Stage31Trainer.stage31_mode=modes[a.method];name=f'{a.method}_fold{a.fold}_seed42';run=a.project.resolve()/name
 if run.exists():raise FileExistsError(run)
 run.mkdir(parents=True);c=yaml.safe_load(Path('chapter4_detection/configs/common.yaml').read_text());keys=('batch','workers','optimizer','lr0','lrf','momentum','weight_decay','warmup_epochs','warmup_momentum','warmup_bias_lr','box','cls','dfl','hsv_h','hsv_s','hsv_v','translate','scale','fliplr','mosaic','mixup','close_mosaic','amp','deterministic');kw={k:c[k] for k in keys};meta={'protocol':'stage31_bn_control_v1','method':a.method.upper(),'mode':modes[a.method],'fold':a.fold,'seed':42,'epochs':a.epochs,'imgsz':1536,'initialization':str(a.weights.resolve()),'initialization_sha256':sha(a.weights),'checkpoint_selection':'last.pt','git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'torch':torch.__version__,'ultralytics':ultralytics.__version__};(run/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
 kw.update(data=str(a.data.resolve()),epochs=a.epochs,imgsz=1536,seed=42,device=a.device,project=str(a.project.resolve()),name=name,exist_ok=True,pretrained=True,val=False,plots=False,patience=0,save=True);model=YOLO(str(a.weights.resolve()));model.train(trainer=Stage31Trainer,**kw);(run/'optimizer_telemetry.json').write_text(json.dumps(model.trainer.stage31_telemetry,indent=2)+'\n');last=run/'weights/last.pt';meta.update(completed=last.exists(),checkpoint_sha256=sha(last) if last.exists() else None,optimizer_steps=len(model.trainer.stage31_telemetry));(run/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':main()
