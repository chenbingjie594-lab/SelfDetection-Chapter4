#!/usr/bin/env python3
"""Train Stage28 SET0/SET1/SET2 Fold0 adaptations."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import torch,ultralytics,yaml
from ultralytics import YOLO
from chapter4_detection.models.set_adapter import SETTrainer
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--method',choices=('set0','set1','set2'),required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--epochs',type=int,default=10);p.add_argument('--device',default='0');p.add_argument('--run-name');a=p.parse_args();name=a.run_name or f'{a.method}_fold0_seed42';run=a.project.resolve()/name
 if run.exists():raise FileExistsError(f'refusing to overwrite {run}')
 run.mkdir(parents=True);SETTrainer.use_hbs=a.method in ('set0','set2');SETTrainer.use_api=a.method in ('set1','set2');SETTrainer.reg_factor=1.0;SETTrainer.aux_scale=1.0
 c=yaml.safe_load(Path('chapter4_detection/configs/common.yaml').read_text());keys=('batch','workers','optimizer','lr0','lrf','momentum','weight_decay','warmup_epochs','warmup_momentum','warmup_bias_lr','box','cls','dfl','hsv_h','hsv_s','hsv_v','translate','scale','fliplr','mosaic','mixup','close_mosaic','amp','deterministic');kw={k:c[k] for k in keys}
 meta={'protocol':'stage28_fold0_set_yolo_adaptation_v1','method':a.method.upper(),'hbs':SETTrainer.use_hbs,'api':SETTrainer.use_api,'seed':42,'epochs':a.epochs,'imgsz':1536,'validation_during_training':False,'checkpoint_selection':f'last.pt_epoch{a.epochs}','initialization':str(a.weights.resolve()),'initialization_sha256':sha(a.weights),'api_reg_factor':1.0,'auxiliary_loss_scale':1.0,'api_gradient_branches':['box','classification','DFL'],'fcos_centerness_adaptation':'DFL substitutes the unavailable FCOS centerness branch','inference_auxiliary_path':False,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'torch':torch.__version__,'ultralytics':ultralytics.__version__};(run/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
 kw.update(data=str(a.data.resolve()),epochs=a.epochs,imgsz=1536,seed=42,device=a.device,project=str(a.project.resolve()),name=name,exist_ok=True,pretrained=True,val=False,plots=False,patience=0,save=True)
 YOLO(str(a.weights.resolve())).train(trainer=SETTrainer,**kw);last=run/'weights/last.pt';meta.update(completed=last.exists(),checkpoint_sha256=sha(last) if last.exists() else None);(run/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':main()
