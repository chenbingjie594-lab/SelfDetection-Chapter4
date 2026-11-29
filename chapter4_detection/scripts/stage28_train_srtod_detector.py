#!/usr/bin/env python3
"""Train Stage28 SR0 (RH-only) or SR1 (RH+DGFE) from the same E0 checkpoint."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import torch,ultralytics,yaml
from ultralytics import YOLO
from chapter4_detection.models.srtod_adapter import SRTODTrainer

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--method',choices=('sr0','sr1'),required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--rh',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--project',type=Path,required=True);p.add_argument('--epochs',type=int,default=10);p.add_argument('--device',default='0');a=p.parse_args();name=f'{a.method}_fold0_seed42';run=a.project.resolve()/name
 if run.exists():raise FileExistsError(f'refusing to overwrite {run}')
 run.mkdir(parents=True);SRTODTrainer.rh_checkpoint=str(a.rh.resolve());SRTODTrainer.use_dgfe=a.method=='sr1'
 c=yaml.safe_load(Path('chapter4_detection/configs/common.yaml').read_text());keys=('batch','workers','optimizer','lr0','lrf','momentum','weight_decay','warmup_epochs','warmup_momentum','warmup_bias_lr','box','cls','dfl','hsv_h','hsv_s','hsv_v','translate','scale','fliplr','mosaic','mixup','close_mosaic','amp','deterministic');kw={k:c[k] for k in keys}
 meta={'protocol':'stage28_fold0_srtod_yolo_adaptation_v1','method':a.method.upper(),'dgfe':a.method=='sr1','seed':42,'epochs':a.epochs,'imgsz':1536,'validation_during_training':False,'checkpoint_selection':f'last.pt_epoch{a.epochs}','initialization':str(a.weights.resolve()),'initialization_sha256':sha(a.weights),'rh_checkpoint':str(a.rh.resolve()),'rh_sha256':sha(a.rh),'reconstruction_loss_weight':1.0,'threshold_initial':0.1,'threshold_gradient_expected':'zero because official torch.sign mask is retained','git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'torch':torch.__version__,'ultralytics':ultralytics.__version__};(run/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
 kw.update(data=str(a.data.resolve()),epochs=a.epochs,imgsz=1536,seed=42,device=a.device,project=str(a.project.resolve()),name=name,exist_ok=True,pretrained=True,val=False,plots=False,patience=0,save=True)
 YOLO(str(a.weights.resolve())).train(trainer=SRTODTrainer,**kw);last=run/'weights/last.pt';meta.update(completed=last.exists(),checkpoint_sha256=sha(last) if last.exists() else None);(run/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':main()
