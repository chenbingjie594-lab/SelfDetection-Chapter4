#!/usr/bin/env python3
"""One-batch, real-image audit of SET-API gradients and downstream backpropagation."""
import argparse,json
from pathlib import Path
import cv2,numpy as np,torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--images-list',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args()
path=Path(next(x for x in a.images_list.read_text().splitlines() if x.strip()));im=cv2.imread(str(path));h,w=im.shape[:2];scale=min(1536/w,1536/h);nw,nh=round(w*scale),round(h*scale);res=cv2.resize(im,(nw,nh));top=(1536-nh)//2;left=(1536-nw)//2;canvas=np.full((1536,1536,3),114,np.uint8);canvas[top:top+nh,left:left+nw]=res
rows=[x.split() for x in path.parent.parent.parent.joinpath('labels','train',path.stem+'.txt').read_text().splitlines() if x.strip()]
boxes=[];classes=[]
for r in rows:
 c,x,y,bw,bh=map(float,r);boxes.append([(x*w*scale+left)/1536,(y*h*scale+top)/1536,bw*w*scale/1536,bh*h*scale/1536]);classes.append([c])
batch={'img':torch.from_numpy(canvas[:,:,::-1].copy()).permute(2,0,1).unsqueeze(0).float().div(255).to(a.device),'bboxes':torch.tensor(boxes,dtype=torch.float32,device=a.device),'cls':torch.tensor(classes,dtype=torch.float32,device=a.device),'batch_idx':torch.zeros(len(rows),device=a.device)}
model=YOLO(str(a.weights)).model.to(a.device);model.args=get_cfg(model.args)
model.args.box=7.5;model.args.cls=.5;model.args.dfl=1.5
for parameter in model.parameters():parameter.requires_grad_(True)
model.train();records=[];model.set_audit_sink=records.append;model.zero_grad(set_to_none=True);loss,_=model.loss(batch);loss.sum().backward()
def coverage(modules):
 ps=[p for m in modules for p in m.parameters() if p.requires_grad];gr=[p.grad for p in ps];return {'parameter_tensors':len(ps),'with_gradient':sum(g is not None for g in gr),'nonzero_gradient':sum(g is not None and bool(torch.any(g!=0)) for g in gr),'gradient_l2':float(torch.sqrt(sum((g.float().square().sum() for g in gr if g is not None),torch.tensor(0.,device=a.device))).detach())}
mode='API alpha=1' if getattr(model,'set_use_api',False) else 'Z0 identical-feature auxiliary path'
out={'protocol':f'real image, 1536 square letterbox, training mode, {mode}, unscaled FP32 loss audit','image':path.name,'instances':len(rows),'loss_components':[float(x) for x in loss.detach()],'api':records[-1],'backpropagation':{'backbone':coverage(list(model.model[:11])),'neck':coverage(list(model.model[11:23])),'detect':coverage([model.model[23]])}}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
