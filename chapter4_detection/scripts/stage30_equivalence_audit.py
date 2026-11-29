#!/usr/bin/env python3
"""Real-image loss, gradient, clipping, and AdamW one-step equivalence audit."""
import argparse,copy,json,math
from pathlib import Path
import cv2,numpy as np,torch,torch.nn as nn
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

def real_batch(path,device):
 im=cv2.imread(str(path));h,w=im.shape[:2];s=min(1536/w,1536/h);nw,nh=round(w*s),round(h*s);top=(1536-nh)//2;left=(1536-nw)//2;canvas=np.full((1536,1536,3),114,np.uint8);canvas[top:top+nh,left:left+nw]=cv2.resize(im,(nw,nh));lp=path.parent.parent.parent/'labels/train'/f'{path.stem}.txt';rows=[x.split() for x in lp.read_text().splitlines() if x.strip()];box=[];cls=[]
 for r in rows:
  c,x,y,bw,bh=map(float,r);box.append([(x*w*s+left)/1536,(y*h*s+top)/1536,bw*w*s/1536,bh*h*s/1536]);cls.append([c])
 return {'img':torch.from_numpy(canvas[:,:,::-1].copy()).permute(2,0,1).unsqueeze(0).float().div(255).to(device),'bboxes':torch.tensor(box,dtype=torch.float32,device=device),'cls':torch.tensor(cls,dtype=torch.float32,device=device),'batch_idx':torch.zeros(len(rows),device=device)},len(rows)

def summary(a,b):
 av=torch.cat([x.float().reshape(-1) for x in a]);bv=torch.cat([x.float().reshape(-1) for x in b]);diff=(av-bv).abs();den=torch.maximum(av.abs(),bv.abs()).clamp_min(1e-12)
 return {'max_absolute_error':float(diff.max()),'max_relative_error':float((diff/den).max()),'cosine':float(torch.nn.functional.cosine_similarity(av,bv,dim=0)),'a_norm':float(av.norm()),'b_norm':float(bv.norm()),'nonfinite_a':int((~torch.isfinite(av)).sum()),'nonfinite_b':int((~torch.isfinite(bv)).sum())}

def make_optimizer(model):
 bn=tuple(v for k,v in nn.__dict__.items() if 'Norm' in k);g=[[],[],[]]
 for mn,m in model.named_modules():
  for pn,p in m.named_parameters(recurse=False):
   if not p.requires_grad:continue
   full=f'{mn}.{pn}' if mn else pn
   if 'bias' in full:g[2].append(p)
   elif isinstance(m,bn) or 'logit_scale' in full:g[1].append(p)
   else:g[0].append(p)
 opt=torch.optim.AdamW([{'params':g[0],'weight_decay':.0005,'param_group':'weight'},{'params':g[1],'weight_decay':0.,'param_group':'bn'},{'params':g[2],'weight_decay':0.,'param_group':'bias'}],lr=.001667,betas=(.9,.999),eps=1e-8)
 return opt,[len(x) for x in g]

p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--images-list',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args();torch.manual_seed(42);path=Path(next(x for x in a.images_list.read_text().splitlines() if x.strip()));batch,ninst=real_batch(path,a.device);model=YOLO(str(a.weights)).model.to(a.device);model.args=get_cfg(model.args);model.args.box=7.5;model.args.cls=.5;model.args.dfl=1.5
for n,q in model.named_parameters():q.requires_grad_('.dfl.' not in n)
model.train();model.criterion=model.init_criterion();params=[q for q in model.parameters() if q.requires_grad]
with torch.autocast(device_type='cuda',dtype=torch.float16):
 preds=model(batch['img']);standard,_=model.criterion(preds,batch);parsed=model.criterion.parse_output(preds);_,primary,_=model.criterion.get_assigned_targets_and_loss(parsed,batch);aux=model.criterion.parse_output(model.model[-1](list(parsed['feats'])));_,secondary,_=model.criterion.get_assigned_targets_and_loss(aux,batch)
losses={'B0':standard.sum(),'C1':primary.sum(),'Z1':(2*primary).sum(),'Z0':(primary+secondary).sum()};grads={k:torch.autograd.grad(v,params,retain_graph=True) for k,v in losses.items()}
updates={};group_counts=None
for key in losses:
 m=copy.deepcopy(model);mp=[q for q in m.parameters() if q.requires_grad];opt,group_counts=make_optimizer(m);before=[q.detach().clone() for q in mp]
 for q,g in zip(mp,grads[key]):q.grad=g.detach().clone()
 pre=float(torch.linalg.vector_norm(torch.cat([q.grad.float().reshape(-1) for q in mp])));ret=float(torch.nn.utils.clip_grad_norm_(mp,10.0));post=float(torch.linalg.vector_norm(torch.cat([q.grad.float().reshape(-1) for q in mp])));opt.step();delta=[q.detach()-b for q,b in zip(mp,before)];theta=float(torch.linalg.vector_norm(torch.cat([b.float().reshape(-1) for b in before])));updates[key]={'pre_clip_norm':pre,'clip_returned_norm':ret,'post_clip_norm':post,'clip_coefficient':min(1.,10./(pre+1e-6)),'delta_norm':float(torch.linalg.vector_norm(torch.cat([x.float().reshape(-1) for x in delta]))),'rho':float(torch.linalg.vector_norm(torch.cat([x.float().reshape(-1) for x in delta]))/(theta+1e-12)),'delta':delta}
out={'protocol':'real E0 batch; CUDA AMP forward; unscaled gradients; max_norm=10; fresh AdamW one step','image':path.name,'instances':ninst,'loss_components':{'B0':[float(x) for x in standard.detach()],'C1':[float(x) for x in primary.detach()],'Z1':[float(x) for x in (2*primary).detach()],'Z0':[float(x) for x in (primary+secondary).detach()]},'loss_totals':{k:float(v.detach()) for k,v in losses.items()},'gradient_comparisons':{'C1-B0':summary(grads['C1'],grads['B0']),'Z0-Z1':summary(grads['Z0'],grads['Z1']),'Z1-2C1':summary(grads['Z1'],[2*x for x in grads['C1']])},'optimizer':{'class':'AdamW','lr':.001667,'betas':[.9,.999],'eps':1e-8,'group_counts':group_counts,'weight_decay':[.0005,0,0],'amp_initial_scale':65536.,'unscale_precedes_clipping':True,'max_norm':10.0},'updates':{k:{x:y for x,y in v.items() if x!='delta'} for k,v in updates.items()},'update_comparisons':{'C1-B0':summary(updates['C1']['delta'],updates['B0']['delta']),'Z0-Z1':summary(updates['Z0']['delta'],updates['Z1']['delta']),'Z1-C1':summary(updates['Z1']['delta'],updates['C1']['delta'])}}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
