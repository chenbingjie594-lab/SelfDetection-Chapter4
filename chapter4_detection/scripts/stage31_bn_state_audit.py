#!/usr/bin/env python3
"""Real-batch causal audit of Stage31 Detect BatchNorm controls (AMP and FP32)."""
import argparse,copy,json,random
from pathlib import Path
import cv2,numpy as np,torch,torch.nn as nn
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from chapter4_detection.models.stage31_bn_control import Stage31BNControlModel,detect_bns,snapshot_bn
def real_batch(path,device):
 im=cv2.imread(str(path));h,w=im.shape[:2];s=min(1536/w,1536/h);nw,nh=round(w*s),round(h*s);top=(1536-nh)//2;left=(1536-nw)//2;canvas=np.full((1536,1536,3),114,np.uint8);canvas[top:top+nh,left:left+nw]=cv2.resize(im,(nw,nh));lp=path.parent.parent.parent/'labels/train'/f'{path.stem}.txt';rows=[x.split() for x in lp.read_text().splitlines() if x.strip()];box=[];cls=[]
 for r in rows:
  c,x,y,bw,bh=map(float,r);box.append([(x*w*s+left)/1536,(y*h*s+top)/1536,bw*w*s/1536,bh*h*s/1536]);cls.append([c])
 return {'img':torch.from_numpy(canvas[:,:,::-1].copy()).permute(2,0,1).unsqueeze(0).float().div(255).to(device),'bboxes':torch.tensor(box,dtype=torch.float32,device=device),'cls':torch.tensor(cls,dtype=torch.float32,device=device),'batch_idx':torch.zeros(len(rows),device=device)},len(rows)
def make_optimizer(model):
 norms=tuple(v for k,v in nn.__dict__.items() if 'Norm' in k);g=[[],[],[]]
 for mn,m in model.named_modules():
  for pn,q in m.named_parameters(recurse=False):
   if q.requires_grad:g[2 if 'bias' in pn else 1 if isinstance(m,norms) else 0].append(q)
 return torch.optim.AdamW([{'params':g[0],'weight_decay':.0005},{'params':g[1],'weight_decay':0.},{'params':g[2],'weight_decay':0.}],lr=.001667,betas=(.9,.999),eps=1e-8),[len(x) for x in g]
def summary(a,b):
 x=torch.cat([q.float().reshape(-1) for q in a]);y=torch.cat([q.float().reshape(-1) for q in b]);d=(x-y).abs();return {'max_absolute_error':float(d.max()),'max_relative_error':float((d/torch.maximum(x.abs(),y.abs()).clamp_min(1e-12)).max()),'cosine':float(torch.nn.functional.cosine_similarity(x,y,dim=0)),'a_norm':float(x.norm()),'b_norm':float(y.norm())}

MODES={'E1':'e1_scaled','E2':'e2_dual','E3':'e3_dual_bn1','E4':'e4_scaled_bn2'}
def build(weights,device):
 src=YOLO(str(weights)).model;m=Stage31BNControlModel(src.yaml,ch=3,nc=src.yaml['nc'],verbose=False,stage31_mode='e1_scaled').to(device);m.load(src);m.install_set();m.args=get_cfg(src.args);m.args.box=7.5;m.args.cls=.5;m.args.dfl=1.5;m.criterion=m.init_criterion();return m
def flat_buffers(model,bn=True):
 names=set()
 if bn:
  for n,m in detect_bns(model).items():
   for k,_ in m.named_buffers(recurse=False):names.add(f'{n}.{k}')
 return {n:x.detach().clone() for n,x in model.named_buffers() if (n in names)==bn}
def bdiff(a,b):
 keys=sorted(set(a)&set(b));changed=[k for k in keys if not torch.equal(a[k],b[k])];return {'changed':len(changed),'count':len(keys),'max_abs':max([float((a[k].float()-b[k].float()).abs().max()) for k in keys] or [0.]),'changed_examples':changed[:12]}
def run(base,batch,mode,use_amp):
 random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42);m=copy.deepcopy(base).train();m.stage31_mode=mode;counts={n:0 for n in detect_bns(m)};hooks=[]
 for n,bn in detect_bns(m).items():hooks.append(bn.register_forward_hook(lambda mod,inp,out,n=n:counts.__setitem__(n,counts[n]+1)))
 before=snapshot_bn(m);non_before=flat_buffers(m,False);params=[p for p in m.parameters() if p.requires_grad];param_before=[p.detach().clone() for p in params]
 with torch.autocast(device_type='cuda',dtype=torch.float16,enabled=use_amp):loss,items=m(batch)
 grads=torch.autograd.grad(loss.sum(),params);after=snapshot_bn(m);non_after=flat_buffers(m,False)
 for h in hooks:h.remove()
 parameters_changed_before_optimizer=sum(not torch.equal(x,y) for x,y in zip(param_before,[p.detach() for p in params]));opt,_=make_optimizer(m);pre=float(torch.linalg.vector_norm(torch.cat([g.float().reshape(-1) for g in grads])));[setattr(p,'grad',g.detach().clone()) for p,g in zip(params,grads)];torch.nn.utils.clip_grad_norm_(params,10);post=float(torch.linalg.vector_norm(torch.cat([p.grad.float().reshape(-1) for p in params])));opt.step();delta=[(p.detach()-q).cpu() for p,q in zip(params,param_before)];grads=[g.detach().cpu() for g in grads]
 bnrows={n:{'calls':counts[n],'momentum':detect_bns(m)[n].momentum,'track_running_stats':detect_bns(m)[n].track_running_stats,'training':detect_bns(m)[n].training,'num_batches_delta':int(after[n]['num_batches_tracked']-before[n]['num_batches_tracked']),'running_mean_l2':float(torch.linalg.vector_norm(after[n]['running_mean']-before[n]['running_mean'])),'running_var_l2':float(torch.linalg.vector_norm(after[n]['running_var']-before[n]['running_var']))} for n in before}
 record={'loss_items':{k:float(x) for k,x in items.items()},'loss_total':float(loss.sum()),'gradient_norm':pre,'post_clip_norm':post,'clip_coefficient':min(1.,10/(pre+1e-6)),'bn_layers':bnrows,'non_bn_buffers':bdiff(non_before,non_after),'parameters_changed_before_optimizer':parameters_changed_before_optimizer};after={n:{k:v.cpu() for k,v in z.items()} for n,z in after.items()};non_after={k:v.cpu() for k,v in non_after.items()};del m,opt,params,param_before;torch.cuda.empty_cache();return record,grads,delta,after,non_after
def main():
 p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--images-list',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args();path=Path(next(x for x in a.images_list.read_text().splitlines() if x.strip()));batch,n=real_batch(path,a.device);base=build(a.weights,a.device);out={'image':path.name,'instances':n,'detect_bn_count':len(detect_bns(base)),'bn_inventory':[{ 'name':x,'type':type(m).__name__,'momentum':m.momentum,'track_running_stats':m.track_running_stats,'training':m.training} for x,m in detect_bns(base).items()]}
 for precision,amp in [('amp',True),('fp32',False)]:
  runs={k:run(base,batch,v,amp) for k,v in MODES.items()};out[precision]={'methods':{k:r[0] for k,r in runs.items()},'gradients':{'E2-E3':summary(runs['E2'][1],runs['E3'][1]),'E1-E4':summary(runs['E1'][1],runs['E4'][1]),'E2-E1':summary(runs['E2'][1],runs['E1'][1])},'updates':{'E2-E3':summary(runs['E2'][2],runs['E3'][2]),'E1-E4':summary(runs['E1'][2],runs['E4'][2]),'E2-E1':summary(runs['E2'][2],runs['E1'][2])},'bn_state':{'E1-E3':bdiff({f'{n}.{k}':v for n,z in runs['E1'][3].items() for k,v in z.items()},{f'{n}.{k}':v for n,z in runs['E3'][3].items() for k,v in z.items()}),'E2-E4':bdiff({f'{n}.{k}':v for n,z in runs['E2'][3].items() for k,v in z.items()},{f'{n}.{k}':v for n,z in runs['E4'][3].items() for k,v in z.items()})},'non_detect_buffer_state':{'E1-E2':bdiff(runs['E1'][4],runs['E2'][4]),'E2-E4':bdiff(runs['E2'][4],runs['E4'][4]),'E1-E3':bdiff(runs['E1'][4],runs['E3'][4])}}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'detect_bn_count':out['detect_bn_count'],'amp_gradients':out['amp']['gradients'],'fp32_gradients':out['fp32']['gradients']},indent=2))
if __name__=='__main__':main()
