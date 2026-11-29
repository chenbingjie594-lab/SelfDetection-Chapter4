#!/usr/bin/env python3
"""Stage30 high-IoU AP and paired GT localization diagnostics."""
import argparse,json
from pathlib import Path
import numpy as np,torch
from ultralytics.utils.metrics import DetMetrics,box_iou
from chapter4_detection.scripts.evaluate_original import load_gt,match_predictions

def evaluate(path,labels):
 d=json.loads(path.read_text()); met=DetMetrics(names={0:'Flash point',1:'Big black spots'}); rows=[]
 for ii,(name,r) in enumerate(sorted(d['images'].items())):
  gc,gb=load_gt(labels/f'{Path(name).stem}.txt',r['width'],r['height']); ps=r['predictions']; pc=torch.tensor([p['class_id'] for p in ps],dtype=torch.float32); pb=torch.tensor([p['xyxy'] for p in ps],dtype=torch.float32).reshape(-1,4); cf=torch.tensor([p['confidence'] for p in ps]); iou=box_iou(gb,pb) if len(gb) and len(pb) else torch.zeros((len(gb),len(pb))); ok=match_predictions(pc,gc,iou) if len(ps) and len(gb) else torch.zeros((len(ps),10),dtype=torch.bool)
  for k,v in [('tp',ok.numpy()),('conf',cf.numpy()),('pred_cls',pc.numpy()),('target_cls',gc.numpy()),('target_img',np.full(len(gc),ii))]:met.stats[k].append(v)
  for gi,(c,b) in enumerate(zip(gc,gb)):
   ids=torch.where(pc==c)[0]; best=float(iou[gi,ids].max()) if len(ids) else 0.; area=float((b[2]-b[0])*(b[3]-b[1])); row={'image':name,'gt_index':gi,'class_id':int(c),'area_px':area,'best_iou':best}
   if len(ids):
    j=int(ids[torch.argmax(iou[gi,ids])]); q=pb[j]; gw=float(b[2]-b[0]);gh=float(b[3]-b[1])
    center=torch.stack(((q[0]+q[2]-b[0]-b[2])/2,(q[1]+q[3]-b[1]-b[3])/2))
    row.update(center_error_px=float(torch.linalg.vector_norm(center)),width_relative_error=abs(float(q[2]-q[0])-gw)/gw,height_relative_error=abs(float(q[3]-q[1])-gh)/gh,boundary_mae_px=float(torch.mean(torch.abs(q-b))))
   rows.append(row)
 met.process(save_dir=path.parent,plot=False); ap=met.box.all_ap
 return {'ap50':float(ap[:,0].mean()),'ap75':float(ap[:,5].mean()),'ap80':float(ap[:,6].mean()),'ap85':float(ap[:,7].mean()),'ap90':float(ap[:,8].mean()),'ap95':float(ap[:,9].mean()),'class_ap80':{str(i):float(ap[i,6]) for i in range(2)},'class_ap90':{str(i):float(ap[i,8]) for i in range(2)},'rows':rows}
def main():
 p=argparse.ArgumentParser();p.add_argument('--labels',type=Path,required=True);p.add_argument('--models',nargs='+',required=True);p.add_argument('--names',nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args(); out={n:evaluate(Path(q),a.labels) for n,q in zip(a.names,a.models)}; areas=np.array([r['area_px'] for r in out[a.names[0]]['rows']]);thr=float(np.median(areas));summary={};all_rows={}
 for n,z in out.items():
  rr=z.pop('rows');all_rows[n]=rr;tiny=[r for r in rr if r['area_px']<=thr]; summary[n]={**z,'tiny_area_threshold_train_median_px':thr,'tiny_n':len(tiny),'tiny_iou50_recall':float(np.mean([r['best_iou']>=.5 for r in tiny])),'tiny_iou75_recall':float(np.mean([r['best_iou']>=.75 for r in tiny])),'geometry_iou50':{k:float(np.mean([r[k] for r in rr if r['best_iou']>=.5 and k in r])) for k in ('center_error_px','width_relative_error','height_relative_error','boundary_mae_px')}}
 b={ (r['image'],r['gt_index']):r for r in all_rows['B0']} if 'B0' in all_rows else {};z={ (r['image'],r['gt_index']):r for r in all_rows['Z0']} if 'Z0' in all_rows else {}
 paired={'b0_50_75_to_z0_ge75':sum(.5<=r['best_iou']<.75 and z[k]['best_iou']>=.75 for k,r in b.items()),'b0_ge75_to_z0_lt75':sum(r['best_iou']>=.75 and z[k]['best_iou']<.75 for k,r in b.items())} if b and z else {}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({'summary':summary,'paired_transitions':paired},indent=2)+'\n')
if __name__=='__main__':main()
