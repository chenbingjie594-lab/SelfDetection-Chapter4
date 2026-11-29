#!/usr/bin/env python3
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from ultralytics.utils.metrics import compute_ap
from chapter4_detection.scripts.paired_group_bootstrap import image_stats,prepare_weighted
def score(prep,mul):
 ap=np.zeros((2,10))
 for c in (0,1):
  tp,g,gt=prep[c];w=np.array([mul.get(x,0) for x in g]);keep=w>0;w=w[keep];tp=tp[keep];ng=sum(mul.get(x,0)*n for x,n in gt.items())
  for j in range(10):
   if ng and len(w):t=np.cumsum(w*tp[:,j]);f=np.cumsum(w*(~tp[:,j]));ap[c,j]=compute_ap(t/ng,t/(t+f+1e-16))[0]
 return np.array([ap[:,0].mean(),ap.mean(),ap[:,5].mean(),ap[:,6].mean(),ap[:,7].mean(),ap[:,8].mean(),ap[0].mean(),ap[1].mean()])
def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--labels',type=Path,required=True);p.add_argument('--models',nargs='+',required=True);p.add_argument('--names',nargs='+',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--repeats',type=int,default=5000);a=p.parse_args();rec=json.loads(a.manifest.read_text()).get('records');groups=defaultdict(list)
 for r in rec:
  if r['split']=='train':groups[r['source_group']].append(r['image_name'])
 ig={n:g for g,ns in groups.items() for n in ns};prep={n:prepare_weighted({im:image_stats(v,a.labels/f'{Path(im).stem}.txt') for im,v in json.loads(Path(q).read_text())['images'].items()},ig) for n,q in zip(a.names,a.models)};pairs=[('Z1','B0'),('Z0','Z1'),('Z0','B0')];vals={f'{x}-{y}':[] for x,y in pairs};rng=np.random.default_rng(20261129);gn=sorted(groups)
 for _ in range(a.repeats):
  s=rng.choice(gn,len(gn),replace=True);mul={g:int(np.sum(s==g)) for g in set(s)};sc={n:score(v,mul) for n,v in prep.items()}
  for x,y in pairs:vals[f'{x}-{y}'].append(sc[x]-sc[y])
 keys=('map50','map50_95','ap75','ap80','ap85','ap90','flash_ap','black_ap');out={'unit':'source_group','groups':len(gn),'repeats':a.repeats,'comparisons':{}}
 for k,v in vals.items():
  z=np.array(v);out['comparisons'][k]={m:{'mean':float(z[:,i].mean()),'ci95':np.quantile(z[:,i],[.025,.975]).tolist(),'p_gt_0':float(np.mean(z[:,i]>0))} for i,m in enumerate(keys)}
 a.output.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
