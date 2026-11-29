#!/usr/bin/env python3
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from chapter4_detection.scripts.paired_group_bootstrap import image_stats,prepare_weighted
from ultralytics.utils.metrics import compute_ap

def score(prepared,mul):
 aps=np.zeros((2,10))
 for c in (0,1):
  tp,groups,gt=prepared[c];w=np.asarray([mul.get(g,0) for g in groups]);keep=w>0;w=w[keep];z=tp[keep];ng=sum(mul.get(g,0)*n for g,n in gt.items())
  if not ng:continue
  for j in range(10):
   t=np.cumsum(w*z[:,j]);f=np.cumsum(w*(~z[:,j]));aps[c,j]=compute_ap(t/ng,t/(t+f+1e-16))[0] if len(t) else 0
 return np.asarray([aps[:,0].mean(),aps.mean(),aps[:,5].mean(),aps[0].mean(),aps[1].mean()])

p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--labels',type=Path,required=True);p.add_argument('--models',nargs='+',required=True);p.add_argument('--names',nargs='+',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--repeats',type=int,default=5000);p.add_argument('--seed',type=int,default=20261129);a=p.parse_args()
if len(a.models)!=len(a.names):raise ValueError('models/names mismatch')
manifest=json.loads(a.manifest.read_text());rec=manifest.get('records',manifest.get('images'))
if not rec:raise ValueError('manifest must contain records or images')
groups=defaultdict(list)
for r in rec:
 if r['split']=='train':groups[r['source_group']].append(r['image_name'])
ig={n:g for g,ns in groups.items() for n in ns};prep={}
for n,q in zip(a.names,a.models):
 d=json.loads(Path(q).read_text())['images'];prep[n]=prepare_weighted({im:image_stats(v,a.labels/f'{Path(im).stem}.txt') for im,v in d.items()},ig)
pairs=[('A1','B0'),('A1','Z0'),('Z0','B0'),('A1','E0')];rng=np.random.default_rng(a.seed);gn=sorted(groups);values={f'{x}-{y}':[] for x,y in pairs}
for _ in range(a.repeats):
 sample=rng.choice(gn,len(gn),replace=True);mul={g:int(np.sum(sample==g)) for g in set(sample)};s={n:score(v,mul) for n,v in prep.items()}
 for x,y in pairs:values[f'{x}-{y}'].append(s[x]-s[y])
metrics=('map50','map50_95','ap75','flash_ap50_95','black_ap50_95');out={'protocol':{'unit':'source_group','groups':len(gn),'images':138,'repeats':a.repeats,'seed':a.seed},'comparisons':{}}
for pair,rows in values.items():
 z=np.asarray(rows);out['comparisons'][pair]={m:{'mean':float(z[:,i].mean()),'ci95':[float(x) for x in np.quantile(z[:,i],[.025,.975])],'p_gt_0':float(np.mean(z[:,i]>0))} for i,m in enumerate(metrics)}
a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
