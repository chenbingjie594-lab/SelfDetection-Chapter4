#!/usr/bin/env python3
"""Create eval-only parameter/BN cross-swap checkpoints."""
import argparse,hashlib,json
from pathlib import Path
import torch
from ultralytics import YOLO
from torch.nn.modules.batchnorm import _BatchNorm
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bn(model):return {n:m for n,m in model.named_modules() if isinstance(m,_BatchNorm)}
def main():
 p=argparse.ArgumentParser();p.add_argument('--e1',type=Path,required=True);p.add_argument('--e2',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True);sources={'e1':a.e1,'e2':a.e2};report={'diagnostic_only':True,'sources':{k:{'path':str(v.resolve()),'sha256':sha(v)} for k,v in sources.items()},'combinations':{}}
 for weights_name,weights_path in sources.items():
  for stats_name,stats_path in sources.items():
   target=YOLO(str(weights_path));source=YOLO(str(stats_path));tb,sb=bn(target.model),bn(source.model)
   if tb.keys()!=sb.keys():raise RuntimeError('BN topology mismatch')
   changed=0
   with torch.no_grad():
    for n,m in tb.items():
     s=sb[n]
     for key in ('running_mean','running_var','num_batches_tracked'):
      x=getattr(m,key);y=getattr(s,key);changed+=int(not torch.equal(x,y));x.copy_(y)
   out=a.output_dir/f'params_{weights_name}_bn_{stats_name}.pt';target.save(out);report['combinations'][out.stem]={'learned_parameters_from':weights_name,'bn_affine_from':weights_name,'bn_running_stats_from':stats_name,'bn_layers':len(tb),'changed_buffers':changed,'path':str(out.resolve()),'sha256':sha(out)}
 (a.output_dir/'swap_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
