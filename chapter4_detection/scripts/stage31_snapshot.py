#!/usr/bin/env python3
import argparse,hashlib,json
from pathlib import Path
import torch
from ultralytics import YOLO
from torch.nn.modules.batchnorm import _BatchNorm
def th(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--models',nargs='+',required=True);p.add_argument('--names',nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out={}
 for name,path in zip(a.names,a.models):
  m=YOLO(path).model;bn={};params={}
  for n,q in m.named_parameters():params[n]={'shape':list(q.shape),'sha256':th(q)}
  for n,z in m.named_modules():
   if isinstance(z,_BatchNorm):bn[n]={'running_mean':z.running_mean.tolist(),'running_var':z.running_var.tolist(),'num_batches_tracked':int(z.num_batches_tracked),'running_mean_sha256':th(z.running_mean),'running_var_sha256':th(z.running_var)}
  out[name]={'checkpoint':str(Path(path).resolve()),'state_dict_key_count':len(m.state_dict()),'parameter_count':sum(q.numel() for q in m.parameters()),'parameters':params,'bn':bn}
 a.output.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
