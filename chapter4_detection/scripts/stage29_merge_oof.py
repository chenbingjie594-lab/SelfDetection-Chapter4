#!/usr/bin/env python3
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,nargs=3,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',required=True);a=p.parse_args();images={}
for q in a.inputs:
 d=json.loads(q.read_text());over=set(images)&set(d['images'])
 if over:raise RuntimeError(f'duplicate images: {sorted(over)}')
 images.update(d['images'])
if len(images)!=138:raise RuntimeError(f'expected 138 images, got {len(images)}')
a.output.write_text(json.dumps({'schema_version':1,'model':a.model,'mode':'source_group_OOF','protocol':'each image predicted once; fold-specific epoch10 last.pt; conf=0.001; class-aware NMS=0.7','images_count':138,'images':dict(sorted(images.items()))},indent=2)+'\n')
