#!/usr/bin/env python3
"""Summarize clip consequences from the strict equivalence audit."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();d=json.loads(a.audit.read_text());u=d['updates'];out={'source':str(a.audit),'rule':'GradScaler.unscale_ then clip_grad_norm_(max_norm=10) then scaler.step','models':{k:{'pre_clip_norm':v['pre_clip_norm'],'post_clip_norm':v['post_clip_norm'],'clip_coefficient':v['clip_coefficient'],'triggered':v['pre_clip_norm']>10,'delta_norm':v['delta_norm'],'rho':v['rho']} for k,v in u.items()},'conclusion':'Scaling changes clip entry, but uniform norm clipping makes Z1 and Z0 identical; AdamW first-step update is nearly scale invariant. Training-wide trigger rates require instrumented retraining and are not inferred.'};a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
