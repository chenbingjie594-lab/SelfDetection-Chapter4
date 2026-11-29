#!/usr/bin/env python3
import argparse,csv,json
from pathlib import Path
from chapter4_detection.scripts.stage25_evaluate import classify,THR
p=argparse.ArgumentParser();p.add_argument('--predictions',type=Path,required=True);p.add_argument('--gt-stats',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
images=json.loads(a.predictions.read_text())['images'];gt=[r for r in csv.DictReader(a.gt_stats.open()) if r['image'] in images]
curves=[{'confidence':t,**classify(images,gt,t)} for t in THR]
eligible=[r for r in curves if r['background_fppi']<=.1]
out={'protocol':{'scope':'merged OOF post-NMS','iou_match':.5,'background_definition':'any-class IoU<0.10','limitation':'does not identify exact pre-NMS suppression; pre-NMS A/B/C/E comparison remains pending'},'images':len(images),'gt':len(gt),'conf025':next(x for x in curves if x['confidence']==.25),'recall_at_fppi_le_0_1':max((x['recall'] for x in eligible),default=None),'froc':curves}
a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'conf025':out['conf025'],'recall_at_fppi_le_0_1':out['recall_at_fppi_le_0_1']},indent=2))
