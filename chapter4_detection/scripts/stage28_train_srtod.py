#!/usr/bin/env python3
"""CPU-safe RH pretraining/mechanism validation; not a formal detector result."""
import argparse,csv,hashlib,json,time
from pathlib import Path
import cv2,torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from chapter4_detection.models.srtod_adapter import ReconstructionHead,difference_map,masked_reconstruction_loss

def main():
 p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--images-list',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--epochs',type=int,default=2);p.add_argument('--max-images',type=int,default=0);p.add_argument('--imgsz',type=int,default=1536);p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cuda:0');a=p.parse_args();torch.manual_seed(a.seed);a.output.mkdir(parents=True,exist_ok=True);viz=a.output/'visualizations';viz.mkdir(exist_ok=True);device=torch.device(a.device)
 model=YOLO(str(a.weights)).model.to(device).eval();[q.requires_grad_(False) for q in model.parameters()];cap={};hook=model.model[16].register_forward_hook(lambda m,i,o:cap.__setitem__('p3',o));all_paths=[Path(x) for x in a.images_list.read_text().splitlines()];paths=all_paths[:a.max_images] if a.max_images else all_paths;lb=LetterBox(new_shape=(a.imgsz,a.imgsz),auto=False,stride=32);rh=opt=None;logs=[];start=time.time()
 for ep in range(a.epochs):
  for i,path in enumerate(paths):
   bgr=cv2.imread(str(path));h,w=bgr.shape[:2];arr=lb(image=bgr);target=torch.from_numpy(arr[:,:,::-1].copy()).permute(2,0,1).float()[None].to(device)/255
   with torch.no_grad():model(target)
   feat=cap['p3'].detach()
   if rh is None:
    ratio=a.imgsz//feat.shape[-1];ups=ratio.bit_length()-1
    if 2**ups!=ratio:raise RuntimeError(f'non-power-of-two RH scale {ratio}')
    rh=ReconstructionHead(feat.shape[1],num_ups=ups).to(device);opt=torch.optim.AdamW(rh.parameters(),lr=1e-3,weight_decay=1e-4)
   gain=min(a.imgsz/w,a.imgsz/h);nw,nh=round(w*gain),round(h*gain);px=(a.imgsz-nw)//2;py=(a.imgsz-nh)//2;valid=torch.zeros(1,1,a.imgsz,a.imgsz,dtype=torch.bool,device=device);valid[:,:,py:py+nh,px:px+nw]=True
   rec=rh(feat);loss=masked_reconstruction_loss(rec,target,valid);opt.zero_grad();loss.backward();opt.step();logs.append({'epoch':ep+1,'image':path.name,'loss':float(loss),'valid_pixels':int(valid.sum())});print(f"RH epoch={ep+1} image={i+1}/{len(paths)} name={path.name} loss={float(loss):.6f}",flush=True)
 hook.remove();ck={'state_dict':rh.state_dict(),'in_channels':feat.shape[1],'num_ups':ups,'imgsz':a.imgsz,'status':'CPU_MECHANISM_VALIDATION_NOT_FORMAL_FOLD0'};torch.save(ck,a.output/'last.pt')
 rh.eval()
 with torch.no_grad():
  path=paths[0];bgr=cv2.imread(str(path));arr=lb(image=bgr);target=torch.from_numpy(arr[:,:,::-1].copy()).permute(2,0,1).float()[None].to(device)/255;cap2={};h2=model.model[16].register_forward_hook(lambda m,i,o:cap2.__setitem__('p3',o));model(target);rec=rh(cap2['p3']);h2.remove();diff=difference_map(rec,target);cv2.imwrite(str(viz/'input.png'),arr);cv2.imwrite(str(viz/'reconstruction.png'),(rec[0].permute(1,2,0).detach().cpu().numpy()[:,:,::-1]*255).clip(0,255).astype('uint8'));cv2.imwrite(str(viz/'difference.png'),(diff[0,0].detach().cpu().numpy()*255).clip(0,255).astype('uint8'))
 with (a.output/'training_log.csv').open('w',newline='') as f:wrt=csv.DictWriter(f,fieldnames=logs[0],lineterminator='\n');wrt.writeheader();wrt.writerows(logs)
 rep={'status':'FORMAL_RH_PRETRAINING' if a.imgsz==1536 and len(paths)==92 and device.type=='cuda' else 'MECHANISM_VALIDATION_NOT_FORMAL_FOLD0','epochs':a.epochs,'images':len(paths),'imgsz':a.imgsz,'device':str(device),'official_formal_imgsz':1536,'final_loss':logs[-1]['loss'],'seconds':time.time()-start,'checkpoint_sha256':hashlib.sha256((a.output/'last.pt').read_bytes()).hexdigest(),'e0_frozen':True,'dgfe_enabled':False};(a.output/'run.json').write_text(json.dumps(rep,indent=2)+'\n');print(json.dumps(rep,indent=2))
if __name__=='__main__':main()
