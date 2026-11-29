"""SET HBS/API primitives with explicit YOLO loss-branch adaptation points."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.tasks import DetectionModel
from ultralytics.models.yolo.detect.train import DetectionTrainer

class DNResBlock(nn.Module):
    def __init__(self,channels,kernel_size,reduction=4):
        super().__init__();p=(kernel_size-1)//2;self.conv_block=nn.Sequential(nn.Conv2d(channels,channels//reduction,kernel_size,1,p),nn.ReLU(),nn.Conv2d(channels//reduction,channels,kernel_size,1,p))
    def forward(self,x):return x+self.conv_block(x)

def kernel_for_stride(stride):return (int(math.log2(stride))//2*2)+1

def gt_foreground_mask(boxes,batch,height,width,device):
    mask=torch.zeros(batch,1,height,width,device=device)
    for i,rows in enumerate(boxes):
        for box in rows:
            x1,y1,x2,y2=box.round().long();mask[i,0,max(0,y1):min(height,y2),max(0,x1):min(width,x2)]=1
    return mask

def hbs_feature(feature,image_mask,denoiser):
    foreground=F.interpolate(image_mask,size=feature.shape[-2:],mode='nearest');background=1-foreground
    return denoiser(feature*background)*background+feature*foreground

def normalized_loss_gradient(loss,feature,stats=None):
    grad=torch.autograd.grad(loss,feature,retain_graph=True,create_graph=False,allow_unused=False)[0]
    # Ultralytics runs AMP; normalize in FP32 so the official unit-norm API
    # perturbation is not turned into NaN by a half-precision norm overflow.
    raw=grad.float(); finite=torch.isfinite(raw); grad32=torch.nan_to_num(raw,nan=0.0,posinf=0.0,neginf=0.0)
    norm=torch.linalg.vector_norm(grad32); normalized=grad32/(norm+1e-12)
    if stats is not None:
        stats.update(elements=raw.numel(),nonfinite=int((~finite).sum()),nonzero=int((grad32!=0).sum()),
                     raw_norm=float(norm.detach()),normalized_norm=float(torch.linalg.vector_norm(normalized).detach()))
    return normalized.to(feature.dtype)

def api_feature(feature,losses,reg_factor,stats=None):
    """YOLO adaptation: losses must be [classification, box, DFL]; no FCOS centerness."""
    branch=[];grads=[]
    for loss in losses:
        item={};grads.append(normalized_loss_gradient(loss,feature,item));branch.append(item)
    avg=sum(grads)/len(grads)
    if stats is not None:
        flat=[g.float().reshape(-1) for g in grads]
        cos=lambda a,b: float(F.cosine_similarity(a,b,dim=0,eps=1e-12).detach())
        stats.update(branches=branch,cosine={'box_cls':cos(flat[0],flat[1]),'box_dfl':cos(flat[0],flat[2]),'cls_dfl':cos(flat[1],flat[2])},
                     mean_direction_norm=float(torch.linalg.vector_norm(avg.float()).detach()),
                     perturbation_norm=float(torch.linalg.vector_norm((avg*reg_factor).float()).detach()),
                     feature_norm=float(torch.linalg.vector_norm(feature.float()).detach()),
                     perturbation_feature_ratio=float((torch.linalg.vector_norm((avg*reg_factor).float())/(torch.linalg.vector_norm(feature.float())+1e-12)).detach()))
    return feature+avg*reg_factor


def batch_foreground_mask(batch, image):
    """Convert Ultralytics normalized xywh GT into a full-resolution binary mask."""
    bs,_,h,w=image.shape; mask=torch.zeros(bs,1,h,w,device=image.device)
    for i in range(bs):
        rows=batch['bboxes'][batch['batch_idx'].view(-1).long()==i]
        for x,y,bw,bh in rows:
            x1=((x-bw/2)*w).floor().long().clamp(0,w);x2=((x+bw/2)*w).ceil().long().clamp(0,w)
            y1=((y-bh/2)*h).floor().long().clamp(0,h);y2=((y+bh/2)*h).ceil().long().clamp(0,h)
            mask[i,0,y1:y2,x1:x2]=1
    return mask


class SETDetectionModel(DetectionModel):
    """Training-only HBS/API auxiliary path; ordinary YOLO inference is unchanged."""
    def __init__(self,cfg='yolo11s.yaml',ch=3,nc=None,verbose=True,use_hbs=False,use_api=False,reg_factor=1.0,scale=1.0,audit_sink=None,loss_mode='dual'):
        if loss_mode not in {'single','scaled','dual'}:raise ValueError(loss_mode)
        super().__init__(cfg,ch=ch,nc=nc,verbose=verbose);self._set_cfg=(bool(use_hbs),bool(use_api),float(reg_factor),float(scale));self.set_audit_sink=audit_sink;self.set_loss_mode=loss_mode
    def install_set(self):
        use_hbs,use_api,reg_factor,scale=self._set_cfg;channels=(128,256,512);strides=(8,16,32)
        self.set_denoisers=nn.ModuleList([DNResBlock(c,kernel_for_stride(s)) for c,s in zip(channels,strides)]) if use_hbs else nn.ModuleList()
        self.set_use_hbs=use_hbs;self.set_use_api=use_api;self.set_reg_factor=reg_factor;self.set_scale=scale
    def loss(self,batch,preds=None):
        if getattr(self,'criterion',None) is None:self.criterion=self.init_criterion()
        if preds is None:preds=self.forward(batch['img'])
        # SET is strictly training-only. Validation loss and inference retain
        # the unmodified detector path and never consume GT masks/API.
        if not self.training:return self.criterion(preds,batch)
        parsed=self.criterion.parse_output(preds)
        _,primary,_=self.criterion.get_assigned_targets_and_loss(parsed,batch)
        if self.set_loss_mode in {'single','scaled'}:
            factor=1.0 if self.set_loss_mode=='single' else 2.0;combined=primary*factor
            if self.set_audit_sink is not None:self.set_audit_sink({'layers':[],'primary':[float(x.detach()) for x in primary],'secondary':None,'factor':factor})
            return combined*parsed['boxes'].shape[0],dict(zip(self.criterion.loss_names,combined.detach()))
        feats=parsed['feats'];mask=batch_foreground_mask(batch,batch['img']);aux=[]
        layer_stats=[]
        for i,feat in enumerate(feats):
            z=feat
            if self.set_use_hbs:z=hbs_feature(z,mask,self.set_denoisers[i])
            if self.set_use_api:
                # Official API gradients come from the original detection path,
                # while the resulting perturbation is added after optional HBS.
                item={'level':f'P{i+3}'};z=z+(api_feature(feat,list(primary),self.set_reg_factor,item)-feat);layer_stats.append(item)
            aux.append(z)
        aux_preds=self.criterion.parse_output(self.model[-1](aux))
        _,secondary,_=self.criterion.get_assigned_targets_and_loss(aux_preds,batch)
        combined=primary+self.set_scale*secondary
        if self.set_audit_sink is not None:
            self.set_audit_sink({'layers':layer_stats,'primary':[float(x.detach()) for x in primary],
                                 'secondary':[float(x.detach()) for x in secondary],
                                 'primary_secondary_max_abs':float((primary-secondary).abs().max().detach())})
        return combined*parsed['boxes'].shape[0],dict(zip(self.criterion.loss_names,combined.detach()))


class SETTrainer(DetectionTrainer):
    use_hbs=False;use_api=False;reg_factor=1.0;aux_scale=1.0;loss_mode='dual'
    def get_model(self,cfg=None,weights=None,verbose=True):
        model=self.set_model_names_for_load(SETDetectionModel(cfg,nc=self.data['nc'],ch=self.data['channels'],verbose=verbose,use_hbs=self.use_hbs,use_api=self.use_api,reg_factor=self.reg_factor,scale=self.aux_scale,loss_mode=self.loss_mode))
        if weights:model.load(weights)
        model.install_set();return model
