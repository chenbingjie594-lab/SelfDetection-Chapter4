"""Faithful SR-TOD primitives and an explicit YOLO stride-8 adaptation."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.tasks import DetectionModel
from ultralytics.models.yolo.detect.train import DetectionTrainer

class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(cin,cout,3,1,1,bias=False),nn.ReLU(inplace=True),nn.Conv2d(cout,cout,3,1,1,bias=False),nn.ReLU(inplace=True))
    def forward(self,x):return self.net(x)

class UpDirect(nn.Module):
    def __init__(self,cin,cout):
        super().__init__();self.up=nn.ConvTranspose2d(cin,cin//2,4,2,1);self.conv=DoubleConv(cin//2,cout)
    def forward(self,x):return self.conv(self.up(x))

class ReconstructionHead(nn.Module):
    """Official two-stage RH; num_ups=3 is the necessary YOLO P3 adaptation."""
    def __init__(self,in_channels,num_ups=2,out_channels=3):
        super().__init__(); widths=[128,64,32][:num_ups]; layers=[];c=in_channels
        for w in widths:layers.append(UpDirect(c,w));c=w
        self.body=nn.Sequential(*layers);self.out=nn.Sequential(nn.Conv2d(c,out_channels,3,1,1),nn.Sigmoid())
    def forward(self,x):return self.out(self.body(x))

class Flatten(nn.Module):
    def forward(self,x):return x.view(x.size(0),-1)

class DGFE(nn.Module):
    def __init__(self,channels,reduction=16):
        super().__init__();self.mlp=nn.Sequential(Flatten(),nn.Linear(channels,channels//reduction),nn.ReLU(),nn.Linear(channels//reduction,channels))
    def forward(self,x,difference_map,threshold):
        mask=(torch.sign(difference_map-threshold)+1)*.5
        mask=F.interpolate(mask,size=x.shape[-2:],mode='nearest')
        avg=self.mlp(F.avg_pool2d(x,x.shape[-2:]));mx=self.mlp(F.max_pool2d(x,x.shape[-2:]));scale=torch.sigmoid(avg+mx)[:,:,None,None]
        weighted=x*scale
        return weighted*mask+weighted,mask

def masked_reconstruction_loss(reconstruction,target,valid_mask):
    valid=valid_mask.expand_as(reconstruction).to(reconstruction.dtype)
    return ((reconstruction-target).abs()*valid).sum()/valid.sum().clamp_min(1)

def difference_map(reconstruction,target):return (reconstruction-target).abs().mean(1,keepdim=True)


class SRTODP3(nn.Module):
    """Wrap YOLO P3 with the pretrained RH and optional official-style DGFE."""
    def __init__(self, block, channels=128, num_ups=3, use_dgfe=False):
        super().__init__(); self.block=block; self.rh=ReconstructionHead(channels,num_ups)
        self.dgfe=DGFE(channels); self.threshold=nn.Parameter(torch.tensor(0.1))
        self.use_dgfe=bool(use_dgfe); self.target=None; self.reconstruction_loss=None
    def forward(self,x):
        feat=self.block(x); target=self.target
        if target is None:return feat
        rec=self.rh(feat)
        if rec.shape[-2:] != target.shape[-2:]:
            raise RuntimeError(f"RH/target mismatch: {rec.shape[-2:]} vs {target.shape[-2:]}")
        # The detector receives the already augmented/letterboxed tensor. Padding is
        # therefore reconstructed consistently; the standalone RH pretraining uses
        # the stricter original-image valid mask.
        self.reconstruction_loss=(rec-target).abs().mean()
        if not self.use_dgfe:return feat
        enhanced,_=self.dgfe(feat,difference_map(rec,target),self.threshold)
        return enhanced


class SRTODDetectionModel(DetectionModel):
    def __init__(self,cfg='yolo11s.yaml',ch=3,nc=None,verbose=True,use_dgfe=False):
        super().__init__(cfg,ch=ch,nc=nc,verbose=verbose)
        self._srtod_use_dgfe=bool(use_dgfe)
    def install_srtod(self):
        if hasattr(self,'srtod'):raise RuntimeError('SRTOD wrapper already installed')
        old=self.model[16]; wrapped=SRTODP3(old,channels=128,num_ups=3,use_dgfe=self._srtod_use_dgfe)
        wrapped.f=old.f;wrapped.i=old.i;wrapped.type='SRTODP3';wrapped.np=sum(p.numel() for p in wrapped.parameters())
        self.model[16]=wrapped;self.srtod=wrapped
    def forward(self,x,*args,**kwargs):
        # DetectionModel.__init__ performs a dummy forward before the wrapper
        # is installed in order to infer strides.
        if hasattr(self,'srtod') and not isinstance(x,dict):self.srtod.target=x
        return super().forward(x,*args,**kwargs)
    def loss(self,batch,preds=None):
        self.srtod.target=batch['img'];loss,items=super().loss(batch,preds)
        if self.srtod.reconstruction_loss is None:raise RuntimeError('RH did not execute in detection forward')
        return loss+self.srtod.reconstruction_loss,items


class SRTODTrainer(DetectionTrainer):
    """Ultralytics trainer with explicit RH checkpoint restoration."""
    rh_checkpoint=None
    use_dgfe=False
    def get_model(self,cfg=None,weights=None,verbose=True):
        model=self.set_model_names_for_load(SRTODDetectionModel(cfg,nc=self.data['nc'],ch=self.data['channels'],verbose=verbose,use_dgfe=self.use_dgfe))
        if weights:model.load(weights)
        model.install_srtod()
        if self.rh_checkpoint is None:raise RuntimeError('SRTODTrainer.rh_checkpoint is not configured')
        ck=torch.load(self.rh_checkpoint,map_location='cpu',weights_only=False)
        model.srtod.rh.load_state_dict(ck['state_dict'],strict=True)
        return model
