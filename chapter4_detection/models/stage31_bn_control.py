"""Stage31 controls that isolate repeated Detect-head BatchNorm updates."""
from __future__ import annotations
import torch
from torch.nn.modules.batchnorm import _BatchNorm
from chapter4_detection.models.set_adapter import SETDetectionModel
from ultralytics.models.yolo.detect.train import DetectionTrainer

MODES={'e1_scaled','e2_dual','e3_dual_bn1','e4_scaled_bn2'}

def detect_bns(model):
    return {f'model.{len(model.model)-1}.{n}':m for n,m in model.model[-1].named_modules() if isinstance(m,_BatchNorm)}

def snapshot_bn(model):
    return {n:{'running_mean':m.running_mean.detach().clone(),'running_var':m.running_var.detach().clone(),'num_batches_tracked':m.num_batches_tracked.detach().clone()} for n,m in detect_bns(model).items() if m.track_running_stats}

def restore_bn(model,state):
    for n,m in detect_bns(model).items():
        if n in state:
            # Buffers are non-differentiable state. Using their data views avoids
            # bumping autograd version counters saved by the second BN forward.
            m.running_mean.data.copy_(state[n]['running_mean']);m.running_var.data.copy_(state[n]['running_var']);m.num_batches_tracked.data.copy_(state[n]['num_batches_tracked'])

class Stage31BNControlModel(SETDetectionModel):
    def __init__(self,*args,stage31_mode='e1_scaled',**kwargs):
        if stage31_mode not in MODES:raise ValueError(stage31_mode)
        super().__init__(*args,loss_mode='single',**kwargs);self.stage31_mode=stage31_mode
    def loss(self,batch,preds=None):
        if getattr(self,'criterion',None) is None:self.criterion=self.init_criterion()
        if preds is None:preds=self.forward(batch['img'])
        if not self.training:return self.criterion(preds,batch)
        parsed=self.criterion.parse_output(preds);_,primary,_=self.criterion.get_assigned_targets_and_loss(parsed,batch)
        if self.stage31_mode=='e1_scaled':combined=2*primary
        elif self.stage31_mode=='e4_scaled_bn2':
            with torch.no_grad():self.model[-1](list(parsed['feats']))
            combined=2*primary
        else:
            first=snapshot_bn(self) if self.stage31_mode=='e3_dual_bn1' else None
            aux=self.criterion.parse_output(self.model[-1](list(parsed['feats'])));_,secondary,_=self.criterion.get_assigned_targets_and_loss(aux,batch)
            if first is not None:restore_bn(self,first)
            combined=primary+secondary
        return combined*parsed['boxes'].shape[0],dict(zip(self.criterion.loss_names,combined.detach()))

class Stage31Trainer(DetectionTrainer):
    stage31_mode='e1_scaled'
    def get_model(self,cfg=None,weights=None,verbose=True):
        model=self.set_model_names_for_load(Stage31BNControlModel(cfg,nc=self.data['nc'],ch=self.data['channels'],verbose=verbose,stage31_mode=self.stage31_mode))
        if weights:model.load(weights)
        model.install_set();return model
    def optimizer_step(self):
        self.scaler.unscale_(self.optimizer);params=[p for p in self.model.parameters() if p.requires_grad and p.grad is not None]
        pre=float(torch.linalg.vector_norm(torch.cat([p.grad.detach().float().reshape(-1) for p in params])))
        before=[p.detach().clone() for p in params];torch.nn.utils.clip_grad_norm_(self.model.parameters(),max_norm=10.0)
        post=float(torch.linalg.vector_norm(torch.cat([p.grad.detach().float().reshape(-1) for p in params])));scale_before=float(self.scaler.get_scale());self.scaler.step(self.optimizer);self.scaler.update();self.optimizer.zero_grad();self.ema.update(self.model)
        update=float(torch.linalg.vector_norm(torch.cat([(p.detach()-q).float().reshape(-1) for p,q in zip(params,before)])));del before
        if not hasattr(self,'stage31_telemetry'):self.stage31_telemetry=[]
        self.stage31_telemetry.append({'optimizer_step':len(self.stage31_telemetry)+1,'pre_clip_norm':pre,'post_clip_norm':post,'clip_coefficient':min(1.,10/(pre+1e-6)),'update_norm':update,'grad_scaler_before':scale_before,'grad_scaler_after':float(self.scaler.get_scale())})
