import torch
from chapter4_detection.models.srtod_adapter import ReconstructionHead,DGFE,difference_map,masked_reconstruction_loss
from chapter4_detection.models.set_adapter import DNResBlock,api_feature,gt_foreground_mask,hbs_feature,kernel_for_stride

def test_rh_shape_and_valid_mask_loss():
    rh=ReconstructionHead(64,num_ups=3);x=torch.randn(1,64,8,16);y=rh(x)
    assert y.shape==(1,3,64,128) and (0<=y).all() and (y<=1).all()
    mask=torch.zeros(1,1,64,128,dtype=torch.bool);mask[:,:,:32]=1
    assert masked_reconstruction_loss(y,y.clone(),mask)==0

def test_dgfe_matches_hard_sign_and_threshold_has_no_gradient():
    x=torch.randn(1,32,8,8,requires_grad=True);d=torch.rand(1,1,32,32);t=torch.tensor(.1,requires_grad=True);out,mask=DGFE(32)(x,d,t);out.sum().backward()
    assert set(mask.unique().tolist())<=set([0.,1.]) and (t.grad is None or float(t.grad)==0.)

def test_set_hbs_preserves_foreground_and_api_uses_real_gradients():
    f=torch.randn(1,16,8,8,requires_grad=True);boxes=[torch.tensor([[0.,0.,16.,16.]])];m=gt_foreground_mask(boxes,1,32,32,f.device);dn=DNResBlock(16,kernel_for_stride(8));h=hbs_feature(f,m,dn)
    fm=torch.nn.functional.interpolate(m,size=(8,8),mode='nearest').bool().expand_as(f);assert torch.equal(h[fm],f[fm])
    losses=[(f**2).mean(),f.abs().mean(),(f-.2).pow(2).mean()];z=api_feature(f,losses,.1);assert not torch.equal(z,f) and torch.isfinite(z).all()
