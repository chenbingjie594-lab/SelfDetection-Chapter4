import torch
from chapter4_detection.models.set_adapter import api_feature, normalized_loss_gradient

def test_api_statistics_are_measured_before_sanitizing():
    x=torch.tensor([1.,2.,3.],requires_grad=True);stats={}
    g=normalized_loss_gradient((x*x).sum(),x,stats)
    assert stats['nonfinite']==0 and stats['nonzero']==3
    assert abs(stats['normalized_norm']-1)<1e-6 and torch.isfinite(g).all()

def test_api_reports_direction_cancellation_and_ratio():
    x=torch.randn(2,3,requires_grad=True);losses=[x.square().sum(),x.sum(),(x*3).sum()];stats={}
    y=api_feature(x,losses,1.0,stats)
    assert y.shape==x.shape and len(stats['branches'])==3
    assert set(stats['cosine'])=={'box_cls','box_dfl','cls_dfl'}
    assert stats['perturbation_feature_ratio']>=0

def test_zero_perturbation_requires_two_real_paths():
    x=torch.randn(4,requires_grad=True);head=torch.nn.Linear(4,2,bias=False)
    primary=head(x).square().sum();secondary=head(x).square().sum()
    assert torch.equal(primary,secondary)
    g_double=torch.autograd.grad(primary+secondary,head.weight,retain_graph=True)[0]
    g_scaled=torch.autograd.grad(2*primary,head.weight)[0]
    assert torch.allclose(g_double,g_scaled,rtol=0,atol=0)
