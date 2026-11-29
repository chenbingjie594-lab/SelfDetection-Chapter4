import copy,torch

def test_z0_z1_and_c1_gradient_identities():
 torch.manual_seed(30);head=torch.nn.Linear(5,3);x=torch.randn(4,5);target=torch.randn(4,3)
 primary=(head(x)-target).square().mean();secondary=(head(x)-target).square().mean()
 params=list(head.parameters());gc=torch.autograd.grad(primary,params,retain_graph=True);gz1=torch.autograd.grad(2*primary,params,retain_graph=True);gz0=torch.autograd.grad(primary+secondary,params)
 for a,b,c in zip(gc,gz1,gz0):assert torch.equal(b,c) and torch.equal(b,2*a)

def test_adamw_scale_invariance_without_clipping_first_step():
 p1=torch.nn.Parameter(torch.tensor([1.,-2.]));p2=torch.nn.Parameter(p1.detach().clone());o1=torch.optim.AdamW([p1],lr=.001667,betas=(.9,.999),eps=1e-8,weight_decay=.0005);o2=torch.optim.AdamW([p2],lr=.001667,betas=(.9,.999),eps=1e-8,weight_decay=.0005);p1.grad=torch.tensor([.3,-.7]);p2.grad=2*p1.grad;o1.step();o2.step();assert torch.allclose(p1,p2,atol=1e-7,rtol=0)
