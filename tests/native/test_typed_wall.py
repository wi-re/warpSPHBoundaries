"""Native aggregate output precision and independent contraction products."""
import os
from contextlib import nullcontext
from types import SimpleNamespace as NS
import pytest
import torch
from warpSPHBoundaries.native.wall import evaluate_wall
from warpSPHBoundaries.scene.fused import WallOutput
from warpSPHBoundaries.scene.fixedadj import FixedTopology
from .test_box_distance import NoDouble

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
DTYPE=getattr(torch,os.environ.get('BOUNDARIES_TEST_PRECISION','float64'))


def test_typed_output_contraction_primal_products():
    n,k=3,2
    c=(torch.sin(torch.arange(n*k*9,device=DEVICE,dtype=DTYPE)*.17)*.13).reshape(n*k,9)
    h=torch.tensor([.7,.8,.9],device=DEVICE,dtype=DTYPE)
    R=torch.tensor([.98,-.19,.19,.98],device=DEVICE,dtype=DTYPE)
    a=torch.tensor([[.3,-.4],[.1,.7],[-.5,.2]],device=DEVICE,dtype=DTYPE).reshape(1,n,2)
    values=(c,h,R,a)
    ind=torch.tensor([0.,1.,0.],device=DEVICE,dtype=DTYPE)
    perm=torch.arange(n*k,device=DEVICE,dtype=torch.int32)
    start=torch.arange(n+1,device=DEVICE,dtype=torch.int32)*k
    cand=torch.arange(n,device=DEVICE,dtype=torch.int32)
    topo=FixedTopology(perm,perm//k,k,ind)
    quad=torch.zeros((n,12),device=DEVICE,dtype=DTYPE)
    status=torch.zeros((n,1),device=DEVICE,dtype=torch.int32)
    kinds=['lam','g0','cov','a1g1','lap','m1']
    outputs=tuple(WallOutput(kind,0,kind) for kind in kinds)
    def evaluate(v,legacy=False):
        c,h,R,a=v
        it=dict(keep=(c,perm,start,cand,h),rows=n,fixed_ind=False,topo=topo,rep=NS(),ba=NS(lpos=c.new_zeros(n,2),lsup=h),R=(R,R),quad=quad,qstatus=status,bi=0)
        wall=NS(scene=NS(bodies=[None]),N=n,dev=DEVICE,groups=[NS(channels=None)],items=[it],output_dtype=torch.float64 if legacy else DTYPE)
        result=evaluate_wall(wall,outputs,a)
        assert all(t.dtype==wall.output_dtype for t in result.values())
        return torch.cat([result[o.kind].reshape(-1) for o in outputs])
    def oracle(v):
        c,h,R,a=v;raw=c.reshape(n,k,9).sum(1);rotation=R.reshape(2,2)
        C=raw[:,5:9].reshape(n,2,2)+ind.double()[:,None,None]*torch.eye(2,device=DEVICE,dtype=torch.float64)
        lam=raw[:,0]+ind.double()
        G=(raw[:,3:5]/h[:,None])@rotation.T
        cov=rotation@C@rotation.T
        A=((a.reshape(n,2)@rotation)[:,None,:]@C).squeeze(1)@rotation.T
        lap=2*raw[:,0]-raw[:,5]-raw[:,8]
        m1=(raw[:,1:3]*h[:,None])@rotation.T
        return torch.cat([x.reshape(-1) for x in (lam,G,cov,A,lap,m1)])
    evaluate(values) # warm native family/specification
    controls=tuple(v.clone().requires_grad_() for v in values)
    direction=tuple(torch.cos(torch.arange(v.numel(),device=DEVICE,dtype=DTYPE)+.3).reshape_as(v)*.03 for v in values)
    with NoDouble() if DTYPE==torch.float32 else nullcontext():out=evaluate(controls)
    torch.testing.assert_close(out.double(),evaluate(controls,legacy=True),rtol=0,atol=0)
    torch.testing.assert_close(out.double(),oracle(tuple(v.double() for v in values)),rtol=4e-6 if DTYPE==torch.float32 else 3e-12,atol=4e-8 if DTYPE==torch.float32 else 3e-13)
    load=torch.sin(torch.arange(out.numel(),device=DEVICE,dtype=DTYPE)*.31)
    with NoDouble() if DTYPE==torch.float32 else nullcontext():reverse=torch.autograd.grad(out,controls,load)
    for chosen in [*range(len(values)),None]:
        ds=tuple(d if chosen is None or i==chosen else torch.zeros_like(d) for i,d in enumerate(direction))
        with torch.autograd.forward_ad.dual_level(),(NoDouble() if DTYPE==torch.float32 else nullcontext()):
            primal,tangent=torch.autograd.forward_ad.unpack_dual(evaluate(tuple(torch.autograd.forward_ad.make_dual(v,d) for v,d in zip(controls,ds))))
        torch.testing.assert_close(primal,out,rtol=0,atol=0)
        torch.testing.assert_close(sum((g.double()*d.double()).sum() for g,d in zip(reverse,ds)),(load.double()*tangent.double()).sum(),rtol=4e-5,atol=4e-6)
        eps=1e-5
        difference=(oracle(tuple(v.double()+eps*d.double() for v,d in zip(values,ds)))-oracle(tuple(v.double()-eps*d.double() for v,d in zip(values,ds))))/(2*eps)
        torch.testing.assert_close(tangent.double(),difference,rtol=4e-3 if DTYPE==torch.float32 else 3e-7,atol=4e-5 if DTYPE==torch.float32 else 3e-9)
