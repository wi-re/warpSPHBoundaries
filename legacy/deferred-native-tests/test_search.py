"""Optimization gates: conservative internal pruning preserves the leaf contract."""
import os
import numpy as np
import pytest
import torch
from warpSPHBoundaries.native import SolidEvaluator
from warpSPHBoundaries.native.search import Search,Adjacency
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@pytest.mark.parametrize('d',[2,3])
def test_ulp_shell_and_periodic_guards(d):
    v=np.vstack([np.zeros(d),np.eye(d)*.01]);vertices=np.array([v+np.arange(d)*.1+np.array([i]+[0]*(d-1)) for i in range(24)])
    e=SolidEvaluator(vertices,device=DEVICE,bundle='lean')
    search=Search(e.geometry,e.device);radius=.25;eps=1.4210854715202004e-14
    q=np.zeros((5,d));q[:]=e.geometry.bounds[0,1]
    q[:,0]+=radius*np.array([1-eps,1.,1+eps*.25,1+eps*.5,1+eps])
    low=np.zeros((5,d));low[:]=e.geometry.bounds[0,0]
    low[:,0]-=radius*np.array([1-eps,1.,1+eps*.25,1+eps*.5,1+eps])
    q=np.concatenate([q,low])
    h=np.full(len(q),radius)
    a=Adjacency(search,len(q),64).update(torch.tensor(q,device=DEVICE),torch.tensor(h,device=DEVICE));count=a.check();assert a.tiled==DEVICE.startswith('cuda')
    expected=[];starts=[0]
    for i,x in enumerate(q):
        delta=np.maximum(np.maximum(e.geometry.bounds[:,0]-x,x-e.geometry.bounds[:,1]),0)/radius
        found=np.flatnonzero(np.sum(delta*delta,axis=1)<=1+eps)
        expected.extend(found.tolist());starts.append(len(expected))
    np.testing.assert_array_equal(a.element[:count].cpu(),expected)
    np.testing.assert_array_equal(a.offsets.cpu(),starts)
    # Error statuses remain explicit and do not fabricate valid pairs.
    x=torch.zeros((1,d),device=DEVICE,dtype=torch.float64);r=torch.ones(1,device=DEVICE,dtype=torch.float64)
    many=Adjacency(search,1,4,periods=(1e-4,)*d).update(x,r)
    with pytest.raises(ValueError,match='4096'):many.check()
    huge=Adjacency(search,1,4,periods=(1.,)*d).update(x+1e20,r)
    with pytest.raises(ValueError,match='integer range'):huge.check()
