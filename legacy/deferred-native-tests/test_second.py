"""Independent scalar second moments with the existing per-channel budgets."""
import numpy as np
import pytest
from .test_edge import DATA,polygon,rounded_indicator,PRECISION,DEVICE
from warpSPHBoundaries.native import second_channels
from warpSPHBoundaries.edge.np2d import kernel_profile

@pytest.mark.parametrize('kernel',['cubic','w2','w4','w6'])
@pytest.mark.parametrize('stable',[None,(16,8)])
def test_second_golden(kernel,stable):
    plane=float(sum(c*R**(n+4)/(n+4) for R,p in kernel_profile(kernel).items() for n,c in p.items()))
    for case in DATA['cases']:
        if case['kind']!='element':continue
        v,x,h,ed=polygon(case)
        actual=second_channels(np.zeros(len(ed),dtype=np.int64),np.arange(len(ed)),x[None],[h],v,ed,kernel,device=DEVICE,precision=PRECISION,stable=stable).sum(0).cpu().numpy()
        actual+=rounded_indicator(v,x,h)*np.array([plane,0.,plane])
        expected=np.array([float(case['kernels'][kernel]['moments'][key])/h**2 for key in ('2,0','1,1','0,2')])
        assert np.max(abs(actual-expected)) <= (2e-7 if PRECISION=='float32' else 1e-12),(case['id'],actual,expected)
