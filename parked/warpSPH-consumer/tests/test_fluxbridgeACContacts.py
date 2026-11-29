"""Requested ACSPH contact geometry, independent box reference and lifetimes."""
import math
import pytest
import torch
import warp as wp
from test_fluxbridgeACSPH import fixture, wall_bounds
from warpSPH.caseUtils.fluxbridgeBodies import rectangleContainer
from warpSPH.modules.analyticBoundary.fluxbridgeDevice import resolveFluxBridgeWall


def contact_fixture(device,precision,scale=1.):
    st,cfg,sc,*_=fixture(device,precision)
    points=[[1.,.125],[1.,1.875],[.125,1.],[1.875,1.],[.125,.125],[1.,1.],
            [0.,1.],[0.,0.],[2.,2.],[1.,-.125],[-.125,-.125],[2.125,2.125],
            [3.,1.],[.5,1.],[1.5,1.5]]
    st.positions=torch.tensor(points,dtype=st.positions.dtype,device=device)*scale
    n=len(points);st.supports=torch.full((n,),.25*scale,dtype=st.positions.dtype,device=device)
    st.supports[0]=1.*scale  # declares the existing search support bound
    st.supports[13:]=.5*scale
    st.masses=torch.full_like(st.supports,.02);st.densities=torch.full_like(st.supports,2.)
    st.pressures=torch.zeros_like(st.supports);st.velocities=torch.zeros_like(st.positions)
    st.kinds=torch.zeros(n,dtype=torch.int32,device=device)
    cfg.domain.min=st.positions.new_tensor([-1.,-1.])*scale
    cfg.domain.max=st.positions.new_tensor([4.,4.])*scale
    sc.fluxbridgeBodies=(rectangleContainer(st.positions.new_tensor([0.,0.]),st.positions.new_tensor([2.,2.])*scale),)
    return st,cfg,sc


def rectangle_reference(st,sc):
    # Independent box projection/minimum-plane formula; no segment primitive.
    lo,hi=wall_bounds(sc)
    distances=[];normals=[];features=[];support=[]
    for point,h in zip(st.positions.cpu().double().tolist(),st.supports.cpu().double().tolist()):
        x,y=point;planes=[y-lo[1],hi[0]-x,hi[1]-y,x-lo[0]]
        if lo[0]<=x<=hi[0] and lo[1]<=y<=hi[1]:
            e=min(range(4),key=lambda j:planes[j]);d=planes[e]
            n=((0.,1.,0.),(-1.,0.,0.),(0.,-1.,0.),(1.,0.,0.))[e]
        else:
            px=min(hi[0],max(lo[0],x));py=min(hi[1],max(lo[1],y))
            d=-math.hypot(x-px,y-py);n=((px-x)/(-d),(py-y)/(-d),0.)
            candidates=[]
            if y<lo[1]:candidates.append(0)
            if x>hi[0]:candidates.append(1)
            if y>hi[1]:candidates.append(2)
            if x<lo[0]:candidates.append(3)
            e=min(candidates)
        distances.append(d);normals.append(n);features.append(e);support.append(d<h)
    return distances,normals,features,support


def check(st,sc,got,precision):
    d,n,f,s=rectangle_reference(st,sc);budget=1e-5 if precision=='float32' else 1e-10
    for name,ref in [('distance',d),('normal',n)]:
        expected=torch.tensor(ref,dtype=torch.float64)
        assert ((got[name].cpu().double()-expected).abs()/(1+expected.abs())).max()<budget
    assert got['feature'].cpu().tolist()==f
    assert got['solid_support'].cpu().tolist()==s


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('precision',['float32','float64'])
@pytest.mark.parametrize('scale',[1.,.7,2.])
def test_requested_ac_contacts_geometry_support_and_changed_inputs(device,precision,scale):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    st,cfg,sc=contact_fixture(device,precision,scale)
    wall=resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True)
    assert not hasattr(wall,'contact_views') and not hasattr(wall,'distance')
    with pytest.raises(ValueError,match='Prepare'):wall.contact_geometry(st)
    with pytest.raises(ValueError, match='not requested'):
        resolveFluxBridgeWall(st,cfg,sc,acsph_contacts=True)
    assert sc._fluxbridgeWall is wall
    st,cfg,sc=contact_fixture(device,precision,scale)
    wall=resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True,acsph_contacts=True)
    assert resolveFluxBridgeWall(st,cfg,sc,acsph_momentum=True) is wall
    assert wall.evaluator.values.shape==(len(st.positions),9)
    got=wall.contact_geometry(st);wall.check();check(st,sc,got,precision)
    pointers={name:t.data_ptr() for name,t in got.items()}
    expected_bytes=len(st.positions)*(4*torch.finfo(st.positions.dtype).bits//8+5)
    assert sum(t.numel()*t.element_size() for t in got.values())==expected_bytes
    wall.contact_geometry(st)
    st.positions.add_(st.positions.new_tensor([.125*scale,-.25*scale]))
    wall.update(st)
    got=wall.contact_geometry(st)
    check(st,sc,got,precision)
    st.supports.mul_(.5)
    wall.update(st)
    got=wall.contact_geometry(st)
    check(st,sc,got,precision)
    st.pressures.add_(1.)
    wall.contact_geometry(st)
    assert {name:t.data_ptr() for name,t in got.items()}==pointers
    wall.check()


@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('precision',['float32','float64'])
def test_solid_support_tangency_guards_and_poisoned_status(device,precision):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    st,cfg,sc=contact_fixture(device,precision)
    wall=resolveFluxBridgeWall(st,cfg,sc,acsph_contacts=True);got=wall.contact_geometry(st)
    assert not got['solid_support'][13]  # exactly tangent, no solid area
    st.supports[13]=torch.nextafter(st.supports[13],torch.full_like(st.supports[13],float('inf')))
    wall.update(st)
    assert wall.contact_geometry(st)['solid_support'][13]
    # A failed launch poisons every contact output and is reported by check().
    wall.evaluator.status.fill_(4)
    wall.evaluator.contact_device()
    assert torch.isnan(got['distance']).all() and torch.isnan(got['normal']).all()
    assert (got['feature']==-1).all() and not got['solid_support'].any()
    with pytest.raises(ValueError,match='status 4'):
        wall.check()
