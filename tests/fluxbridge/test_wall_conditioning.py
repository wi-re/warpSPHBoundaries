"""Actual eight-wall coordinates, physical jets and concentrated CPU reductions."""
from pathlib import Path
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,DeviceSearch,PolynomialField,FieldEvaluator,monomials
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
from test_resident_search import DEVICES,TYPES,block


def wall_batch(device,precision,degree,side,queries):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    vertices=[]
    for x0,x1,y0,y1 in [(-.125,0.,0.,1.),(1.,1.125,0.,1.),(0.,1.,-.125,0.),(0.,1.,1.,1.125)]:
        vertices.extend([[[x0,y0],[x1,y0],[x0,y1]],[[x1,y0],[x1,y1],[x0,y1]]])
    vertices=np.asarray(vertices,dtype=precision);q=np.asarray(queries,dtype=precision)
    radius=float(np.asarray(2.6/side,dtype=precision));N=len(q)
    g=Geometry(wp.array(vertices,dtype=real,device=device),2)
    grid=ParticleHashFixture(q,np.full(N,radius,dtype=precision),precision=precision,device=device)
    capacity=8*(int(1.5/radius)+4)*(int(.25/radius)+4)
    search=DeviceSearch(g,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,cell_capacity=capacity,device=device)
    coeff=np.random.default_rng(744).normal(size=(8,len(monomials(2,degree)),2)).astype(precision)*.1
    owner=FieldEvaluator(PolynomialField(g,wp.array(coeff,dtype=real,device=device),degree=degree),
        differential=True,hessian=True,precision=precision,device=device,search=search)
    b=owner.prepare_device(wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device),
        wp.full(N,radius,dtype=real,device=device),pair_capacity=8*N,transpose=True)
    loads={k:wp.full(v.shape,.13,dtype=v.dtype,device=device) for k,v in b.results.items()}
    volumes=wp.full(N,1/side**2,dtype=real,device=device);out=wp.empty_like(owner.coefficients)
    return b,loads,volumes,out,vertices,q,radius,coeff


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('degree',[0,3,9])
@pytest.mark.parametrize('side',[32,256,1024])
def test_wall_corner_and_grazing_jets(device,precision,budget,degree,side,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'scripts/bench'))
    from fluxbridge_coo import independent_forward
    dx=1/side;q=[[dx/2,dx/2],[1-dx/2,1-dx/2],[1-dx/2,2.5*dx]]
    b,loads,volumes,out,v,q,h,c=wall_batch(device,precision,degree,side,q)
    def action():return b.launch(loads=loads,volumes=volumes,coefficient_loads=out)
    action();b.check()
    result=independent_forward(b,v,q,h,c,b.owner.origins.numpy()[:,:2].astype(float),degree)
    assert result['oracle_refinement']<=budget/10,result
    assert result['independent_scaled_error']<=budget,result
    with monkeypatch.context() as patch:block(patch,wp.get_device(device),True);action()
    b.check()


@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('degree',[0,9])
def test_cpu_concentrated_wall_load_work(precision,budget,degree,monkeypatch):
    # Keep the boundary strip of the million-particle case. Omitted bulk rows
    # have zero adjacency/output and do not change its physical coefficient sum.
    side=1024;iy,ix=np.indices((side,side));mask=(ix<3)|(ix>=side-3)|(iy<3)|(iy>=side-3)
    q=np.column_stack(((ix[mask]+.5)/side,(iy[mask]+.5)/side))
    b,loads,volumes,out,*_=wall_batch('cpu',precision,degree,side,q)
    def joint():return b.launch(loads=loads,volumes=volumes,coefficient_loads=out)
    def work():
        lhs=sum(np.sum(v.numpy().astype(float)*loads[k].numpy()) for k,v in b.results.items())*float(volumes.numpy()[0])
        rhs=np.sum(out.numpy().astype(float)*b.owner.coefficients.numpy())
        assert abs(lhs-rhs)/(1+abs(lhs))<=budget
    joint();b.check();work()
    addresses=(b.work.ptr,b.moments.ptr,out.ptr)
    with monkeypatch.context() as patch:block(patch,wp.get_device('cpu'),True);joint()
    b.check();work()
    b.launch();b.transpose_device(loads,volumes,out);b.check();work()
    assert addresses==(b.work.ptr,b.moments.ptr,out.ptr)
