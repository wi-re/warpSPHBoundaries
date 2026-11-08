"""Native material forward actions against reference and physical work gates."""
import math,os,subprocess,sys
import numpy as np
import pytest
import torch
import warp as wp
from warpSPHBoundaries.fluxbridge.geometry import Geometry
from warpSPHBoundaries.fluxbridge.material import ResistanceMaterial as WarpMaterial
from warpSPHBoundaries.fluxbridge.affine import AffineResistanceMaterial as WarpAffine
from warpSPHBoundaries.native.material import ResistanceMaterial,AffineResistanceMaterial,local_response

DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')

@pytest.mark.parametrize('dimension',[2,3])
@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('precision,budget',[('float64',1e-8),('float32_compensated',1e-5)])
def test_material_forward_parity_and_work(monkeypatch,dimension,affine,precision,budget):
    d=dimension;vertices=np.vstack((np.zeros(d),2*np.eye(d)));g=Geometry([vertices],d)
    rng=np.random.default_rng(359);q=np.array([[.2]*d,[.3]*d]);u=rng.normal(size=(2,d));L=rng.normal(size=(2,d,d));mass=np.array([.5,.8])
    native=AffineResistanceMaterial if affine else ResistanceMaterial;reference=WarpAffine if affine else WarpMaterial
    for degree in (1,3):
        count=math.comb(degree+d,d);controls=rng.normal(size=(1,count,d));rd=3 if degree==3 else 0
        factors=rng.normal(size=(1,count if rd else 1,d,d));R=factors@factors.swapaxes(-1,-2)+np.eye(d)*.2
        for kernel in ('w2','w4'):
            options=dict(resistance_degree=rd,velocity_degree=degree)
            expected=reference(g,R,controls,**options).prepare(q,1.,kernel=kernel,precision=precision,device=DEVICE).apply(u,mass,L) if affine else reference(g,R,controls,**options).prepare(q,1.,kernel=kernel,precision=precision,device=DEVICE).apply(u,mass)
            with monkeypatch.context() as guard:
                guard.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Native material launched Warp')))
                model=native(g,R,controls,**options);compiled=model.compile(kernel=kernel,precision=precision,device=DEVICE,search='device');batch=compiled.prepare(q,1.)
                actual=batch.apply(u,mass,L) if affine else batch.apply(u,mass)
                for key in ('fluid_force','reaction','dissipation','resistance','skeleton_product')+(('gradient_load','affine_forcing') if affine else ()):
                    np.testing.assert_allclose(getattr(actual,key),getattr(expected,key),rtol=budget,atol=budget)
                np.testing.assert_allclose(actual.fluid_force.sum(0)+actual.reaction.sum((0,1)),0.,atol=budget)
                work=np.sum(actual.fluid_force*u)+np.sum(actual.reaction*controls)+(np.sum(actual.gradient_load*L) if affine else 0.)
                np.testing.assert_allclose(work,-actual.dissipation,rtol=budget,atol=budget)
                assert actual.dissipation>=-budget
                if degree==1 and affine:np.testing.assert_allclose(actual.torque_defect(q,vertices[None]),0.,atol=budget)
                again=batch.apply(u,mass,L) if affine else batch.apply(u,mass)
                assert np.array_equal(again.fluid_force,actual.fluid_force)

@pytest.mark.parametrize('affine',[False,True])
def test_material_compiled_snapshots_and_streaming(affine,monkeypatch):
    d=2;g=Geometry([[[0,0],[2,0],[0,2]]],d);controls=np.arange(6.).reshape(1,3,2)/7
    factory=AffineResistanceMaterial if affine else ResistanceMaterial;model=factory(g,[[np.eye(2)]],controls);compiled=model.compile(device=DEVICE)
    q=np.array([[.2,.2],[.3,.2],[.4,.1]]);u=np.ones((3,2));m=np.array([.2,.3,.4]);L=np.ones((3,2,2))*.1
    monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Warp material snapshots')))
    batch=compiled.prepare(q,1.);expected=batch.apply(u,m,L) if affine else batch.apply(u,m)
    streamed=compiled.apply_streamed(q,1.,u,m,L if affine else None,chunk_size=2)
    for name in ('fluid_force','reaction','dissipation')+(('gradient_load',) if affine else ()):
        np.testing.assert_allclose(getattr(streamed,name),getattr(expected,name),atol=1e-10,rtol=1e-10)
    for poly in model.field.coefficients:
        for key,value in tuple(poly.items()):poly[key]=value*1.5
    model.controls.fill(123);model.offsets.fill(0)
    result=compiled.prepare(q,1.).apply(u,m,L) if affine else compiled.prepare(q,1.).apply(u,m)
    assert np.array_equal(result.fluid_force,expected.fluid_force)
    assert not compiled.material.controls.flags.writeable and not compiled.material.offsets.flags.writeable
    with pytest.raises(ValueError):batch.apply(u,[-1.,.3,.4],L) if affine else batch.apply(u,[-1.,.3,.4])


def test_material_native_import_and_response_without_warp():
    code="""
import importlib.abc,sys
class NoWarp(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name=='warp' or name.startswith('warp.') or name=='warpSPHCore' or name.startswith('warpSPHCore.'):raise ImportError(name)
sys.meta_path.insert(0,NoWarp())
import numpy as np
from warpSPHBoundaries.native.material import ResistanceMaterial,AffineResistanceMaterial,local_response
from warpSPHBoundaries.fluxbridge import Geometry
g=Geometry([[[0,0],[1,0],[0,1]]],2)
for factory in (ResistanceMaterial,AffineResistanceMaterial):
    b=factory(g,[[np.eye(2)]],np.zeros((1,3,2))).prepare([[.2,.1]],1.,device=DEVICE)
    r=b.apply([[1.,2.]],[1.],np.zeros((1,2,2))) if factory is AffineResistanceMaterial else b.apply([[1.,2.]],[1.])
    assert r.fluid_force.shape==(1,2) and r.dissipation>0
    owner=factory(g,[[np.eye(2)]],np.zeros((1,3,2))).compile(device=DEVICE)
    streamed=owner.apply_streamed([[.2,.1]],1.,[[1.,2.]],[1.],np.zeros((1,2,2)) if factory is AffineResistanceMaterial else None,chunk_size=1)
    np.testing.assert_allclose(streamed.fluid_force,r.fluid_force)
out,B=local_response(np.eye(2)[None],np.ones((1,2)),np.zeros((1,2)),1.,device=DEVICE)
np.testing.assert_allclose(out,.5)
""".replace('device=DEVICE','device='+repr(DEVICE))
    result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,env=os.environ)
    assert result.returncode==0,result.stdout+result.stderr

@pytest.mark.skipif(not DEVICE.startswith('cuda'),reason='CUDA material graph')
@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('dimension',[2,3])
@pytest.mark.parametrize('precision',['float64','float32_compensated'])
def test_material_graph_mutable_particle_inputs(affine,dimension,precision,monkeypatch):
    d=dimension;g=Geometry([np.vstack((np.zeros(d),2*np.eye(d)))],d);factory=AffineResistanceMaterial if affine else ResistanceMaterial
    model=factory(g,[[np.eye(d)]],np.zeros((1,d+1,d)));compiled=model.compile(device=DEVICE,precision=precision);b=compiled.prepare([[.2]*d,[.3]*d],1.)
    monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('Warp material graph')))
    dtype=b.batch.evaluator.dtype;u=torch.ones((2,d),device=DEVICE,dtype=dtype);m=torch.ones(2,device=DEVICE,dtype=dtype);L=torch.zeros((2,d,d),device=DEVICE,dtype=dtype)
    apply=lambda batch:batch.apply_device(u,m,L) if affine else batch.apply_device(u,m)
    apply(b);torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):out=apply(b)
    u.mul_(.7);m.mul_(.4);L.add_(.1);graph.replay();observed=[a.clone() for a in out]
    expected=apply(compiled.prepare([[.2]*d,[.3]*d],1.))
    for a,want in zip(observed,expected):assert torch.equal(a,want)
