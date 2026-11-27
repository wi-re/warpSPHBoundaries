"""Adopted control-only defaults and full material actions on finite edges."""
from functools import lru_cache
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,ResistanceMaterial,AffineResistanceMaterial
from test_resident_search import DEVICES,TYPES,search_for,block
from test_device_materials import lattice
from test_triangle_primals import material_oracle


@lru_cache(None)
def fixture(precision,p,affine,case):
    rng=np.random.default_rng(22)
    f=rng.normal(size=(10,2,2));D=(f@f.swapaxes(-1,-2)+np.eye(2)*.2).astype(precision)
    controls=rng.normal(size=(len(lattice(p)),2)).astype(precision)
    u=rng.normal(size=(2,2)).astype(precision);L=rng.normal(size=(2,2,2)).astype(precision)
    if not affine:L.fill(0)
    v=np.array([[0,0],[1,0],[.2,.03]],dtype=precision)
    if case=='small':v=np.array([[0,0],[.3,0],[.06,.24]],dtype=precision)
    if case=='rotated':v=(v@np.array([[.8,-.6],[.6,.8]],dtype=precision)).astype(precision)
    if case=='clockwise':v=v[[2,1,0]]
    q=(np.array([[1/3,1/3,1/3],[.4,.3,.3]])@v).astype(precision)
    return v,D,controls,q,u,L


@lru_cache(None)
def references(precision,p,affine,case,kernel,order):
    v,D,c,q,u,L=fixture(precision,p,affine,case)
    return [material_oracle(v.astype(float),D.astype(float),c.astype(float),x.astype(float),velocity.astype(float),grad.astype(float),.7,kernel,order,rd=3,vd=p)
        for x,velocity,grad in zip(q,u,L)]


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('p',[0,1,2,3])
@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('precompute',[False,True],ids=['controls','prepared'])
def test_default_full_material_terms(device,precision,budget,p,affine,kernel,monkeypatch,precompute):
    if affine and p==0:pytest.skip('affine reconstruction requires a position-reproducing test basis')
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    for case in ('thin','rotated','small','clockwise'):
        v,D,c,q,u,L=fixture(precision,p,affine,case)
        g=Geometry(wp.array(v[None],dtype=real,device=device),2)
        search,grid=search_for(g,q,np.ones(2,dtype=precision))
        cls=AffineResistanceMaterial if affine else ResistanceMaterial
        model=cls(g,wp.array(D[None],dtype=real,device=device),wp.array(c[None],dtype=real,device=device),resistance_degree=3,velocity_degree=p,**({'precompute':True} if precompute else {}))
        assert model.precompute is precompute
        assert not hasattr(model,'field') and not hasattr(model,'_update_fields')
        owner=model.compile(kernel=kernel,precision=precision,device=device,search=search)
        b=owner.prepare_device(wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device),wp.ones(2,dtype=real,device=device),pair_capacity=3)
        uw=wp.array(u,dtype=real,device=device);mw=wp.full(2,.7,dtype=real,device=device);lw=wp.array(L,dtype=real,device=device)
        def apply():return b.apply_device(uw,mw,lw) if affine else b.apply_device(uw,mw)
        apply();b.check()
        # The new collection is selected without replacing private kernels.
        tag=0 if p==0 and kernel=='w2' and not precompute else 1
        assert np.all(b.batch.moments.numpy()[:2,-1]==tag)
        expected=references(precision,p,affine,case,kernel,256)
        refined=references(precision,p,affine,case,kernel,384)
        for a,z in zip(expected,refined):
            for x,y in zip(a,z):assert np.max(abs(x-y)/(1+abs(y)))<1e-10
        actual=[b.force.numpy(),b.gradient_load.numpy() if affine else np.stack([x[1] for x in refined]),b.reaction.numpy()[0],b.power.numpy()]
        truth=[np.stack([x[0] for x in refined]),np.stack([x[1] for x in refined]),sum(x[2] for x in refined),np.array([x[3] for x in refined])]
        for name,x,y in zip(('force','gradient','reaction','power'),actual,truth):
            err=np.max(abs(x-y)/(1+abs(y)))
            assert err<=budget,(device,precision,p,affine,kernel,case,name,err)
        work=np.sum(actual[0]*u)+np.sum(actual[2]*c)+(np.sum(actual[1]*L) if affine else 0)
        assert abs(work+actual[3].sum())/(1+abs(actual[3].sum()))<=budget
        np.testing.assert_allclose(actual[0].sum(0)+actual[2].sum(0),0,atol=budget)
        addresses=[a.ptr for a in (b.force,b.reaction,b.power,b.batch.moments,b.batch.work)]
        if wp.get_device(device).is_cuda:
            with wp.ScopedCapture(device=device) as capture:apply()
            with monkeypatch.context() as patch:block(patch,wp.get_device(device),True);wp.capture_launch(capture.graph)
        else:
            with monkeypatch.context() as patch:block(patch,wp.get_device(device),True);apply()
        b.check()
        assert addresses==[a.ptr for a in (b.force,b.reaction,b.power,b.batch.moments,b.batch.work)]


@lru_cache(None)
def lower_resistance_reference(precision,rd,p,order):
    v,_,c,q,u,_=fixture(precision,p,False,'rotated')
    rng=np.random.default_rng(22);f=rng.normal(size=(len(lattice(rd)),2,2))
    D=(f@f.swapaxes(-1,-2)+np.eye(2)*.2).astype(precision)
    truth=[material_oracle(v.astype(float),D.astype(float),c.astype(float),x.astype(float),velocity.astype(float),np.zeros((2,2)),.7,'cubic',order,rd=rd,vd=p) for x,velocity in zip(q,u)]
    return D,truth


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('rd',[0,1,2])
@pytest.mark.parametrize('p',[0,1,2,3])
@pytest.mark.parametrize('precompute',[False,True],ids=['controls','expanded'])
def test_cubic_knot_lower_resistance_degrees(device,precision,budget,rd,p,precompute):
    v,_,c,q,u,_=fixture(precision,p,False,'rotated');D,expected=lower_resistance_reference(precision,rd,p,384)
    _,coarse=lower_resistance_reference(precision,rd,p,256)
    for a,z in zip(coarse,expected):
        for x,y in zip(a,z):assert np.max(abs(x-y)/(1+abs(y)))<1e-10
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    g=Geometry(wp.array(v[None],dtype=real,device=device),2);search,grid=search_for(g,q,np.ones(2,dtype=precision))
    owner=ResistanceMaterial(g,wp.array(D[None],dtype=real,device=device),wp.array(c[None],dtype=real,device=device),resistance_degree=rd,velocity_degree=p,precompute=precompute).compile(kernel='cubic',precision=precision,device=device,search=search)
    batch=owner.prepare_device(wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device),wp.ones(2,dtype=real,device=device),pair_capacity=3)
    batch.apply_device(wp.array(u,dtype=real,device=device),wp.full(2,.7,dtype=real,device=device));batch.check()
    actual=(batch.force.numpy(),batch.reaction.numpy()[0],batch.power.numpy())
    truth=(np.stack([x[0] for x in expected]),sum(x[2] for x in expected),np.array([x[3] for x in expected]))
    for x,y in zip(actual,truth):assert np.max(abs(x-y)/(1+abs(y)))<=budget


@lru_cache(None)
def physical_reference(precision,affine,order,case,kernel):
    from test_triangle_primals import material_data
    v=np.array([[0.,0.],[1.,0.],[.2,.03]])
    if 'rotated' in case:v=v@np.array([[.8,-.6],[.6,.8]])
    if case=='clockwise_clipped':v=v[[2,1,0]]
    if case=='regular_exterior':v=np.array([[0.,0.],[2.,0.],[0.,2.]])
    v=v.astype(precision);q=v.mean(0,dtype=np.dtype(precision))
    if case=='thin_exterior':q=q+np.array([0.,.05],dtype=precision)
    if case=='regular_exterior':q=np.array([-.1,.2],dtype=precision)
    h=np.asarray(.25 if 'clipped' in case else 1.,dtype=precision);hf=float(h)
    _,D,c,u,L=material_data(precision,'cpu')
    if not affine:L.fill(0)
    expected=list(material_oracle(v.astype(float)/hf,D[0].astype(float),c[0].astype(float),q.astype(float)/hf,u[0].astype(float),L[0].astype(float)*hf,float(np.asarray(.7,dtype=precision)),kernel,order))
    expected[1]*=hf
    return v,q,D,c,u,L,h,expected


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('affine',[False,True])
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('case',['thin_exterior','thin_clipped','thin_rotated_clipped','clockwise_clipped','regular_exterior'])
@pytest.mark.parametrize('precompute',[False,True],ids=['controls','expanded'])
def test_clipped_exterior_physical_regression(device,precision,budget,affine,case,kernel,precompute):
    low,high=(720,1024) if kernel=='cubic' else (360,512)
    v,q,D,c,u,L,h,truth=physical_reference(precision,affine,high,case,kernel)
    coarse=physical_reference(precision,affine,low,case,kernel)[-1]
    for a,z in zip(coarse,truth):assert np.max(abs(a-z)/(1+abs(z)))<1e-11
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    g=Geometry(wp.array(v[None],dtype=real,device=device),2);search,grid=search_for(g,[q],[h])
    cls=AffineResistanceMaterial if affine else ResistanceMaterial
    owner=cls(g,wp.array(D,dtype=real,device=device),wp.array(c,dtype=real,device=device),resistance_degree=3,velocity_degree=3,precompute=precompute).compile(kernel=kernel,precision=precision,device=device,search=search)
    b=owner.prepare_device(wp.array([[*q,0]],dtype=vec,device=device),wp.full(1,float(h),dtype=real,device=device),pair_capacity=3)
    args=(wp.array(u,dtype=real,device=device),wp.full(1,.7,dtype=real,device=device))
    b.apply_device(*args,wp.array(L,dtype=real,device=device)) if affine else b.apply_device(*args)
    b.check()
    actual=(b.force.numpy()[0],b.gradient_load.numpy()[0] if affine else truth[1],b.reaction.numpy()[0],b.power.numpy()[0])
    for a,z in zip(actual,truth):assert np.max(abs(a-z)/(1+abs(z)))<=budget
    assert actual[-1]>=0
    work=np.sum(actual[0]*u[0])+np.sum(actual[2]*c[0])+(np.sum(actual[1]*L[0]) if affine else 0)
    assert abs(work+actual[-1])/(1+abs(actual[-1]))<=budget


@pytest.mark.parametrize('device',DEVICES)
def test_clipped_material_recomputes_poisoned_tile(device,monkeypatch):
    """Warmed clipped W6 consumes current controls and overwrites its tile."""
    v,q,D,c,u,L,h,truth=physical_reference('float32',True,512,'thin_clipped','w6')
    g=Geometry(wp.array(v[None],dtype=wp.float32,device=device),2)
    search,grid=search_for(g,[q],[h])
    dw=wp.array(D,dtype=wp.float32,device=device);cw=wp.array(c,dtype=wp.float32,device=device)
    owner=AffineResistanceMaterial(g,dw,cw,resistance_degree=3,velocity_degree=3).compile(kernel='w6',precision='float32',device=device,search=search)
    b=owner.prepare_device(wp.array([[*q,0]],dtype=wp.vec3,device=device),wp.full(1,float(h),device=device),pair_capacity=3)
    args=(wp.array(u,dtype=wp.float32,device=device),wp.full(1,.7,device=device),wp.array(L,dtype=wp.float32,device=device))
    apply=lambda:b.apply_device(*args)
    apply();b.check()
    outputs=(b.force,b.gradient_load,b.reaction,b.power,b.rhs)
    expected=[a.numpy().copy() for a in outputs]
    for a,z in zip(expected[:4],truth):assert np.max(abs(a[0]-z)/(1+abs(z)))<=1e-5
    pointers=[a.ptr for a in (*outputs,b.batch.work,b.batch.moments)]
    zeros=wp.zeros_like(dw)
    for controls in (zeros,dw):
        owner.update_device(controls,cw)
        b.batch.work.fill_(wp.nan);b.batch.moments.fill_(wp.nan)
        if wp.get_device(device).is_cuda:
            with wp.ScopedCapture(device=device) as capture:apply()
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True);wp.capture_launch(capture.graph)
        else:
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True);apply()
        b.check()
        for actual,initial in zip(outputs,expected):
            target=initial if controls is dw else np.zeros_like(initial)
            assert np.max(abs(actual.numpy()-target)/(1+abs(target)))<=1e-5
        assert pointers==[a.ptr for a in (*outputs,b.batch.work,b.batch.moments)]


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_w6_mixed_charts_reused_partial_tiles(device,precision,budget,monkeypatch):
    """Query and exterior charts must overwrite the same tile on every replay."""
    from warpSPHBoundaries.fluxbridge import _device_material_direct as direct
    data=[physical_reference(precision,True,512,case,'w6')
          for case in ('thin_clipped','thin_exterior')]
    v,_,D,c,u,L,_,_=data[0]
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    # One copy of each original conditioning interaction is sufficient to
    # check the handoff. Repeating a thin diagnostic to manufacture a large
    # cancelling aggregate would introduce a different numerical requirement.
    selection=np.arange(2)
    q=np.array([data[k][1] for k in selection],dtype=precision)
    h=np.array([data[k][6] for k in selection],dtype=precision)
    geometry=Geometry(wp.array(v[None],dtype=real,device=device),2)
    search,_=search_for(geometry,q,h)
    dw=wp.array(D,dtype=real,device=device);cw=wp.array(c,dtype=real,device=device)
    owner=AffineResistanceMaterial(geometry,dw,cw,resistance_degree=3,velocity_degree=3).compile(
        kernel='w6',precision=precision,device=device,search=search)
    with monkeypatch.context() as patch:
        columns=owner.evaluator.api.workspace_columns+len(owner.evaluator.alphas)+1
        patch.setattr(direct,'WORKSPACE_BYTES',columns*wp.types.type_size_in_bytes(real))
        b=owner.prepare_device(wp.array(np.pad(q,((0,0),(0,1))),dtype=vec,device=device),
                               wp.array(h,dtype=real,device=device),pair_capacity=3)
    assert b.batch.work.shape[0]==1
    args=(wp.array(np.repeat(u,len(q),axis=0),dtype=real,device=device),
          wp.full(len(q),.7,dtype=real,device=device),
          wp.array(np.repeat(L,len(q),axis=0),dtype=real,device=device))
    apply=lambda:b.apply_device(*args)
    apply();b.check()
    arrays=(b.force,b.gradient_load,b.reaction,b.power,b.rhs)
    truth=(np.array([data[k][-1][0] for k in selection]),
           np.array([data[k][-1][1] for k in selection]),
           sum(data[k][-1][2] for k in selection)[None],
           np.array([data[k][-1][3] for k in selection]))
    for actual,expected in zip(arrays,truth):
        assert np.max(abs(actual.numpy()-expected)/(1+abs(expected)))<=budget
    initial=[a.numpy().copy() for a in arrays]
    pointers=[a.ptr for a in (*arrays,b.batch.work,b.batch.moments)]
    zeros=wp.zeros_like(dw)
    for controls in (zeros,dw):
        owner.update_device(controls,cw)
        b.batch.work.fill_(wp.nan);b.batch.moments.fill_(wp.nan)
        if wp.get_device(device).is_cuda:
            with wp.ScopedCapture(device=device) as capture:apply()
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True);wp.capture_launch(capture.graph)
        else:
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True);apply()
        b.check()
        for actual,expected in zip(arrays,initial):
            target=expected if controls is dw else np.zeros_like(expected)
            assert np.max(abs(actual.numpy()-target)/(1+abs(target)))<=budget
        assert pointers==[a.ptr for a in (*arrays,b.batch.work,b.batch.moments)]
