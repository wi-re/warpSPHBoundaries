"""Independent frozen-integral physical transpose and work checks."""
from math import prod
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import FieldEvaluator
from test_resident_search import DEVICES,TYPES,block
from test_device_differential import prepare,reference


def retained_layout(batch):
    """Explicit original full-moment layout for rejected/control kernels only."""
    from warpSPHBoundaries.fluxbridge import _device_differential as original
    o=batch.owner;ev=batch.evaluator
    vector=o.field.shape==(2,)
    batch.jet_api=original.kernels(ev.precision,o.components,len(o.derivatives),vector)
    batch.transpose_api=original.transpose_kernels(ev.precision,o.components,len(o.derivatives),vector,o.field.degree)
    count=len(batch.owner.alphas)*len(batch.owner.derivatives)
    if batch.moments.shape[1]!=count:
        batch.moments_storage=wp.empty((count,batch.work.shape[0]),dtype=batch.evaluator.api.real,device=batch.evaluator.device)
        batch.moments=batch.moments_storage.transpose()


def loads_for(b,precision,seed=997):
    rng=np.random.default_rng(seed)
    return {k:wp.array(rng.normal(size=v.numpy().shape).astype(precision),dtype=v.dtype,device=v.device) for k,v in b.results.items()}


def expected_loads(owner,b,loads,volumes,kernel,degree,shape,origin):
    # Frozen independent integrals, evaluated on unit physical basis fields.
    n=owner.coefficients.shape[1];c=prod(shape);out=np.zeros((1,n,c))
    for a in range(n):
        for col in range(c):
            unit=np.zeros((n,c));unit[a,col]=1
            result=reference(kernel,unit,degree,shape,origin)
            out[0,a,col]=volumes[0]*sum(float(np.sum(loads[k].numpy()[0]*v)) for k,v in result.items() if k in loads)
    return out


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('degree',[0,3,9])
@pytest.mark.parametrize('assembly',['direct','grouped','grouped32'])
def test_coo_many_entries_against_frozen_integrals(device,precision,budget,degree,assembly,record_property):
    from warpSPHBoundaries.fluxbridge import Geometry,PolynomialField,monomials
    from warpSPHBoundaries.fluxbridge._device_differential import combined_kernels
    from test_resident_search import search_for
    device=wp.get_device(device);real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    if assembly.startswith('grouped') and not device.is_cuda:pytest.skip('grouped execution is CUDA only')
    n=1024
    geo=Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device=device),2)
    points=np.tile([.2,.2],(n,1)).astype(precision)
    search,grid=search_for(geo,points,np.ones(n,dtype=precision))
    rng=np.random.default_rng(145)
    coefficients=rng.normal(size=(1,len(monomials(2,degree)),2)).astype(precision)*.1
    field=PolynomialField(geo,wp.array(coefficients,dtype=real,device=device),degree=degree)
    owner=FieldEvaluator(field,differential=True,hessian=True,precision=precision,device=device,search=search)
    q=wp.array(np.pad(points,((0,0),(0,1))),dtype=vec,device=device);h=wp.ones(n,dtype=real,device=device)
    b=owner.prepare_device(q,h,pair_capacity=n+7,transpose=True)
    if assembly.startswith('grouped'):
        from warpSPHBoundaries.fluxbridge._device_triangle_channels import kernels
        b.combined_api=kernels(precision,degree,block=32 if assembly=='grouped32' else 256)
    else:
        retained_layout(b)
        b.combined_api=combined_kernels(precision,2,6,True,degree,True,atomic=True)
    loads=loads_for(b,precision);volume_data=rng.uniform(.1,1,n).astype(precision)
    volumes=wp.array(volume_data,dtype=real,device=device);out=wp.empty_like(owner.coefficients)
    result=b.launch(loads=loads,volumes=volumes,coefficient_loads=out);b.check()
    expected=np.zeros_like(coefficients,dtype=float);origin=field.origins.numpy()[0,:2]
    # Each adjacency has the same independently frozen integral, while its
    # supplied load and volume differ. Only the validation oracle reduces on CPU.
    combined_loads={k:np.sum(v.numpy().astype(float)*volume_data.reshape((n,)+(1,)*(v.numpy().ndim-1)),axis=0) for k,v in loads.items()}
    for a in range(len(owner.alphas)):
        for c in range(2):
            unit=np.zeros((len(owner.alphas),2));unit[a,c]=1
            refs=reference('w2',unit,degree,(2,),origin)
            expected[0,a,c]=sum(float(np.sum(combined_loads[k]*refs[k])) for k in refs)
    coefficient_error=float(np.max(abs(out.numpy()-expected)/(1+abs(expected))))
    record_property('coefficient_error',coefficient_error)
    if assembly.startswith('grouped'):
        # Atomic order is not deterministic. Keep the original budget across
        # ten actual actions rather than accepting a favorable single sum.
        for _ in range(9):
            b.launch(loads=loads,volumes=volumes,coefficient_loads=out);b.check()
            coefficient_error=max(coefficient_error,float(np.max(abs(out.numpy()-expected)/(1+abs(expected)))))
    record_property('repeat_max_coefficient_error',coefficient_error)
    assert coefficient_error<=budget
    lhs=sum(np.sum(v.numpy().astype(float)*loads[k].numpy()*volume_data.reshape((n,)+(1,)*(v.numpy().ndim-1))) for k,v in result.items())
    rhs=np.sum(owner.coefficients.numpy().astype(float)*out.numpy())
    work_error=float(abs(lhs-rhs)/(1+abs(lhs)))
    record_property('work_error',work_error)
    assert work_error<=budget



@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('degree,shape',[(0,()),(1,(2,)),(3,(2,2)),(9,(2,))])
@pytest.mark.parametrize('joint',[False,True,'atomic'])
def test_bundle_transpose_against_frozen_integrals(device,precision,budget,kernel,degree,shape,joint,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision)
    field,owner,old,coeff,q,h,grid=prepare(device,precision,degree,shape,kernel)
    b=owner.prepare_device(q,h,pair_capacity=3,transpose=True)
    if joint=='atomic':
        from warpSPHBoundaries.fluxbridge._device_differential import combined_kernels
        retained_layout(b)
        b.combined_api=combined_kernels(precision,owner.components,len(owner.derivatives),owner.field.shape==(2,),degree,owner.evaluator.width>=owner.components*len(owner.alphas) and owner.components<=len(owner.derivatives),atomic=True)
    loads=loads_for(b,precision);vol=np.array([.7,.4],dtype=precision);volumes=wp.array(vol,dtype=real,device=device)
    out=wp.empty(owner.coefficients.shape,dtype=real,device=device)
    origin=field.origins.numpy()[0,:2]
    expected=expected_loads(owner,b,loads,vol,kernel,degree,shape,origin)
    def action():
        if joint:return b.launch(loads=loads,volumes=volumes,coefficient_loads=out)
        result=b.launch();b.transpose_device(loads,volumes,out);return result
    result=action();b.check()
    forward=reference(kernel,coeff,degree,shape,origin)
    for k,value in result.items():
        assert np.max(abs(value.numpy()[0]-forward[k])/(1+abs(forward[k])))<=budget
        np.testing.assert_array_equal(value.numpy()[1],0)
    assert np.max(abs(out.numpy()-expected)/(1+abs(expected)))<=budget
    lhs=sum(np.sum(v.numpy().astype(float)*loads[k].numpy()*vol.reshape((2,)+(1,)*(v.numpy().ndim-1))) for k,v in result.items())
    rhs=np.sum(owner.coefficients.numpy().astype(float)*out.numpy())
    assert abs(lhs-rhs)/(1+abs(lhs))<=budget
    pointers=(out.ptr,b.work.ptr,b.moments.ptr,b.transpose_residual.ptr)
    with monkeypatch.context() as patch:block(patch,device,True);action()
    np.testing.assert_allclose(out.numpy(),expected,atol=budget,rtol=budget)
    assert pointers==(out.ptr,b.work.ptr,b.moments.ptr,b.transpose_residual.ptr)
    assert b.transpose_residual.size==0


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('degree',[1,9])
def test_subsets_guards_updates_aliases_and_graphs(device,precision,budget,degree,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision)
    field,owner,old,coeff,q,h,grid=prepare(device,precision,degree,(2,),hessian=True)
    with pytest.raises(ValueError,match='transpose=True'):old.transpose_device({},None,None)
    b=owner.prepare_device(q,h,pair_capacity=4,transpose=True);b.launch();b.check()
    loads=loads_for(b,precision);vol=wp.full(2,.7,dtype=real,device=device);out=wp.empty_like(owner.coefficients)
    for name in loads:
        one={name:loads[name]};b.transpose_device(one,vol,out);b.check()
        ref=expected_loads(owner,b,one,[.7,.7],'w2',degree,(2,),field.origins.numpy()[0,:2])
        assert np.max(abs(out.numpy()-ref)/(1+abs(ref)))<=budget
    b.transpose_device({},vol,out);b.check();np.testing.assert_array_equal(out.numpy(),0)
    with pytest.raises(ValueError,match='overlap'):b.transpose_device(loads,vol,owner.coefficients)
    with pytest.raises(ValueError):b.transpose_device({'bad':vol},vol,out)
    bad=wp.full(2,-1,dtype=real,device=device);b.transpose_device(loads,bad,out)
    with pytest.raises(ValueError):b.check()
    assert np.isnan(out.numpy()).all()
    b.transpose_device(loads,vol,out);b.check();before=out.numpy().copy()
    q.fill_(owner.evaluator.api.vec(9,9,0));grid.update([[9.,9.],[9.,9.]],[1.,1.]);b.update_device(q,h)
    with pytest.raises(RuntimeError,match='launch'):b.transpose_device(loads,vol,out)
    b.launch();b.transpose_device(loads,vol,out);b.check();np.testing.assert_array_equal(out.numpy(),0)
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:b.update_device(q,h);b.launch();b.transpose_device(loads,vol,out)
        with monkeypatch.context() as patch:block(patch,device,True);wp.capture_launch(capture.graph)
        b.check();np.testing.assert_array_equal(out.numpy(),0)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('degree,shape,hessian,scale',[(9,(2,),True,.5),(3,(2,2),False,1.75)])
@pytest.mark.parametrize('joint',[False,True,'atomic'])
def test_translation_preserves_physical_support_units(device,precision,budget,kernel,degree,shape,hessian,scale,joint):
    from warpSPHBoundaries.fluxbridge import Geometry,PolynomialField,monomials
    from test_resident_search import search_for
    device=wp.get_device(device);real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    vertices=np.array([[[0.,0.],[2.,0.],[0.,2.]]])*scale
    geo=Geometry(wp.array(vertices.astype(precision),dtype=real,device=device),2)
    search,grid=search_for(geo,[[.2*scale,.2*scale]],[scale])
    alphas=monomials(2,degree);components=prod(shape)
    coeff=np.random.default_rng(559).normal(size=(1,len(alphas),components)).astype(precision)*.1
    field=PolynomialField(geo,wp.array(coeff.reshape((1,len(alphas))+shape),dtype=real,device=device),degree=degree)
    owner=FieldEvaluator(field,differential=True,hessian=hessian,kernel=kernel,precision=precision,device=device,search=search)
    q=wp.array([[.2*scale,.2*scale,0.]],dtype=vec,device=device);h=wp.full(1,scale,dtype=real,device=device)
    b=owner.prepare_device(q,h,pair_capacity=1,transpose=True)
    if joint=='atomic':
        from warpSPHBoundaries.fluxbridge._device_differential import combined_kernels
        retained_layout(b)
        b.combined_api=combined_kernels(precision,owner.components,len(owner.derivatives),owner.field.shape==(2,),degree,owner.evaluator.width>=owner.components*len(owner.alphas) and owner.components<=len(owner.derivatives),atomic=True)
    loads=loads_for(b,precision);vol=wp.full(1,.7,dtype=real,device=device);out=wp.empty_like(owner.coefficients)
    if joint:result=b.launch(loads=loads,volumes=vol,coefficient_loads=out)
    else:
        result=b.launch();b.transpose_device(loads,vol,out)
    b.check()
    expected=np.zeros_like(coeff,dtype=float);origin=field.origins.numpy()[0,:2].astype(float)/scale
    orders=dict(interpolation=0,gradient=1,divergence=1,curl=1,hessian=2,laplacian=2)
    for a,alpha in enumerate(alphas):
        for c in range(components):
            unit=np.zeros((len(alphas),components));unit[a,c]=scale**sum(alpha)
            values=reference(kernel,unit,degree,shape,origin)
            expected[0,a,c]=float(vol.numpy()[0])*sum(float(np.sum(loads[k].numpy()[0]*values[k]))/scale**orders[k] for k in loads)
    assert np.max(abs(out.numpy()-expected)/(1+abs(expected)))<=budget
    lhs=float(vol.numpy()[0])*sum(float(np.sum(v.numpy().astype(float)*loads[k].numpy())) for k,v in result.items())
    rhs=float(np.sum(coeff.astype(float)*out.numpy()))
    assert abs(lhs-rhs)/(1+abs(lhs))<=budget


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('atomic',[False,True])
def test_joint_action_lifetime_guards_and_graphs(device,precision,budget,atomic,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision)
    field,owner,old,coeff,q,h,grid=prepare(device,precision,9,(2,),hessian=True)
    b=owner.prepare_device(q,h,pair_capacity=4,transpose=True)
    if atomic:
        from warpSPHBoundaries.fluxbridge._device_differential import combined_kernels
        retained_layout(b)
        b.combined_api=combined_kernels(precision,2,6,True,9,True,atomic=True)
    loads=loads_for(b,precision);vol=wp.full(2,.7,dtype=real,device=device);out=wp.empty_like(owner.coefficients)
    def action():return b.launch(loads=loads,volumes=vol,coefficient_loads=out)
    with pytest.raises(ValueError,match='transpose=True'):old.launch(loads=loads,volumes=vol,coefficient_loads=out)
    with pytest.raises(ValueError,match='requires'):b.launch(loads=loads)
    with monkeypatch.context() as patch:
        patch.setattr(wp,'launch',lambda *a,**k:pytest.fail('alias must reject before launch'))
        with pytest.raises(ValueError,match='overlap'):b.launch(loads=loads,volumes=vol,coefficient_loads=owner.coefficients)
        with pytest.raises(ValueError,match='overlap'):b.launch(loads={'interpolation':b.results['interpolation']},volumes=vol,coefficient_loads=out)
    # No preliminary forward launch, and both output families are current.
    result=action();b.check();expected=out.numpy().copy();forward={k:v.numpy().copy() for k,v in result.items()}
    b.transpose_device(loads,vol,out);b.check();np.testing.assert_array_equal(out.numpy(),expected)
    pointers=(out.ptr,b.work.ptr,b.moments.ptr,b.pairs.ptr)
    with monkeypatch.context() as patch:block(patch,device,True);action()
    np.testing.assert_array_equal(out.numpy(),expected)
    assert pointers==(out.ptr,b.work.ptr,b.moments.ptr,b.pairs.ptr)
    # A bad load on a disjoint query must still reject all requested outputs.
    load_data=loads['interpolation'].numpy();load_data[-1,0]=np.nan;loads['interpolation'].assign(load_data);action()
    with pytest.raises(ValueError):b.check()
    assert np.isnan(out.numpy()).all()
    for value in b.results.values():assert np.isnan(value.numpy()).all()
    load_data[-1,0]=.1;loads['interpolation'].assign(load_data);action();b.check()
    vol.fill_(-1);action()
    with pytest.raises(ValueError):b.check()
    assert np.isnan(out.numpy()).all()
    for value in b.results.values():assert np.isnan(value.numpy()).all()
    vol.fill_(.7);action();b.check()
    # Coefficient changes invalidate retained forward outputs; the joint action
    # refreshes generations and results without retaining weights or moments.
    changed=wp.full(owner.coefficients.shape,.03,dtype=real,device=device)
    owner.update_coefficients_device(changed)
    with pytest.raises(ValueError,match='stale'):b.check()
    action();b.check();np.testing.assert_allclose(out.numpy(),expected,atol=budget,rtol=budget)
    q.fill_(owner.evaluator.api.vec(9,9,0));grid.update([[9.,9.],[9.,9.]],[1.,1.]);b.update_device(q,h)
    action();b.check();np.testing.assert_array_equal(out.numpy(),0)
    for value in b.results.values():np.testing.assert_array_equal(value.numpy(),0)
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:b.update_device(q,h);action()
        with monkeypatch.context() as patch:block(patch,device,True);wp.capture_launch(capture.graph)
        b.check();np.testing.assert_array_equal(out.numpy(),0)
