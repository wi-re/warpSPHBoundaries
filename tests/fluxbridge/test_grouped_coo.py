"""Polynomial-field grouped COO: mixed elements, padding, reuse and guards."""
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,PolynomialField,FieldEvaluator
from warpSPHBoundaries.fluxbridge._device_triangle_channels import kernels as channel_kernels


from test_resident_search import DEVICES,TYPES,search_for,block
from test_device_differential import reference
from test_differential_transpose import loads_for


def grouped_kernels(precision,components,jets,vector,block=256,degree=0):
    assert (components,jets,vector)==(2,6,True)
    return channel_kernels(precision,degree,block)


@pytest.mark.parametrize('precision,budget',TYPES)
def test_grouped_cpu_rejects_before_work(precision,budget,monkeypatch):
    from test_device_differential import prepare
    _,owner,_,_,q,h,_=prepare('cpu',precision,0,(2,))
    b=owner.prepare_device(q,h,pair_capacity=3,transpose=True)
    b.combined_api=grouped_kernels(precision,2,6,True)
    volumes=wp.ones(2,dtype=getattr(wp,precision),device='cpu');out=wp.empty_like(owner.coefficients)
    with monkeypatch.context() as patch:
        patch.setattr(wp,'launch',lambda *a,**k:pytest.fail('reject before device work'))
        with pytest.raises(NotImplementedError,match='CUDA only'):b.launch(loads={},volumes=volumes,coefficient_loads=out)


@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('degree',[0,3,9])
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
@pytest.mark.parametrize('block_size,count',[(32,3),(128,257),(256,519)])
@pytest.mark.skipif(not wp.is_cuda_available(),reason='grouped COO CUDA trial')
def test_mixed_grouped_action(precision,budget,kernel,degree,block_size,count,monkeypatch):
    device=wp.get_device('cuda:0');real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    vertices=wp.array([[[0.,0.],[2.,0.],[0.,2.]],[[2.,2.],[0.,2.],[2.,0.]]],dtype=real,device=device)
    geo=Geometry(vertices,2)
    positions=np.array([[.2,.2] if i%2==0 else [1.8,1.8] for i in range(count)],dtype=precision)
    search,grid=search_for(geo,positions,np.ones(count,dtype=precision))
    from warpSPHBoundaries.fluxbridge import monomials
    alphas=monomials(2,degree);A=len(alphas)
    coefficients=np.random.default_rng(735).normal(size=(2,A,2)).astype(precision)*.1
    owner=FieldEvaluator(PolynomialField(geo,wp.array(coefficients,dtype=real,device=device),degree=degree),differential=True,hessian=True,kernel=kernel,precision=precision,device=device,search=search)
    q=wp.array(np.pad(positions,((0,0),(0,1))),dtype=vec,device=device);h=wp.ones(count,dtype=real,device=device)
    b=owner.prepare_device(q,h,pair_capacity=2*count+7,transpose=True)
    assert b.combined_api.grouped and b.combined_api.block==(32 if degree==9 else 256)
    assert b.moments.shape[1]==2*A
    assert b.work.shape[1]==owner.evaluator.width
    b.combined_api=grouped_kernels(precision,2,6,True,block_size,degree)
    loads=loads_for(b,precision);volume_data=np.random.default_rng(135).uniform(.2,1.,count).astype(precision)
    volumes=wp.array(volume_data,dtype=real,device=device);out=wp.empty_like(owner.coefficients)
    def action():return b.launch(loads=loads,volumes=volumes,coefficient_loads=out)
    results=action();b.check()
    actual={k:v.numpy() for k,v in results.items()};load_data={k:v.numpy() for k,v in loads.items()}
    expected=np.zeros((2,A,2));origins=owner.origins.numpy()[:,:2]
    for e in range(2):
        mask=np.arange(count)%2==e
        parity=np.array([(-1)**(ax+ay) if e else 1 for ax,ay in alphas])
        origin=2-origins[e] if e else origins[e]
        for key,target in reference(kernel,coefficients[e]*parity[:,None],degree,(2,),origin).items():
            if e==1 and key in ('gradient','divergence','curl'):target=-target
            np.testing.assert_allclose(actual[key][mask],np.broadcast_to(target,actual[key][mask].shape),atol=budget,rtol=budget)
        combined={k:np.sum(v[mask].astype(float)*volume_data[mask].reshape((-1,)+(1,)*(v.ndim-1)),axis=0) for k,v in load_data.items()}
        for a in range(A):
            for c in range(2):
                basis=np.zeros((A,2));basis[a,c]=parity[a]
                ref=reference(kernel,basis,degree,(2,),origin)
                for k,v in ref.items():
                    sign=-1 if e==1 and k in ('gradient','divergence','curl') else 1
                    expected[e,a,c]+=np.sum(combined[k]*v*sign)
    assert np.max(abs(out.numpy()-expected)/(1+abs(expected)))<=budget
    lhs=sum(np.sum(v.astype(float)*load_data[k]*volume_data.reshape((count,)+(1,)*(v.ndim-1))) for k,v in actual.items())
    rhs=np.sum(owner.coefficients.numpy().astype(float)*out.numpy());assert abs(lhs-rhs)/(1+abs(lhs))<=budget
    for value in [out,b.work_storage,b.moments_storage,b.pairs,*results.values()]:value.fill_(wp.nan)
    with monkeypatch.context() as patch:block(patch,device,True);action()
    b.check();assert np.max(abs(out.numpy()-expected)/(1+abs(expected)))<=budget
    # Failure must not skip a collective, hang or expose a partial load.
    volumes.fill_(-1);action()
    with pytest.raises(ValueError):b.check()
    assert np.isnan(out.numpy()).all()
    for v in results.values():assert np.isnan(v.numpy()).all()
    volumes.assign(volume_data);action();b.check()
    if block_size==256 and kernel=='w2':
        changed=wp.full(owner.coefficients.shape,.07,dtype=real,device=device)
        owner.update_coefficients_device(changed);action();b.check()
        with wp.ScopedCapture(device=device) as capture:action()
        with monkeypatch.context() as patch:block(patch,device,True);wp.capture_launch(capture.graph)
        b.check();assert np.max(abs(out.numpy()-expected)/(1+abs(expected)))<=budget

    # Changed inputs rebuild the same adjacency buffers; the zero-live round
    # still executes matching collectives and must clear all requested outputs.
    q.fill_(vec(9,9,0));grid.update([[9.,9.]]*count,[1.]*count);b.update_device(q,h)
    action();b.check();np.testing.assert_array_equal(out.numpy(),0)
    for v in results.values():np.testing.assert_array_equal(v.numpy(),0)


@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('degree',[1,2,4,5,6,7,8])
@pytest.mark.skipif(not wp.is_cuda_available(),reason='grouped COO CUDA execution')
def test_intermediate_degrees(precision,budget,degree,monkeypatch):
    # Every public polynomial degree uses the same finite translation and
    # reduction. Exercise the intervening sizes without a redundant profile sweep.
    test_mixed_grouped_action(precision,budget,'w2',degree,256,263,monkeypatch)
