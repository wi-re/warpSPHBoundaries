"""Independent local algebra, device guards and complete material chaining."""
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import local_response
from test_resident_search import DEVICES,TYPES,block
from test_device_consumers import material_batch,apply


def reference(D,u,b,dt):
    # Independent decimal inverse avoids a double-precision oracle losing the
    # identity in extremely stiff rank-one matrices.
    from decimal import Decimal,localcontext
    ys=[];Bs=[]
    with localcontext() as context:
        context.prec=160
        q=lambda x:Decimal(float(x))
        for A,v,f in zip(D,u,b):
            a=1+q(dt)*q(A[0,0]);c=q(dt)*q(A[1,0]);d=1+q(dt)*q(A[1,1]);det=a*d-c*c
            B=[[d/det,-c/det],[-c/det,a/det]]
            rhs=[q(v[j])+q(dt)*q(f[j]) for j in range(2)]
            ys.append([float(sum(B[j][k]*rhs[k] for k in range(2))) for j in range(2)])
            Bs.append([[float(x) for x in row] for row in B])
    return np.array(ys).reshape(-1,2),np.array(Bs).reshape(-1,2,2)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_device_response_accuracy_guards_recovery_and_graph(device,precision,budget,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision)
    D=np.array([[[0.,0.],[0.,0.]],[[1.,1.],[1.,1.]],[[2.,.3],[.3,7.]],[[1.e-30,0.],[0.,1.e30]]],dtype=precision)
    u=np.array([[.2,-.3],[.4,-.2],[.3,.1],[.3,-.1]],dtype=precision)
    b=np.array([[.1,.2],[0.,0.],[.2,-.1],[.2,.3]],dtype=precision)
    Dw=wp.array(D,dtype=real,device=device);uw=wp.array(u,dtype=real,device=device);bw=wp.array(b,dtype=real,device=device)
    dt=wp.ones(1,dtype=real,device=device);y=wp.empty_like(uw);B=wp.empty_like(Dw);status=wp.zeros(1,dtype=int,device=device)
    def run():return local_response(Dw,uw,bw,dt,out=(y,B),status=status,precision=precision,device=device)
    run();pointers=[x.ptr for x in (Dw,uw,bw,dt,y,B,status)]
    for step in (0.,1.e-20,.1,1.e8,1.e30):
        dt.fill_(step)
        with monkeypatch.context() as patch:block(patch,device,True);run()
        assert status.numpy()[0]==0
        expected=reference(D,u,b,float(np.array(step,dtype=precision)))
        for actual,target in zip((y.numpy(),B.numpy()),expected):
            assert np.max(abs(actual-target)/(1+abs(target)))<=budget
    for target,values in ((Dw,np.array([[[-1.,0.],[0.,1.]]]*4,dtype=precision)),
                          (Dw,np.array([[[1.,.2],[0.,1.]]]*4,dtype=precision)),
                          (uw,np.full_like(u,np.nan)),(bw,np.full_like(b,np.inf))):
        original=target.numpy().copy();target.assign(values)
        with monkeypatch.context() as patch:block(patch,device,True);run()
        assert status.numpy()[0]!=0;assert np.isnan(y.numpy()).all() and np.isnan(B.numpy()).all()
        target.assign(original);run();assert status.numpy()[0]==0
    for step in (-1.,np.nan,np.inf):
        dt.fill_(step);run();assert status.numpy()[0]!=0;assert np.isnan(y.numpy()).all()
    dt.fill_(.1);run();expected=y.numpy().copy()
    wrong=wp.ones(1,dtype=wp.float64 if precision=='float32' else wp.float32,device=device)
    with monkeypatch.context() as patch:
        block(patch,device,True)
        with pytest.raises(ValueError,match='dt'):local_response(Dw,uw,bw,wrong,out=(y,B),status=status,precision=precision,device=device)
    np.testing.assert_array_equal(y.numpy(),expected)
    with pytest.raises(ValueError,match='overlap'):local_response(Dw,uw,bw,dt,out=(uw,B),status=status,precision=precision,device=device)
    assert pointers==[x.ptr for x in (Dw,uw,bw,dt,y,B,status)]
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:run()
        dt.fill_(-1.);wp.capture_launch(capture.graph);assert status.numpy()[0]!=0;assert np.isnan(y.numpy()).all()
        dt.fill_(.1);wp.capture_launch(capture.graph);assert status.numpy()[0]==0;np.testing.assert_array_equal(y.numpy(),expected)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_material_integral_view_to_local_response(device,precision,budget,monkeypatch):
    device=wp.get_device(device);real=getattr(wp,precision)
    material,u,mass,L=material_batch(device,precision,False);apply(material,u,mass,L,False)
    values=material.batch.values;n=values.shape[0];item=wp.types.type_size_in_bytes(real)
    # Zero-copy shape/stride metadata over actual packed device material outputs.
    D=wp.array(ptr=values.ptr,shape=(n,2,2),strides=(values.strides[0],2*item,item),dtype=real,device=device)
    b=wp.array(ptr=values.ptr+4*item,shape=(n,2),strides=(values.strides[0],item),dtype=real,device=device)
    forcing=b  # Both packed inputs remain device views; no extraction/copy.
    dt=wp.full(1,.1,dtype=real,device=device);out=wp.empty_like(u);B=wp.empty((n,2,2),dtype=real,device=device);status=wp.zeros(1,dtype=int,device=device)
    expected=reference(D.numpy(),u.numpy(),forcing.numpy(),float(np.array(.1,dtype=precision)))
    with monkeypatch.context() as patch:
        block(patch,device,True)
        local_response(D,u,forcing,dt,out=(out,B),status=status,precision=precision,device=device)
    assert status.numpy()[0]==0
    for a,z in zip((out.numpy(),B.numpy()),expected):assert np.max(abs(a-z)/(1+abs(z)))<=budget


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_response_empty_dt_and_overflow_status(device,precision,budget):
    real=getattr(wp,precision);D=wp.empty((0,2,2),dtype=real,device=device);u=wp.empty((0,2),dtype=real,device=device)
    y=wp.empty_like(u);B=wp.empty_like(D);dt=wp.full(1,-1.,dtype=real,device=device);status=wp.zeros(1,dtype=int,device=device)
    local_response(D,u,u,dt,out=(y,B),status=status,precision=precision,device=device);assert status.numpy()[0]!=0
    dt.zero_();local_response(D,u,u,dt,out=(y,B),status=status,precision=precision,device=device);assert status.numpy()[0]==0


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_nonrepresentable_response_gates_all_rows(device,precision,budget):
    real=getattr(wp,precision);huge=float(np.finfo(precision).max*.75)
    D=wp.zeros((2,2,2),dtype=real,device=device);u=wp.zeros((2,2),dtype=real,device=device);b=wp.full((2,2),huge,dtype=real,device=device)
    y=wp.empty_like(u);B=wp.empty_like(D);dt=wp.full(1,2.,dtype=real,device=device);status=wp.zeros(1,dtype=int,device=device)
    local_response(D,u,b,dt,out=(y,B),status=status,precision=precision,device=device)
    assert status.numpy()[0]==6;assert np.isnan(y.numpy()).all() and np.isnan(B.numpy()).all()
    dt.zero_();local_response(D,u,b,dt,out=(y,B),status=status,precision=precision,device=device)
    assert status.numpy()[0]==0;np.testing.assert_array_equal(y.numpy(),0.)
