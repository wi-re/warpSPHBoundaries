"""World force and source-tile torque for moving P0 point materials."""
import numpy as np
import pytest
import warp as wp

from warpSPHBoundaries.fluxbridge import ResistanceMaterial
from warpSPHBoundaries.validation.periodic_channel import channel, strip_oracle
from test_device_frames import setup
from test_point_material_torque import distributed_load
from test_resident_search import DEVICES, TYPES, block


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('kernel', ['cubic','w2','w4','w6'])
@pytest.mark.parametrize('periodic', [False,True])
def test_rotating_p0_body_world_load(device,precision,budget,kernel,periodic,monkeypatch):
    c=setup(device,precision,2,periodic,n=1,e=1)
    c.v[:]=[[[0.,0.],[.36,-.04],[.05,.38]]]
    c.geo.update_device(wp.array(c.v,dtype=c.real,device=device))
    c.search.rebuild_device()
    density=np.array([[1.25,.375],[.375,.75]],dtype=precision)
    wall_velocity=np.array([.15,-.25],dtype=precision)
    D=wp.array(density[None,None],dtype=c.real,device=device)
    us=wp.array(wall_velocity[None,None],dtype=c.real,device=device)
    owner=ResistanceMaterial(c.geo,D,us,resistance_degree=0,velocity_degree=0).compile(
        kernel=kernel,precision=precision,device=device,search=c.search)
    world_velocity=wp.array([[.5,.625]],dtype=c.real,device=device)
    local_velocity=wp.empty_like(world_velocity)
    mass=wp.full(1,1.5,dtype=c.real,device=device)
    centers=wp.empty((1,2),dtype=c.real,device=device)
    ids=wp.zeros(1,dtype=int,device=device)
    for step in range(2):
        if step:
            c.C+=np.array([.125,-.0625],dtype=precision)
            c.R[:]=[[0,-1],[1,0]]
            c.center.assign(c.C)
            c.rotation.assign(c.R)
            c.search.update_frame_device(c.center,c.rotation)
            with pytest.raises(ValueError):
                loads.check()
        q_local=np.array([-.04,.1],dtype=precision)
        image=np.array([8.,-8.] if periodic else [0.,0.],dtype=precision)
        c.world[:]=q_local@c.R.T+c.C+image
        c.x.assign(c.world)
        c.slots.update_device(c.x,c.hw)
        c.search.local_queries_device(c.x,out=c.queries,status=c.status)
        if not step:
            batch=owner.prepare_device(c.queries,c.hw,pair_capacity=1)
            loads=batch.prepare_body_loads(ids,1)
            integrals=batch.prepare_integrals_device()
            stream=owner.prepare_streamed_device(c.queries,c.hw,query_capacity=1,pair_capacity=1)
            stream_loads=stream.prepare_body_loads(ids,1)
        else:
            batch.update_device(c.queries,c.hw)
        assert batch.batch.work.size==batch.batch.pairs.size==batch.batch.moments.size==0
        center=(c.C+np.array([-.32,.12],dtype=precision)@c.R.T).astype(precision)
        centers.assign(center[None])
        c.search.vectors_to_local_device(world_velocity,out=local_velocity,status=c.status)
        def run():
            loads.apply_device(centers,velocity=local_velocity,masses=mass)
            integrals.launch()
            stream_loads.apply_device(centers,velocity=local_velocity,masses=mass)
        run()
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True)
            run()
        loads.check()
        integrals.check()
        stream.check()
        stream_loads.check()
        R=c.R.astype(float)
        solid=(c.v[0].astype(float)@R.T)+c.C.astype(float)
        query=c.world[0].astype(float)-image
        world_D=R@density.astype(float)@R.T
        d=1.5*world_D@(world_velocity.numpy()[0].astype(float)-R@wall_velocity.astype(float))
        args=(solid,query,float(c.h[0]),d,center.astype(float),kernel)
        expected=distributed_load(*args,128)
        np.testing.assert_allclose(distributed_load(*args,96),expected,atol=budget/10,rtol=budget/10)
        np.testing.assert_allclose(np.r_[loads.force.numpy()[0],loads.torque.numpy()[0]],expected,atol=budget,rtol=budget)
        np.testing.assert_allclose(np.r_[stream_loads.force.numpy()[0],stream_loads.torque.numpy()[0]],expected,atol=budget,rtol=budget)
        np.testing.assert_allclose(batch.force.numpy()[0]@R.T,-expected[:2],atol=budget,rtol=budget)
        weight=distributed_load(solid,query,float(c.h[0]),np.array([1.,0.]),center,kernel,128)[0]
        np.testing.assert_allclose(integrals.resistance.numpy()[0],weight*density,atol=budget,rtol=budget)
        np.testing.assert_allclose(integrals.forcing.numpy()[0],weight*(density@wall_velocity),atol=budget,rtol=budget)
        for name in ('force','power','reaction','dissipation'):
            np.testing.assert_allclose(getattr(stream,name).numpy(),getattr(batch,name).numpy(),atol=budget,rtol=budget)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('framed', [False,True])
def test_periodic_p0_source_tile_torque(device,precision,budget,framed):
    c=channel(device,precision,framed=framed)
    V=np.asarray([.25,.375],dtype=precision)
    us=np.asarray([[.1,-.05],[-.07,.04]],dtype=precision)
    tensor=np.asarray([[2.,.25],[.25,3.]],dtype=precision)
    Dw=wp.array(np.tile(tensor,(len(c.v),1,1,1)),dtype=c.real,device=device)
    sw=wp.array(us[c.ids,None],dtype=c.real,device=device)
    owner=ResistanceMaterial(c.geo,Dw,sw,resistance_degree=0,velocity_degree=0).compile(
        kernel='w2',precision=precision,device=device,search=c.search)
    batch=owner.prepare_device(c.queries,c.hw,pair_capacity=len(c.q)*len(c.v))
    ids=wp.array(c.ids,dtype=int,device=device)
    loads=batch.prepare_body_loads(ids,2)
    stream=owner.prepare_streamed_device(c.queries,c.hw,query_capacity=3,pair_capacity=3*len(c.v))
    stream_loads=stream.prepare_body_loads(ids,2)
    centers=np.array([[.375,-.25],[3.375,2.25]],dtype=precision)
    cw=wp.array(centers,dtype=c.real,device=device)
    velocity=wp.array(np.tile(V,(len(c.q),1)),dtype=c.real,device=device)
    mass=wp.full(len(c.q),.75,dtype=c.real,device=device)
    for step in range(2):
        if step:
            c.q[:,0]+=4
            c.x.assign(c.q)
            c.slots.update_device(c.x,c.hw)
            if framed:
                c.C[0]+=.125
                c.center.assign(c.C)
                c.search.update_frame_device(c.center,c.rotation)
                c.search.local_queries_device(c.x,out=c.queries,status=c.status)
            else:
                c.queries.assign(np.pad(c.q,((0,0),(0,1))))
            batch.update_device(c.queries,c.hw)
        loads.apply_device(cw,velocity=velocity,masses=mass)
        loads.check()
        stream_loads.apply_device(cw,velocity=velocity,masses=mass)
        stream_loads.check()
        assert np.any(batch.batch.shifts.numpy()[:batch.batch.neighbors.check(),0]!=0)
        expected=np.zeros((2,3))
        for pos,radius in zip(c.q,c.h):
            query=(float(pos[0])%4,float(pos[1]))
            for body,(lo,hi) in enumerate(c.strips):
                args=(query,float(radius),tuple(V.astype(float)),(0.,)*4,.75,tuple(tensor.astype(float).ravel()),
                      tuple(us[body].astype(float)),(0.,0.),lo,hi,float(c.C[0]-2) if framed else 0.,tuple(centers[body]))
                ref=strip_oracle(*args,72)[2]
                np.testing.assert_allclose(strip_oracle(*args,48)[2],ref,atol=1e-12,rtol=1e-12)
                expected[body]+=ref
        np.testing.assert_allclose(np.column_stack((loads.force.numpy(),loads.torque.numpy())),expected,atol=budget,rtol=budget)
        np.testing.assert_allclose(np.column_stack((stream_loads.force.numpy(),stream_loads.torque.numpy())),expected,atol=budget,rtol=budget)


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('kernel',['cubic','w4','w6'])
def test_spanning_kernel_seam_against_physical_area(device,precision,budget,kernel):
    # A query just outside the canonical tile samples both source endpoints.
    c=channel(device,precision,queries=[[4.04,.13]])
    D=np.array([[1.,.25],[.25,1.5]],dtype=precision)
    u=np.array([.25,.75],dtype=precision)
    tensor=wp.array(np.tile(D,(len(c.v),1,1,1)),dtype=c.real,device=device)
    wall=wp.zeros((len(c.v),1,2),dtype=c.real,device=device)
    owner=ResistanceMaterial(c.geo,tensor,wall,resistance_degree=0,velocity_degree=0).compile(
        kernel=kernel,precision=precision,device=device,search=c.search)
    batch=owner.prepare_device(c.queries,c.hw,pair_capacity=len(c.v))
    loads=batch.prepare_body_loads(wp.array(c.ids,dtype=int,device=device),2)
    center=np.array([[2.75,-.125],[1.,2.125]],dtype=precision)
    loads.apply_device(wp.array(center,dtype=c.real,device=device),
                       velocity=wp.array(u[None],dtype=c.real,device=device),
                       masses=wp.ones(1,dtype=c.real,device=device))
    loads.check()
    moments=[]
    for order in (48,72):
        expected=np.zeros(3)
        for image in (0.,4.):
            query=c.q[0].astype(float)-[image,0.]
            for verts in c.vertices[c.ids==0]:
                distance=np.maximum(0,np.maximum(verts.min(axis=0)-query,query-verts.max(axis=0)))
                if np.linalg.norm(distance)>c.h[0]:continue
                expected+=distributed_load(verts,query,float(c.h[0]),D.astype(float)@u,center[0],kernel,order)
        moments.append(expected)
    np.testing.assert_allclose(moments[0],moments[1],atol=budget/10,rtol=budget/10)
    np.testing.assert_allclose(np.r_[loads.force.numpy()[0],loads.torque.numpy()[0]],moments[1],atol=budget,rtol=budget)
    np.testing.assert_array_equal(loads.force.numpy()[1],0.)
    np.testing.assert_array_equal(loads.torque.numpy()[1],0.)
