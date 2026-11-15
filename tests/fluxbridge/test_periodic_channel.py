"""A practical channel: x periodic; only top/bottom are walls.

The runtime input is one triangulated period of each strip. Independent strip
area quadrature below never calls runtime integration or triangle primitives.
"""
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import (
    Geometry,DeviceSearch,DeviceAdjacency,Evaluator,Request,PolynomialField,
    FieldEvaluator,ResistanceMaterial,AffineResistanceMaterial,
)
from test_resident_search import DEVICES,TYPES,block
from warpSPHBoundaries.validation.periodic_channel import channel,strip_oracle




def candidate_reference(c):
    q=c.q.astype(float).copy();q[:,0]%=4
    v=c.v.astype(float)+c.C.astype(float);lo=v.min(1);hi=v.max(1)
    delta=q-c.C.astype(float);folded=delta.copy();folded[:,0]=(delta[:,0]+2)%4-2
    shifts=delta-folded;result=[]
    for qi in range(len(q)):
        for e in range(len(v)):
            for image in [-4.,0.,4.]:
                d=np.maximum(0,np.maximum(lo[e]+[image,0]-q[qi],q[qi]-hi[e]-[image,0]))/c.h[qi]
                if d@d<=1+64*np.finfo(c.precision).eps:
                    result.append((qi,e,image-shifts[qi,0],0.,0.))
    return np.asarray(result).reshape(-1,5)




@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('solid_box',[False,True])
@pytest.mark.parametrize('precompute',[True,False])
def test_semi_periodic_channel_fields_materials_and_world_loads(device,precision,budget,solid_box,precompute,monkeypatch):
    c=channel(device,precision);n=len(c.q);e=len(c.v)
    if solid_box:
        # The .5-thick exterior bands exceed support .4. For all fluid queries
        # in 0<y<2 they are exactly the solid lower/upper half-spaces, without
        # introducing an implicit-geometry runtime or duplicating periodic tiles.
        c.vertices[c.ids==0,:,1]*=2
        c.vertices[c.ids==1,:,1]=2+(c.vertices[c.ids==1,:,1]-2)*2
        c.v=(c.vertices-c.C).astype(precision);c.strips=[(-.5,0.),(2.,2.5)]
        c.geo.update_device(wp.array(c.v,dtype=c.real,device=device));c.search.rebuild_device()
        c.q[-2:,1]=[-1.15,3.15];c.x.assign(c.q);c.slots.update_device(c.x,c.hw)
        c.search.local_queries_device(c.x,out=c.queries,status=c.status)
    options=dict(precision=precision,device=device,search=c.search)
    base=np.asarray([[.1,-.05],[-.07,.04]],dtype=precision);slope=np.asarray([[.2,.1],[-.15,.05]],dtype=precision)
    mid=np.asarray([(lo+hi)/2 for lo,hi in c.strips],dtype=precision)
    controls=(base[c.ids,None]+slope[c.ids,None]*(c.vertices[:,:,1]-mid[c.ids,None])[...,None]).astype(precision)
    D=np.asarray([[2.,.25],[.25,3.]],dtype=precision)
    Dw=wp.array(np.broadcast_to(D,(e,1,2,2)).copy(),dtype=c.real,device=device);us=wp.array(controls,dtype=c.real,device=device)
    velocity=np.asarray([.3,-.2],dtype=precision);L=np.asarray([[.1,.2],[-.05,.07]],dtype=precision)
    uw=wp.array(np.tile(velocity,(n,1)),dtype=c.real,device=device);mw=wp.full(n,.7,dtype=c.real,device=device)
    Lw=wp.array(np.tile(L,(n,1,1)),dtype=c.real,device=device)
    ownership=wp.array(c.ids,dtype=int,device=device)
    centers=np.column_stack((np.full(2,2.),mid)).astype(precision);cw=wp.array(centers,dtype=c.real,device=device)
    density=Evaluator(c.geo,[Request((0,0)),Request((0,0),(0,)),Request((0,0),(1,))],**options).prepare_device(c.queries,c.hw,pair_capacity=n*e)
    field=PolynomialField.from_controls(c.geo,us,1,'lagrange')
    fb=FieldEvaluator(field,**options).prepare_device(c.queries,c.hw,pair_capacity=n*e)
    owners=[model(c.geo,Dw,us,precompute=precompute).compile(**options) for model in (ResistanceMaterial,AffineResistanceMaterial)]
    batches=[m.prepare_device(c.queries,c.hw,pair_capacity=n*e) for m in owners]
    loads=[mb.prepare_body_loads(ownership,2) for mb in batches]
    snapshots=[m.evaluator.coefficients if precompute else m.material.controls for m in owners]
    coefficients=[a.numpy().copy() for a in snapshots]
    pointers=[a.ptr for a in [c.geo.elements,c.geo.facets,*[p.force for p in loads]]]
    max_errors={}
    def compute():
        c.search.local_queries_device(c.x,out=c.queries,status=c.status)
        for b in [density,fb,*batches]:b.update_device(c.queries,c.hw)
        density.launch();fb.launch()
        for affine,(mb,p) in enumerate(zip(batches,loads)):
            mb.apply_device(uw,mw,Lw) if affine else mb.apply_device(uw,mw)
            p.apply_device(cw)
    for step in range(3 if wp.get_device(device).is_cuda else 2):
        if step:
            # Translate the source tile while leaving the physical periodic wall
            # unchanged. Folded queries/image offsets and torque references move.
            c.C[0]+=np.asarray(.125,dtype=precision);c.center.assign(c.C)
            centers[:,0]=c.C[0];cw.assign(centers)
            c.q[:,0]+=np.asarray(4.,dtype=precision);c.x.assign(c.q)
            if step==2:wp.capture_launch(motion_graph.graph)
            else:c.slots.update_device(c.x,c.hw);c.search.update_frame_device(c.center,c.rotation)
            batches[0].apply_device(uw,mw)
            assert np.isnan(batches[0].force.numpy()).all()
            with pytest.raises(ValueError):loads[1].check()
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),allocations=True)
            if step==2:wp.capture_launch(action_graph.graph)
            else:compute()
        if step==0 and wp.get_device(device).is_cuda:
            with wp.ScopedCapture(device=device) as motion_graph:
                c.slots.update_device(c.x,c.hw);c.search.update_frame_device(c.center,c.rotation)
            with wp.ScopedCapture(device=device) as action_graph:compute()
        density.check();fb.check()
        adj=density.neighbors;count=adj.check();expected=candidate_reference(c)
        actual=np.column_stack((adj.query.numpy()[:count],adj.element.numpy()[:count],adj.shift.numpy()[:count]))
        np.testing.assert_allclose(actual,expected,atol=0,rtol=0)
        # Remote vertical rows stay empty: y is not periodic.
        np.testing.assert_array_equal(density.numpy()[-3:],0)
        q=c.q.astype(float).copy();q[:,0]%=4
        for affine,(mb,p) in enumerate(zip(batches,loads)):
            mb.check();p.check();expected_bodies=np.zeros((2,3));expected_values=[]
            for qi in range(n):
                values=[np.zeros(2),np.zeros((2,2)),np.zeros(3),0.,np.zeros(3),np.zeros(2)]
                for body,(lo,hi) in enumerate(c.strips):
                    args=(tuple(q[qi]),float(c.h[qi]),tuple(velocity.astype(float)),tuple((L if affine else np.zeros((2,2))).astype(float).ravel()),float(np.asarray(.7,dtype=precision)),tuple(D.astype(float).ravel()),tuple(base[body].astype(float)),tuple(slope[body].astype(float)),lo,hi,float(c.C[0]-2),tuple(centers[body].astype(float)))
                    target=strip_oracle(*args,72);coarse=strip_oracle(*args,48)
                    for a,z in zip(target,coarse):np.testing.assert_allclose(a,z,atol=1e-12,rtol=1e-12)
                    for i,value in enumerate(target):values[i]+=value
                    expected_bodies[body]+=target[2]
                expected_values.append(values)
            actual=[mb.force.numpy(),mb.gradient_load.numpy() if affine else np.asarray([v[1] for v in expected_values]),np.column_stack((p.force.numpy(),p.torque.numpy())),mb.power.numpy(),density.numpy(),fb.numpy()]
            targets=[np.asarray([v[i] for v in expected_values]) for i in range(6)]
            targets[2]=expected_bodies
            for name,a,z in zip(['force','gradient_load','body_force_torque','power','density_gradient','field'],actual,targets):
                error=float(np.max(abs(a-z)/(1+abs(z)))) if a.size else 0.
                max_errors[f'{affine}-{name}']=max(error,max_errors.get(f'{affine}-{name}',0.))
                assert error<=budget,(step,affine,name,error,budget)
            np.testing.assert_allclose(mb.force.numpy().sum(0)+p.force.numpy().sum(0),0,atol=budget,rtol=budget)
            work=np.sum(mb.force.numpy()*velocity)+np.sum(mb.reaction.numpy()*controls)+(np.sum(mb.gradient_load.numpy()*L) if affine else 0.)
            np.testing.assert_allclose(work,-mb.dissipation.numpy()[0],atol=budget,rtol=budget)
            # Independent rigid virtual work about each supplied source-tile centre.
            V=np.asarray([[.2,-.1],[-.1,.3]]);omega=np.asarray([.17,-.11])
            lever=c.v.astype(float)+c.C.astype(float)-centers[c.ids,None].astype(float)
            nodal_velocity=V[c.ids,None]+omega[c.ids,None,None]*np.stack((-lever[:,:,1],lever[:,:,0]),-1)
            direct=np.sum(mb.reaction.numpy()*nodal_velocity)
            reduced=np.sum(p.force.numpy()*V)+p.torque.numpy()@omega
            np.testing.assert_allclose(direct,reduced,atol=budget,rtol=budget)
        assert pointers==[a.ptr for a in [c.geo.elements,c.geo.facets,*[p.force for p in loads]]]
        for array,value in zip(snapshots,coefficients):np.testing.assert_array_equal(array.numpy(),value)
    # Visible under pytest -s and retained in performance/qualification receipts.
    print('CHANNEL_ERRORS',device,precision,'solid_box',solid_box,max_errors)
