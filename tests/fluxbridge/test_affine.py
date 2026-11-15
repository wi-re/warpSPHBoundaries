"""Existing affine physical regressions through explicit typed construction."""
from types import SimpleNamespace
import numpy as np
import pytest
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry,AffineResistanceMaterial
from test_resident_search import search_for


def run(vertices,D,controls,queries,u,L,masses,degree=1):
    g=Geometry(wp.array(np.asarray(vertices)[None],dtype=wp.float64,device='cpu'),2)
    s,_=search_for(g,queries,np.ones(len(queries)))
    material=AffineResistanceMaterial(g,wp.array(D,dtype=wp.float64,device='cpu'),wp.array(controls,dtype=wp.float64,device='cpu'),
        resistance_degree=3 if degree==3 else 0,velocity_degree=degree)
    owner=material.compile(search=s)
    b=owner.prepare_device(wp.array(np.pad(queries,((0,0),(0,1))),dtype=wp.vec3d,device='cpu'),wp.ones(len(queries),dtype=wp.float64,device='cpu'),pair_capacity=len(queries))
    b.apply_device(wp.array(u,dtype=wp.float64,device='cpu'),wp.array(masses,dtype=wp.float64,device='cpu'),wp.array(np.array(L,copy=True),dtype=wp.float64,device='cpu'));b.check()
    return SimpleNamespace(force=b.force.numpy(),M=b.gradient_load.numpy(),reaction=b.reaction.numpy(),
        dissipation=b.dissipation.numpy()[0],rhs=b.rhs.numpy(),resistance=b.batch.values.numpy()[:,:4].reshape(-1,2,2))


def cross(x,f):return (x[...,0]*f[...,1]-x[...,1]*f[...,0]).sum()


def test_affine_common_work_torque_and_rigid_rotation():
    vertices=np.array([[0.,0.],[2.,0.],[0.,2.]]);rng=np.random.default_rng(8)
    R=np.diag([1.,2.]);c=rng.normal(size=(1,3,2));q=np.array([[.2,.2],[.3,.3]])
    u=rng.normal(size=(2,2));L=rng.normal(size=(2,2,2));mass=[.7,.3]
    r=run(vertices,[[R]],c,q,u,L,mass)
    np.testing.assert_allclose(np.sum(r.force*u)+np.sum(r.M*L)+np.sum(r.reaction*c),-r.dissipation,atol=1e-9,rtol=1e-9)
    assert r.dissipation>=-1e-9
    np.testing.assert_allclose(r.force.sum(0)+r.reaction.sum((0,1)),0.,atol=1e-9)
    np.testing.assert_allclose(cross(q,r.force)+cross(vertices,r.reaction[0])+np.sum(r.M[:,1,0]-r.M[:,0,1]),0.,atol=1e-9)
    omega=rng.normal(size=(2,2));omega-=omega.T.copy();shift=rng.normal(size=2)
    rigid=run(vertices,[[R]],vertices[None]@omega.T+shift,q,q@omega.T+shift,np.broadcast_to(omega,(2,2,2)),mass)
    for out in (rigid.force,rigid.M,rigid.reaction):np.testing.assert_allclose(out,0.,atol=1e-9)
    assert abs(rigid.dissipation)<1e-9


def test_affine_rotation_covariance():
    v=np.array([[0.,0.],[2.,0.],[0.,2.]]);q=np.array([[.2,.2]]);rng=np.random.default_rng(7)
    Q,_=np.linalg.qr(rng.normal(size=(2,2)))
    if np.linalg.det(Q)<0:Q[:,0]*=-1
    D=np.diag([1.,2.]);c=rng.normal(size=(1,3,2));u=rng.normal(size=(1,2));L=rng.normal(size=(1,2,2))
    original=run(v,[[D]],c,q,u,L,[.7]);moved=run(v@Q.T,[[Q@D@Q.T]],c@Q.T,q@Q.T,u@Q.T,Q@L@Q.T,[.7])
    for actual,expected in ((moved.force,original.force@Q.T),(moved.M,Q@original.M@Q.T),(moved.reaction,original.reaction@Q.T),(moved.dissipation,original.dissipation)):
        np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=1e-8)


def test_affine_virtual_work_directional_derivative():
    v=np.array([[0.,0.],[2.,0.],[0.,2.]]);rng=np.random.default_rng(16)
    u=rng.normal(size=(1,2));L=rng.normal(size=(1,2,2));c=rng.normal(size=(1,3,2))
    du=rng.normal(size=u.shape);dL=rng.normal(size=L.shape);dc=rng.normal(size=c.shape)
    def result(u,L,c):return run(v,[[np.eye(2)]],c,np.array([[.2,.2]]),u,L,[.7])
    r=result(u,L,c);work=np.sum(r.force*du)+np.sum(r.M*dL)+np.sum(r.reaction*dc);eps=1e-5
    derivative=(result(u+eps*du,L+eps*dL,c+eps*dc).dissipation-result(u-eps*du,L-eps*dL,c-eps*dc).dissipation)/(4*eps)
    np.testing.assert_allclose(work,-derivative,atol=1e-8,rtol=1e-8)
    np.testing.assert_allclose(r.rhs,r.force/.7+np.einsum('nij,nj->ni',r.resistance,u),atol=1e-10)


def test_cubic_affine_material_through_degree_nine():
    v=np.array([[0.,0.],[2.,0.],[0.,2.]]);rng=np.random.default_rng(52)
    f=rng.normal(size=(1,10,2,2));D=f@f.swapaxes(-1,-2)+np.eye(2)*.2
    c=rng.normal(size=(1,10,2));u=rng.normal(size=(1,2));L=rng.normal(size=(1,2,2));q=np.array([[.2,.2]])
    r=run(v,D,c,q,u,L,[.7],3)
    np.testing.assert_allclose(np.sum(r.force*u)+np.sum(r.M*L)+np.sum(r.reaction*c),-r.dissipation,atol=1e-8,rtol=1e-8)
    assert r.dissipation>=-1e-8
    from test_device_materials import lattice
    nodes=np.array(lattice(3))/3@v
    np.testing.assert_allclose(cross(q,r.force)+cross(nodes,r.reaction[0])+np.sum(r.M[:,1,0]-r.M[:,0,1]),0.,atol=1e-8)
