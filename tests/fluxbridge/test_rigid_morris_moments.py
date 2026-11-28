"""Morris moments selected by live rigid contact on a compact periodic body."""
from math import pi

import numpy as np
import pytest
import warp as wp

from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture


def rectangle_moments(bounds, query, h, normal):
    # Independent area quadrature. All rectangles in the witness are inside
    # support and the selected body has a finite gap to the fluid query.
    x0, x1, y0, y1 = bounds
    nodes, weights = np.polynomial.legendre.leggauss(64)
    x = x0+(nodes+1.)*(x1-x0)/2.-query[0]
    y = y0+(nodes+1.)*(y1-y0)/2.-query[1]
    x, y = np.meshgrid(x,y,indexing='ij')
    weights = (x1-x0)*(y1-y0)/4.*weights[:,None]*weights[None,:]
    r = np.hypot(x,y)/h
    assert r.max() < 1.
    K = (-140./pi)*(1.-r)**3*r*r/(h**4*(r*r+.0025))
    W = (7./pi)*(1.-r)**4*(1.+4.*r)/(h*h)
    n = normal[0]*x+normal[1]*y
    return np.array([np.sum(weights*f) for f in (W,K*x,K*y,K*n*n)])


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_rigid_morris_selected_image_and_body(device,precision,budget,monkeypatch):
    real = getattr(wp,precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    array = lambda data,dtype=real: wp.array(data,dtype=dtype,device=device)
    numeric = np.dtype(precision).type
    period = numeric(.7)
    world = np.array([[.66,.35],[.66+2*float(period),.35]],dtype=precision)
    wrapped = world.copy()
    wrapped[1,0] -= numeric(2.)*period
    h = np.full(2,.25,dtype=precision)
    grid = ParticleHashFixture(wrapped,h,precision=precision,device=device,qmin=(0.,0.),cells=(7,7),width=.1,bound=.25)
    rectangles = np.array([[[.015,.27],[.095,.27],[.095,.37],[.015,.37]],
                           [[.48,.30],[.55,.30],[.55,.38],[.48,.38]]],dtype=precision)
    indices = [[0,1,2],[0,2,3]]
    geometry = Geometry(array(rectangles[:,indices].reshape((-1,3,2))),2)
    search = DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                          periodic=array([True,False],wp.bool),domain_max=array([period,.7]),
                          cell_capacity=512,image_capacity=36,device=device)
    original = array(np.column_stack((world,np.zeros(2,dtype=precision))),vec)
    batch = Evaluator(geometry,(),precision=precision,device=device,search=search).prepare_device(
        original,array(h),pair_capacity=24)
    grid_points = array(world)
    centre = np.array([.055,.32],dtype=precision)
    local = rectangles[0]-centre
    first = Geometry(array(local[indices]),2,boundary_sides=array([0,1,4,5],wp.int32))
    centre2 = np.array([.515,.34],dtype=precision)
    local2 = rectangles[1]-centre2
    second = Geometry(array(local2[indices]),2,boundary_sides=array([0,1,4,5],wp.int32))
    rotation, linear, angular = array(np.eye(2)), array([0.,0.]), array([1.])
    distance = wp.empty(2,dtype=real,device=device)
    normal = wp.empty(2,dtype=vec,device=device)
    translation = wp.empty_like(normal)
    feature = wp.empty(2,dtype=wp.int32,device=device)
    body = wp.empty_like(feature)
    contact_status = wp.empty(1,dtype=wp.int32,device=device)
    status = wp.empty_like(contact_status)
    batch.rigid_contact_device(distance,normal,feature,body_frame=(first,array(centre),rotation),
        world_positions=grid_points,body_ids=body,source_translation=translation,linear_velocity=linear,
        angular_velocity=angular,body_id=0,status=contact_status,
        additional_bodies=(((second,array(centre2),rotation),1,linear,angular),))
    assert contact_status.numpy()[0] == 0
    np.testing.assert_array_equal(body.numpy(),[0,0])
    np.testing.assert_allclose(normal.numpy(),[[-1.,0.,0.]]*2,atol=budget)

    owners = array([0,0,1,1],wp.int32)
    packing = array([.75])
    out = wp.empty((1,5),dtype=real,device=device)

    def action(row):
        batch.rigid_morris_moments_device(out,element_body_ids=owners,body_ids=body,normals=normal,
            original_positions=original,source_translation=translation,packing=packing,
            contact_status=contact_status,status=status,query_first=row)

    action(0)
    for row in range(2):
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True)
            action(row)
        assert status.numpy()[0] == 0
        query = wrapped[row].astype(float)
        r1,r2 = rectangles.astype(float)
        first_bounds = (r1[0,0]+period,r1[1,0]+period,r1[0,1],r1[2,1])
        second_bounds = (r2[0,0],r2[1,0],r2[0,1],r2[2,1])
        a = rectangle_moments(first_bounds,query,float(h[row]),[-1.,0.])
        b = rectangle_moments(second_bounds,query,float(h[row]),[-1.,0.])
        expected = np.r_[.75*(a[0]+b[0]),a]
        scales = np.array([1.,1.,h[row],h[row],1.])
        np.testing.assert_allclose(out.numpy()[0]*scales,expected*scales,rtol=budget,atol=budget)

    wp.copy(normal,array([[0.,0.,1.]]*2,vec))
    action(0)
    assert status.numpy()[0] != 0 and np.isnan(out.numpy()).all()

    wp.copy(normal,array([[-1.,0.,0.]]*2,vec))
    wp.copy(translation,array([[period,.125,0.],[3*period,0.,0.]],vec))
    action(0)
    assert status.numpy()[0] != 0 and np.isnan(out.numpy()).all()

    wp.copy(translation,array([[period,0.,0.],[3*period,0.,0.]],vec))
    wp.copy(owners,array([-1,0,1,1],wp.int32))
    action(0)
    assert status.numpy()[0] != 0 and np.isnan(out.numpy()).all()


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_source_image_conversion_preserves_lever_on_nonbinary_period(device,precision,budget):
    from warpSPHBoundaries.fluxbridge._resident_search import frame_kernels

    real = getattr(wp,precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    translate = frame_kernels(precision,2,True).wrapped_translation

    @wp.kernel(enable_backward=False)
    def verify(original: wp.array(dtype=vec), snapshot: wp.array(dtype=vec), image: wp.array(dtype=vec),
               lo: wp.array(dtype=real), hi: wp.array(dtype=real), periodic: wp.array(dtype=bool),
               resolved: wp.array(dtype=vec), reaction: wp.array(dtype=real)):
        i = wp.tid()
        selected = translate(original[i],snapshot[i],image[i],lo,hi,periodic)
        resolved[i] = selected
        lever = snapshot[i]-selected-vec(real(.025),real(.125),real(0.))
        reaction[i] = lever[0]*real(3.)-lever[1]*real(2.)

    period = float(np.dtype(precision).type(.7))
    original = wp.array([[.66+2*period,.25,0.],[.66,.25,0.]],dtype=vec,device=device)
    snapshot = wp.array([[.66,.25,0.]]*2,dtype=vec,device=device)
    image = wp.array([[3*period,0.,0.],[period,0.,0.]],dtype=vec,device=device)
    low = wp.array([0.,-1.],dtype=real,device=device)
    high = wp.array([period,1.],dtype=real,device=device)
    periodic = wp.array([True,False],dtype=wp.bool,device=device)
    resolved = wp.empty_like(image)
    reaction = wp.empty(2,dtype=real,device=device)
    wp.launch(verify,2,[original,snapshot,image,low,high,periodic,resolved,reaction],device=device)
    np.testing.assert_array_equal(resolved.numpy(),[[period,0.,0.]]*2)
    np.testing.assert_allclose(reaction.numpy(),[3*(.66-.025-period)-.25]*2,atol=budget)
