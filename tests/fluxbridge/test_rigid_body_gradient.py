"""Physical forward, transpose and diagonal for compact periodic triangle bodies."""
from math import pi

import numpy as np
import pytest
import warp as wp

from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture


def rectangle_gradient(vertices, query, h, kernel):
    """Independent boundary quadrature of minus W times outward normal."""
    nodes, weights = np.polynomial.legendre.leggauss(32)
    result = np.zeros(2)
    for a,b in zip(vertices,np.roll(vertices,-1,axis=0)):
        length = np.linalg.norm(b-a)
        tangent = (b-a)/length
        depth = (query-a) @ tangent
        distance = np.linalg.norm(query-a-depth*tangent)
        if distance >= h:
            continue
        span = np.sqrt(h*h-distance*distance)
        lo, hi = max(depth-span,0.), min(depth+span,length)
        for left,right in ((lo,min(depth,hi)),(max(depth,lo),hi)):
            if left >= right:
                continue
            t = left+(right-left)*(nodes+1.)/2.
            r = np.hypot(t-depth,distance)/h
            if kernel == 'w2':
                shape = 7.*(1.-r)**4*(1.+4.*r)
            elif kernel == 'w4':
                shape = 9.*(1.-r)**6*(1.+6.*r+(35./3.)*r*r)
            else:
                shape = (78./7.)*(1.-r)**8*(1.+8.*r+25.*r*r+32.*r*r*r)
            line = (1./pi)/(h*h)*(right-left)/2.*(weights @ shape)
            result += line*np.array([-tangent[1],tangent[0]])
    return result


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',('w2','w4','w6'))
def test_rigid_gradient_reduces_images_before_body_contractions(device,precision,budget,kernel,monkeypatch):
    real = getattr(wp,precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    array = lambda data,dtype=real: wp.array(data,dtype=dtype,device=device)
    centres = np.array([[.125,.125],[.625,.5]],dtype=precision)
    half = np.array([[.75,.125],[.125,.125]],dtype=precision)
    corners = np.array([[-1,-1],[1,-1],[1,1],[-1,1]],dtype=precision)
    rectangles = centres[:,None]+half[:,None]*corners[None]
    triangles = rectangles[:,[[0,1,2],[0,2,3]]].reshape((-1,3,2))
    x = np.array([[-.8125,.21875],[-.9375,-.125],[.5,.4375],[.375,-.625]],dtype=precision)
    h = np.full(len(x),.75,dtype=precision)
    grid = ParticleHashFixture(x,h,precision=precision,device=device,qmin=(-1.,-1.),
                               cells=(8,8),width=.25,bound=.75)
    geometry = Geometry(array(triangles),2)
    search = DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                          cell_capacity=512,device=device,periodic=array([True,False],wp.bool),
                          domain_max=array([1.,1.]),image_capacity=36)
    batch = Evaluator(geometry,(),kernel=kernel,precision=precision,device=device,search=search).prepare_device(
        array(np.column_stack((x,np.zeros(len(x),dtype=precision))),vec),array(h),pair_capacity=64)
    groups = array([0,0,1,1],wp.int32)
    centre_data = array(centres)
    packing = array([.75])
    status = wp.empty(1,dtype=wp.int32,device=device)
    row_out = wp.empty(len(x),dtype=real,device=device)
    body_out = wp.empty((len(centres),3),dtype=real,device=device)

    shifted = np.zeros((len(x),len(centres),3,3))
    for row,query in enumerate(x.astype(float)):
        for body,(rectangle,centre) in enumerate(zip(rectangles.astype(float),centres.astype(float))):
            for image,shift in enumerate((-2.,0.,2.)):
                delta = np.array([shift,0.])
                gradient = rectangle_gradient(rectangle+delta,query,float(h[row]),kernel)
                arm = query-centre-delta
                shifted[row,body,image] = .75*np.r_[gradient,arm[0]*gradient[1]-arm[1]*gradient[0]]
    # The first query intersects two source images of the same body. The
    # quadratic action retains their cross term after summing that body's row.
    assert np.count_nonzero(np.linalg.norm(shifted[0,0],axis=1) > .01) == 2
    gradient = shifted.sum(axis=2)
    field = np.array([[.5,.25,-.75],[-.5,.125,.75]])
    metric = np.array([[.25,.25,1.5],[.5,.5,.75]])
    weight = np.array([.125,-.5,.75,.25])
    cases = (
        ('forward',array(field),row_out,np.einsum('qbc,bc->q',gradient,field)),
        ('quadratic',array(metric),row_out,np.einsum('qbc,bc,qbc->q',gradient,metric,gradient)),
        ('transpose',array(weight),body_out,np.einsum('q,qbc->bc',weight,gradient)),
    )
    for mode,control,out,expected in cases:
        def action():
            batch.rigid_body_gradient_device(control,out,element_body_ids=groups,centres=centre_data,
                                             packing=packing,status=status,mode=mode)
        action()
        with monkeypatch.context() as patch:
            block(patch,wp.get_device(device),True)
            action()
        assert status.numpy()[0] == 0
        np.testing.assert_allclose(out.numpy(),expected,atol=budget,rtol=budget)

    # Malformed ownership invalidates outputs rather than choosing a body.
    wp.copy(groups,array([0,1,0,1],wp.int32))
    action()
    assert status.numpy()[0] != 0 and np.isnan(body_out.numpy()).all()
