"""Independent affine gradient and moment checks for bounded body windows."""
from math import pi

import numpy as np
import pytest
import warp as wp

from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture


def rectangle_gradient_moments(rectangle, query, support, direction, kernel):
    """Volume quadrature split where the rectangle meets the support circle."""
    nodes, weights = np.polynomial.legendre.leggauss(64)
    x0, y0 = rectangle.min(axis=0)-query
    x1, y1 = rectangle.max(axis=0)-query
    x0, x1 = max(x0,-support), min(x1,support)
    result = np.zeros((2,2))
    if x0 >= x1 or y0 >= support or y1 <= -support:
        return result
    cuts = [x0,x1]
    for y in (y0,0.,y1):
        if abs(y) <= support:
            reach = np.sqrt(support**2-y**2)
            cuts.extend(x for x in (-reach,0.,reach) if x0 < x < x1)
    cuts = sorted(set(cuts))
    for lo,hi in zip(cuts,cuts[1:]):
        x = lo+(hi-lo)*(nodes+1.)/2.
        y_reach = np.sqrt(support**2-x*x)
        lower, upper = np.maximum(y0,-y_reach), np.minimum(y1,y_reach)
        midpoint = np.clip(0.,lower,upper)
        for start,end in ((lower,midpoint),(midpoint,upper)):
            width = np.maximum(end-start,0.)
            y = start[:,None]+width[:,None]*(nodes[None,:]+1.)/2.
            displacement = np.stack(np.broadcast_arrays(x[:,None],y),axis=-1)
            r = np.minimum(np.hypot(x[:,None],y)/support,1.)
            if kernel == 'w2':
                derivative = 140.*(1.-r)**3
            elif kernel == 'w4':
                derivative = 168.*(1.+5.*r)*(1.-r)**5
            else:
                derivative = (78.*22./7.)*(1.+7.*r+16.*r*r)*(1.-r)**7
            measure = (hi-lo)*width[:,None]*weights[:,None]*weights[None,:]/4.
            gradient = ((measure*derivative/(pi*support**4))[...,None])*displacement
            result[0] += gradient.sum(axis=(0,1))
            result[1] += ((displacement @ direction)[...,None]*gradient).sum(axis=(0,1))
    return result


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
@pytest.mark.parametrize('kernel', ('w2','w4','w6'))
def test_rigid_affine_gradient_moments_keep_body_and_source_image(device,precision,budget,kernel,monkeypatch):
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
    queries = array(np.column_stack((x,np.zeros(len(x),dtype=precision))),vec)
    batch = Evaluator(geometry,(),kernel=kernel,precision=precision,device=device,search=search).prepare_device(
        queries,array(h),pair_capacity=64)
    groups, centre_data, packing = array([0,0,1,1],wp.int32), array(centres), array([.75])
    status = wp.empty(1,dtype=wp.int32,device=device)
    out = wp.empty((2,6),dtype=real,device=device)
    direction_values = np.array([-.375,.625],dtype=precision)
    direction = array(direction_values)
    for body, (rectangle,centre) in enumerate(zip(rectangles.astype(float),centres.astype(float))):
        expected = np.zeros((len(x),6))
        for i,query in enumerate(x.astype(float)):
            for image in (-2.,0.,2.):
                shift = np.array([image,0.])
                g,a = rectangle_gradient_moments(rectangle+shift,query,float(h[i]),direction_values,kernel)
                dx,dy = query-centre-shift
                expected[i] += .75*np.r_[g,dx*g[1]-dy*g[0],a,dx*a[1]-dy*a[0]]
        for first in range(0,len(x),out.shape[0]):
            def action():
                batch.rigid_body_gradient_moments_device(direction,out,element_body_ids=groups,
                    centres=centre_data,packing=packing,status=status,body=body,query_first=first)

            action()
            with monkeypatch.context() as patch:
                block(patch,wp.get_device(device),True)
                action()
            assert status.numpy()[0] == 0
            np.testing.assert_allclose(out.numpy(),expected[first:first+out.shape[0]],atol=budget,rtol=budget)
    direction.fill_(float('nan'))
    action()
    assert status.numpy()[0] != 0 and np.isnan(out.numpy()).all()
