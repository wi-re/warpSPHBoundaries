"""Independent clipped area checks on body-local polygon and disc actions."""
from math import pi

import numpy as np
import pytest
import warp as wp

from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry
from warpSPHBoundaries.fluxbridge import _device_rigid_disc as disc
from warpSPHBoundaries.fluxbridge import _device_rigid_polygon as polygon
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture


@wp.struct
class EmptyPlan:
    unused: int


def area_moments(shape, bounds, q, support, direction, normal):
    """Integrate with independent Cartesian quadrature and exact circle clipping."""
    nodes, weights = np.polynomial.legendre.leggauss(96)
    if shape == 'polygon':
        x0, y0 = bounds[0]-q
        x1, y1 = bounds[1]-q
        centre = np.zeros(2)
        radius = 0.
    else:
        centre, radius = bounds[0]-q, float(bounds[1])
        x0, y0 = centre-radius
        x1, y1 = centre+radius
    lo, hi = max(x0,-support), min(x1,support)
    if lo >= hi or y0 >= support or y1 <= -support:
        return np.zeros(8)
    breakpoints = [lo,hi]
    if shape == 'polygon':
        for v in (y0,y1):
            if abs(v) <= support:
                reach = np.sqrt(support**2-v*v)
                breakpoints.extend(x for x in (-reach,reach) if lo < x < hi)
    else:
        distance = np.linalg.norm(centre)
        if abs(radius-support)<distance<radius+support:
            tangent = centre/distance
            projection = (support**2-radius**2+distance**2)/(2.*distance)
            cross = np.sqrt(max(0.,support**2-projection**2))
            breakpoints.extend(x for x in (projection*tangent[0]-cross*tangent[1],
                                           projection*tangent[0]+cross*tangent[1]) if lo < x < hi)
    if lo<0.<hi:
        breakpoints.append(0.)
    result = np.zeros(8)
    cuts = sorted(set(breakpoints))
    angle = (nodes+1.)*pi/2.
    for start,stop in zip(cuts,cuts[1:]):
        # The cosine change of variables removes the square-root measure at
        # the ends of disc chords without sampling the tangent endpoints.
        x = start+(stop-start)*(1.-np.cos(angle))/2.
        x_weight = (stop-start)*pi/4.*np.sin(angle)*weights
        reach = np.sqrt(support**2-x*x)
        if shape == 'polygon':
            lower, upper = np.maximum(y0,-reach), np.minimum(y1,reach)
        else:
            arc = np.sqrt(np.maximum(0.,radius**2-(x-centre[0])**2))
            lower, upper = np.maximum(centre[1]-arc,-reach), np.minimum(centre[1]+arc,reach)
        split = np.clip(0.,lower,upper)
        for a,b in ((lower,split),(split,upper)):
            width = np.maximum(0.,b-a)
            y = a[:,None]+width[:,None]*(nodes[None,:]+1.)/2.
            x_grid = np.broadcast_to(x[:,None],y.shape)
            r = np.minimum(1.,np.hypot(x_grid,y)/support)
            weight = x_weight[:,None]*width[:,None]*weights[None,:]/2.
            mass = (7./pi)*(1.-r)**4*(1.+4.*r)/(support**2)
            gradient = (140./pi)*(1.-r)**3/(support**4)
            x_grad,y_grad = gradient*x_grid,gradient*y
            hydro = direction[0]*x_grid+direction[1]*y
            morris = -gradient*r*r/(r*r+.0025)
            n = normal[0]*x_grid+normal[1]*y
            result += np.sum(weight*np.asarray((mass,x_grad,y_grad,x_grad*hydro,y_grad*hydro,
                                               morris*x_grid,morris*y,morris*n*n)),axis=(1,2))
    return result


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('shape',('polygon','disc'))
def test_framed_geometry_rows_keep_analytic_source_images(device,precision,budget,shape,monkeypatch):
    real = getattr(wp,precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    array = lambda value,dtype=real:wp.array(value,dtype=dtype,device=device)
    centre = np.array([.08,.125],dtype=precision)
    theta = .31
    c,s = np.cos(theta),np.sin(theta)
    rotation = np.array([[c,-s],[s,c]],dtype=precision)
    tail_gap = .2375/np.sqrt(2.)
    tail_local = np.array([.75+tail_gap,-.19-tail_gap] if shape == 'polygon'
                          else [.03,-.025-.68-.2375],dtype=precision)
    tail = centre + tail_local @ rotation.T
    world = np.array([[.995,.1],[2.995,.1],centre,[.6,.83],tail],dtype=precision)
    wrapped = world.copy()
    wrapped[world[:,0]>=1.,0] -= 2.
    h = np.array([.56,.56,.09,.56,.25],dtype=precision)
    grid = ParticleHashFixture(wrapped,h,precision=precision,device=device,qmin=(-1.,-1.),
                               cells=(8,8),width=.25,bound=.56)
    corners = np.array([[-.75,-.19],[.75,-.19],[.75,.19],[-.75,.19]],dtype=precision)
    disc_centre = np.array([.03,-.025],dtype=precision)
    radius = np.dtype(precision).type(.68)
    if shape == 'polygon':
        geometry = Geometry.polygon(array(np.stack((corners,np.roll(corners,-1,axis=0)),axis=1)),
                                   solid='inside')
        bounds = corners[[0,2]].astype(float)
    else:
        geometry = Geometry.discs(array(disc_centre[None,:]),array([radius]))
        bounds = (disc_centre.astype(float),radius)
    search = DeviceSearch(geometry,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                          cell_capacity=512,device=device,periodic=array([True,False],wp.bool),
                          domain_max=array([1.,1.]),image_capacity=36,frame=(array(centre),array(rotation)))
    q = wp.empty(len(world),dtype=vec,device=device)
    status = wp.empty(1,dtype=wp.int32,device=device)
    search.local_queries_device(array(world),out=q,status=status)
    batch = Evaluator(geometry,(polygon.MORRIS_REQUESTS[0],),precision=precision,device=device,
                      search=search).prepare_device(q,array(h),pair_capacity=64)
    direction_values = [-.375,.625,0.]
    normal_values = [.8,.6,0.]
    direction, normal = vec(*direction_values), vec(*normal_values)
    # Both images intersect the first support. Select its noncentral image
    # for Morris, and the fully contained central support in row two.
    shift_values = [2.,0.] @ rotation
    selected = array([(*shift_values,0.),(*shift_values,0.),(0.,0.,0.),(0.,0.,0.),(0.,0.,0.)],vec)
    wanted = array([True, True, True, False, True],wp.bool)
    gradient_out, affine_out = wp.empty_like(q),wp.empty_like(q)
    Morris = wp.vec4 if precision == 'float32' else wp.vec4d
    morris_out = wp.empty(len(world),dtype=Morris,device=device)
    if shape == 'polygon':
        grad_api, grad_plan = polygon.polygon_plan(precision,'w2',device,polygon.GRADIENT_REQUESTS)
        morris_api, morris_plan = polygon.polygon_plan(precision,'w2',device,polygon.MORRIS_REQUESTS[1:])
        gradient = polygon.gradient_function(precision,'w2',grad_api,True)
        morris = polygon.morris_function(precision,'w2',morris_api)
        facets,starts = geometry.facets,geometry.starts
        GradPlan,MorrisPlan = grad_api.Plan,morris_api.Plan
    else:
        gradient = disc.gradient_function(precision,'w2',True,True)
        morris = disc.morris_function(precision,'w2',True)
        facets,starts,grad_plan,morris_plan = None,None,None,None
        GradPlan = MorrisPlan = EmptyPlan

    @wp.kernel(module='unique',enable_backward=False,module_options={'fuse_fp':False})
    def evaluate(queries: wp.array(dtype=vec), support: wp.array(dtype=real),
                 offsets: wp.array(dtype=int), elements: wp.array(dtype=int), shifts: wp.array(dtype=vec),
                 facets: wp.array2d(dtype=vec), starts: wp.array(dtype=int), centres: wp.array(dtype=vec),
                 radii: wp.array(dtype=real), g_plan: GradPlan, m_plan: MorrisPlan,
                 direction: vec, normal: vec, selected: wp.array(dtype=vec), wanted: wp.array(dtype=bool),
                 status: wp.array(dtype=int), G: wp.array(dtype=vec), A: wp.array(dtype=vec),
                 M: wp.array(dtype=Morris)):
        i = wp.tid()
        if status[0] != 0:
            return
        p, h = queries[i], support[i]
        first, last = offsets[i],offsets[i+1]
        if wp.static(shape == 'polygon'):
            g,a = gradient(p,h,first,last,facets,starts,elements,shifts,g_plan,direction,status)
            M[i] = morris(p,h,first,last,facets,starts,elements,shifts,m_plan,wanted[i],selected[i],normal,status)
        else:
            g,a = gradient(p,h,first,last,centres,radii,elements,shifts,direction,status)
            M[i] = morris(p,h,first,last,centres,radii,elements,shifts,wanted[i],selected[i],normal,status)
        G[i] = g
        A[i] = a

    def action():
        batch.launch()
        wp.launch(evaluate,len(world),[batch.q,batch.h,batch.offsets,batch.pe,batch.shifts,facets,starts,
            getattr(geometry,'centers',None),getattr(geometry,'radii',None),
            grad_plan if grad_plan is not None else GradPlan(),morris_plan if morris_plan is not None else MorrisPlan(),
            direction,normal,selected,wanted,batch.status,gradient_out,affine_out,morris_out],device=device)

    action()
    with monkeypatch.context() as patch:
        block(patch,wp.get_device(device),True)
        action()
    assert status.numpy()[0] == 0
    assert batch.status.numpy()[0] == 0
    batch.check()
    expected = np.zeros((len(world),11))
    selected_images = (2.,2.,0.,None,0.)
    for i, q_local in enumerate(q.numpy()[:,:2].astype(float)):
        hit_terms = []
        for image in (-2.,0.,2.):
            lever = q_local-np.array([image,0.]) @ rotation.astype(float)
            values = area_moments(shape,bounds,lever,float(h[i]),direction_values,normal_values)
            W,gx,gy,ax,ay,mx,my,m2 = values
            expected[i,:7] += [gx,gy,lever[0]*gy-lever[1]*gx,ax,ay,lever[0]*ay-lever[1]*ax,W]
            if image == selected_images[i]:
                expected[i,7:] += [W,mx,my,m2]
            hit_terms.append(W)
        if i<2:
            assert np.count_nonzero(np.asarray(hit_terms)>1.e-4)==2
    actual = np.concatenate((gradient_out.numpy(),affine_out.numpy(),batch.values.numpy(),morris_out.numpy()),axis=1)
    np.testing.assert_allclose(actual,expected,atol=budget,rtol=budget)
    np.testing.assert_allclose(actual[0],actual[1],atol=budget,rtol=budget)
    assert 0. < expected[-1,7] < 1.e-6
    assert actual[-1,7] > 0.
