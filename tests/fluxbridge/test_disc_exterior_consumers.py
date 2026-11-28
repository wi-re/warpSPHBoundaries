"""Physical field/point-material actions over the occupied exterior of a circle."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs, oracle
from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import (
    AffineResistanceMaterial, Evaluator, FieldEvaluator, PolynomialField, Request, ResistanceMaterial,
)
from warpSPHBoundaries.validation.disc_gradient import disc_gradient
from warpSPHBoundaries.validation.disc_weighted import first_weights, second_weights
from warpSPHBoundaries.validation.disc_directional import disc_sector_area


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
def test_exterior_disc_field_material_and_contact(device,precision,budget,oracle,monkeypatch):
    real = getattr(wp,precision)
    vec = wp.vec3 if precision=='float32' else wp.vec3d

    def typed(data,dtype=real):
        return wp.array(data,dtype=dtype,device=device)

    centre = np.array([.0625,-.125],dtype=precision)
    r = np.array([.65],dtype=precision)
    sites = centre + np.array([[0.,0.],[.51,.18],[.72,.1],[1.,-.25],[0.,.44]],dtype=precision)
    h = np.full(len(sites),.25,dtype=precision)
    g,search,_,_,_,q,ht = inputs([centre],r,sites,h,precision,device,solid='outside')
    raw = Evaluator(g,(Request((0,0)),Request((0,0),profile='support')),precision=precision,
                    device=device,search=search).prepare_device(q,ht,pair_capacity=len(q))
    bound = raw.evaluator.bind_device(raw.neighbors)
    bound_values = typed([[.75,-.25]])
    bound_loads = typed(np.tile([[[.125,.25],[-.375,.5]]],(len(q),1,1)))
    bound_interpolation = wp.empty((len(q),2,2),dtype=real,device=device)
    bound_transpose = wp.empty_like(bound_values)
    status = typed([0],wp.int32)
    coeff = np.array([[[.875,-.25],[2.,-.75],[1.,.5]]],dtype=precision)
    field = PolynomialField(g,typed(coeff),degree=1)
    action = FieldEvaluator(field,differential=True,precision=precision,device=device,search=search)
    batch = action.prepare_device(q,ht,pair_capacity=len(q),transpose=True)
    stream = action.prepare_streamed_device(q,ht,query_capacity=3,pair_capacity=3,transpose=True)
    load = np.tile([[.125,.25,-.5],[.625,-.125,.375]],(len(q),1,1)).astype(precision)
    products = dict(interpolation=typed(load[:,:,0]),gradient=typed(load[:,:,1:]))
    volumes = np.linspace(.5,1.,len(q)).astype(precision)
    v = typed(volumes)
    direct,streamed = wp.empty_like(field.coefficients),wp.empty_like(field.coefficients)

    D = np.array([[1.5,.25],[.25,.875]],dtype=precision)
    us = np.array([.125,-.25],dtype=precision)
    velocity = np.tile([.625,.375],(len(q),1)).astype(precision)
    material = ResistanceMaterial(g,typed(D[None,None]),typed(us[None,None]),velocity_degree=0)
    material_action = material.compile(precision=precision,device=device,search=search)
    resist = material_action.prepare_device(q,ht,pair_capacity=len(q))
    compact = resist.prepare_integrals_device()
    body = resist.prepare_body_loads(typed([0],wp.int32),1)
    body_origin = typed([[.25,-.125]])
    u = typed(velocity)
    skeleton = np.concatenate((us[None],coeff[0,1:]),axis=0)
    gradients = np.broadcast_to(np.array([[.25,-.125],[.5,.5]],dtype=precision),(len(q),2,2)).copy()
    affine_model = AffineResistanceMaterial(g,typed(D[None,None]),typed(skeleton[None]),velocity_degree=1)
    affine = affine_model.compile(precision=precision,device=device,search=search).prepare_device(q,ht,pair_capacity=len(q))
    fluid_grad = typed(gradients)

    distance = wp.empty_like(ht)
    normal = wp.empty_like(q)
    feature = typed([0]*len(q),wp.int32)
    solid = typed([False]*len(q),wp.bool)
    axes = np.array([[1,0],[.6,.8],[-.8,.6],[-1,0],[0,1]],dtype=precision)
    half = np.array([.6,.875,1.8,.3,2.3],dtype=precision)
    typed_axes = typed(np.pad(axes,((0,0),(0,1))),vec)
    angles,area = typed(half),wp.empty_like(ht)
    speed = wp.empty_like(ht)

    def apply():
        raw.launch()
        raw.contact_device(distance,normal,feature,solid_support=solid)
        raw.sector_area_device(typed_axes,angles,area)
        speed.zero_()
        raw.merge_directional_speed_device(typed_axes,speed)
        bound.interpolate_device(bound_values,out=bound_interpolation,status=status)
        bound.transpose_device(bound_loads,v,bound_transpose,status=status)
        batch.launch(loads=products,volumes=v,coefficient_loads=direct)
        stream.transpose_device(products,v,streamed)
        body.apply_device(body_origin,velocity=u,masses=v)
        compact.launch()
        affine.apply_device(u,v,fluid_grad)

    apply()
    with monkeypatch.context() as patch:
        block(patch,g.device,True)
        apply()
    for current in (raw,bound,batch,stream,resist,compact,body,affine):
        current.check()
    assert not resist.batch.neighbors.build_reverse and not batch.neighbors.build_reverse

    weights = np.empty((len(q),3,3))
    relative = sites.astype(float)-centre.astype(float)
    for i,(site,support) in enumerate(zip(sites,h)):
        w = 1.-oracle(float(r[0])/float(support),np.linalg.norm(relative[i])/float(support),192)
        grad = -disc_gradient(centre,r[0],site,support,192)
        first,cov = first_weights(centre,r[0],site,support,192)
        weights[i,0] = np.r_[w,grad]
        weights[i,1:,0] = relative[i]*w-first
        weights[i,1:,1:] = np.eye(2)-cov+np.outer(relative[i],grad)
    mass = weights[:,0,0]
    expected = np.einsum('naj,ac->ncj',weights,coeff[0])
    expected_load = np.einsum('naj,ncj,n->ac',weights,load,volumes)
    np.testing.assert_allclose(raw.values.numpy()[:,0],mass,rtol=budget,atol=budget)
    np.testing.assert_allclose(bound_interpolation.numpy(),raw.values.numpy()[:,:,None]*bound_values.numpy()[0],
                               rtol=budget,atol=budget)
    np.testing.assert_allclose(bound_transpose.numpy()[0],np.einsum('nk,nkc,n->c',raw.values.numpy(),bound_loads.numpy(),volumes),
                               rtol=budget,atol=budget)
    for prepared,transpose in ((batch,direct),(stream,streamed)):
        np.testing.assert_allclose(prepared.results['interpolation'].numpy(),expected[:,:,0],rtol=budget,atol=budget)
        np.testing.assert_allclose(prepared.results['gradient'].numpy()*h[:,None,None],expected[:,:,1:]*h[:,None,None],
                                   rtol=budget,atol=budget)
        np.testing.assert_allclose(transpose.numpy()[0]*h[0],expected_load*h[0],rtol=budget,atol=budget)

    gap = r[0]-np.linalg.norm(relative,axis=1)
    np.testing.assert_allclose(distance.numpy(),gap,rtol=budget,atol=budget)
    np.testing.assert_array_equal(solid.numpy(),gap<h)
    np.testing.assert_allclose(normal.numpy()[1:,:2],relative[1:]/(-np.linalg.norm(relative[1:],axis=1)[:,None]),
                               rtol=budget,atol=budget)
    exterior_area = np.array([float(a)*float(s)**2-disc_sector_area(centre,float(r[0]),p,float(s),axis,float(a),192)
                              for p,s,axis,a in zip(sites,h,axes,half)])
    np.testing.assert_allclose(area.numpy()/h**2,exterior_area/h**2,rtol=budget,atol=budget)
    projected_speed = np.zeros(len(q))
    for i,(p,s,axis) in enumerate(zip(relative,h,axes)):
        if gap[i]>=s:
            continue
        radial = np.linalg.norm(p)
        cosine = (float(r[0])**2-float(s)**2-radial**2)/(2*float(s)*radial)
        angle = np.arccos(np.clip(cosine,-1.,1.))
        direction = np.arctan2(p[1],p[0])
        extrema = np.array([direction-angle,direction+angle])
        endpoint = np.column_stack((np.cos(extrema),np.sin(extrema)))
        parallel = abs(axis@p)/radial
        projected_speed[i] = np.linalg.norm(axis) if cosine<=0. or parallel>=cosine*np.linalg.norm(axis) \
                             else np.max(abs(endpoint@axis))
    np.testing.assert_allclose(speed.numpy(),projected_speed,rtol=budget,atol=budget)

    action_density = (velocity-us) @ D.T
    reaction = volumes[:,None]*mass[:,None]*action_density
    lever = weights[:,1:,0]+(centre-body_origin.numpy()[0])*mass[:,None]
    torque = np.sum(volumes*(lever[:,0]*action_density[:,1]-lever[:,1]*action_density[:,0]))
    np.testing.assert_allclose(resist.force.numpy(),-reaction,rtol=budget,atol=budget)
    np.testing.assert_allclose(resist.power.numpy(),np.sum(reaction*(velocity-us),axis=1),rtol=budget,atol=budget)
    np.testing.assert_allclose(body.force.numpy()[0],reaction.sum(axis=0),rtol=budget,atol=budget)
    np.testing.assert_allclose(body.torque.numpy()[0],torque,rtol=budget,atol=budget)
    np.testing.assert_allclose(compact.resistance.numpy(),mass[:,None,None]*D,rtol=budget,atol=budget)
    np.testing.assert_allclose(compact.forcing.numpy(),mass[:,None]*(D@us),rtol=budget,atol=budget)

    y = weights[:,1:,0]-relative*mass[:,None]
    second = np.stack([np.eye(2)*(5./72.)*float(s)**2-second_weights(centre,r[0],p,s)
                       for p,s in zip(sites,h)])
    delta = velocity-us-relative @ skeleton[1:]
    slope = gradients-skeleton[1:].T
    stress = np.einsum('ij,nj->ni',D,mass[:,None]*delta+np.einsum('nij,nj->ni',slope,y))
    moments = np.einsum('ni,nj->nij',delta,y)+slope @ second
    gradient_load = -volumes[:,None,None]*(D @ moments)
    np.testing.assert_allclose(affine.force.numpy(),-volumes[:,None]*stress,rtol=budget,atol=budget)
    np.testing.assert_allclose(affine.gradient_load.numpy(),gradient_load,rtol=budget,atol=budget)
    np.testing.assert_allclose(affine.rhs.numpy(),mass[:,None]*(velocity@D.T)-stress,rtol=budget,atol=budget)


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('shape',('polygon','disc'))
def test_circular_exterior_group_validates_containment_and_periodicity(device,shape):
    from warpSPHBoundaries.fluxbridge import DeviceSearch, Geometry
    from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture

    def real(data):
        return wp.array(data,dtype=wp.float32,device=device)

    world = [[0.,.4],[.53,.04],[.95,.2]]
    supports = [.25]*len(world)
    radius = .65
    grid = ParticleHashFixture(world,supports,precision='float32',device=device,qmin=(-1.25,-1.25),
                               cells=(10,10),width=.25,bound=.25)
    outside = Geometry.discs(real([[0.,0.]]),real([radius]),solid='outside')
    if shape=='polygon':
        compact = Geometry.polygon(real([[[-.125,-.125],[.125,-.125]],
                                         [[.125,-.125],[.125,.125]],
                                         [[.125,.125],[-.125,.125]],
                                         [[-.125,.125],[-.125,-.125]]]))
    else:
        compact = Geometry.discs(real([[0.,0.]]),real([.125]))
    rotation = real([[.8,-.6],[.6,.8]])
    centre = real([.25,.0625])
    frames = ((outside,real([-.0625,.03125]),rotation),(compact,centre,rotation))
    periodic = wp.zeros(2,dtype=wp.bool,device=device)
    grid.periodicT = wp.zeros_like(periodic)
    search = DeviceSearch(outside,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                          cell_capacity=128,periodic=periodic,domain_max=real([1.25,1.25]),device=device)
    q = wp.array([[*row,0.] for row in world],dtype=wp.vec3,device=device)
    h = real(supports)
    direct = Evaluator(outside,(Request((0,0)),),precision='float32',device=device,
                       search=search).prepare_device(q,h,pair_capacity=24)
    direct.launch()
    direct.check()
    batch = Evaluator.prepare_framed_bodies_device(frames,(Request((0,0)),),particle_grid=grid,
        cell_width=grid.width,support_bound=grid.bound,cell_capacity=128,pair_capacity=24,
        periodic=periodic,domain_max=real([1.25,1.25]),project_gradient=True)
    batch.update_device(real(world),real(supports))
    values = batch.launch().numpy().copy()
    batch.check()
    assert values[1,0]>0. and values[2,0]==1.
    wp.copy(centre,real([.625,.125]))
    assert np.isnan(batch.launch().numpy()).all()
    with pytest.raises(ValueError,match='contained within'):
        batch.check()
    wp.copy(centre,real([.25,.0625]))
    np.testing.assert_array_equal(batch.launch().numpy(),values)
    wp.copy(periodic,wp.array([False,True],dtype=wp.bool,device=device))
    assert np.isnan(batch.launch().numpy()).all()
    with pytest.raises(NotImplementedError,match='nonperiodic'):
        batch.check()
    periodic.zero_()
    wp.copy(grid.periodicT,wp.array([True,False],dtype=wp.bool,device=device))
    assert np.isnan(direct.update_device(q,h).launch().numpy()).all()
    with pytest.raises(NotImplementedError,match='nonperiodic'):
        direct.check()
    assert np.isnan(batch.launch().numpy()).all()
    with pytest.raises(NotImplementedError,match='nonperiodic'):
        batch.check()
