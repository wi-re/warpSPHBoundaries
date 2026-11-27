"""Disc terms for the Barecasco cover axis and directional solid count."""
import numpy as np
import pytest
import warp as wp

from test_disc_frontend import inputs
from test_disc_gradient import AREA, OBLIQUE_LATTICE, RADIUS, SPACING, SUPPORT
from test_resident_search import DEVICES, TYPES, block
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.validation.disc_directional import (
    disc_cone_gradient, disc_sector_area, polygon_cone_gradient, polygon_sector_area,
)


CONE = (Request((0,0),(0,),profile='cone'),Request((0,0),(1,),profile='cone'))


def sector(batch, axes, halves):
    api = batch.evaluator.api
    device = batch.evaluator.device
    a = wp.array(np.pad(np.asarray(axes),((0,0),(0,1))),dtype=api.vec,device=device)
    h = wp.array(halves,dtype=api.real,device=device)
    out = wp.empty(len(halves),dtype=api.real,device=device)
    batch.sector_area_device(a,h,out)
    batch.check()
    return out.numpy()


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("precision,budget",TYPES)
def test_disc_cone_and_sector_sweeps(device,precision,budget):
    rotation = np.array([3.,4.])/5.
    centers = [[.125,-.25],[6.125,.25]]
    angles = np.array([0.,.15,.75,1.55,2.15,2.95,3.7,4.55,5.85])
    support = .75
    for ratio in (.125,.375,.625,.875,1.,2.,4.,16.):
        radius = ratio*support
        radial = np.r_[np.linspace(0.,ratio+1.,21),ratio,abs(ratio-1.),ratio+.999]
        q = np.vstack((centers[0]+support*radial[:,None]*rotation,
                       np.asarray(centers[1])+[0.,.2*support])).astype(precision)
        r = np.array([radius,.25],dtype=precision)
        h = np.full(len(q),support,dtype=precision)
        phase = np.resize(angles,len(q))
        axes = np.column_stack((np.cos(phase),np.sin(phase))).astype(precision)
        halves = np.resize([0.,np.pi,.04,.25,.9,1.75,2.8,.5,1.32,3.05],len(q)).astype(precision)
        axes[:2] = 0.
        c = np.asarray(centers,dtype=precision)
        geo,search,_,_,_,x,d = inputs(c,r,q,h,precision,device)
        batch = Evaluator(geo,(*CONE,AREA),precision=precision,device=device,search=search
                          ).prepare_device(x,d,pair_capacity=2*len(q))
        batch.launch()
        batch.check()
        values = batch.numpy()
        actual_area = sector(batch,axes,halves)
        expected_gradient = np.array([sum(disc_cone_gradient(ce,float(ra),p,float(z),96) for ce,ra in zip(c,r))
                                      for p,z in zip(q,h)])
        expected_area = np.array([sum(disc_sector_area(ce,float(ra),p,float(z),a,float(b),112) for ce,ra in zip(c,r))
                                  for p,z,a,b in zip(q,h,axes,halves)])
        cone_error = np.max(abs(values[:,:2]-expected_gradient)*h[:,None]/(1.+abs(expected_gradient)*h[:,None]))
        sector_error = np.max(abs(actual_area-expected_area)/h**2)
        assert cone_error <= budget,(ratio,cone_error)
        assert sector_error <= budget,(ratio,sector_error,q[np.argmax(abs(actual_area-expected_area))])
        np.testing.assert_array_equal(values[0,:2],0.)
        assert actual_area[0] == 0.
        np.testing.assert_allclose(actual_area[1],values[1,2],rtol=budget,atol=budget*support**2)
        assert not batch.pairs.capacity and not batch.work.capacity and not batch.neighbors.build_reverse

    geo,search,_,_,_,x,d = inputs([[0.,0.]],[.0625],[[.5,0.]],[1.],precision,device)
    mixed = Evaluator(geo,(*CONE,AREA),precision=precision,device=device,search=search
                      ).prepare_device(x,d,pair_capacity=1)
    mixed.launch()
    with pytest.raises(ValueError,match="0.125 <= radius/support <= 16"):
        mixed.check()

    area = Evaluator(geo,(AREA,),precision=precision,device=device,search=search
                     ).prepare_device(x,d,pair_capacity=1)
    area.launch()
    area.check()
    full = sector(area,[[0.,0.]],[np.pi])
    np.testing.assert_allclose(full,np.pi*.0625**2,rtol=budget,atol=0.)
    np.testing.assert_array_equal(full,area.numpy()[:,0])


@pytest.mark.parametrize("device",DEVICES)
@pytest.mark.parametrize("precision,budget",TYPES)
def test_resolved_disc_barecasco_cover_and_mesh(device,precision,budget,monkeypatch):
    real = getattr(wp,precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    sites = np.asarray([OBLIQUE_LATTICE,[17,0],[16,7],[14,13],[15,12]],dtype=precision)*SPACING
    assert np.all(np.linalg.norm(sites,axis=1)>RADIUS)
    supports = np.full(len(sites),SUPPORT,dtype=precision)
    half = float(np.array(np.pi/6,dtype=precision))
    geo,search,grid,_,_,q,h = inputs([[0.,0.]],[RADIUS],sites,supports,precision,device)
    ev = Evaluator(geo,(*CONE,AREA),precision=precision,device=device,search=search)
    batch = ev.prepare_device(q,h,pair_capacity=len(sites))
    batch.launch()
    batch.check()
    values = batch.numpy()
    offsets = SPACING*np.stack(np.meshgrid(np.arange(-4,5),np.arange(-4,5)),axis=-1).reshape(-1,2)
    norm = np.linalg.norm(offsets,axis=1)
    active = (norm > 0.)&(norm <= SUPPORT)
    offsets,norm = offsets[active],norm[active]
    unit = offsets/norm[:,None]
    samples = sites[:,None,:]+offsets
    # A planar free surface intersects the circular wall near its shoulder.
    # This fluid occupies x >= 13.75 dx and lies outside the obstacle.
    fluid = (np.linalg.norm(samples,axis=-1)>RADIUS)&(samples[...,0]>=13.75*SPACING)
    fluid_cover = -(fluid@unit)
    scale = (np.pi/3.)*SUPPORT**3/SPACING**2
    cover = fluid_cover-scale*values[:,:2]
    expected_gradient = np.array([disc_cone_gradient([0.,0.],RADIUS,p,SUPPORT,128) for p in sites])
    expected_cover = fluid_cover-scale*expected_gradient
    assert np.all(np.linalg.norm(expected_cover,axis=1)>.4)
    axes = (cover/np.linalg.norm(cover,axis=1)[:,None]).astype(precision)
    np.testing.assert_allclose(SUPPORT*values[:,:2],SUPPORT*expected_gradient,rtol=budget,atol=budget)
    np.testing.assert_allclose(cover,expected_cover,rtol=8*budget,atol=8*budget)
    cone_count = np.sum(fluid & (axes@unit.T >= np.cos(half)),axis=1)
    np.testing.assert_array_equal(cone_count,[7,8,7,0,1])
    expected_area = np.array([disc_sector_area([0.,0.],RADIUS,p,SUPPORT,a,half,128) for p,a in zip(sites,axes)])
    np.testing.assert_allclose(expected_area,[disc_sector_area([0.,0.],RADIUS,p,SUPPORT,a,half,64)
                                             for p,a in zip(sites,axes)],atol=1e-14,rtol=1e-12)
    dev_axes = wp.array(np.pad(axes,((0,0),(0,1))),dtype=vec,device=device)
    dev_half = wp.full(len(sites),half,dtype=real,device=device)
    out = wp.empty(len(sites),dtype=real,device=device)
    batch.sector_area_device(dev_axes,dev_half,out)
    with monkeypatch.context() as patch:
        block(patch,geo.device,True)
        batch.launch()
        batch.sector_area_device(dev_axes,dev_half,out)
    batch.check()
    area = out.numpy()
    np.testing.assert_allclose(area,expected_area,rtol=budget,atol=budget*SUPPORT**2)
    assert np.all(area[-2:] > 0.)
    count = cone_count+area/SPACING**2
    np.testing.assert_allclose(count,cone_count+expected_area/SPACING**2,rtol=budget,atol=budget)
    np.testing.assert_array_equal(count < .5,[False,False,False,True,False])

    errors = []
    for sides in (64,256,1024,4096):
        angle = np.arange(sides)*(2*np.pi/sides)
        vertices = (RADIUS*np.column_stack((np.cos(angle),np.sin(angle)))).astype(precision)
        poly_gradient = np.array([polygon_cone_gradient(vertices,p,SUPPORT) for p in sites])
        poly_areas = np.array([polygon_sector_area(vertices,p,SUPPORT,a,half) for p,a in zip(sites,axes)])
        errors.append(max(np.max(abs(poly_gradient-expected_gradient))*SUPPORT,
                          np.max(abs(poly_areas-expected_area))/SUPPORT**2))
        if precision == 'float64' or sides <= 1024:
            edges = np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
            poly = Geometry.polygon(wp.array(edges,dtype=real,device=device))
            ss = DeviceSearch(poly,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                              cell_capacity=sides*64,device=device)
            pb = Evaluator(poly,(*CONE,AREA),precision=precision,device=device,search=ss
                           ).prepare_device(q,h,pair_capacity=sides*len(sites))
            pb.launch()
            pb.check()
            np.testing.assert_allclose(pb.numpy()[:,:2]*SUPPORT,poly_gradient*SUPPORT,atol=budget,rtol=budget)
            np.testing.assert_allclose(sector(pb,axes,np.full(len(sites),half,dtype=precision)),
                                       poly_areas,atol=budget*SUPPORT**2,rtol=budget)
    assert np.all(np.array(errors[1:])<.2*np.array(errors[:-1])),errors
    assert errors[-1]<2e-6,errors
