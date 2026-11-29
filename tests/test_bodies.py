"""BodySet and Evaluator(bodies, terms): world geometry from body frames.

Fixtures are 2D walls with supports of 0.1-0.5 m. Checks are identities on
matched representable inputs: a body at the zero pose equals its geometry, a
rotated body equals the same geometry authored pre-rotated, a periodic body
equals its translate, merged bodies equal the sum of single bodies.
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from warpSPHBoundaries import Body, BodySet, Evaluator, TERMS
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.device_search import DeviceSearch
from warpSPHBoundaries.fluxbridge.evaluate import Evaluator as GeometryEvaluator

DEVICE = 'cpu'


def particles(points, support, low, high, periodic=(False, False), precision='float64'):
    from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
    real = getattr(wp, precision)
    domain = SimpleNamespace(dim=2, min=wp.array(low, dtype=real, device=DEVICE),
                             max=wp.array(high, dtype=real, device=DEVICE),
                             periodic=wp.array(periodic, dtype=bool, device=DEVICE))
    slots = makeHashMapSlots(len(points), domain, wp.full(1, support, dtype=real, device=DEVICE), device=DEVICE)
    positions = wp.array(points, dtype=real, device=DEVICE)
    supports = wp.full(len(points), support, dtype=real, device=DEVICE)
    grid = slots.update_device(positions, supports)
    return SimpleNamespace(domain=domain, slots=slots, grid=grid, positions=positions, supports=supports,
                           periodic=tuple(periodic), real=real)


def evaluate(bodies, terms, p, *, kernel='w2', actions=()):
    body_set = BodySet(bodies, domain_min=p.domain.min, domain_max=p.domain.max, periodic=p.periodic)
    ev = Evaluator(body_set, terms, kernel=kernel, particle_grid=p.grid, cell_width=p.slots.hCell,
                   support_bound=p.slots.radius, actions=actions)
    ev.update_device(p.positions, p.supports).launch().check()
    return ev


def triangle(vertices, real=wp.float64, sides=None):
    sides = None if sides is None else wp.array(sides, dtype=wp.int32, device=DEVICE)
    return fb.Geometry(wp.array([vertices], dtype=real, device=DEVICE), 2, boundary_sides=sides)


def polygon(edges, solid='inside', real=wp.float64):
    return fb.Geometry.polygon(wp.array(edges, dtype=real, device=DEVICE), solid=solid)


def disc(centre, radius, solid='inside', real=wp.float64):
    return fb.Geometry.discs(wp.array([centre], dtype=real, device=DEVICE),
                             wp.array([radius], dtype=real, device=DEVICE), solid=solid)


def square(half, centre=(0., 0.)):
    x, y = centre
    corners = [(x-half, y-half), (x+half, y-half), (x+half, y+half), (x-half, y+half)]
    return [[list(corners[k]), list(corners[(k+1) % 4])] for k in range(4)]


def geometry_values(geometry, requests, p, kernel='w2'):
    """The same terms from the per-geometry evaluator on its own search."""
    search = DeviceSearch(geometry, particle_grid=p.grid, cell_width=p.slots.hCell,
                             support_bound=p.slots.radius, device=DEVICE)
    q = wp.array([(x, y, 0.) for x, y in p.positions.numpy()], dtype=wp.vec3d, device=DEVICE)
    batch = GeometryEvaluator(geometry, requests, kernel=kernel, device=DEVICE, search=search).prepare_device(q, p.supports)
    return batch.launch().numpy()


RECTANGLE = square(.5, (.5, .5))
INSIDE = [(.05, .5), (.5, .03), (.97, .96), (.5, .5), (.93, .12)]


@pytest.mark.parametrize('kind', ['triangle', 'polygon', 'container', 'disc'])
def test_a_body_at_the_zero_pose_is_its_geometry(kind):
    """Fixed walls authored in world coordinates evaluate exactly as before (1/m terms, m^-2 Hessian)."""
    p = particles(INSIDE, .1, (-1., -1.), (2., 2.))
    make = {'triangle': lambda: triangle([[0., 0.], [1., 0.], [0., 1.]]),
            'polygon': lambda: polygon(square(.3, (.5, .5))),
            'container': lambda: polygon(RECTANGLE, 'outside'),
            'disc': lambda: disc((.5, .5), .3)}[kind]
    terms = ('occupancy', 'gradient', 'hessian')
    ev = evaluate([Body(make())], terms, p)
    expected = geometry_values(make(), ev.requests, p)
    np.testing.assert_array_equal(ev.values.numpy(), expected)
    assert ev['occupancy'].shape == (len(INSIDE),) and ev['gradient'].shape == (len(INSIDE), 2)
    np.testing.assert_array_equal(ev['gradient'].numpy(), expected[:, 1:3])


@pytest.mark.parametrize('kind', ['triangle', 'polygon', 'disc'])
def test_a_rotated_body_equals_its_world_geometry(kind):
    """Pose (c, theta) about the centre of mass; compared with the geometry written at that pose."""
    theta, centre = .7, np.array([.45, .52])
    R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    p = particles([(.4, .3), (.62, .55), (.2, .66), (.5, .5), (.8, .9)], .15, (-1., -1.), (2., 2.))
    terms = ('occupancy', 'gradient', 'first_moment_gradient', 'hessian')
    if kind == 'disc':
        local, world = disc((.1, -.05), .2), disc(tuple(centre + R @ [.1, -.05]), .2)
    elif kind == 'triangle':
        v = np.array([[-.2, -.15], [.25, -.1], [-.05, .3]])
        local, world = triangle(v.tolist()), triangle((v @ R.T + centre).tolist())
    else:
        e = np.array(square(.2))
        local, world = polygon(e.tolist()), polygon((e @ R.T + centre).tolist())
    rotated = evaluate([Body(local, centre=tuple(centre), orientation=theta)], terms, p).values.numpy()
    fixed = evaluate([Body(world)], terms, p).values.numpy()
    np.testing.assert_allclose(rotated, fixed, rtol=1e-11, atol=1e-11*np.abs(fixed).max())


def test_moving_bodies_follow_explicit_updates_only():
    """A moved body equals a body built at the new pose once the evaluator is updated."""
    p = particles([(.3, .3), (.55, .4), (.1, .2)], .2, (-1., -1.), (2., 2.))
    v = [[-.2, -.15], [.25, -.1], [-.05, .3]]
    body_set = BodySet([Body(triangle(v), centre=(.3, .3), moving=True)],
                       domain_min=p.domain.min, domain_max=p.domain.max)
    ev = Evaluator(body_set, ('occupancy', 'gradient'), particle_grid=p.grid, cell_width=p.slots.hCell,
                   support_bound=p.slots.radius)
    before = ev.update_device(p.positions, p.supports).launch().values.numpy().copy()
    pose = wp.array([[.4, .35, .5]], dtype=wp.float64, device=DEVICE)
    body_set.update_device(pose, wp.zeros((1, 3), dtype=wp.float64, device=DEVICE))
    # Launching on the moved geometry without the evaluator's update fails closed.
    assert np.isnan(ev.launch().values.numpy()).all()
    with pytest.raises(ValueError, match='status 7'):
        ev.check()
    moved =ev.update_device(p.positions, p.supports).launch().check().values.numpy()
    expected = evaluate([Body(triangle(v), centre=(.4, .35), orientation=.5)], ('occupancy', 'gradient'), p)
    np.testing.assert_array_equal(moved, expected.values.numpy())
    assert not np.array_equal(moved, before)


def test_bodies_of_one_kind_share_a_search_and_add():
    p = particles([(.3, .3), (.75, .5), (.5, .45), (1.2, .4)], .2, (-1., -1.), (2., 2.))
    a, b = square(.15, (.3, .3)), square(.1, (.8, .45))
    together = evaluate([Body(polygon(a)), Body(polygon(b))], ('occupancy', 'gradient'), p)
    assert len(together.groups) == 1
    apart = sum(evaluate([Body(polygon(e))], ('occupancy', 'gradient'), p).values.numpy() for e in (a, b))
    np.testing.assert_allclose(together.values.numpy(), apart, rtol=0, atol=1e-15)


@pytest.mark.parametrize('kind', ['triangle', 'polygon', 'disc'])
def test_a_body_across_a_periodic_seam_equals_its_translate(kind):
    """Domain [-1,1) periodic in x: whole-period images, no frame-relative queries."""
    terms = ('occupancy', 'gradient', 'hessian')
    queries = [(.95, 0.), (-.96, .05), (.86, .17), (-.88, -.12), (.2, .3)]

    def at(x0, shift):
        p = particles([((x - shift + 1.) % 2. - 1., y) for x, y in queries], .1, (-1., -1.), (1., 1.), (True, False))
        local = {'triangle': lambda: triangle([[-.2, -.15], [.25, -.1], [-.05, .3]]),
                 'polygon': lambda: polygon(square(.15)),
                 'disc': lambda: disc((0., 0.), .15)}[kind]()
        return evaluate([Body(local, centre=(x0, 0.), orientation=.3)], terms, p).values.numpy()

    seam, interior = at(1., 0.), at(.5, .5)
    assert np.abs(seam[:, 0]).max() > 0
    np.testing.assert_allclose(seam, interior, rtol=1e-11, atol=1e-11*np.abs(interior).max())


@pytest.mark.parametrize('kind', ['polygon', 'container', 'disc', 'triangle'])
def test_contact_matches_the_geometry_contact(kind):
    """Signed distance (m), normal and feature against the per-geometry contact on the same inputs."""
    p = particles(INSIDE, .1, (-1., -1.), (2., 2.))
    make = {'polygon': lambda: polygon(square(.3, (.5, .5))),
            'container': lambda: polygon(RECTANGLE, 'outside'),
            'disc': lambda: disc((.5, .5), .3),
            'triangle': lambda: triangle([[0., 0.], [1., 0.], [0., 1.]], sides=[0, 1, 2])}[kind]
    ev = evaluate([Body(make())], ('occupancy',), p, actions=('contact',))
    c = ev.contact_device()
    ev.check()
    geometry = make()
    search = DeviceSearch(geometry, particle_grid=p.grid, cell_width=p.slots.hCell,
                             support_bound=p.slots.radius, device=DEVICE)
    q = wp.array([(x, y, 0.) for x, y in INSIDE], dtype=wp.vec3d, device=DEVICE)
    batch = GeometryEvaluator(geometry, [fb.Request((0, 0))], device=DEVICE, search=search).prepare_device(q, p.supports)
    n = len(INSIDE)
    distance, normal = wp.empty(n, dtype=wp.float64, device=DEVICE), wp.empty(n, dtype=wp.vec3d, device=DEVICE)
    feature, solid = wp.empty(n, dtype=wp.int32, device=DEVICE), wp.empty(n, dtype=wp.bool, device=DEVICE)
    batch.contact_device(distance, normal, feature, solid_support=solid)
    np.testing.assert_array_equal(c.distance.numpy(), distance.numpy())
    np.testing.assert_array_equal(c.normal.numpy(), normal.numpy())
    np.testing.assert_array_equal(c.feature.numpy(), feature.numpy())
    np.testing.assert_array_equal(c.solid_support.numpy(), solid.numpy())
    assert (c.body.numpy() == 0).all() and (c.velocity.numpy() == 0).all()


def test_contact_reports_the_nearest_body_and_its_wall_velocity():
    """Two discs; wall velocity v + omega x (p - c) in m/s at the contact point."""
    points = [(.3, .0), (.75, .05), (.52, .0)]
    p = particles(points, .1, (-1., -1.), (2., 2.))
    bodies = [Body(disc((0., 0.), .2), centre=(0., 0.), moving=True), Body(disc((0., 0.), .1), centre=(1., 0.))]
    body_set = BodySet(bodies, domain_min=p.domain.min, domain_max=p.domain.max)
    ev = Evaluator(body_set, ('occupancy',), particle_grid=p.grid, cell_width=p.slots.hCell,
                   support_bound=p.slots.radius, actions=('contact',))
    body_set.update_device(wp.array([[0., 0., 0.]], dtype=wp.float64, device=DEVICE),
                           wp.array([[.1, 0., 2.]], dtype=wp.float64, device=DEVICE))
    ev.update_device(p.positions, p.supports).launch()
    c = ev.contact_device()
    ev.check()
    np.testing.assert_array_equal(c.body.numpy(), [0, 1, 0])
    np.testing.assert_allclose(c.distance.numpy(), [.1, math.hypot(.25, .05) - .1, .32], rtol=1e-15)
    # Body 0 contact points (.2,0) for both of its queries: v = (0.1, 0) + 2 * (0, 0.2).
    np.testing.assert_allclose(c.velocity.numpy()[[0, 2], :2], [[.1, .4], [.1, .4]], rtol=1e-15)
    np.testing.assert_array_equal(c.velocity.numpy()[1], [0., 0., 0.])


@pytest.mark.parametrize('kind', ['polygon', 'disc'])
def test_periodic_contact_and_sector_equal_their_translate(kind):
    queries = [(.95, 0.), (-.9, .05), (.75, .2)]
    axes = wp.array([(1., 0., 0.), (0., 1., 0.), (.6, .8, 0.)], dtype=wp.vec3d, device=DEVICE)
    halves = wp.full(3, 1., dtype=wp.float64, device=DEVICE)

    def at(x0, shift):
        p = particles([((x - shift + 1.) % 2. - 1., y) for x, y in queries], .1, (-1., -1.), (1., 1.), (True, False))
        local = polygon(square(.12)) if kind == 'polygon' else disc((0., 0.), .12)
        ev = evaluate([Body(local, centre=(x0, 0.))], ('occupancy',), p, actions=('contact', 'sector_area'))
        c = ev.contact_device()
        area = ev.sector_area_device(axes, halves, wp.empty(3, dtype=wp.float64, device=DEVICE))
        ev.check()
        return c.distance.numpy(), c.normal.numpy(), area.numpy()

    for seam, interior in zip(at(1., 0.), at(.5, .5)):
        np.testing.assert_allclose(seam, interior, rtol=1e-12, atol=1e-14)


def test_sector_matches_the_geometry_sector():
    p = particles(INSIDE, .1, (-1., -1.), (2., 2.))
    axes = wp.array([(1., 0., 0.)]*len(INSIDE), dtype=wp.vec3d, device=DEVICE)
    halves = wp.full(len(INSIDE), .8, dtype=wp.float64, device=DEVICE)
    ev = evaluate([Body(polygon(RECTANGLE, 'outside'))], ('occupancy',), p, actions=('sector_area',))
    area = ev.sector_area_device(axes, halves, wp.empty(len(INSIDE), dtype=wp.float64, device=DEVICE))
    geometry = polygon(RECTANGLE, 'outside')
    search = DeviceSearch(geometry, particle_grid=p.grid, cell_width=p.slots.hCell,
                             support_bound=p.slots.radius, device=DEVICE)
    q = wp.array([(x, y, 0.) for x, y in INSIDE], dtype=wp.vec3d, device=DEVICE)
    batch = GeometryEvaluator(geometry, [fb.Request((0, 0))], device=DEVICE, search=search).prepare_device(q, p.supports)
    expected = batch.sector_area_device(axes, halves, wp.empty(len(INSIDE), dtype=wp.float64, device=DEVICE))
    np.testing.assert_array_equal(area.numpy(), expected.numpy())


def test_adjacency_grows_like_core_particle_lists():
    """Pairs are counted and sized with Core's CapacityPolicy as particles approach the wall."""
    far = [(1.5, 1.5 + .01*k) for k in range(20)]
    near = [(.5 + .01*k, .02) for k in range(20)]
    p = particles(far, .1, (-1., -1.), (2., 2.))
    body_set = BodySet([Body(polygon(RECTANGLE, 'outside'))], domain_min=p.domain.min, domain_max=p.domain.max)
    ev = Evaluator(body_set, ('occupancy',), particle_grid=p.grid, cell_width=p.slots.hCell,
                   support_bound=p.slots.radius)
    ev.update_device(p.positions, p.supports).launch().check()
    before = ev.groups[0].batch.count
    moved = wp.array(near, dtype=wp.float64, device=DEVICE)
    p.slots.update_device(moved, p.supports)
    ev.update_device(moved, p.supports).launch().check()
    assert ev.groups[0].batch.count > before >= 0
    q = [(x, y, 0.) for x, y in near]
    p.positions = moved
    np.testing.assert_array_equal(ev['occupancy'].numpy(), geometry_values(polygon(RECTANGLE, 'outside'),
                                                                           ev.requests, p)[:, 0])
    del q


def test_terms_and_actions_are_named_and_unsupported_combinations_rejected_at_setup():
    p = particles(INSIDE, .1, (-1., -1.), (2., 2.))
    body_set = BodySet([Body(triangle([[0., 0.], [1., 0.], [0., 1.]]))], domain_min=p.domain.min,
                       domain_max=p.domain.max)
    common = dict(particle_grid=p.grid, cell_width=p.slots.hCell, support_bound=p.slots.radius)
    with pytest.raises(ValueError, match='terms'):
        Evaluator(body_set, ('density',), **common)
    with pytest.raises(ValueError, match='actions'):
        Evaluator(body_set, ('occupancy',), actions=('bounce',), **common)
    with pytest.raises(NotImplementedError, match='cubic'):
        Evaluator(body_set, ('occupancy', 'gradient'), kernel='cubic', **common)
    ev = Evaluator(body_set, ('gradient',), **common)
    with pytest.raises(KeyError, match='occupancy'):
        ev['occupancy']
    assert set(TERMS) >= {'occupancy', 'gradient', 'hessian', 'cone_gradient', 'support', 'power5_gradient',
                          'morris', 'alpha_viscosity'}


def test_a_failed_launch_raises_its_decoded_status_at_check():
    p = particles([(.3, .3)], .2, (-1., -1.), (2., 2.))
    body_set = BodySet([Body(triangle([[-.2, -.15], [.25, -.1], [-.05, .3]]), moving=True)],
                       domain_min=p.domain.min, domain_max=p.domain.max)
    ev = Evaluator(body_set, ('occupancy',), particle_grid=p.grid, cell_width=p.slots.hCell,
                   support_bound=p.slots.radius)
    body_set.update_device(wp.array([[float('nan'), 0., 0.]], dtype=wp.float64, device=DEVICE),
                           wp.zeros((1, 3), dtype=wp.float64, device=DEVICE))
    ev.update_device(p.positions, p.supports).launch()
    assert np.isnan(ev['occupancy'].numpy()).all()
    with pytest.raises(ValueError, match='status 4'):
        ev.check()


def rigid_body(kind, centre, theta):
    local = {'triangle': lambda: triangle([[-.2, -.15], [.25, -.1], [-.05, .3]], sides=[0, 1, 2]),
             'polygon': lambda: polygon(square(.15)),
             'disc': lambda: disc((.03, -.02), .15)}[kind]()
    return Body(local, centre=centre, orientation=theta)


def rigid_evaluator(kind, centre, theta, points, support=.12):
    p = particles(points, support, (-2., -2.), (2., 2.))
    ev = evaluate([rigid_body(kind, centre, theta)], ('occupancy', 'gradient', 'morris_moments'), p,
                  actions=('contact', 'rigid_gradient', 'rigid_moments', 'rigid_morris'))
    return ev


RIGID_POINTS = [(.31, .12), (.05, .27), (.22, .25), (-.1, .05), (.12, -.18), (.9, .9)]


@pytest.mark.parametrize('kind', ['triangle', 'polygon', 'disc'])
def test_rigid_gradient_rows_are_the_gradient_term_with_torque_about_the_centre(kind):
    ev = rigid_evaluator(kind, (.1, .05), .4, RIGID_POINTS)
    rows = ev.groups[0].projection
    live = rows.offsets.numpy()[-1]
    G = np.zeros((ev.n, 3))
    G[rows.queries.numpy()[:live]] = rows.coefficients.numpy()[:live]
    np.testing.assert_allclose(G[:, :2], ev['gradient'].numpy(), rtol=1e-12, atol=1e-12)
    controls = wp.array([[.3, -.2, .7]], dtype=wp.float64, device=DEVICE)
    weights = wp.array(np.linspace(-1., 1., len(RIGID_POINTS)), dtype=wp.float64, device=DEVICE)
    forward = ev.rigid_gradient_device(controls, wp.empty(len(RIGID_POINTS), dtype=wp.float64, device=DEVICE),
                                       packing=2.)
    adjoint = ev.rigid_gradient_device(weights, wp.empty((1, 3), dtype=wp.float64, device=DEVICE),
                                       packing=2., mode='transpose')
    ev.check()
    np.testing.assert_allclose(forward.numpy() @ weights.numpy(), adjoint.numpy()[0] @ controls.numpy()[0],
                               rtol=1e-13)
    np.testing.assert_allclose(forward.numpy(), 2.*G @ controls.numpy()[0], rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('kind', ['triangle', 'polygon', 'disc'])
def test_rigid_moments_rotate_with_the_configuration_and_keep_their_torques(kind):
    """Rotating body, queries and direction by phi rotates G and A; torques are invariant."""
    phi = .9
    R = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    centre, direction = np.array([.1, .05]), np.array([.2, -1.])

    def moments(rotation, theta):
        points = [tuple(rotation @ x) for x in np.array(RIGID_POINTS)]
        ev = rigid_evaluator(kind, tuple(rotation @ centre), theta, points)
        d = wp.array(rotation @ direction, dtype=wp.float64, device=DEVICE)
        out = ev.rigid_moments_device(d, wp.empty((len(points), 6), dtype=wp.float64, device=DEVICE), body=0, packing=1.)
        ev.check()
        return out.numpy()

    a, b = moments(np.eye(2), .4), moments(R, .4 + phi)
    scale = np.abs(a).max()
    for first in (0, 3):
        np.testing.assert_allclose(b[:, first:first+2], a[:, first:first+2] @ R.T, rtol=0, atol=1e-11*scale)
        np.testing.assert_allclose(b[:, first+2], a[:, first+2], rtol=0, atol=1e-11*scale)
    assert np.abs(a[:, 2]).max() > 0 and np.abs(a[:, 5]).max() > 0


@pytest.mark.parametrize('kind', ['triangle', 'polygon', 'disc'])
def test_rigid_morris_rows_contract_the_morris_moments_along_the_contact_normal(kind):
    ev = rigid_evaluator(kind, (.1, .05), .4, RIGID_POINTS)
    c = ev.contact_device()
    out = ev.rigid_morris_device(wp.empty((len(RIGID_POINTS), 5), dtype=wp.float64, device=DEVICE), body=0, packing=3.)
    ev.check()
    m, n, rows = ev['morris_moments'].numpy(), c.normal.numpy(), out.numpy()
    occupancy = ev['occupancy'].numpy()
    second = n[:, 0]**2*m[:, 3] + 2*n[:, 0]*n[:, 1]*m[:, 4] + n[:, 1]**2*m[:, 5]
    np.testing.assert_allclose(rows[:, 0], 3.*occupancy, rtol=1e-15)
    np.testing.assert_allclose(rows[:, 1], occupancy, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(rows[:, 2:4], m[:, 1:3], rtol=1e-11, atol=1e-11*np.abs(m[:, 1:3]).max())
    np.testing.assert_allclose(rows[:, 4], second, rtol=1e-11, atol=1e-11*np.abs(second).max())


def test_rigid_actions_require_wendland_c2():
    p = particles(RIGID_POINTS, .12, (-2., -2.), (2., 2.))
    body_set = BodySet([rigid_body('polygon', (0., 0.), 0.)], domain_min=p.domain.min, domain_max=p.domain.max)
    with pytest.raises(NotImplementedError, match='rigid body actions'):
        Evaluator(body_set, ('gradient',), kernel='w4', particle_grid=p.grid, cell_width=p.slots.hCell,
                  support_bound=p.slots.radius, actions=('rigid_gradient',))


def test_a_circular_cavity_with_an_inner_body_adds_and_guards_containment():
    """Taylor-Couette layout: cavity of radius 1 m and an inner disc of 0.3 m, support 0.1 m."""
    points = [(.95, 0.), (0., .35), (.6, .1), (.25, .1)]
    p = particles(points, .1, (-1.5, -1.5), (1.5, 1.5))
    shell, inner = Body(disc((0., 0.), 1., 'outside')), Body(disc((0., 0.), .3), moving=True)
    ev = evaluate([shell, inner], ('occupancy', 'gradient'), p)
    apart = sum(evaluate([b], ('occupancy', 'gradient'), p).values.numpy()
                for b in (Body(disc((0., 0.), 1., 'outside')), Body(disc((0., 0.), .3))))
    np.testing.assert_allclose(ev.values.numpy(), apart, rtol=0, atol=1e-15)
    body_set = BodySet([shell, inner], domain_min=p.domain.min, domain_max=p.domain.max)
    ev = Evaluator(body_set, ('occupancy',), particle_grid=p.grid, cell_width=p.slots.hCell,
                   support_bound=p.slots.radius)
    body_set.update_device(wp.array([[.8, 0., 0.]], dtype=wp.float64, device=DEVICE),
                           wp.zeros((1, 3), dtype=wp.float64, device=DEVICE))
    ev.update_device(p.positions, p.supports).launch()
    with pytest.raises(ValueError, match='status 11'):
        ev.check()


def test_a_spanning_channel_tile_is_uniform_along_its_periodic_axis():
    """Plates y=0 and y=1 m in a 2 m periodic domain; support 0.1 m; values independent of x."""
    L, W, half = 2., 1., 1.
    edges = [[[-half, 0.], [half, 0.]], [[half, 0.], [half, W]], [[half, W], [-half, W]], [[-half, W], [-half, 0.]]]
    xs = [0., .03, 1., 1.97, 1.999]
    points = [(x, .04) for x in xs] + [(x, .97) for x in xs]
    p = particles(points, .1, (0., -1.), (L, 2.), (True, False))
    tile = fb.Geometry.polygon(wp.array(edges, dtype=wp.float64, device=DEVICE), solid='outside',
                               periodic_seams=wp.array([[1, 3]], dtype=wp.int32, device=DEVICE))
    ev = evaluate([Body(tile, centre=(half, 0.))], ('occupancy', 'gradient', 'hessian'), p, actions=('contact',))
    c = ev.contact_device()
    ev.check()
    values = ev.values.numpy()
    for rows in (slice(0, 5), slice(5, 10)):
        np.testing.assert_allclose(values[rows], np.broadcast_to(values[rows][0], values[rows].shape),
                                   rtol=0, atol=1e-12*np.abs(values).max())
        np.testing.assert_allclose(c.distance.numpy()[rows], c.distance.numpy()[rows][0], rtol=1e-13)
    assert 0 < values[0, 0] < .5 and values[0, 2] < 0 < values[5, 2]
    np.testing.assert_allclose(c.distance.numpy(), [.04]*5 + [.03]*5, rtol=1e-12)


def test_positive_affine_pressure_is_offered_for_one_polygon_container():
    p = particles(INSIDE, .1, (-1., -1.), (2., 2.))
    ev = evaluate([Body(polygon(RECTANGLE, 'outside'))], ('gradient', 'first_moment_gradient'), p)
    hooks = ev.positive_affine()
    assert hooks.edges.shape == (4, 2, 2) and hooks.plan is not None
    with pytest.raises(NotImplementedError, match='polygon container'):
        evaluate([Body(triangle([[0., 0.], [1., 0.], [0., 1.]]))], ('gradient',), p).positive_affine()


@pytest.fixture(params=['cpu', pytest.param('cuda:0', marks=pytest.mark.skipif(
    not wp.is_cuda_available(), reason='CUDA unavailable'))])
def action_device(request, monkeypatch):
    monkeypatch.setitem(globals(), 'DEVICE', request.param)
    return request.param


def test_channel_and_obstacle_terms_are_independent_of_body_order(action_device):
    p = particles([(.2, .04), (.75, .5), (.75, .67)], .1, (0., -1.), (2., 2.), (True, False))
    points = [(-1., 0.), (1., 0.), (1., 1.), (-1., 1.)]
    edges = wp.array([[points[i], points[(i+1) % 4]] for i in range(4)], dtype=p.real, device=DEVICE)
    tile = Body(fb.Geometry.polygon(edges, solid='outside', periodic_seams=wp.array([[1, 3]], dtype=int,
                device=DEVICE)), centre=(1., 0.))
    obstacle = Body(disc((0., 0.), .15), centre=(.75, .5))
    terms = ('occupancy', 'gradient')
    expected = sum(evaluate([b], terms, p).values.numpy() for b in (tile, obstacle))
    for bodies in ([tile, obstacle], [obstacle, tile]):
        ev = evaluate(bodies, terms, p, actions=('contact',))
        np.testing.assert_allclose(ev.values.numpy(), expected, atol=1e-14)
        contact = ev.contact_device()
        ev.check()
        tile_id = int(bodies[0] is obstacle)
        np.testing.assert_array_equal(contact.body.numpy(), [tile_id, 1-tile_id, 1-tile_id])


@pytest.mark.parametrize('kind', ['polygon', 'triangles'])
def test_nearest_spanning_tile_and_equal_distance_tie(action_device, kind):
    p = particles([(.25, -.125), (1.75, .4375), (0., .125), (0., -.4375)], .125,
                  (0., -1.), (2., 1.), (True, False))
    bands = []
    for lo, hi in ((-.5, -.25), (.5, .75)):
        corners = [(-1., lo), (1., lo), (1., hi), (-1., hi)]
        seams = wp.array([[1, 3]], dtype=int, device=DEVICE)
        if kind == 'polygon':
            edges = wp.array([[corners[i], corners[(i+1) % 4]] for i in range(4)], dtype=p.real, device=DEVICE)
            tile = fb.Geometry.polygon(edges, periodic_seams=seams)
        else:
            a, b, c, d = corners
            triangles = wp.array([[a,b,c], [a,c,d]], dtype=p.real, device=DEVICE)
            sides = wp.array([0,1,4,5], dtype=int, device=DEVICE)
            tile = fb.Geometry(triangles, 2, boundary_sides=sides, periodic_seams=seams)
        bands.append(Body(tile, centre=(1., 0.)))
    for bodies in (bands, bands[::-1]):
        ev = evaluate(bodies, ('occupancy',), p, actions=('contact',))
        contact = ev.contact_device()
        ev.check()
        first = int(bodies[0] is bands[1])
        np.testing.assert_array_equal(contact.body.numpy(), [first, 1-first, 0, first])
        np.testing.assert_allclose(contact.distance.numpy(), [.125, .0625, .375, -.0625])
        np.testing.assert_array_equal(contact.feature.numpy(), [2, 0, 0 if first else 2, 0])


def test_container_rigid_actions_integrate_exterior(action_device):
    p = particles([(.5, .04), (.5, .5), (.5, -.04)], .1, (-1., -1.), (2., 2.))
    ev = evaluate([Body(polygon(RECTANGLE, 'outside'))],
                  ('occupancy', 'gradient', 'first_moment_gradient', 'morris_moments'), p,
                  actions=('rigid_moments', 'rigid_gradient', 'rigid_morris', 'contact'))
    controls = wp.array([[0., 1., 0.]], dtype=p.real, device=DEVICE)
    out = wp.empty(ev.n, dtype=p.real, device=DEVICE)
    ev.rigid_gradient_device(controls, out, packing=1.)
    np.testing.assert_allclose(out.numpy(), ev['gradient'].numpy()[:, 1], atol=1e-13)
    direction = wp.array([.2, 1.], dtype=p.real, device=DEVICE)
    rows = wp.empty((ev.n, 6), dtype=p.real, device=DEVICE)
    ev.rigid_moments_device(direction, rows, body=0, packing=1.)
    moment = ev['first_moment_gradient'].numpy().reshape(-1, 2, 2)
    np.testing.assert_allclose(rows.numpy()[:, 3:5], direction.numpy() @ moment, atol=1e-13)
    normals = ev.contact_device().normal.numpy()[:, :2]
    morris = wp.empty((ev.n, 5), dtype=p.real, device=DEVICE)
    ev.rigid_morris_device(morris, body=0, packing=1.)
    m = ev['morris_moments'].numpy()
    expected = np.column_stack((ev['occupancy'].numpy(), m[:, 1:3],
                                normals[:, 0]**2*m[:, 3]+2*normals.prod(axis=1)*m[:, 4]+normals[:, 1]**2*m[:, 5]))
    np.testing.assert_allclose(morris.numpy()[:, 1:], expected, rtol=1e-12, atol=1e-12)
    ev.check()


def _unit_pressure(hooks):
    Plan, positive = hooks.Plan, hooks.positive_gradient

    @wp.kernel(module='unique', enable_backward=False)
    def sample(edges: wp.array3d(dtype=wp.float64), plan: Plan, out: wp.array(dtype=wp.vec3d)):
        out[0] = positive(wp.vec3d(wp.float64(.5), wp.float64(.04), wp.float64(0)), wp.float64(.1),
                          edges, plan, wp.float64(1), wp.vec3d(wp.float64(0)))
    return sample


def test_clipped_pressure_has_its_own_plan(action_device):
    p = particles([(.5, .04)], .1, (-1., -1.), (2., 2.))
    body = Body(polygon(RECTANGLE, 'outside'))
    expected = evaluate([body], ('gradient',), p)['gradient'].numpy()
    for names in [('occupancy',), ('first_moment_gradient', 'gradient')]:
        hooks = evaluate([body], names, p).positive_affine()
        out = wp.empty(1, dtype=wp.vec3d, device=DEVICE)
        wp.launch(_unit_pressure(hooks), 1, [hooks.edges, hooks.plan, out], device=DEVICE)
        np.testing.assert_allclose(out.numpy()[:, :2], expected, atol=1e-13)


def test_contact_and_projection_require_current_inputs(action_device):
    p = particles([(.16, 0.)], .125, (-1., -1.), (1., 1.))
    bodies = [Body(disc((0., 0.), .15), moving=True), Body(disc((0., 0.), .15), centre=(.34, 0.))]
    ev = evaluate(bodies, ('occupancy',), p, actions=('contact', 'rigid_gradient', 'rigid_morris', 'directional_speed'))
    rows = wp.empty((1, 5), dtype=p.real, device=DEVICE)
    with pytest.raises(RuntimeError, match='contact_device'):
        ev.rigid_morris_device(rows, body=0, packing=1.)
    assert ev.contact_device().body.numpy()[0] == 0
    ev.bodies.update_device(wp.array([[-.6, 0., 0.]], dtype=p.real, device=DEVICE),
                            wp.zeros((1, 3), dtype=p.real, device=DEVICE))
    out = wp.zeros(1, dtype=p.real, device=DEVICE)
    with pytest.raises(RuntimeError, match='body poses changed'):
        ev.rigid_gradient_device(wp.zeros((2, 3), dtype=p.real, device=DEVICE), out, packing=1.)
    ev.update_device(p.positions, p.supports).launch()
    axes = wp.array([[-1., 0., 0.]], dtype=wp.vec3d, device=DEVICE)
    with pytest.raises(RuntimeError, match='contact_device'):
        ev.directional_speed_device(axes, out)
    assert ev.contact_device().body.numpy()[0] == 1
    ev.rigid_morris_device(rows, body=1, packing=1.)
    assert rows.numpy()[0, 0] > 0
    ev.check()


def test_contact_winding_and_sector_share_translated_periodic_images(action_device):
    p = particles([(.03, 0.), (.16, 0.)], .125, (-1., -1.), (1., 1.), (True, False))
    def sample(shift):
        ev = evaluate([Body(polygon(square(.15, (shift, 0.))))], ('occupancy', 'gradient'), p,
                      actions=('contact', 'sector_area', 'rigid_moments'))
        c = ev.contact_device()
        sector = wp.empty(2, dtype=p.real, device=DEVICE)
        ev.sector_area_device(wp.array([[-1., 0., 0.]]*2, dtype=wp.vec3d, device=DEVICE),
                              wp.full(2, .5, dtype=p.real, device=DEVICE), sector)
        direction = wp.array([1., 0.], dtype=p.real, device=DEVICE)
        moments = wp.empty((2, 6), dtype=p.real, device=DEVICE)
        ev.rigid_moments_device(direction, moments, body=0, packing=1.)
        ev.check()
        return np.column_stack((ev.values.numpy(), c.distance.numpy(), c.image.numpy()[:, 0]+shift,
                                sector.numpy(), moments.numpy()[:, 3:5]))
    for shift in (4., -6.):
        np.testing.assert_allclose(sample(shift), sample(0.), rtol=1e-12, atol=1e-13)


def test_wall_and_grid_must_have_the_same_periodic_domain():
    p = particles([(.98, 0.)], .125, (-1., -1.), (1., 1.), (True, False))
    for high, periodic in [((3., 1.), (True, False)), ((1., 1.), (False, False))]:
        bodies = BodySet([Body(disc((0., 0.), .125), centre=(-.95, 0.))], domain_min=p.domain.min,
                         domain_max=wp.array(high, dtype=p.real, device=DEVICE), periodic=periodic)
        ev = Evaluator(bodies, ('occupancy',), particle_grid=p.grid, cell_width=p.slots.hCell, support_bound=p.slots.radius)
        ev.update_device(p.positions, p.supports).launch()
        assert np.isnan(ev['occupancy'].numpy()).all()
        with pytest.raises(ValueError, match='status 5'):
            ev.check()


def test_cavity_requires_bounded_inner_solids_and_reports_disc_domain():
    p = particles([(.997, 0.)], .05, (-2., -2.), (2., 2.))
    outer = Body(disc((0., 0.), 1., 'outside'))
    for inner in (disc((0., 0.), .4, 'outside'), polygon(square(.3), 'outside')):
        with pytest.raises(ValueError, match='bounded inner solids'):
            BodySet([outer, Body(inner)], domain_min=p.domain.min, domain_max=p.domain.max)
    with pytest.raises(ValueError, match='radius/support'):
        evaluate([Body(disc((0., 0.), 1.))], ('occupancy',), p)


def test_invalid_pose_recovers_and_sector_rejects_overlapping_output():
    p = particles([(.16, 0.)], .125, (-1., -1.), (1., 1.))
    ev = evaluate([Body(disc((0., 0.), .15), moving=True)], ('occupancy',), p, actions=('sector_area',))
    pose = wp.zeros((1, 3), dtype=p.real, device=DEVICE)
    ev.bodies.update_device(pose, wp.array([[float('nan'), 0., 0.]], dtype=p.real, device=DEVICE))
    ev.update_device(p.positions, p.supports).launch()
    # Repair before check: the failed launch still belongs to the current step.
    ev.bodies.update_device(pose, pose)
    ev.update_device(p.positions, p.supports).launch()
    with pytest.raises(ValueError, match='status 4'):
        ev.check()
    ev.launch().check()
    half = wp.array([.5], dtype=p.real, device=DEVICE)
    with pytest.raises(ValueError, match='overlap'):
        ev.sector_area_device(wp.array([[-1., 0., 0.]], dtype=wp.vec3d, device=DEVICE), half, half)
    assert half.numpy()[0] == .5
    bodies = BodySet([Body(triangle([[0., 0.], [1., 0.], [0., 1.]]))],
                     domain_min=p.domain.min, domain_max=p.domain.max)
    with pytest.raises(NotImplementedError, match='boundary_sides'):
        Evaluator(bodies, ('occupancy',), actions=('contact',), particle_grid=p.grid,
                  cell_width=p.slots.hCell, support_bound=p.slots.radius)


@pytest.mark.parametrize('precision', ['float32', 'float64'])
def test_projection_csr_tracks_live_query_body_rows(action_device, precision):
    # Two nearby solids, fourteen distant ones. Several element pairs in a
    # polygon belong to the same body. Use independent single-body gradients
    # as the matrix reference for the three physical contractions.
    points = [(.20, .015), (.19, .025)] + [(1., .8)]*62
    p = particles(points, .125, (-2., -2.), (6., 2.), precision=precision)
    near = [Body(polygon(square(.09), real=p.real), centre=(.1, .0)),
            Body(disc((0., 0.), .09, real=p.real), centre=(.32, .04))]
    distant = [Body(disc((0., 0.), .04, real=p.real), centre=(2.+.2*i, 0.)) for i in range(14)]
    ev = evaluate([*near, *distant], ('gradient',), p, actions=('rigid_gradient',))
    dtype = np.float32 if precision == 'float32' else np.float64
    matrix = np.zeros((ev.n, len(near)+len(distant), 3), dtype=dtype)
    for i, body in enumerate(near):
        g = evaluate([body], ('gradient',), p)['gradient'].numpy()
        lever = np.asarray(points, dtype=dtype) - np.asarray(body.centre, dtype=dtype)
        matrix[:, i, :2] = g
        matrix[:, i, 2] = lever[:, 0]*g[:, 1] - lever[:, 1]*g[:, 0]
    controls = np.arange(48, dtype=dtype).reshape(16, 3) / 48
    weights = np.linspace(-1., 1., ev.n, dtype=dtype)
    out = wp.empty(ev.n, dtype=p.real, device=DEVICE)
    forces = wp.empty((16, 3), dtype=p.real, device=DEVICE)
    tol = 2e-5 if precision == 'float32' else 1e-12
    u = wp.array(controls, dtype=p.real, device=DEVICE)
    ev.rigid_gradient_device(u, out, packing=2.)
    np.testing.assert_allclose(out.numpy(), np.sum(2*matrix*controls, axis=(1, 2)), rtol=tol, atol=tol)
    ev.rigid_gradient_device(u, out, mode='quadratic', packing=2.)
    np.testing.assert_allclose(out.numpy(), np.sum((2*matrix)**2*controls, axis=(1, 2)), rtol=tol, atol=tol)
    ev.rigid_gradient_device(wp.array(weights, dtype=p.real, device=DEVICE), forces, mode='transpose', packing=2.)
    np.testing.assert_allclose(forces.numpy(), np.einsum('ijk,i->jk', 2*matrix, weights), rtol=tol, atol=tol)
    ev.check()
    def capacities():
        return [(int(item.projection.offsets.numpy()[-1]), item.projection.capacity) for item in ev.groups]
    initial = capacities()
    assert [n for n, _ in initial] == [2, 2]
    for count, (n, cap) in enumerate(initial):
        assert cap == ev.groups[count].search.capacity_policy.capacityFor(n)
    for near_count in (64, 0, 2):
        q = wp.array([points[0]]*near_count+[points[-1]]*(64-near_count), dtype=p.real, device=DEVICE)
        p.slots.update_device(q, p.supports)
        ev.update_device(q, p.supports).launch().check()
        assert [n for n, _ in capacities()] == [near_count]*2
        ev.rigid_gradient_device(u, out, packing=2.)
        np.testing.assert_allclose(out.numpy()[:near_count], (2*matrix[0]*controls).sum(), atol=tol, rtol=tol)
        assert not np.any(out.numpy()[near_count:])
        ev.check()
    assert capacities() == initial
    weights[1] = np.nan
    ev.rigid_gradient_device(wp.array(weights, dtype=p.real, device=DEVICE), forces, mode='transpose', packing=1.)
    with pytest.raises(ValueError, match='nonfinite'):
        ev.check()
    assert np.isnan(forces.numpy()).all()


def test_transpose_checks_the_final_sum_of_finite_lane_contributions(action_device):
    points = [(.14, 0.)]*2
    p = particles(points, .125, (-1., -1.), (1., 1.))
    ev = evaluate([Body(disc((0., 0.), .15))], ('gradient',), p, actions=('rigid_gradient',))
    gx = abs(ev['gradient'].numpy()[0, 0])
    weight = (.625*np.finfo(np.float64).max)/gx
    assert np.isfinite(weight*gx)
    out = wp.empty((1, 3), dtype=p.real, device=DEVICE)
    ev.rigid_gradient_device(wp.full(2, weight, dtype=p.real, device=DEVICE), out, packing=1., mode='transpose')
    with pytest.raises(ValueError, match='nonfinite'):
        ev.check()
    assert np.isnan(out.numpy()).all()


def test_separated_authored_images_share_a_periodic_search(action_device):
    p = particles([(-.375, .015625), (.375, .015625)], .125, (-1., -1.), (1., 1.), (True, False))
    def result(left, right):
        walls = [Body(polygon(square(.0625, (x, 0.)))) for x in (left, right)]
        ev = evaluate(walls, ('occupancy', 'gradient'), p, actions=('contact',))
        c = ev.contact_device()
        ev.check()
        return np.column_stack((ev.values.numpy(), c.distance.numpy(), c.body.numpy()))
    np.testing.assert_allclose(result(-.375-2048., .375+4096.), result(-.375, .375), atol=1e-12)


def test_velocity_update_keeps_terms_and_moves_contact_velocity():
    p = particles([(.16, 0.)], .125, (-1., -1.), (1., 1.))
    ev = evaluate([Body(disc((0., 0.), .15), moving=True)], ('occupancy',), p, actions=('contact',))
    before = ev['occupancy'].numpy().copy()
    revision = ev.bodies.revision
    ev.bodies.update_velocities_device(wp.array([[.5, -.25, 2.]], dtype=wp.float64, device=DEVICE))
    assert ev.bodies.revision == revision
    contact = ev.contact_device()
    ev.check()
    # v + omega x (p - c) at the contact point (0.15, 0).
    np.testing.assert_allclose(contact.velocity.numpy()[0, :2], [.5, -.25 + 2.*.15], rtol=1e-15, atol=1e-15)
    np.testing.assert_array_equal(ev['occupancy'].numpy(), before)
    with pytest.raises(ValueError, match='no moving bodies'):
        BodySet([Body(disc((0., 0.), .15))], domain_min=p.domain.min,
                domain_max=p.domain.max).update_velocities_device(wp.zeros((0, 3), dtype=wp.float64, device=DEVICE))
