"""Inspect and run the periodic hydrostatic tank with an open surface."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import warp as wp
from bench_continuity_wall import _channel
from warpSPH.caseUtils.weaklyCompressible import alignInteriorDomainToLattice
from warpSPH.cases.common.plotting import Field, particlePlot
from warpSPH.cases.freeSurface.dambreak import dambreakCase
from warpSPH.configurations.region import BCType, RegionType
from warpSPH.configurations.rigidBody import RigidBody
from warpSPH.enumTypes import PressureForceScheme
from warpSPH.initializers import initializeWeaklyCompressibleSimulation
from warpSPH.modules.eos import weaklyCompressibleEOS
from warpSPH.modules.pressure import computePressureForceSurfaceAware
from warpSPH.modules.pressure.elementWall import pressureWallAcceleration
from warpSPH.modules.pressure.wp_surfaceAware import computePressureSurfaceAwareWarp
from warpSPH.rigidBody import attachRigidBodies, withRoster
from warpSPH.runner import CaseSpec, run, runner
from warpSPH.runner.runner import prepareContext
from warpSPH.schemes.weaklyCompressible import deltaSPH
from warpSPHCore import GradientScheme, OperationDirection, OperationProperties, ParticleType, SupportScheme, WarpOperation, warpOperation
from warpSPHCore.linalg.pinv import applyPinv
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.edges.occupancy import segment_occupancy_flux
from warpSPHBoundaries.fluxbridge.types.geometry import vec2
from warpSPHBoundaries.fluxbridge.types.interactions import ElementInteraction


@wp.func
def _wall_mass(rows: fb.InteractionRows, particle: int, hit: ElementInteraction, kernel: int):
    if rows.points.shape[1] == 1:
        return fb.kernel_occupancy(rows, particle, hit, kernel)
    # For an exterior query the winding number vanishes.
    edge = int(hit.element)
    return -segment_occupancy_flux(hit.query, rows.points[edge, 0], rows.points[edge, 1],
                                   rows.supports[particle], kernel)


@wp.kernel(enable_backward=False)
def _wall_moments(rows: fb.InteractionRows, kinds: wp.array(dtype=wp.int32), kernel: int,
                  mass: wp.array(dtype=scalar_t), gradient: wp.array(dtype=vec2),
                  overlaps: wp.array(dtype=wp.bool)):
    particle = wp.tid()
    if kinds[particle] != wp.static(ParticleType.Fluid.value):
        return
    total = scalar_t(0)
    grad = vec2(scalar_t(0))
    active = bool(False)
    for candidate in range(fb.interaction_count(rows, particle)):
        hit = fb.element_interaction(rows, particle, candidate)
        if hit.active:
            active = True
            total += _wall_mass(rows, particle, hit, kernel)
            if gradient.shape[0]:
                grad += fb.kernel_gradient(rows, particle, hit, kernel)
    mass[particle] = total
    if gradient.shape[0]:
        gradient[particle] = grad
    if overlaps.shape[0]:
        overlaps[particle] = active


@wp.kernel(enable_backward=False)
def _affine_pressure_increment(rows: fb.InteractionRows, pressure_gradients: wp.array(dtype=vec2),
                               densities: wp.array(dtype=scalar_t), kernel: wp.int32,
                               acceleration: wp.array(dtype=vec2)):
    """Integrate the pressure increment about the contact, for exterior polygon or C2 disc queries."""
    particle = wp.tid()
    gradient = pressure_gradients[particle]
    total = vec2(scalar_t(0))
    count = fb.interaction_count(rows, particle)
    first = int(0)
    while first < count:
        contact = fb.body_contact(rows, particle, first)
        contact_increment = wp.dot(gradient, contact.offset)
        for candidate in range(first, int(contact.end)):
            hit = fb.element_interaction(rows, particle, candidate)
            if hit.active:
                occupancy = _wall_mass(rows, particle, hit, kernel)
                trace = fb.kernel_affine_trace(rows, particle, hit, kernel)
                relative_trace = wp.transpose(trace) * gradient - contact_increment * fb.kernel_gradient(
                    rows, particle, hit, kernel)
                total += relative_trace + occupancy * gradient
        first = int(contact.end)
    acceleration[particle] = -total / densities[particle]


def configure(ctx):
    dambreakCase.configureScheme(ctx)
    domain = ctx.config.domain
    domain.periodic[1] = False
    alignInteriorDomainToLattice(domain, ctx.scratch['interiorDomain'], ctx.config.dx)


def attach_floor(ctx, state, *, offset_dx=0., square_side=0.):
    """Append the stationary polygon at the physical floor to this state's roster."""
    if square_side:
        from warpSPH.caseUtils.attachedBoundary import floorAttachedPolygon
        half = square_side / 2
        roof = -1 + square_side
        corners = [(-half, -1), (half, -1), (half, roof), (-half, roof)]
        outline = floorAttachedPolygon((-2, -1), (2, 1), corners)
        if outline is None:
            raise ValueError('Square must fit inside the open tank')
        # Omit the two sides and lid of the helper's closed tank. Reverse
        # the exposed polyline so that the solid stays on its left.
        edges = []
        exposed = outline[:-2]
        for a, b in zip(exposed[:-1], exposed[1:]):
            n = max(1, round(max(abs(b - a)) / (2 * ctx.config.dx)))
            t = torch.arange(n + 1, device=state.positions.device, dtype=state.positions.dtype)[:, None] / n
            nodes = state.positions.new_tensor(a) + t * state.positions.new_tensor(b - a)
            edges.append(torch.stack((nodes[1:], nodes[:-1]), dim=1))
        geometry = fb.Discretization('polygons', torch.cat(edges))
    else:
        _, strips, _ = _channel(ctx.config.dx, state.positions.dtype, state.positions.device, 'polygons')
        geometry = strips[0].discretization
    floor = RigidBody(
        mass=None, inertia=None, sdf=None, kind=BCType.noSlip, discretization=geometry,
        particlePositions=None, particleVelocities=None, particleMasses=None, particleUIDs=None,
        particleIndices=None, particleBoundaryDistances=None, particleBoundaryNormals=None,
        ghostParticlePositions=None, ghostParticleIndices=None, ghostParticleUIDs=None,
        ghostParticleBoundaryDistances=None, ghostParticleBoundaryNormals=None,
    )
    pose = state.positions.new_zeros((1, 3))
    pose[0, 1] = ctx.scratch['interiorDomain'].min[1] + 1 + offset_dx * ctx.config.dx
    floor.bodyID = len(state.rigidBodies)
    zero = torch.zeros_like(pose)

    def append(prior, value):
        return value if prior is None else torch.cat((prior, value))

    return withRoster(state, (*state.rigidBodies, floor), bodyPoses=append(state.bodyPoses, pose),
                      bodyVelocities=append(state.bodyVelocities, zero),
                      bodyAccelerations=append(state.bodyAccelerations, zero))


def _jittered_positions(ctx, state, sigma, seed):
    from warpSPH.modules.noise.shuffleParticles import shuffleParticles
    generator = torch.Generator(device=state.positions.device).manual_seed(seed)
    return shuffleParticles(state, ctx.config, ctx.schemeConfig, shiftIters=0,
                            jitterAmount=sigma, generator=generator)


def floor_system(ctx, *, offset_dx=0., square_side=0., position_jitter=0., jitter_seed=42):
    dambreakCase.buildSystem(ctx)
    fluid, = (region for region in ctx.schemeConfig.regions if region.type == RegionType.Fluid)
    ctx.schemeConfig.regions = [fluid]
    system = initializeWeaklyCompressibleSimulation(
        [fluid], ctx.config, ctx.schemeConfig, ctx.SimulationSystem, ctx.SimulationState, verbose=False,
    )
    if square_side:
        from warpSPH.cases.common.weaklyCompressible import buildRegionSystem, shapeSdf
        half = square_side / 2
        floor = ctx.scratch['interiorDomain'].min[1] + offset_dx * ctx.config.dx
        centre = torch.stack((torch.zeros_like(floor), floor + half))
        solid = shapeSdf('box', [half, half], offset=centre)
        if position_jitter:
            # Sample noise on the full lattice so surviving particles get
            # exactly the same displacements as in the flat-floor control.
            positions = _jittered_positions(ctx, system.state, position_jitter, jitter_seed)
            fluid.particles = fluid.particles._replace(positions=positions)
        system = buildRegionSystem(ctx, [fluid], solidSdfs=[solid])
    system.state = attach_floor(ctx, system.state, offset_dx=offset_dx, square_side=square_side)
    return system


def inspect_sampling(ctx, system):
    state = system.state
    interior = ctx.scratch['interiorDomain']
    sampling = dict(positions=state.positions.cpu(), kinds=state.kinds.cpu(),
                    floor=float(interior.min[1]), roof=float(interior.max[1]), dx=ctx.config.dx)
    fluid_y = sampling['positions'][sampling['kinds'] == ParticleType.Fluid.value, 1]
    receipt = dict(periodic=ctx.config.domain.periodic.tolist(),
                   surface_detection=ctx.schemeConfig.surfaceDetectionConfig.active,
                   gravity=ctx.schemeConfig.gravityConfig.active,
                   floor=sampling['floor'], roof=sampling['roof'],
                   fluid_top=float(fluid_y.max()))
    for part, kind in (('sampled', ParticleType.Boundary), ('ghost', ParticleType.Ghost)):
        y = sampling['positions'][sampling['kinds'] == kind.value, 1]
        levels, counts = torch.unique(y, return_counts=True)
        receipt[part] = dict(levels=levels.tolist(), counts=counts.tolist(), n=len(y))
    return sampling, receipt


def plot_sampling(output, roofed, open_top):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.3, 5), sharex=True, sharey=True, layout='constrained')
    fig.suptitle('Actual startup particle positions at the tank walls', fontweight='bold')
    panels = ((roofed, 'floor', 'Roofed case · floor'), (roofed, 'roof', 'Roofed case · roof'),
              (open_top, 'floor', 'Open surface case · floor'))
    for axis, (sampling, wall, title) in zip(axes, panels, strict=True):
        positions = sampling['positions'].clone()
        positions[:, 1] -= sampling[wall]
        positions /= sampling['dx']
        visible = (positions[:, 0].abs() <= 5) & (positions[:, 1].abs() <= 8)
        for kind, label, color, marker, size in (
            (ParticleType.Fluid, 'Fluid', '#303744', '.', 11),
            (ParticleType.Boundary, 'Sampled wall', '#226b91', 'o', 18),
            (ParticleType.Ghost, 'mDBC ghost', '#c74e18', 'o', 32),
        ):
            points = positions[visible & (sampling['kinds'] == kind.value)]
            face = 'none' if kind == ParticleType.Ghost else color
            axis.scatter(*points.T.numpy(), s=size, marker=marker, facecolors=face, edgecolors=color,
                         label=label, linewidths=.9)
        axis.axhline(0, linewidth=1.15, color='#626e7c')
        axis.set(title=title, xlabel='Horizontal offset / Δx', xlim=(-5.5, 5.5),
                 ylim=(-8.2, 8.2), aspect='equal', yticks=range(-8, 9, 2))
        axis.grid(alpha=.18)
        axis.set_axisbelow(True)
    axes[0].set_ylabel('Height relative to wall / Δx')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=3, frameon=False)
    fig.savefig(output / 'wall-sampling.png', dpi=175)
    plt.close(fig)


def tank_case(output, *, shifting=False):
    case = replace(dambreakCase, configureScheme=configure)
    base = CaseSpec(caseName=case.name, scheme=case.scheme, params=dict(case.params)).merged(**case.defaults)
    spec = base.merged(
        device='cuda:0', cudaGraph=False, nx=128, L=2., nSteps=1, show=False,
        plot=True, video=True, progress=True, quiet=True, exportRoot=str(output / 'open-top'),
        schemeOverrides={'mdbcNoPenShiftMode': 'off'},
        params=dict(W=4., band=5, fillRatio=.5, fluidWidth=1., semiPeriodic=True, fullyPeriodic=False,
                    alignBoundaryLattice=False, hydrostaticInit=True, machTarget=.1,
                    enableFreestream=False, enableNoise=False, enableKolmogorovForcing=False,
                    obstacleActive=False, disableGravity=False, wallBC='noSlip', shifting=shifting),
    )
    return case, spec


def check(output):
    output.mkdir(parents=True, exist_ok=True)
    case, spec = tank_case(output)
    instances = {'roofed': spec.merged(params={'fillRatio': 1.}), 'open_top': spec}
    sampling, receipt = {}, {}
    for name, settings in instances.items():
        ctx = prepareContext(case, settings)
        sampling[name], receipt[name] = inspect_sampling(ctx, case.buildSystem(ctx))
        torch.save(sampling[name], output / f'{name}-initial-sampling.pt')

    try:
        run(replace(case, buildSystem=floor_system), spec)
    except NotImplementedError as error:
        receipt['open_top']['setup_rejection'] = str(error)
    else:
        receipt['open_top']['setup_rejection'] = None
    (output / 'sampling.json').write_text(json.dumps(receipt, indent=2))
    plot_sampling(output, **sampling)
    print(json.dumps(receipt, indent=2), flush=True)


def _floor_normalization_inputs(stage, floor):
    state, config, scheme = (stage[key] for key in ('currentState', 'config', 'schemeConfig'))
    fluid = state.kinds == ParticleType.Fluid.value
    gap = state.positions[:, 1] - floor
    band = fluid & (gap < state.supports)
    if (scheme.pressureForceTerm != PressureForceScheme.Antuono or scheme.pressureForceRenormalized
            or not torch.all(state.pressures[band] >= 0)):
        raise ValueError('This pressure probe requires an unrenormalized positive-pressure Antuono query')
    if not torch.all(gap[fluid] > 0):
        raise ValueError('The exterior polygon occupancy requires fluid probes above the floor')
    mass = torch.zeros_like(state.densities)
    gradient = torch.zeros_like(state.positions)
    stage['boundary'].evaluate({'polygons': _wall_moments}, state.positions, state.supports,
                               config.domain, inputs=(wp.from_torch(state.kinds), int(config.kernel.value)),
                               outputs=(wp.from_torch(mass), wp.from_torch(gradient, dtype=vec2),
                                        wp.empty(0, dtype=wp.bool, device=str(state.positions.device))))
    return band, mass[band], gradient[band]


def _product_acceleration(beta, s, wall_gradient, grad_s, pair_moment, rho):
    grad_beta = (-wall_gradient - beta[:, None] * grad_s) / s[:, None]
    return grad_beta, -(pair_moment / rho)[:, None] * grad_beta


def _normalized_floor_probe(state, config, adjacency, band, wall_mass, wall_gradient, particles, element, gravity):
    """Apply the product rule on the positive Antuono branch of the frozen floor stencil."""
    properties = OperationProperties(kernel=config.kernel, supportMode=SupportScheme.SuperSymmetric,
                                     operationMode=OperationDirection.FluidToFluid)
    one = torch.ones_like(state.pressures)
    fields = torch.stack((one, state.pressures), dim=1)
    sums = warpOperation(state, properties, config.domain, fields, adjacency=adjacency)[band]
    grad_s = warpOperation(state, replace(properties, operation=WarpOperation.Gradient),
                           config.domain, one, adjacency=adjacency)[band]
    s, weighted_p = sums.unbind(1)
    rho, p = state.densities[band], state.pressures[band]
    beta = (1 - wall_mass) / s
    # The actual fluid pressure force holds p_i+p_j fixed when differentiating W.
    # Its weighted zeroth moment multiplies grad(beta); the contact wall force stays as measured.
    pair_moment = p * s + weighted_p
    scaled = beta[:, None] * particles
    grad_beta, product = _product_acceleration(beta, s, wall_gradient, grad_s, pair_moment, rho)
    return (
        dict(fluid_weight=s, wall_weight=wall_mass, beta=beta, unit_value=beta * s + wall_mass),
        dict(grad_beta=grad_beta, scaled_net=scaled + element + gravity,
             product_acceleration=product, normalized_net=scaled + product + element + gravity),
    )


def check_pressure_balance(output, device, precision):
    """Freeze the first sampled RHS and compare the two wall measures on identical rows."""
    output.mkdir(parents=True, exist_ok=True)
    case, spec = tank_case(output)
    spec = spec.merged(device=device, precision=precision, plot=False, video=False, store=False,
                       progress=False, exportRoot=str(output))
    floor = {}
    rows = []

    def initialize(ctx, system):
        dambreakCase.initialConditions(ctx, system)
        state = attachRigidBodies(system.state, ctx.schemeConfig.regions)
        if not state.rigidBodies or any(body.discretization is not None for body in state.rigidBodies):
            raise ValueError('The control requires the sampled floor in the case roster')
        system.state = attach_floor(ctx, state)
        floor.update(height=float(ctx.scratch['interiorDomain'].min[1]), dx=ctx.config.dx)

    def observe(frame, event, result):
        if rows or event != 'return' or result is None or frame.f_code is not deltaSPH._deltaSPH_rhs.__code__:
            return
        stage = frame.f_locals
        state, config, scheme = (stage[key] for key in ('currentState', 'config', 'schemeConfig'))
        fluid = state.kinds == ParticleType.Fluid.value
        wall_band, mass_band, gradient_band = _floor_normalization_inputs(stage, floor['height'])
        y = state.positions[:, 1]
        # Export the actual periodic column for independent first-force evaluations.
        # Row reduction is exact only when positions repeat and the fields agree.
        column = []
        reference_x = None
        dx = floor['dx']
        if torch.any(state.velocities[fluid] != 0):
            raise ValueError('The hydrostatic column must start at rest')
        for level in torch.unique(y[fluid], sorted=True):
            mask = fluid & (y == level)
            x = torch.sort(state.positions[mask, 0]).values
            if reference_x is None:
                reference_x = x
            if not torch.equal(x, reference_x) or not torch.all(x.diff() == dx):
                raise ValueError('The periodic tank requires aligned, equally spaced fluid rows')
            fields = torch.stack((state.densities[mask], state.pressures[mask], state.masses[mask],
                                  state.supports[mask], stage['dvdt_gravity'][mask, 1]), dim=1)
            if not torch.all(fields == fields[0]):
                raise ValueError('Fluid fields vary along a tank row')
            rho, p, mass, support, gravity_y = fields[0].tolist()
            column.append(dict(y=float(level), density=rho, pressure=p, mass=mass, support=support,
                               gravity_y=gravity_y))
        (output / 'frozen-column.json').write_text(json.dumps(dict(
            precision=precision, floor=floor['height'], dx=dx, count_x=len(reference_x), first_x=float(reference_x[0]),
            rho0=scheme.fluid.restDensity, c0=scheme.fluid.fixedSoundSpeed, rows=column), indent=2))
        unit = replace(state, pressures=torch.ones_like(state.pressures))
        rho0 = scheme.fluid.restDensity
        equal_volume = replace(unit, densities=torch.full_like(state.densities, rho0),
                               masses=torch.full_like(state.masses, rho0 * floor['dx']**2))

        def pair(frozen, direction):
            properties = OperationProperties(kernel=config.kernel, supportMode=SupportScheme.SuperSymmetric,
                                             operationMode=direction)
            return computePressureSurfaceAwareWarp(
                frozen, properties, config.domain, adjacency=stage['adjacency'], pressureTerm=scheme.pressureForceTerm,
                queryPressures=frozen.pressures, querySurfaceMask=frozen.surfaceIndicators)

        cases = (
            ('hydrostatic', state, stage['wallPressure']),
            ('unit_pressure', unit, None),
            ('equal_volume_unit_pressure', equal_volume, None),
        )
        for name, frozen, element in cases:
            particles = pair(frozen, OperationDirection.FluidToFluid)
            sampled = pair(frozen, OperationDirection.BoundaryToFluid)
            if element is None:
                element = pressureWallAcceleration(stage['boundary'], frozen, config, scheme, torch.zeros_like(state.positions))
            gravity = stage['dvdt_gravity'] if name == 'hydrostatic' else 0
            fields = dict(fluid=particles, sampled_wall=sampled, element_wall=element,
                          sampled_net=particles + sampled + gravity, element_net=particles + element + gravity)
            scalars, normalized = _normalized_floor_probe(
                frozen, config, stage['adjacency'], wall_band, mass_band, gradient_band,
                particles[wall_band], element[wall_band], gravity[wall_band] if name == 'hydrostatic' else 0)
            for level in torch.unique(y[wall_band], sorted=True):
                mask = wall_band & (y == level)
                record = dict(field=name, gap_dx=float((level - floor['height']) / floor['dx']), count=int(mask.sum()))
                row_in_band = y[wall_band] == level
                for key, value in scalars.items():
                    row = value[row_in_band]
                    record[key] = dict(min=float(row.min()), max=float(row.max()))
                vectors = {key: value[mask] for key, value in fields.items()}
                vectors.update({key: value[row_in_band] for key, value in normalized.items()})
                for key, band in vectors.items():
                    record[key] = dict(y_min=float(band[:, 1].min()), y_mean=float(band[:, 1].double().mean()),
                                       y_max=float(band[:, 1].max()), max_abs_x=float(band[:, 0].abs().max()))
                if name == 'hydrostatic':
                    record['sampled_rhs_max_difference'] = float((fields['sampled_net'] - result[0].dvdt)[mask].abs().max())
                    for key in ('drhodt', 'drhodt_diss', 'dvdt_diss', 'wallRate', 'wallViscosity'):
                        record[key + '_max_abs'] = float(stage[key][mask].abs().max())
                rows.append(record)

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        result = run(replace(case, initialConditions=initialize), spec)
    finally:
        sys.setprofile(previous)
    if result.diverged or result.nSteps != 1 or not rows:
        raise RuntimeError('Missing first-stage pressure balance')
    (output / 'pressure-balance.json').write_text(json.dumps(rows, indent=2))


def diagnostic_admission():
    """Keep the usual setup checks, omitting only the two coverage gates for this probe."""
    validate = runner._requireActiveElementWalls

    def validate_probe(ctx, state):
        scheme = ctx.schemeConfig
        # Copy only the validation inputs. The runner and its stages continue
        # to receive the live configuration with both terms enabled.
        validation_scheme = replace(
            scheme, gravityConfig=replace(scheme.gravityConfig, active=False),
            surfaceDetectionConfig=replace(scheme.surfaceDetectionConfig, active=False),
        )
        validate(replace(ctx, schemeConfig=validation_scheme), state)

    return patch.object(runner, '_requireActiveElementWalls', validate_probe)


def diagnostic_surface_cutoff(cutoff_y):
    """Preserve the periodic floor experiment's fluid-only detector and optional height cutoff."""
    detect = deltaSPH.detectFreeSurface

    def detect_with_cutoff(state, *args, **kwargs):
        result = detect(state, *args, **{**kwargs, "boundaryAdjacency": None})
        if cutoff_y is None:
            return result
        raw, expanded, *geometry = result
        below = state.positions[:, 1] < cutoff_y
        return (raw.masked_fill(below, 0), expanded.masked_fill(below, 0), *geometry)

    return patch.object(deltaSPH, 'detectFreeSurface', detect_with_cutoff)


def check_pcbi_floor(stage, initial, unit_wall, unit_force, output):
    """Boregowda & Liu Eqs. 40–42 on the frozen flat floor, with its actual pressure stencil."""
    state, config, scheme = (stage[key] for key in ('currentState', 'config', 'schemeConfig'))
    x, y = state.positions.unbind(1)
    gap = y - initial['floor']
    band = (state.kinds == ParticleType.Fluid.value) & (gap > 0) & (gap < state.supports)
    rho = state.densities[band]
    p = state.pressures
    slope = -initial['reference_density'] * initial['gravity']
    p_floor = slope * (initial['floor'] - initial['surface'])
    properties = OperationProperties(kernel=config.kernel, operation=WarpOperation.Covariance,
                                     supportMode=SupportScheme.SuperSymmetric, operationMode=OperationDirection.FluidToFluid)
    adjacency = stage['adjacency']
    fluid_moment = warpOperation(state, properties, config.domain, adjacency=adjacency)[band]
    properties = replace(properties, operation=WarpOperation.Gradient, gradientMode=GradientScheme.Difference)
    values = torch.stack((torch.ones_like(p), x + 2 * y, p), dim=1)
    difference = warpOperation(state, properties, config.domain, values, adjacency=adjacency)[band]

    # On the flat floor, the tangential first moment of W about the closest point vanishes.
    # The unit-pressure wall force is -2G/rho on this branch, where G = integral W n_fluid ds.
    if (scheme.pressureForceTerm != PressureForceScheme.Antuono or scheme.pressureForceRenormalized
            or not torch.all(p[band] >= 0)):
        raise ValueError('The pressure decomposition requires the unrenormalized positive-pressure Antuono branch')
    normal_integral = -0.5 * rho[:, None] * unit_wall[band]
    offset = torch.stack((torch.zeros_like(gap[band]), -gap[band]), dim=1)
    moment = fluid_moment + offset[:, :, None] * normal_integral[:, None, :]
    contact_increment = (stage['pressureGradients'][band] * offset).sum(1)
    wall_increments = torch.stack((1 - values[band, 0], x[band] + 2 * initial['floor'] - values[band, 1],
                                   p_floor - p[band], contact_increment), dim=1)
    # Compare the independently prescribed floor pressure and the solver's own contact extrapolation.
    rhs = difference[:, [0, 1, 2, 2]] + wall_increments[:, :, None] * normal_integral[:, None, :]
    constant, affine, prescribed, contact = applyPinv(rhs, moment).unbind(1)
    gravity = stage['dvdt_gravity'][band]
    trial_gradient = stage['pressureGradients'].clone()
    trial_gradient[band] = contact
    trial_wall = pressureWallAcceleration(stage['boundary'], state, config, scheme, trial_gradient)
    raw_net = stage['dvdt_pressure'][band] + gravity
    # On this positive-pressure branch p_i+p_j = 2p_i + (p_j-p_i), including at the wall.
    # The measured unit-pressure response already contains the factor of two.
    offset_force = p[band, None] * unit_force[band]
    difference_net = gravity - rhs[:, 3] / rho[:, None]
    fields = dict(constant_gradient=constant, affine_gradient=affine, prescribed_gradient=prescribed,
                  contact_gradient=contact, stage_gradient=stage['pressureGradients'][band],
                  prescribed_net=gravity - prescribed / rho[:, None], contact_net=gravity - contact / rho[:, None],
                  offset_acceleration=offset_force, difference_net=difference_net,
                  decomposition_residual=raw_net - offset_force - difference_net,
                  pressure_sum_net=raw_net, pressure_sum_new_gradient_net=raw_net + (trial_wall - stage['wallPressure'])[band])
    # x + 2y has a jump at the periodic cut. Its reference gradient applies only on uncut supports.
    uncut = (x[band] - config.domain.min[0] > state.supports[band]) & (config.domain.max[0] - x[band] > state.supports[band])
    rows = []
    for level in torch.unique(y[band], sorted=True):
        mask = y[band] == level
        row = dict(gap_dx=float((level - initial['floor']) / initial['dx']), count=int(mask.sum()),
                   affine_count=int((mask & uncut).sum()), density=float(rho[mask].mean()),
                   continuum_net_y=float((gravity[mask, 1] - slope / rho[mask]).double().mean()))
        for key, field in fields.items():
            selected = field[mask & uncut if key == 'affine_gradient' else mask]
            row[key] = dict(min=selected.amin(0).tolist(), max=selected.amax(0).tolist(),
                            mean=selected.double().mean(0).tolist())
        rows.append(row)
    (output / 'pcbi-floor.json').write_text(json.dumps(rows, indent=2, allow_nan=False))


def run_tank(output, end_time, *, element_diagnostic=False, kick_audit=False,
             element_floor_offset_dx=0., local_only=False, surface_cutoff_y=None,
             affine_pressure_audit=False, normalized_pressure_audit=False, pcbi_pressure_audit=False,
             device=None, precision=None, render=True, export_interval=None, shifting=False, additional_wall_terms=(),
             position_jitter=0., jitter_seed=42, floor_square_side=0., kernel=None):
    output.mkdir(parents=True, exist_ok=True)
    if floor_square_side and not element_diagnostic:
        raise ValueError('The floor-attached square requires the element tank')
    case, spec = tank_case(output, shifting=shifting)
    overrides = dict(device=device, precision=precision, kernel=kernel)
    spec = spec.merged(**{k: v for k, v in overrides.items() if v is not None})
    spec = spec.merged(nSteps=None, tLimit=end_time, plot=render, video=render, plotInterval=60, plotBackend='vispy',
                       exportRoot=str(output), stallProgress=1e-3, velocityAlarmPlotInterval=1)
    if export_interval is not None and export_interval <= 0:
        raise ValueError('Particle export interval must be positive')
    if kick_audit:
        spec = spec.merged(nSteps=1, plotInterval=1)
    label = 'Element floor diagnostic' if element_diagnostic else 'Sampled wall'
    if element_diagnostic:
        case = replace(case, buildSystem=partial(floor_system, offset_dx=element_floor_offset_dx,
                                                 square_side=floor_square_side, position_jitter=position_jitter,
                                                 jitter_seed=jitter_seed))
        if element_floor_offset_dx:
            label += f' · offset {element_floor_offset_dx:+.5f} Δx'
    setup, update = particlePlot([
        Field('velocities', f'{label} · speed', mapping='L2Norm', vMin=0., vMax=.5 if element_diagnostic else .025),
        Field('densities', 'Density', vMin=.995 if element_diagnostic else .9995,
              vMax=1.015 if element_diagnostic else 1.005),
    ], figsize=(11, 5))
    fluid = surface = None
    initial = {}
    first_crossing = None
    stages = []
    frames = []

    def record_particles(ctx, system, *, final=False):
        if export_interval is None:
            return
        t = ctx.readTime(system)
        if frames and (t == frames[-1][0] or (not final and t < len(frames) * export_interval)):
            return
        from warpSPHPlotting.export import export_particles_vtp
        state = system.state
        path = output / 'particles' / f'particles_{len(frames):05d}.vtp'
        export_particles_vtp(path, state,
                             dict(velocity=state.velocities, density=state.densities),
                             domain=ctx.config.domain, metadata=dict(time=t))
        frames.append((t, path))

    def trace_kick(frame, event, result):
        if event != 'return' or result is None or frame.f_code is not deltaSPH._deltaSPH_rhs.__code__ or len(stages) >= 2:
            return
        fields = frame.f_locals
        state = fields['currentState']
        pressure = fields['dvdt_pressure']
        wall_pressure = fields['wallPressure']
        features = dict(positions=state.positions, density=state.densities, surface=state.surfaceIndicators,
                        pressure=state.pressures, total_acceleration=result[0].dvdt,
                        gravity=fields['dvdt_gravity'], viscosity=fields['dvdt_diss'],
                        pair_pressure=pressure, continuity=fields['drhodt'],
                        density_diffusion=fields['drhodt_diss'])
        if wall_pressure is not None:
            # Measure the wall response to a pair pressure of two on the
            # same stencil, so the contact pressure can be recovered from
            # the actual wall acceleration without copying the contact code.
            config, scheme, adjacency = (fields[name] for name in ('config', 'schemeConfig', 'adjacency'))
            unit = replace(state, pressures=torch.ones_like(state.pressures))
            boundary = fields['boundary']
            unit_wall = pressureWallAcceleration(boundary, unit, config, scheme, torch.zeros_like(state.positions))
            features.update(pair_pressure=pressure - wall_pressure, wall_pressure=wall_pressure,
                            unit_wall_pressure=unit_wall, pressure_gradient=fields['pressureGradients'])
            if normalized_pressure_audit:
                band, mass_band, gradient_band = _floor_normalization_inputs(fields, initial['floor'])
                scalars, vectors = _normalized_floor_probe(
                    state, config, adjacency, band, mass_band, gradient_band,
                    features['pair_pressure'][band], wall_pressure[band], fields['dvdt_gravity'][band])
                probe = dict(positions=state.positions[band], raw_net=(pressure + fields['dvdt_gravity'])[band],
                             **scalars, **vectors)
                torch.save({key: value.cpu() for key, value in probe.items()},
                           output / f'normalized-stage-{len(stages)}.pt')
            if affine_pressure_audit:
                if not torch.all(state.positions[:, 1] > initial['floor']):
                    raise ValueError('The affine pressure audit requires exterior queries above the floor')
                increment = torch.zeros_like(wall_pressure)
                boundary.evaluate({'polygons': _affine_pressure_increment}, state.positions,
                                  state.supports, config.domain,
                                  inputs=(wp.from_torch(fields['pressureGradients'], dtype=vec2),
                                          wp.from_torch(state.densities), int(config.kernel.value)),
                                  outputs=(wp.from_torch(increment, dtype=vec2),))
                features.update(affine_pressure_increment=increment, affine_acceleration=result[0].dvdt + increment)
            if not stages:
                uniform = computePressureForceSurfaceAware(unit, config, scheme, adjacency) + unit_wall
                if pcbi_pressure_audit:
                    check_pcbi_floor(fields, initial, unit_wall, uniform, output)
                exact_gradient = torch.zeros_like(state.positions)
                exact_gradient[:, 1] = -initial['reference_density'] * initial['gravity']
                wall_exact = pressureWallAcceleration(boundary, state, config, scheme, exact_gradient)
                features.update(uniform_pressure_acceleration=uniform, exact_gradient_wall_pressure=wall_exact)
        rows = state.kinds == ParticleType.Fluid.value
        stage = {name: value[rows].cpu() for name, value in features.items()}
        if wall_pressure is None:
            sampled = state.kinds == ParticleType.Boundary.value
            stage.update(sampled_positions=state.positions[sampled].cpu(),
                         sampled_pressure=state.pressures[sampled].cpu())
        stages.append(stage)

    def initialize(ctx, system):
        nonlocal fluid, surface
        if position_jitter:
            if not floor_square_side:
                system.state.positions = _jittered_positions(ctx, system.state, position_jitter, jitter_seed)
            initial.update(position_jitter_sigma_support=position_jitter, jitter_seed=jitter_seed)
        dambreakCase.initialConditions(ctx, system)
        state = system.state
        y = state.positions[:, 1]
        fluid = state.kinds == ParticleType.Fluid.value
        surface_y = y[fluid].max()
        surface = fluid & (y >= surface_y - .5 * ctx.config.dx)
        interior = ctx.scratch['interiorDomain']
        if additional_wall_terms:
            fb.require_terms(state.rigidBodies, additional_wall_terms, ctx.config.kernel, ctx.config.domain)
        floor = float(state.bodyPoses[0, 1] - 1) if element_diagnostic else float(interior.min[1])
        if floor_square_side:
            initial.update(floor_square_side=floor_square_side, floor_square_centre_x=0.)
        initial.update(
            particles=int(fluid.sum()), top_row_particles=int(surface.sum()),
            floor=floor, authored_floor=float(interior.min[1]),
            surface=float(surface_y), dx=ctx.config.dx,
            depth=ctx.spec.L * ctx.param('fillRatio'), gravity=ctx.param('gravityMagnitude'),
            reference_density=ctx.schemeConfig.fluid.restDensity,
            sound_speed=ctx.schemeConfig.fluid.fixedSoundSpeed, initial_dt=float(ctx.config.dt),
            periodic=ctx.config.domain.periodic.tolist(),
            surface_detection=ctx.schemeConfig.surfaceDetectionConfig.active,
            shifting=ctx.schemeConfig.shiftProperties.active, kernel=ctx.config.kernel.name,
            shift_scheme=ctx.schemeConfig.shiftProperties.scheme.name,
            shift_projection=ctx.schemeConfig.shiftProperties.projectionScheme.name,
            surface_cutoff_y=surface_cutoff_y,
            wall_and_ghost_particles=int((~fluid).sum()),
        )
        assert initial['periodic'] == [True, False] and initial['surface_detection']
        assert ctx.schemeConfig.gravityConfig.active
        assert not ctx.schemeConfig.boundaryConditions
        record_particles(ctx, system)
        print(f'Initialized open tank {initial}', flush=True)

    def diagnostics(ctx, system):
        nonlocal first_crossing
        record_particles(ctx, system)
        state = system.state
        position = state.positions[fluid]
        y = position[:, 1]
        mass = state.masses[fluid]
        speed_squared = state.velocities[fluid].square().sum(1)
        p = weaklyCompressibleEOS(state, ctx.schemeConfig)[fluid]
        p_reference = initial['reference_density'] * initial['gravity'] * (initial['surface'] - y).clamp_min(0.)
        gap = y - initial['floor']
        top_row = state.positions[surface, 1]
        fields = (
            speed_squared.max().sqrt(), speed_squared.mean().sqrt(),
            (0.5 * mass * speed_squared).sum(), p.min(),
            (p - p_reference).square().mean().sqrt(), gap.min(), (gap < 0).sum(),
            top_row.mean(), top_row.min(), top_row.max(),
        )
        names = ('maxVelocity', 'rms_velocity', 'kinetic_energy', 'min_pressure', 'pressure_rmse',
                 'floor_gap', 'inside_floor', 'surface_mean', 'surface_min', 'surface_max')
        if floor_square_side:
            inside = (position[:, 0].abs() < floor_square_side / 2) & (gap >= 0) & (gap < floor_square_side)
            fields += (inside.sum(),)
            names += ('inside_square',)
        row = dict(zip(names, torch.stack(fields).tolist(), strict=True))
        if element_diagnostic and shifting and first_crossing is None and row['inside_floor']:
            # This tank applies elementWallShift to the accepted positions and
            # has no contact impulse. Resolve the two displacements at entry.
            entered = gap < 0
            dy = system.elementWallShift[fluid, 1][entered]
            first_crossing = dict(t=ctx.readTime(system), x=position[entered, 0].tolist(),
                                  gap_before_shift_dx=((gap[entered]-dy)/initial['dx']).tolist(),
                                  applied_shift_y_dx=(dy/initial['dx']).tolist(),
                                  gap_after_shift_dx=(gap[entered]/initial['dx']).tolist(),
                                  velocity_y=state.velocities[fluid, 1][entered].tolist())
        return row

    case = replace(case, initialConditions=initialize, diagnostics=diagnostics,
                      setupPlot=setup, updatePlot=update)
    viewer = None
    registration = {}
    if not local_only:
        try:
            from warpsph_remote.publisher import SimulationPublisher

            viewer = SimulationPublisher(f'Hydrostatic tank | open free surface | {label}', measurements=True)
            registration = dict(run_id=viewer.id, endpoint=viewer.info['endpoint'])
            case = viewer.bind_case(case)
        except Exception as error:
            registration = dict(error=f'{type(error).__name__}: {error}')
        print(f'Viewer {registration}', flush=True)

    admission = diagnostic_admission() if element_diagnostic else nullcontext()
    surface_cutoff = diagnostic_surface_cutoff(surface_cutoff_y) if element_diagnostic else nullcontext()
    try:
        with admission, surface_cutoff:
            previous_profile = sys.getprofile()
            if kick_audit:
                sys.setprofile(trace_kick)
            try:
                result = run(case, spec)
            finally:
                if kick_audit:
                    sys.setprofile(previous_profile)
        if viewer is not None:
            viewer.finish(result.ctx, result.state, result.nSteps)
    except BaseException:
        if viewer is not None:
            viewer.close(status='failed')
        raise
    else:
        if viewer is not None:
            viewer.close(status='failed' if result.diverged else 'completed', message=result.stopReason or '')

    state = result.state.state
    if export_interval is not None:
        from warpSPHPlotting.export import write_time_series_pvd
        record_particles(result.ctx, result.state, final=True)
        write_time_series_pvd(output / 'particles' / 'tank.pvd', frames)
    torch.save(dict(positions=state.positions[fluid].cpu(),
                    pressures=weaklyCompressibleEOS(state, result.ctx.schemeConfig)[fluid].cpu(),
                    velocities=state.velocities[fluid].cpu()),
               output / ('element-final.pt' if element_diagnostic else 'sampled-final.pt'))
    if kick_audit:
        assert len(stages) == 2
        torch.save(stages, output / 'first-kick.pt')
    rows = result.trajectory
    report = dict(initial=initial, viewer=registration, steps=result.nSteps, wall_seconds=result.wallTime,
                  element_diagnostic=element_diagnostic,
                  diverged=result.diverged, stop_reason=result.stopReason, video=result.videoPath,
                  final=rows[-1], peak_speed=max(rows, key=lambda row: row['maxVelocity']),
                  maximum_inside_floor=max(row['inside_floor'] for row in rows),
                  minimum_floor_gap=min(row['floor_gap'] for row in rows),
                  maximum_surface_spread=max(row['surface_max'] - row['surface_min'] for row in rows))
    if first_crossing is not None:
        report['first_crossing'] = first_crossing
    (output / 'trajectory.json').write_text(json.dumps(rows))
    (output / 'summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--sampled-until', type=float, help='Run the sampled-wall tank to this time')
    mode.add_argument('--element-diagnostic-until', type=float,
                      help='Run the element-floor diagnostic to this time, bypassing two setup coverage checks')
    mode.add_argument('--pressure-balance', action='store_true', help='Measure the frozen first RHS with a read-only polygon')
    parser.add_argument('--device', help='Device for the tank run')
    parser.add_argument('--precision', choices=('float32', 'float64'), help='Precision for the tank run')
    parser.add_argument('--kick-audit', action='store_true', help='Record the two right-hand sides of one step')
    parser.add_argument('--element-floor-offset-dx', type=float, default=0.,
                        help='Raise the analytic floor by this many particle spacings; negative lowers it')
    parser.add_argument('--surface-cutoff-y', type=float,
                        help='Clear free-surface flags below this height in the one-step element diagnostic')
    parser.add_argument('--affine-pressure-audit', action='store_true',
                        help='Compare the affine wall pressure force on the one-step diagnostic states')
    parser.add_argument('--normalized-pressure-audit', action='store_true',
                        help='Measure fluid-only weighting and its gradient on the element-only kick')
    parser.add_argument('--pcbi-pressure-audit', action='store_true',
                        help='Measure the particle-consistent boundary integral gradient on the initial element-only state')
    parser.add_argument('--local-only', action='store_true', help='Keep video and measurements on disk')
    parser.add_argument('--no-video', action='store_true', help='Run the trajectory without rendering frames')
    args = parser.parse_args()
    if args.element_floor_offset_dx and args.element_diagnostic_until is None:
        parser.error('--element-floor-offset-dx requires --element-diagnostic-until')
    if args.surface_cutoff_y is not None and (args.element_diagnostic_until is None or not args.kick_audit):
        parser.error('--surface-cutoff-y requires the one-step element diagnostic (--kick-audit)')
    if (args.affine_pressure_audit or args.normalized_pressure_audit or args.pcbi_pressure_audit) and (args.element_diagnostic_until is None or not args.kick_audit):
        parser.error('Pressure audits require the one-step element diagnostic (--kick-audit)')
    output = args.output.resolve()
    if args.pressure_balance:
        check_pressure_balance(output, args.device or 'cuda:0', args.precision or 'float32')
    elif args.element_diagnostic_until is not None:
        run_tank(output, args.element_diagnostic_until, element_diagnostic=True, kick_audit=args.kick_audit,
                 element_floor_offset_dx=args.element_floor_offset_dx, local_only=args.local_only,
                 surface_cutoff_y=args.surface_cutoff_y, affine_pressure_audit=args.affine_pressure_audit,
                 normalized_pressure_audit=args.normalized_pressure_audit, pcbi_pressure_audit=args.pcbi_pressure_audit,
                 device=args.device, precision=args.precision, render=not args.no_video)
    elif args.sampled_until is not None:
        run_tank(output, args.sampled_until, kick_audit=args.kick_audit, local_only=args.local_only,
                 device=args.device, precision=args.precision, render=not args.no_video)
    else:
        check(output)
