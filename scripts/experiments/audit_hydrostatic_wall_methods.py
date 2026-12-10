"""Compare pressure-law accelerations on the registered tank's first RHS."""

import argparse
from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch
from warpSPH.enumTypes import PressureForceScheme
from warpSPH.modules.density.gradRhoL import computeGradRhoL
from warpSPH.modules.eos.weaklyCompressible import weaklyCompressibleEOS
from warpSPH.modules.pressure import computePressureForceSurfaceAware
from warpSPH.modules.pressure.elementWall import pressureWallAcceleration
from warpSPH.rigidBody.elements import buildBoundaryAdjacency
from warpSPH.runner import run
from warpSPH.schemes.weaklyCompressible import deltaSPH
from warpSPHCore import GradientScheme, OperationDirection, OperationProperties, ParticleState, WarpOperation, warpOperation
from warpSPHCore.radiusSearch import buildVerletList

from audit_square_pressure_pair import operations, product_force, product_weights
from check_mirrored_hydrostatic_tank import observe, tank_case, tank_system
from reference_wall_operators import FerrandFaces, evaluate_ferrand_vertex_terms, evaluate_reference, reconstruct_ferrand_vertices


def ferrand_floor(state, config, adjacency, boundary, gravity, floor):
    """Evaluate the flat-wall reference with a half-mass vertex row."""
    x = state.positions[:, 0].unique(sorted=True)
    rho = state.densities
    vertices = ParticleState(torch.column_stack((x, floor.expand_as(x))),
                             state.supports[0].expand_as(x).contiguous(),
                             (.5 * state.masses[0]).expand_as(x).contiguous(),
                             state.kinds.new_ones(x.shape), rho[0].expand_as(x).contiguous())
    to_wall = buildVerletList(vertices, config.domain, referenceParticles=state, backend='warp')
    to_fluid = buildVerletList(state, config.domain, referenceParticles=vertices, backend='warp')
    normals = torch.zeros_like(state.positions)
    normals[:, 1] = 1.
    values = reconstruct_ferrand_vertices(state, vertices, config, to_wall, viscosity=0.,
                                          body_acceleration=gravity[0], fluid_wall_gaps=state.positions[:, 1]-floor,
                                          fluid_wall_normals=normals)
    # The initial field and the periodic lattice are uniform in x. Every
    # segment shares the same endpoint state up to summation roundoff.
    shape = (len(boundary.groups['triangles']), 3)
    density = values.density.mean()
    pressure = density * (values.pressure / values.density).mean()
    faces = FerrandFaces(density.expand(shape).contiguous(), pressure.expand(shape).contiguous(),
                         x.new_zeros((*shape, 2)))
    surface = evaluate_reference('ferrand', state, config, boundary, viscosity=0., ferrand_faces=faces)
    vertex = evaluate_ferrand_vertex_terms(state, vertices, values, config, to_fluid, surface.gamma, viscosity=0.)
    props = OperationProperties(config.kernel, WarpOperation.Gradient, gradientMode=GradientScheme.Symmetric,
                                operationMode=OperationDirection.FluidToFluid)
    bulk = -warpOperation(state, props, config.domain, queryValues=state.pressures, adjacency=adjacency)
    return bulk / (rho * surface.gamma)[:, None] + vertex.pressure + surface.pressure


def measure(stage, result, box, depth, dx, periodic, sampled):
    update, adjacency, state = result[:3]
    boundary = stage['boundary']
    fluid = state.kinds == 0
    positions = state.positions[fluid]
    h = state.supports[fluid]
    gravity = stage['dvdt_gravity']
    viscosity = stage['dvdt_diss']
    pressure = stage['dvdt_pressure']
    fields = {'sampled' if sampled else 'mirror': (pressure, update.dvdt)}
    if not sampled:
        config, scheme = (stage[key] for key in ('config', 'schemeConfig'))
        grad = computeGradRhoL(state, config, scheme, adjacency, stage['renormalizationState_'], field=state.pressures)
        for name, form in (('contact_sum', PressureForceScheme.nonConservative),
                           ('difference', PressureForceScheme.conservative)):
            alternative = replace(scheme, elementMirrorPressure=False, pressureForceTerm=form)
            particle_force = computePressureForceSurfaceAware(state, config, alternative, adjacency)
            element_force = pressureWallAcceleration(boundary, state, config, alternative, grad)
            total = particle_force + element_force
            fields[name] = (total, total + gravity + viscosity)
        op, _, _, _ = operations(state, config, scheme, adjacency, boundary)
        beta, grad_beta, S, _, _ = product_weights(state, config, op, scheme, boundary)
        wall = stage['wallPressure']
        product = product_force(state.densities, state.pressures, pressure-wall, wall, beta, grad_beta, S, op)
        fields['product'] = (product, product + gravity + viscosity)
        if periodic:
            ferrand = ferrand_floor(state, config, adjacency, boundary, gravity, box.min[1])
            fields['ferrand'] = (ferrand, ferrand + gravity)

    start = positions - box.min
    side = torch.minimum(start[:, 0], box.max[0] - positions[:, 0])
    clear = torch.ones_like(side, dtype=torch.bool) if periodic else side > h
    regions = {'first_floor_row': (start[:, 1] < dx) & clear,
               'second_floor_row': (start[:, 1] >= dx) & (start[:, 1] < 2 * dx) & clear,
               'free_surface_row': (start[:, 1] > depth-dx) & clear}
    if not periodic:
        regions.update(side_band=(side < dx) & (start[:, 1] > h) & (start[:, 1] < depth-h),
                       floor_corners=(side < dx) & (start[:, 1] < dx),
                       contact_lines=(side < dx) & (start[:, 1] > depth-dx))
    weight = -(state.masses[fluid] * gravity[fluid, 1]).sum()
    report = {}
    for name, (p_acceleration, net) in fields.items():
        a = net[fluid]
        report[name] = dict(rms_acceleration=float(a.norm(dim=1).square().mean().sqrt()),
                            peak_acceleration=float(a.norm(dim=1).max()),
                            pressure_support_over_weight=float((state.masses[fluid] * p_acceleration[fluid, 1]).sum() / weight),
                            regions={key: dict(count=int(mask.sum()), mean_acceleration=a[mask].mean(0).tolist(),
                                               peak_acceleration=float(a[mask].norm(dim=1).max()))
                                     for key, mask in regions.items()})
    comparison = dict(initial_lattice=sha256(positions.cpu().numpy().tobytes()).hexdigest(),
                      fluid_count=len(positions), maximum_viscous_acceleration=float(viscosity[fluid].norm(dim=1).max()),
                      maximum_continuity_rate=float(stage['drhodt'][fluid].abs().max()),
                      maximum_density_diffusion_rate=float(stage['drhodt_diss'][fluid].abs().max()), methods=report)
    if periodic and not sampled:
        # The published flat-wall sampling puts the first fluid row one
        # spacing above the vertices. Move the read-only probe lattice half
        # a spacing and evaluate the same initialized hydrostatic profile.
        offset = positions.new_tensor((0., .5 * dx))
        density = state.densities + .5 * dx * scheme.fluid.restDensity * gravity[:, 1] / scheme.fluid.fixedSoundSpeed**2
        aligned = replace(state, positions=state.positions + offset, densities=density)
        aligned = replace(aligned, pressures=weaklyCompressibleEOS(aligned, scheme))
        aligned_adjacency = buildVerletList(aligned, config.domain, backend='warp')
        aligned_boundary = buildBoundaryAdjacency(aligned, config.domain, verletScale=config.verletScale)
        net = ferrand_floor(aligned, config, aligned_adjacency, aligned_boundary, gravity, box.min[1]) + gravity
        height = (aligned.positions[:, 1] - box.min[1]) / dx
        comparison['ferrand_aligned_rows_ay'] = [float(net[(height - row).abs() < .5, 1].mean()) for row in (1, 2, 3)]
    return comparison


def audit(root, periodic, sampled):
    case, spec = tank_case(root, shifting=False)
    spec = spec.merged(kernel='Wendland4', plot=False, video=False, progress=False, nSteps=1, exportRoot=str(root),
                       params={'semiPeriodic': periodic}, schemeOverrides={'pressureForceTerm': 'nonConservative',
                           'elementMirrorPressure': not sampled, 'mdbcNoPenShiftMode': 'off'})
    result = {}

    def initialize(ctx, system):
        case.initialConditions(ctx, system)
        step = ctx.stepFunction
        box = ctx.scratch['interiorDomain']
        depth = ctx.param('fillRatio') * ctx.spec.L

        def trace(frame, event, returned):
            if event == 'return' and returned is not None and frame.f_code is deltaSPH._deltaSPH_rhs.__code__:
                result.update(measure(frame.f_locals, returned, box, depth, ctx.config.dx, periodic, sampled))

        def tapped(system, dt, config, schemeConfig, verbose=False, stageIndex=None):
            previous = sys.getprofile()
            if not result:
                sys.setprofile(trace)
            try:
                return step(system, dt, config, schemeConfig, verbose, stageIndex)
            finally:
                sys.setprofile(previous)

        ctx.bundle = replace(ctx.bundle, stepFunction=tapped)

    builder = case.buildSystem if sampled else partial(tank_system, split_rectangles=not periodic)
    run(replace(case, buildSystem=builder, initialConditions=initialize, diagnostics=observe), spec)
    assert result
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    comparison = {}
    for label, periodic in (('periodic', True), ('bounded', False)):
        analytic = audit(out / 'stages' / f'{label}-analytic', periodic, False)
        sampled = audit(out / 'stages' / f'{label}-sampled', periodic, True)
        assert analytic['initial_lattice'] == sampled['initial_lattice']
        comparison[label] = dict(analytic=analytic, sampled=sampled)
    (out / 'initial-force-comparison.json').write_text(json.dumps(comparison, indent=2, allow_nan=False) + '\n')
