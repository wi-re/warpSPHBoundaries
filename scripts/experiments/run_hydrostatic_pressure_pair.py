"""Compare the pressure pairs on the split-wall, free-surface hydrostatic tank."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import torch
import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHCore import ParticleState
from warpSPH.cases.common.plotting import Field, particlePlot
from warpSPH.enumTypes import EquationOfState
from warpSPH.rigidBody.loads import BodyLoadChannel
from warpSPH.runner import CaseSpec, run
from warpSPHPlotting.export import export_particles_vtp, write_time_series_pvd

from run_square_pressure_pair import pressure_assembly, product_pressure_pair
from bench_continuity_wall import _occupancy
from warpSPHCases.tank import filled_strip, rectangular_wall
from check_mirrored_hydrostatic_tank import observe, tank_case, tank_system
from reference_wall_operators import ferrand_pressure, reconstruct_gpusph_vertices


def ferrand_tank_walls(ctx):
    """Author wall vertices at the fluid spacing on the tank's physical faces."""
    interior = ctx.scratch['interiorDomain']
    lo, hi = interior.min, interior.max
    dx = ctx.config.dx
    band = ctx.param('band')
    down = lo.new_tensor((0., -band * dx))
    left = down.flip(0)
    device = lo.device
    nx = round(ctx.param('W') / dx)
    if ctx.param('semiPeriodic'):
        domain = ctx.config.domain
        start = torch.stack((domain.min[0], lo[1]))
        end = torch.stack((domain.max[0], lo[1]))
        faces, exposed = filled_strip(start, end, start + down, end + down, nx)
        vertices = faces[:nx, 0].contiguous()
        ids = torch.arange(nx, device=device)
        endpoints = torch.full((2 * nx, 3, 2), -1, device=device, dtype=torch.long)
        endpoints[:nx, 0] = torch.stack((ids, ids.roll(-1)), dim=1)
        return [fb.Discretization('triangles', faces, exposed_edges=exposed)], vertices, endpoints, lo.new_full((nx,), .5)

    # The registered bounded tank moves both sides in by half a spacing.
    nx -= 1
    ny = round(ctx.spec.L / dx) - 1
    lower_right = torch.stack((hi[0], lo[1]))
    upper_left = torch.stack((lo[0], hi[1]))
    walls = [
        rectangular_wall(lo + left, lower_right - left, down, nx + 2 * band),
        rectangular_wall(lo, upper_left, left, ny),
        rectangular_wall(lower_right, hi, -left, ny),
        rectangular_wall(upper_left + left, hi - left, -down, nx + 2 * band),
    ]
    # Number the true perimeter counterclockwise. Corner vertices are shared
    # across bodies and take the fluid wedge's quarter-cell initial volume.
    side_count = 2 * (nx + ny)
    horizontal = torch.arange(nx, device=device)
    vertical = torch.arange(ny, device=device)
    lower_ids = torch.arange(nx + 1, device=device)
    right_ids = nx + torch.arange(ny + 1, device=device)
    upper_ids = 2 * nx + ny - torch.arange(nx + 1, device=device)
    left_ids = (-torch.arange(ny + 1, device=device)) % side_count
    vertices = torch.cat((
        lo + horizontal[:, None] * lo.new_tensor((dx, 0.)),
        lower_right + vertical[:, None] * lo.new_tensor((0., dx)),
        hi - horizontal[:, None] * lo.new_tensor((dx, 0.)),
        upper_left - vertical[:, None] * lo.new_tensor((0., dx)),
    ))
    fractions = lo.new_full((side_count,), .5)
    fractions[[0, nx, nx + ny, 2 * nx + ny]] = .25

    endpoints = []
    for count, start, ids in ((nx + 2 * band, band, lower_ids), (ny, 0, left_ids),
                              (ny, 0, right_ids), (nx + 2 * band, band, upper_ids)):
        indices = torch.full((2 * count, 3, 2), -1, device=device, dtype=torch.long)
        indices[start:start + len(ids) - 1, 0] = torch.stack((ids[:-1], ids[1:]), dim=1)
        endpoints.append(indices)
    return walls, vertices, torch.cat(endpoints), fractions


def experiment(source, out, mode, mirrored_continuity):
    if mode not in ('mirror', 'product', 'ferrand'):
        raise ValueError(f'Unsupported tank pressure pair: {mode}')
    out.mkdir(parents=True, exist_ok=True)
    case, _ = tank_case(out, shifting=True)
    spec = CaseSpec.load(source).merged(exportRoot=str(out), progress=False)
    initial = {}
    first_operator = {}
    samples = []
    vertices = endpoints = None
    vertex_gamma = None
    accepted = 0
    latest = None
    weight = None
    channel = BodyLoadChannel.pressure
    bounded = not spec.params['semiPeriodic']

    def build(ctx):
        nonlocal vertices, endpoints
        if mode != 'ferrand':
            return tank_system(ctx, split_rectangles=bounded)
        walls, positions, endpoints, fractions = ferrand_tank_walls(ctx)
        system = tank_system(ctx, walls=walls)
        state = system.state
        rho0 = ctx.schemeConfig.fluid.restDensity
        vertices = ParticleState(positions, state.supports[0].expand(len(positions)).contiguous(),
                                 fractions * (rho0 * ctx.config.dx**2),
                                 state.kinds.new_ones(len(positions)), positions.new_full((len(positions),), rho0))
        return system

    def transform(stage, state, pressure, continuity):
        nonlocal vertex_gamma
        boundary = stage['boundary']
        config = stage['config']
        if vertex_gamma is None:
            neighbors = fb.build_adjacency(boundary.groups['triangles'], vertices.positions, vertices.supports,
                                           config.domain)
            occupancy = torch.empty_like(vertices.densities)
            static = replace(boundary, lists={'triangles': neighbors}, status=wp.to_torch(neighbors.status))
            static.evaluate({'triangles': _occupancy}, vertices.positions, vertices.supports, config.domain,
                            inputs=(int(config.kernel.value),), outputs=(wp.from_torch(occupancy),))
            vertex_gamma = 1 - occupancy

        def reconstruct(fluid, vertices, config, adjacency):
            values = reconstruct_gpusph_vertices(fluid, vertices, config, adjacency, gamma=vertex_gamma,
                                                 gravity=stage['gravity'],
                                                 sound_speed=stage['schemeConfig'].fluid.fixedSoundSpeed)
            if not first_operator:
                with (out/'initial-wall-vertices.json').open('w') as report:
                    json.dump(dict(positions=vertices.positions.tolist(), pressure=values.pressure.tolist(),
                                   density=values.density.tolist(), gamma=vertex_gamma.tolist()), report)
            return values

        gamma, fluid, vertex, segment = ferrand_pressure(state, stage['config'], stage['adjacency'],
                                                          boundary, vertices, endpoints, stage['gravity'][0],
                                                          reconstruct=reconstruct)
        if not first_operator:
            for key, term in (('fluid', fluid), ('vertices', vertex), ('segments', segment)):
                invalid = ~term.isfinite().all(dim=1)
                first_operator[key] = dict(invalid_count=int(invalid.sum()),
                                           invalid_positions=state.positions[invalid][:16].tolist())
            first_operator['gamma_range'] = [float(gamma.min()), float(gamma.max())]
        stage['stageLoads'].measured[:, channel] = False
        return fluid + vertex + segment, continuity

    def initialize(ctx, system):
        nonlocal weight
        if mode == 'ferrand' and ctx.schemeConfig.fluid.eosType != EquationOfState.isoThermal:
            raise NotImplementedError('The GPUSPH vertex comparison uses the tank’s isothermal EOS.')
        case.initialConditions(ctx, system)
        state = system.state
        weight = float(state.masses.double().sum()) * ctx.param('gravityMagnitude')
        step = ctx.stepFunction

        def measured(system, dt, config, schemeConfig, verbose=False, stageIndex=None):
            nonlocal latest
            result = step(system, dt, config, schemeConfig, verbose, stageIndex)
            loads = result[-1]
            if mode != 'ferrand':
                latest = loads.bodies[:, channel, 1]
            if not initial:
                a, state = result[0].dvdt, result[2]
                box = ctx.scratch['interiorDomain']
                half = .5 * config.dx
                corner = box.min + half
                row = state.positions[:, 1] == corner[1]
                mid = row & (state.positions[:, 0].abs() < config.dx)
                initial.update(weight=weight, rms_a=float(a.norm(dim=1).square().mean().sqrt()),
                               peak_a=float(a.norm(dim=1).max()), floor_ay=float(a[mid, 1].mean()),
                               corner_a=a[(state.positions == corner).all(1)].tolist(),
                               top_ay=float(a[state.positions[:, 1] == state.positions[:, 1].max(), 1].mean()),
                               initial_sha256={k: sha256(getattr(state, k).cpu().contiguous().numpy().tobytes()).hexdigest()
                                               for k in ('positions','velocities','supports','densities','masses')})
                for key in ('rms_a', 'peak_a', 'floor_ay', 'top_ay'):
                    if not isfinite(initial[key]):
                        initial[key] = None
                if latest is not None:
                    assert bool(loads.measured[0, channel])
                    initial['floor_support'] = -float(latest[0])
                    initial['wall_support'] = -float(latest.sum())
                if first_operator:
                    initial['pressure_operator'] = first_operator
                (out/'first.json').write_text(json.dumps(initial, indent=2))
            return result
        ctx.bundle = replace(ctx.bundle, stepFunction=measured)

    def record(ctx, system):
        state = system.state
        box = ctx.scratch['interiorDomain']
        t = ctx.readTime(system)
        path = out/'particles'/f'frame_{len(samples):05}.vtp'
        export_particles_vtp(path, state, dict(uid=state.UIDs, velocity=state.velocities),
                             domain=ctx.config.domain, metadata=dict(time=t, dx=ctx.config.dx,
                             lower=box.min.tolist(), upper=box.max.tolist()))
        samples.append((t, path))

    def diagnostics(ctx, system):
        nonlocal accepted
        row = observe(ctx, system, ceiling=bounded)
        if latest is not None:
            row.update(floor_support=-float(latest[0]), wall_support=-float(latest.sum()))
        if accepted % 100 == 0:
            record(ctx, system)
        accepted += 1
        return row

    plot, update = particlePlot([Field('velocities', 'Fluid speed (m/s)', mapping='L2Norm', vMin=0.)],
                                figsize=(21, 7))
    driver = replace(case, buildSystem=build,
                     initialConditions=initialize, diagnostics=diagnostics, setupPlot=plot, updatePlot=update)
    pairing = {'mirror': nullcontext, 'product': partial(product_pressure_pair, not mirrored_continuity),
               'ferrand': partial(pressure_assembly, transform)}[mode]()
    with pairing as counts:
        result = run(driver, spec)
    if samples[-1][0] != result.trajectory[-1]['t']:
        record(result.ctx, result.state)
    write_time_series_pvd(out/'particles'/'tank.pvd', samples)
    density_model = ('product-rule continuity and case diffusion' if mode == 'product' and not mirrored_continuity
                     else 'case continuity and diffusion')
    report = dict(first=initial, steps=result.nSteps, last=result.trajectory[-1], diverged=result.diverged,
                  stop=result.stopReason, video=result.videoPath, drift=counts, pressure_mode=mode,
                  density_model=density_model)
    if mode == 'ferrand':
        report['wall_states'] = 'GPUSPH vertex pressure reconstruction and Ferrand segment endpoint averages'
    (out/'trajectory.json').write_text(json.dumps(result.trajectory))
    (out/'summary.json').write_text(json.dumps(report, indent=2))
    print(mode, result.nSteps, report['last'], result.stopReason, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path, help='Case spec from the full split-rectangle hydrostatic tank')
    parser.add_argument('output', type=Path)
    parser.add_argument('mode', choices=('mirror', 'product', 'ferrand'))
    parser.add_argument('--mirror-continuity', action='store_true')
    args = parser.parse_args()
    experiment(args.spec, args.output.resolve(), args.mode, args.mirror_continuity)
