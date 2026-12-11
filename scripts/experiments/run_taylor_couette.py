"""Run circular Couette spin-up with the current Warp δ-SPH solver."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from math import pi
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_mirrored_hydrostatic_tank import fixed_tank_walls
from warpSPH.cases.common.plotting import Field, particlePlot
from warpSPH.cases.common.weaklyCompressible import (
    boundaryRegion, buildRegionSystem, fluidRegion, setupTimestep, shapeSdf,
)
from warpSPH.cases.wallBounded.movingObstacle import movingObstacleCase
from warpSPH.configurations.region import BCType
from warpSPH.geometry import ParticleSet
from warpSPH.rigidBody import attachRigidBodies
from warpSPH.runner import CaseSpec, run
from warpSPH.runner.media import encodeFrames
from warpSPH.sample import sampleShellv2
from warpSPHBoundaries import fluxbridge as fb
from warpSPHCore import ParticleType


INNER, OUTER = .2, .5
OMEGA, NU, RHO = 1., .0185, 1.
COEFFICIENT = OMEGA * INNER**2 * OUTER**2 / (OUTER**2 - INNER**2)


def exact_velocity(radius):
    return COEFFICIENT * (1 / radius - radius / OUTER**2)


def radial_velocity(positions, velocities, radius):
    return (positions * velocities).sum(dim=1) / radius


def plot_radial_velocity(runs, path, earlier_profiles=()):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10.5, 4), layout='constrained')
    FigureCanvasAgg(figure)
    history, profile = figure.subplots(1, 2)
    profile.axhline(0, color='black', linewidth=1, linestyle='--', label='Exact solution')
    colors = {'Analytic walls': '#1863a7', 'Sampled walls': '#bf4c21'}
    for label, result in runs.items():
        times, peaks = zip(*result['radial_peaks'], strict=True)
        color = colors[label]
        history.semilogy(times, [1000 * peak if peak > 0 else float('nan') for peak in peaks],
                         color=color, label=f'{label}, C4 rings')
        radius, velocity = zip(*result['radial_samples'], strict=True)
        profile.scatter(radius, [1000 * speed for speed in velocity], s=6, alpha=.35,
                        linewidths=0, color=color, label=label)
    for label, samples in earlier_profiles:
        history.scatter([row['time_s'] for row in samples],
                        [1000 * row['max_abs_radial_velocity_m_s'] for row in samples],
                        marker='x', s=25, color=colors[label], label=f'{label}, C2 grid')
    end = max(result['end_s'] for result in runs.values())
    history.set(xlabel='Time (s)', ylabel='Peak absolute radial velocity (mm/s)',
                title='Radial motion during spin-up', xlim=(0, 1.02 * end))
    profile.set(xlabel='Radius (m)', ylabel='Signed radial velocity (mm/s)',
                title=f'Radial velocity at {end:.1f} s', xlim=(INNER, OUTER))
    for axis in (history, profile):
        axis.grid(alpha=.2)
        axis.legend(frameon=False, fontsize=8)
    figure.savefig(path, dpi=180)


def plot_profiles(profiles, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 4), layout='constrained')
    FigureCanvasAgg(figure)
    velocity, error = figure.subplots(1, 2)
    radii = [INNER + i * (OUTER - INNER) / 200 for i in range(201)]
    velocity.plot(radii, [exact_velocity(r) for r in radii], '--', color='black', label='Exact steady profile')
    for sample in profiles:
        t = sample['time_s']
        if sample is not profiles[-1] and t > 5.01:
            continue
        bins = sample['bins']
        velocity.plot([row['radius_m'] for row in bins], [row['velocity_m_s'] for row in bins],
                      '.-', label=f'{t:g} s' if t < 1 else f'{t:.1f} s')
    final = profiles[-1]
    error.axhline(0, color='black', linestyle='--', linewidth=1)
    error.plot([row['radius_m'] for row in final['bins']],
               [1000 * (row['velocity_m_s'] - row['exact_m_s']) for row in final['bins']], '.-')
    velocity.set(xlabel='Radius (m)', ylabel='Azimuthal velocity (m/s)', title='Taylor–Couette spin-up')
    error.set(xlabel='Radius (m)', ylabel='Simulated minus exact (mm/s)',
              title=f'Profile error at {final["time_s"]:.1f} s')
    velocity.legend()
    for axis in (velocity, error):
        axis.set_xlim(INNER, OUTER)
        axis.grid(alpha=.2)
    figure.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('walls', choices=('sampled', 'analytic'))
    parser.add_argument('--nx', type=int, default=50,
                        help='Requested spacings across the diameter, rounded to put both walls between rings')
    parser.add_argument('--until', type=float, default=25.)
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    if args.nx < 1:
        parser.error('--nx must be positive')
    # Over each five radial cells, two lie inside the inner cylinder.
    nx = 10 * max(1, round(args.nx / 10))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    analytic = args.walls == 'analytic'
    profiles = []
    radial_peaks = [(0., 0.)]
    radial_sample_interval = .1
    next_radial_sample = radial_sample_interval
    targets = iter(t for t in (1., 2., 5., 10., 15., 20.) if t < args.until)
    next_target = next(targets, float('inf'))
    setup = dict(sampling='sampleShellv2', requested_nx=args.nx, nx=nx,
                 inner_radius_m=INNER, outer_radius_m=OUTER, rotation_rad_s=OMEGA,
                 kinematic_viscosity_m2_s=NU, rest_density_kg_m3=RHO,
                 gap_reynolds=OMEGA * INNER * (OUTER - INNER) / NU,
                 exact_inner_torque_per_depth_N=-4 * pi * RHO * NU * COEFFICIENT)

    def build(ctx):
        inner = shapeSdf('circle', INNER)
        interior = shapeSdf('circle', OUTER)
        outer = shapeSdf('circle', OUTER, invert=True)
        particles, shells = sampleShellv2(ctx.config.nx // 2, ctx.config.domain, ctx.config.targetNeighbors)
        # Use the standard shell areas for masses and the common support of
        # the wall solver, as in warpSPH's sampled cylinder wake.
        particles = particles._replace(supports=torch.full_like(particles.supports, ctx.spec.n_h * ctx.config.dx))
        inner_shells = round(INNER / ctx.config.dx)
        outer_shells = ctx.spec.nx // 2
        inner_end = sum(len(shell[4]) for shell in shells[:inner_shells])
        outer_end = sum(len(shell[4]) for shell in shells[:outer_shells])
        inner_rows = ParticleSet(*(field[:inner_end] for field in particles))
        fluid_rows = ParticleSet(*(field[inner_end:outer_end] for field in particles))
        outer_rows = ParticleSet(*(field[outer_end:] for field in particles))
        setup.update(fluid_rings=outer_shells - inner_shells)
        fluid = fluidRegion(ctx, interior, particles=fluid_rows)
        if not analytic:
            return buildRegionSystem(ctx, [fluid, boundaryRegion(ctx, inner, kind=BCType.noSlip, particles=inner_rows),
                                          boundaryRegion(ctx, outer, kind=BCType.noSlip, particles=outer_rows)])

        system = buildRegionSystem(ctx, [fluid], solidSdfs=(inner,))
        positions = system.state.positions
        walls = tuple(fb.Discretization('discs', positions.new_zeros((1, 1, 2)), positions.new_tensor([r]))
                      for r in (INNER, -OUTER))
        system.state = fixed_tank_walls(system.state, walls)
        return system

    def initialize(ctx, system):
        setupTimestep(ctx, system)
        if not analytic:
            system.state = attachRigidBodies(system.state, ctx.config.regions)
        state = system.state
        state.bodyVelocities[0, 2] = OMEGA
        fluid = state.kinds == ParticleType.Fluid.value
        radius = state.positions[fluid].norm(dim=1)
        setup.update(dx_m=ctx.config.dx, support_m=float(state.supports[fluid][0]),
                     initial_wall_gaps_m=[float(radius.min()) - INNER, OUTER - float(radius.max())],
                     fluid_count=int(fluid.sum()), initial_dt_s=float(ctx.config.dt),
                     sampled_wall_particles=int((state.kinds == ParticleType.Boundary.value).sum()),
                     c0_m_s=ctx.schemeConfig.fluid.fixedSoundSpeed,
                     viscosity=ctx.schemeConfig.diffusionParams.viscousTerm.name,
                     shifting=ctx.schemeConfig.shiftProperties.active,
                     initial_fluid={key: sha256(getattr(state, key)[fluid].cpu().numpy().tobytes()).hexdigest()
                                    for key in ('positions', 'velocities', 'densities', 'masses', 'supports')})
        (output / 'setup.json').write_text(json.dumps(setup, indent=2) + '\n')

    def profile(state, t, *, radial_samples=None):
        fluid = state.kinds == ParticleType.Fluid.value
        positions = state.positions[fluid]
        velocities = state.velocities[fluid]
        x, y = positions.T
        u, v = velocities.T
        radius = torch.hypot(x, y)
        tangent = (x * v - y * u) / radius
        radial = radial_velocity(positions, velocities, radius)
        if radial_samples is not None:
            radial_samples.extend(torch.stack((radius, radial), dim=1).tolist())
        edges = torch.linspace(INNER, OUTER, 13, device=radius.device, dtype=radius.dtype)
        bins = (radius[None, :] >= edges[:-1, None]) & (radius[None, :] < edges[1:, None])
        weights = bins.to(radius.dtype)
        count = weights.sum(1)
        averages = (weights @ torch.stack((radius, tangent, exact_velocity(radius)), dim=1)) / count[:, None]
        rows = [dict(radius_m=r, velocity_m_s=speed, exact_m_s=exact, count=int(n))
                for (r, speed, exact), n in zip(averages.tolist(), count.tolist(), strict=True) if n]
        penetration = torch.maximum(INNER - radius, radius - OUTER)
        return dict(time_s=t, bins=rows, max_abs_radial_velocity_m_s=float(radial.abs().max()),
                    inside_wall=int((penetration > 0).sum()),
                    max_penetration_m=max(0., float(penetration.max())),
                    tangential_mae_m_s=float((tangent - exact_velocity(radius)).abs().mean()),
                    tangential_peak_m_s=float(tangent.max()))

    def observe(ctx, system):
        nonlocal next_target, next_radial_sample
        t = ctx.readTime(system)
        if t >= next_target:
            profiles.append(profile(system.state, t))
            next_target = next(targets, float('inf'))
        if t >= next_radial_sample:
            state = system.state
            fluid = state.kinds == ParticleType.Fluid.value
            positions = state.positions[fluid]
            radius = torch.hypot(*positions.T)
            peak = radial_velocity(positions, state.velocities[fluid], radius).abs().max()
            radial_peaks.append((t, float(peak)))
            next_radial_sample += radial_sample_interval
        return {}

    plot, update = particlePlot([Field('velocities', 'Fluid speed (m/s)', mapping='L2Norm', vMin=0.)], figsize=(11, 10))
    case = replace(movingObstacleCase, name='taylorCouette', buildSystem=build, initialConditions=initialize,
                   acceptedStep=None, diagnostics=observe, setupPlot=plot, updatePlot=update)
    spec = CaseSpec(caseName=case.name, scheme=case.scheme, params=dict(case.params)).merged(**case.defaults)
    spec = spec.merged(
        caseName='taylorCouette', L=2 * OUTER, nx=nx, periodic=False, kernel='Wendland4',
        device='cuda:0', precision='float32', integrationScheme='symplecticEuler', cudaGraph=True,
        tLimit=args.until, plot=not args.no_video, show=False, video=False, store=False,
        plotBackend='vispy', plotInterval=max(1, round(1.5 * nx)), exportRoot=str(output),
        quiet=True, progress=True,
        params=dict(band=4, rho0=RHO, obstacleOmega=OMEGA, inviscid=False, nu=NU,
                    soundSpeed=10., targetDt=.001 * 48 / nx, freeSurface=False, gravity=False,
                    markerSize=8, flowDrive='mean'),
        schemeOverrides=dict(elementMirrorPressure=analytic, pressureForceTerm='nonConservative',
                             mdbcNoPenShiftMode='impulse',
                             diffusionParams=dict(viscousTerm='morris1997', densityDiffusionTerm='fourtakas2019')),
    )
    spec.save(output / 'caseSpec.json')
    try:
        result = run(case, spec)
    except NotImplementedError as error:
        (output / 'rejected.json').write_text(json.dumps(dict(error=str(error)), indent=2) + '\n')
        raise
    end = result.trajectory[-1]['t']
    radial_samples = []
    final = profile(result.state.state, end, radial_samples=radial_samples)
    profiles.append(final)
    if end > radial_peaks[-1][0]:
        radial_peaks.append((end, final['max_abs_radial_velocity_m_s']))
    summary = dict(end_s=end, steps=result.nSteps, diverged=result.diverged,
                   stop_reason=result.stopReason, profiles=profiles,
                   radial_peaks=radial_peaks, radial_samples=radial_samples)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    plot_profiles(profiles, output / 'velocity-profile.png')
    plot_radial_velocity({f'{args.walls.capitalize()} walls': summary}, output / 'radial-velocity.png')
    if spec.plot and not encodeFrames(result.ctx.imagePath, str(output), width=1000, gif=False):
        raise RuntimeError('No velocity video was encoded')


if __name__ == '__main__':
    main()
