"""Compare free-slip wall treatments against one inviscid Taylor–Green cell."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from math import pi
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from warpSPHCases.tank import fixed_tank_walls
from check_mirrored_hydrostatic_tank import tank_geometry
from warpSPH.cases.common.plotting import Field, particlePlot
from warpSPH.cases.common.weaklyCompressible import (
    boundaryRegion, buildRegionSystem, configureWeaklyCompressible, fluidRegion, shapeSdf,
)
from warpSPH.cases.periodic.tgvWeaklyCompressible import tgvWeaklyCompressibleCase
from warpSPH.configurations.region import BCType
from warpSPH.modules.eos.weaklyCompressible import weaklyCompressibleEOS
from warpSPH.rigidBody import attachRigidBodies
from warpSPH.runner import CaseSpec, run
from warpSPH.runner.media import encodeFrames
from warpSPHCore import ParticleType


LENGTH, U, RHO, SOUND_SPEED = 1., 1., 1., 20.


def reference(positions):
    """One phase-shifted Taylor–Green cell with zero normal flow on all faces."""
    x, y = (pi / LENGTH * positions).T
    velocity = U * torch.stack((x.cos() * y.sin(), -x.sin() * y.cos()), dim=1)
    pressure = -.25 * RHO * U**2 * ((2 * x).cos() + (2 * y).cos())
    return velocity, pressure


def measure(ctx, state, time, *, fields=None):
    fluid = state.kinds == ParticleType.Fluid.value
    xy, velocity = state.positions[fluid], state.velocities[fluid]
    exact_velocity, exact_pressure = reference(xy)
    velocity_error = (velocity - exact_velocity).norm(dim=1)
    pressure_error = weaklyCompressibleEOS(state, ctx.schemeConfig)[fluid] - exact_pressure
    pressure_offset = pressure_error.mean()
    pressure_error = pressure_error - pressure_offset
    gap = LENGTH / 2 - xy.abs().amax(dim=1)
    wall = gap < ctx.spec.n_h * ctx.config.dx
    energy = .5 * (state.masses[fluid] * velocity.square().sum(1)).sum()
    outside = gap < 0
    values = torch.stack((velocity_error[wall].mean(), velocity_error[~wall].mean(),
                          pressure_error[wall].abs().mean(), pressure_error[~wall].abs().mean(),
                          energy, pressure_offset, outside.sum().to(xy.dtype), (-gap.min()).clamp_min(0.))).tolist()
    if fields is not None:
        fields.extend(torch.cat((xy, velocity_error[:, None], pressure_error[:, None]), dim=1).tolist())
    wall_u, bulk_u, wall_p, bulk_p, ke, offset, crossed, penetration = values
    return dict(time_s=time, wall_velocity_mae_m_s=wall_u, bulk_velocity_mae_m_s=bulk_u,
                wall_pressure_mae_pa=wall_p, bulk_pressure_mae_pa=bulk_p, pressure_offset_pa=offset,
                kinetic_energy_j=ke, outside=int(crossed), penetration_m=penetration)


def plot_comparison(analytic, sampled, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    figure = Figure(figsize=(10, 12), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(4, 2)
    runs = (analytic, sampled)
    labels = ('Analytic walls', 'Sampled walls')
    velocity_limit = max(row[2] for run in runs for row in run['final_fields'])
    pressure_magnitudes = sorted(abs(row[3]) for run in runs for row in run['final_fields'])
    pressure_limit = pressure_magnitudes[round(.99 * (len(pressure_magnitudes) - 1))]
    for column, (run, label, color) in enumerate(zip(runs, labels, ('#1863a7', '#bf4c21'), strict=True)):
        x, y, velocity, pressure = zip(*run['final_fields'], strict=True)
        speed_map = axes[0, column].scatter(x, y, c=velocity, s=6, linewidths=0, cmap='magma', vmin=0,
                                           vmax=velocity_limit)
        pressure_map = axes[1, column].scatter(x, y, c=pressure, s=6, linewidths=0, cmap='RdBu_r',
                                              vmin=-pressure_limit, vmax=pressure_limit)
        axes[0, column].set_title(f'{label} at {run["history"][-1]["time_s"]:.2f} s')
        for ax in axes[:2, column]:
            ax.set(xlim=(-.52, .52), ylim=(-.52, .52), aspect='equal', xlabel='x (m)', ylabel='y (m)')
            ax.add_patch(Rectangle((-.5, -.5), 1., 1., fill=False, edgecolor='.35', linewidth=.6))
        history = run['history']
        time = [row['time_s'] for row in history]
        for axis, key in zip(axes[2], ('velocity_mae_m_s', 'pressure_mae_pa'), strict=True):
            for band, linestyle in (('wall', '-'), ('bulk', '--')):
                axis.plot(time, [row[f'{band}_{key}'] for row in history], color=color, linestyle=linestyle,
                          label=f'{label}, {band}')
        axes[3, 0].plot(time, [row['pressure_offset_pa'] for row in history], color=color, label=label)
        exact_energy = RHO * U**2 * LENGTH**2 / 4
        axes[3, 1].plot(time, [100 * row['kinetic_energy_j'] / exact_energy for row in history],
                        color=color, label=label)
    figure.colorbar(speed_map, ax=axes[0], label='Velocity error magnitude (m/s)')
    figure.colorbar(pressure_map, ax=axes[1], extend='both', label='Pressure error after mean offset (Pa)')
    axes[3, 1].axhline(100, color='black', linestyle=':', linewidth=1, label='Exact solution')
    labels = ('Mean velocity error (m/s)', 'Mean absolute pressure error (Pa)',
              'Mean pressure offset (Pa)', 'Kinetic energy (% of exact)')
    for axis, label in zip(axes[2:].flat, labels, strict=True):
        axis.set(xlabel='Time (s)', ylabel=label)
        axis.grid(alpha=.2)
        axis.legend(fontsize=8, frameon=False)
    figure.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('walls', choices=('analytic', 'sampled'))
    parser.add_argument('--nx', type=int, default=64)
    parser.add_argument('--until', type=float, default=5.)
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    analytic = args.walls == 'analytic'
    history = []
    next_sample = .05
    setup = {}

    def configure(ctx):
        configureWeaklyCompressible(ctx)
        # Center-align fluid cells within the physical box.
        ctx.config.domain.min += ctx.config.dx / 2
        ctx.config.domain.max += ctx.config.dx / 2

    def build(ctx):
        fluid = fluidRegion(ctx, shapeSdf('box', [LENGTH / 2] * 2))
        if analytic:
            system = buildRegionSystem(ctx, [fluid])
            walls = tank_geometry(ctx, True, width=LENGTH, height=LENGTH)
            system.state = fixed_tank_walls(system.state, walls, wall_kind=BCType.freeSlip)
        else:
            exterior = shapeSdf('box', [LENGTH / 2] * 2, invert=True)
            system = buildRegionSystem(ctx, [fluid, boundaryRegion(ctx, exterior, kind=BCType.freeSlip)])
            system.state = attachRigidBodies(system.state, ctx.config.regions)
        return system

    def initialize(ctx, system):
        tgvWeaklyCompressibleCase.initialConditions(ctx, system)
        state = system.state
        state.pressures = weaklyCompressibleEOS(state, ctx.schemeConfig)
        fluid = state.kinds == ParticleType.Fluid.value
        setup.update(dx_m=ctx.config.dx, support_m=float(state.supports[fluid][0]),
                     initial_dt_s=float(ctx.config.dt), fluid_count=int(fluid.sum()),
                     shifting=ctx.schemeConfig.shiftProperties.active,
                     initial_fluid={key: sha256(getattr(state, key)[fluid].cpu().numpy().tobytes()).hexdigest()
                                    for key in ('positions', 'velocities', 'masses', 'supports', 'densities')})
        history.append(measure(ctx, state, 0.))

    def observe(ctx, system):
        nonlocal next_sample
        t = ctx.readTime(system)
        if t >= next_sample:
            history.append(measure(ctx, system.state, t))
            next_sample += .05
        return {}

    fields = [Field('velocities', 'Fluid speed (m/s)', mapping='L2Norm', vMin=0.),
              Field('pressures', 'Pressure (Pa)', colorMap='RdBu', colorMapKind='diverging', flip=True, midPoint=0.)]
    plot, update = particlePlot(fields, figsize=(16, 8))
    base = tgvWeaklyCompressibleCase
    case = replace(base, name='walledTaylorGreen', configureScheme=configure, buildSystem=build,
                   initialConditions=initialize, diagnostics=observe, setupPlot=plot, updatePlot=update)
    spec = CaseSpec(caseName=case.name, scheme=case.scheme, params=dict(case.params)).merged(**case.defaults)
    spec = spec.merged(
        caseName=case.name, L=LENGTH, nx=args.nx, periodic=False, kernel='Wendland4',
        device='cuda:0', precision='float32', integrationScheme='symplecticEuler', cudaGraph=True,
        tLimit=args.until, plot=not args.no_video, show=False, video=False, store=False,
        plotBackend='vispy', plotInterval=max(1, round(1.5 * args.nx)), exportRoot=str(output),
        quiet=True, progress=True,
        params=dict(band=4, rho0=RHO, uMag=U, inviscid=True, alpha=0., nu=0.,
                    k=2 * pi / LENGTH, phase=0., initialPressure=True, soundSpeed=SOUND_SPEED,
                    targetDt=.0004 * 64 / args.nx, freeSurface=False, gravity=False, markerSize=5),
        schemeOverrides=dict(elementMirrorPressure=analytic, pressureForceTerm='nonConservative',
                             mdbcNoPenShiftMode='impulse',
                             diffusionParams=dict(densityDiffusionTerm='fourtakas2019')),
    )
    spec.save(output / 'caseSpec.json')
    result = run(case, spec)
    final_fields = []
    end = result.trajectory[-1]['t']
    final = measure(result.ctx, result.state.state, end, fields=final_fields)
    if history[-1]['time_s'] == end:
        history[-1] = final
    else:
        history.append(final)
    summary = dict(setup=setup, steps=result.nSteps, diverged=result.diverged, stop_reason=result.stopReason,
                   history=history, final_fields=final_fields)
    (output / 'summary.json').write_text(json.dumps(summary) + '\n')
    if spec.plot and not encodeFrames(result.ctx.imagePath, str(output), gif=False):
        raise RuntimeError('No Taylor–Green video was encoded')


if __name__ == '__main__':
    main()
