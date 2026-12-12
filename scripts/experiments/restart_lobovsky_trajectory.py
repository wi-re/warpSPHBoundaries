"""Advance the registered warpSPH dam-break scheme from an observed fluid state."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np

from check_lobovsky_matched_steps import match_release_sites, read_particles
from compare_channel_work import load_json, write_csv
from compare_lobovsky_reference import wall_probe
from lobovsky_wall_fit import install_stock_ghosts
from replay_lobovsky_equations import by_id, read_rows
from run_lobovsky_impact import configure, dambreakCase
from warpSPH.runner import CaseSpec, run


def vector_rms(values):
    return np.sqrt(np.mean(np.sum(values**2, axis=1)))


def advance(root, dual, observer, source, until, out, at_release=False):
    baseline = root / 'bed-ablation/all-three/fp64'
    setup = load_json(baseline / 'setup.json')
    origin = np.array(setup['tank_min_m'])
    dt = np.genfromtxt(root / 'timestep-replay/accepted-dt.csv', delimiter=',', names=True)
    times = np.r_[dt['time_s'], dt['time_s'][-1] + dt['dt_s'][-1]]
    pairs = read_rows(observer, 'PAIR')
    start = 0 if at_release else int(max(pairs[:, 0]))
    start_rows = by_id(pairs[(pairs[:, 0] == start) & (pairs[:, 1] == 0) & (pairs[:, 3] == 0)], 2)
    np.testing.assert_allclose(start_rows[:, 4], times[start], rtol=0, atol=1e-12)
    release = read_particles(dual / 'snapshots/fluid_0000.csv')
    np.testing.assert_array_equal(start_rows[:, 2], release[:, 2])
    stop = int(np.searchsorted(times, until))
    assert 0 <= start < stop < len(dt)
    with (dual / 'run/RunPARTs.csv').open() as stream:
        records = [r for r in csv.DictReader(stream, delimiter=';') if r['Part'].isdigit()]
    parts = {int(i): int(r['Part']) for i, r in zip(np.cumsum([int(r['Steps']) for r in records]), records, strict=True)}
    scores, gauge = [], []
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(next(baseline.glob('*/trajectory.h5'))) as h:
        order = match_release_sites(h, setup, release)

        def frame(i):
            key = f'frame_{i-1:05d}'
            assert abs(float(h['times'][key][0]) - times[i]) < 1e-12
            return key

        def initialize(ctx, system):
            dambreakCase.initialConditions(ctx, system)
            state = system.state
            assert ctx.scheme.name == 'DualSPHysics' and str(state.positions.dtype) == 'torch.float64'
            np.testing.assert_allclose(state.positions[order].cpu().numpy() - origin, release[:, :2], atol=4e-8, rtol=0)
            install_stock_ghosts(state, ctx.scratch['interiorDomain'].min, ctx.config.dx, root/'wall-reconstruction/wall-fit.csv')
            native_fields = [start_rows[:, 5:7] + origin, start_rows[:, 7:9].astype('f4'), start_rows[:, 9].astype('f4')]
            names = ('positions', 'velocities', 'densities')
            if start == 0:
                # The initial coordinate dataset may be exported in FP32.
                # Use the registered lattice and the matched release densities.
                fields = [state.positions[order].cpu().numpy(), state.velocities[order].cpu().numpy(),
                          h['combinedDensities'][:][order]]
            else:
                fields = [h[name][frame(start)][:][order] for name in names]
            if source == 'dual':
                fields = native_fields
            elif source in names:
                j = names.index(source)
                fields[j] = native_fields[j]
            elif source == 'pair':
                error2 = np.sum((fields[1] - native_fields[1])**2, axis=1)
                worst = np.argsort(error2)[-2:]
                selected = [dict(id=int(start_rows[j, 2]), x_m=start_rows[j, 5], z_m=start_rows[j, 6],
                                 squared_velocity_error_fraction=error2[j]/error2.sum()) for j in worst]
                write_csv(out/'replaced-particles.csv', selected)
                for values, native in zip(fields, native_fields, strict=True):
                    values[worst] = native[worst]
            for name, data in zip(names, fields, strict=True):
                arr = getattr(state, name)
                arr[order] = arr.new_tensor(data)
            system.adjacency = None
            system.t = float(times[start])
            ctx.config.dt = float(dt['dt_s'][start])

        def step_index(ctx, system):
            t = ctx.readTime(system)
            i = int(np.searchsorted(times, t - 1e-12))
            assert abs(times[i] - t) < 1e-12
            return i

        def timestep(ctx, system):
            return float(dt['dt_s'][step_index(ctx, system)])

        def observe(ctx, system):
            i = step_index(ctx, system)
            if i not in parts and i != start+1:
                return {}
            fields = [getattr(system.state, name)[order].detach().cpu().numpy()
                      for name in ('positions','velocities','densities')]
            x, v, rho = fields
            if i == start + 1 and source == 'warp':
                for name, values in zip(('positions','velocities','densities'), fields, strict=True):
                    np.testing.assert_allclose(values, h[name][frame(i)][:][order], rtol=1e-11, atol=1e-11)
            if i not in parts:
                return {}
            p, k = wall_probe(x-origin, rho, .025, .020, setup['sound_speed_m_s'])
            gauge.append(dict(step=i, part=parts[i], time_s=times[i], pressure_kPa=p/1000, kernel_sum=k))
            snapshot = dual/'snapshots'/f'fluid_{parts[i]:04d}.csv'
            if not snapshot.exists():
                return {}
            native = read_particles(snapshot)
            np.testing.assert_array_equal(native[:, 2], release[:, 2])
            original_v = h['velocities'][frame(i)][:][order] if i else h['combinedVelocities'][:][order]
            delta = v - native[:, 3:5]
            inherited = original_v - v
            bed = native[:, 1] < .020
            for region, mask in [('bed', bed), ('above bed', ~bed), ('all', np.ones(len(bed), dtype=bool))]:
                scores.append(dict(step=i, time_s=times[i], region=region, count=mask.sum(),
                                   original_vs_dual_m_s=vector_rms(original_v[mask] - native[mask, 3:5]),
                                   restarted_vs_dual_m_s=vector_rms(delta[mask]),
                                   original_vs_restarted_m_s=vector_rms(inherited[mask]),
                                   restarted_vs_dual_position_mm=1000*vector_rms(x[mask]-origin-native[mask, :2]),
                                   restarted_vs_dual_density_kg_m3=np.sqrt(np.mean((rho[mask]-native[mask, 5])**2))))
            return {}

        case = replace(dambreakCase, configureScheme=configure, initialConditions=initialize,
                       timestep=timestep, diagnostics=observe)
        spec = CaseSpec.load(baseline/'caseSpec.json').merged(
            nSteps=stop-start, tLimit=times[stop], plot=False, progress=False, store=False,
            video=False, resumeStepOffset=start, exportRoot=str(out))
        result = run(case, spec)
        assert not result.diverged and result.nSteps == stop-start
        np.testing.assert_allclose([r['t'] for r in result.trajectory], times[start:stop+1], atol=1e-12, rtol=0)
    write_csv(out/'trajectory-errors.csv', scores)
    write_csv(out/'p1.csv', gauge)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'dual', 'observer'):
        parser.add_argument(name, type=Path)
    parser.add_argument('source', choices=('warp', 'dual', 'pair', 'positions', 'velocities', 'densities'))
    parser.add_argument('until', type=float)
    parser.add_argument('out', type=Path)
    parser.add_argument('--at-release', action='store_true')
    args = parser.parse_args()
    advance(args.root, args.dual, args.observer, args.source, args.until, args.out, args.at_release)
