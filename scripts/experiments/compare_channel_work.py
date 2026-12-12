"""Close the transverse kinetic-energy budget on each solver's own channel trajectory."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from compare_dualsphysics_poiseuille import dual_profiles


def load_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def dual_budgets(root, gap, support):
    with (root/'dual/data/PartCsv_0000.csv').open() as stream:
        initial = sorted((int(row['Idp']), float(row['Pos.z [m]']))
                         for row in csv.DictReader(stream, delimiter=';') if int(row['Type']) == 3)
    ids, z = np.array(initial).T
    wall = np.minimum(z, gap-z) <= support
    previous = None
    rows = []
    with gzip.open(root/'dual.log.gz', 'rb') as stream:
        batch = []
        for line in stream:
            if not line.startswith(b'WORK,'):
                continue
            batch.append(line[5:])
            if len(batch) < len(ids):
                continue
            a = np.loadtxt(batch, delimiter=',')
            batch.clear()
            a = a[np.argsort(a[:, 1])]
            step, _, time, dt = a[0, :4]
            np.testing.assert_array_equal(a[:, 1], ids)
            for col in (0, 2, 3):
                np.testing.assert_array_equal(a[:, col], a[0, col])
            np.testing.assert_array_equal(np.minimum(a[:, 4], gap-a[:, 4]) <= support, wall)
            # The probe prints the solver's float velocities and force sums with 9 significant digits.
            old, new, fluid_p, fluid_v, wall_p, wall_v = a[:, 5:].astype('f4').astype(float).T
            if previous is not None:
                np.testing.assert_array_equal(old, previous)
            previous = new
            weight = dt * (old+new)/2
            for name, mask in [('all', slice(None)), ('wall', wall)]:
                rows.append(dict(solver='DualSPHysics', region=name, step=int(step), time_s=time, dt_s=dt,
                                 start_J_kg=np.mean(old[mask]**2)/2, end_J_kg=np.mean(new[mask]**2)/2,
                                 pressure_J_kg=np.mean((weight * (fluid_p+wall_p))[mask]),
                                 viscosity_J_kg=np.mean((weight * (fluid_v+wall_v))[mask])))
        if batch:
            raise ValueError('Incomplete DualSPHysics kick')
    return rows


def warp_budgets(root):
    run = load_json(root/'warp/summary.json')
    if run['diverged'] or run['shifting'] or run['contact'] != 'off':
        raise ValueError('Expected a completed unshifted run without contact')
    dt = float(np.float32(run['initial_dt']))
    history = load_json(root/'warp/trajectory.json')
    rows = []
    for before, after in zip(history, history[1:]):
        if 'work_wall_start_J_kg' not in after:
            continue
        for region, metric in [('all', 'rms_crossflow'), ('wall', 'rms_crossflow_wall_band')]:
            values = {key: after[f'work_{region}_{key}'] for key in
                      ['start_J_kg', 'end_J_kg', 'pressure_J_kg', 'viscosity_J_kg']}
            for end, snapshot in [('start', before), ('end', after)]:
                # Independent channel diagnostic accumulates mean squared speed in FP32.
                np.testing.assert_allclose(values[end+'_J_kg'], snapshot[metric]**2/2, rtol=1e-6, atol=0)
            rows.append(dict(solver='warpSPH', region=region, step=after['step'], time_s=before['t'], dt_s=dt,
                             **values))
    return run, rows


def summarize(rows, boundaries):
    result = []
    for solver in ('DualSPHysics', 'warpSPH'):
        for region in ('all', 'wall'):
            history = [r for r in rows if r['solver'] == solver and r['region'] == region]
            np.testing.assert_array_equal([r['step'] for r in history], np.arange(boundaries[0], boundaries[-1]))
            # Half-second bins, plus the requested 8–10 s interval.
            intervals = [*zip(boundaries, boundaries[1:]), (boundaries[4], boundaries[-1])]
            for start, stop in intervals:
                window = history[start-boundaries[0]:stop-boundaries[0]]
                pressure = sum(r['pressure_J_kg'] for r in window)
                viscosity = sum(r['viscosity_J_kg'] for r in window)
                # Trapezoidal integral of <vz^2>. Work divided by this measures the
                # signed power per unit mean-square transverse velocity (1/s).
                motion = sum(r['dt_s'] * (r['start_J_kg'] + r['end_J_kg']) for r in window)
                delta = window[-1]['end_J_kg'] - window[0]['start_J_kg']
                residual = delta - pressure - viscosity
                absolute_residual = sum(abs(r['end_J_kg'] - r['start_J_kg'] - r['pressure_J_kg'] -
                                            r['viscosity_J_kg']) for r in window)
                result.append(dict(solver=solver, region=region, first_step=start, stop_step=stop,
                                   start_s=window[0]['time_s'], stop_s=window[-1]['time_s'] + window[-1]['dt_s'],
                                   start_J_kg=window[0]['start_J_kg'], end_J_kg=window[-1]['end_J_kg'],
                                   pressure_J_kg=pressure, viscosity_J_kg=viscosity, gain_J_kg=delta,
                                   residual_J_kg=residual, sum_abs_step_residual_J_kg=absolute_residual,
                                   pressure_per_motion_s_inv=pressure/motion,
                                   viscosity_per_motion_s_inv=viscosity/motion))
    return result


def plot_windows(root, windows):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10, 4), layout='constrained')
    axes[0].set_yscale('symlog', linthresh=.001)
    for ax, solver in zip(axes, ('DualSPHysics', 'warpSPH')):
        bins = [r for r in windows if r['region'] == 'wall' and r['solver'] == solver and
                r['stop_s'] - r['start_s'] < 1]
        mid = np.array([(r['start_s'] + r['stop_s'])/2 for r in bins])
        for key, label, style in [('pressure', 'Pressure', 'o-'), ('viscosity', 'Viscosity', 's-'),
                                  ('gain', 'Kinetic-energy change', 'k.-')]:
            ax.plot(mid, [1e6*r[key+'_J_kg'] for r in bins], style, label=label)
        ax.axhline(0, color='0.6', linewidth=.7)
        ax.set(xlabel='Time at bin midpoint (s)', title=solver)
    axes[0].set_ylabel('Near-wall transverse work per 0.5 s (µJ/kg)')
    axes[0].legend(fontsize=8)
    fig.savefig(root/'wall-work.png', dpi=160)
    plt.close(fig)


def compare(root):
    run, warp = warp_budgets(root)
    rows = dual_budgets(root, run['gap'], run['support']) + warp
    # Match half-second particle frames by accepted step count in the fixed-step run.
    with (root/'dual/RunPARTs.csv').open() as stream:
        frames = [r for r in csv.DictReader(stream, delimiter=';') if r['Part'].isdigit()]
    counts = np.cumsum([int(r['Steps'].replace(',', '')) for r in frames])
    boundaries = counts[12:21]
    assert len(boundaries) == 9
    windows = summarize(rows, boundaries)
    ends = {(r['region'], r['step']+1): r['end_J_kg'] for r in rows if r['solver'] == 'DualSPHysics'}
    for step, (_, particles) in zip(counts, dual_profiles(root/'dual'), strict=True):
        if step <= boundaries[0] or step > boundaries[-1]:
            continue
        z, _, v = particles.T
        wall = np.minimum(z, run['gap']-z) <= run['support']
        for region, velocity in [('all', v), ('wall', v[wall])]:
            # The stock particle CSV stores eight significant decimal digits.
            np.testing.assert_allclose(ends[region, step], np.mean(velocity**2)/2, rtol=1e-7, atol=0)
    write_csv(root/'steps.csv', rows)
    write_csv(root/'windows.csv', windows)
    plot_windows(root, windows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    compare(parser.parse_args().root)
