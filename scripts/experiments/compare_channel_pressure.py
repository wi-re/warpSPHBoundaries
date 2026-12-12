"""Resolve transverse pressure work by magnitude, alignment, neighbor kind and material row."""

import argparse
import csv
import gzip
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from compare_channel_work import load_json, write_csv


def sorted_sites(sites, dx):
    cells = np.rint(sites / dx - .5).astype(int)
    order = np.lexsort((cells[:, 0], cells[:, 1]))
    assert np.unique(cells, axis=0).shape == cells.shape
    return order, cells[order]


def dual_trace(root, run, steps):
    with (root/'dual/data/PartCsv_0000.csv').open() as stream:
        particles = [r for r in csv.DictReader(stream, delimiter=';') if int(r['Type']) == 3]
    points = np.array([[float(r['Pos.x [m]']), float(r['Pos.z [m]'])] for r in particles])
    ids = np.array([int(r['Idp']) for r in particles])
    wall = np.minimum(points[:, 1], run['gap']-points[:, 1]) <= run['support']
    order, sites = sorted_sites(points[wall], run['dx'])
    ids = ids[wall][order]
    by_id = np.argsort(ids)
    trace = np.empty((steps, len(ids), 7))
    step = 0
    with gzip.open(root/'dual.log.gz', 'rb') as stream:
        batch = []
        for line in stream:
            if not line.startswith(b'PRESSURE_KICK,'):
                continue
            batch.append(line[len(b'PRESSURE_KICK,'):])
            if len(batch) < len(ids):
                continue
            rows = np.loadtxt(batch, delimiter=',')
            batch.clear()
            rows = rows[np.argsort(rows[:, 1])]
            np.testing.assert_array_equal(rows[:, 0], step)
            np.testing.assert_array_equal(rows[:, 1], ids[by_id])
            # Recover the native FP32 velocity, acceleration and pressure from the probe text.
            rows[:, 2:7] = rows[:, 2:7].astype('f4')
            trace[step, by_id] = rows[:, 2:]
            step += 1
    assert not batch and step == steps
    return sites, trace


def measurements(a, dt, row_numbers, warp, period):
    # a has shape (steps, initial rows, periodic columns, fields).
    old, new, fluid, wall, pressure = np.moveaxis(a[..., :5], -1, 0)
    v = (old + new)/2
    acceleration = a[..., 7] if warp else fluid+wall
    duration = len(a)*dt

    def work(force):
        return duration * np.mean(v*force)

    def rms(q):
        return np.sqrt(np.mean(q*q))

    def fluct(q):
        return q - q.mean(axis=2, keepdims=True)

    vr, ar = rms(v), rms(acceleration)
    total = work(acceleration)
    # Each material row is ordered by initial streamwise position. Wrap the
    # spacing across the periodic seam, then subtract the uniform spacing.
    spacing = np.roll(a[..., 5], -1, axis=2) - a[..., 5]
    spacing -= period*np.rint(spacing/period)
    result = dict(v_rms_m_s=vr, a_rms_m_s2=ar, alignment=np.mean(v*acceleration)/(vr*ar) if vr*ar else 0.,
                  p_rms_Pa=rms(pressure), p_within_row_rms_Pa=rms(fluct(pressure)),
                  z_within_row_rms_m=rms(fluct(a[..., 6])),
                  x_spacing_error_rms_m=rms(spacing-period/a.shape[2]),
                  pressure_J_kg=total, fluid_pairs_J_kg=work(fluid), wall_pairs_J_kg=work(wall),
                  row_fluctuation_J_kg=duration*np.mean(fluct(v)*fluct(acceleration)),
                  row_mean_J_kg=duration*np.mean(v.mean(axis=2)*acceleration.mean(axis=2)))
    if warp:
        result.update(row_mean_field_J_kg=work(a[..., 8]), row_mean_wall_field_J_kg=work(a[..., 9]),
                      split_residual_rms_m_s2=rms(acceleration-fluid-wall))
    else:
        result.update(row_mean_field_J_kg='', row_mean_wall_field_J_kg='', split_residual_rms_m_s2='')
    np.testing.assert_allclose(total, result['row_mean_J_kg']+result['row_fluctuation_J_kg'], atol=1e-20)
    row_work = duration*np.mean(v*acceleration, axis=(0, 2))
    layers = [dict(initial_row=int(r), pressure_J_kg=w) for r, w in zip(row_numbers, row_work, strict=True)]
    return result, layers


def plot_onset(root, windows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), layout='constrained', sharex=True)
    for solver, style in [('DualSPHysics', 'o-'), ('warpSPH', 's-'),
                          ('warpSPH midpoint continuity', '^--')]:
        rows = [r for r in windows if r['solver'] == solver and r['stop_s'] - r['start_s'] < 1]
        if rows:
            time = [(r['start_s'] + r['stop_s'])/2 for r in rows]
            for ax, key, scale in zip(axes, ('p_within_row_rms_Pa', 'pressure_J_kg'), (1e3, 1e6)):
                ax.plot(time, [scale*r[key] for r in rows], style, markersize=3, label=solver)
    for ax in axes:
        ax.set(xlabel='Time at interval midpoint (s)', yscale='log', xlim=(0, 10))
        ax.grid(axis='y', alpha=.25)
    axes[0].set_ylabel('Within-row fluid pressure, RMS (mPa)')
    axes[1].set_ylabel('Transverse pressure work per 0.5 s (µJ/kg)')
    axes[0].legend(fontsize=8)
    fig.savefig(root/'pressure-onset.png', dpi=160)
    plt.close(fig)


def compare(root, previous):
    run = load_json(root/'warp/summary.json')
    history = load_json(root/'warp/trajectory.json')
    prior_history = load_json(previous/'warp/trajectory.json')
    for observed, original in zip(history, prior_history, strict=True):
        for field in ('step', 't', 'bulk_speed', 'rms_crossflow', 'rms_crossflow_wall_band', 'maxVelocity'):
            assert observed[field] == original[field], (observed['step'], field)
    for particle_file in (root/'dual/data').glob('PartCsv_*.csv'):
        assert particle_file.read_bytes() == (previous/'dual/data'/particle_file.name).read_bytes()
    saved = np.load(root/'warp/pressure-sites.npz')
    order, sites = sorted_sites(saved['sites'], run['dx'])
    warp = np.load(root/'warp/pressure-kicks.npy', mmap_mode='r')
    dual_sites, dual = dual_trace(root, run, len(warp))
    np.testing.assert_array_equal(sites, dual_sites)
    heights, counts = np.unique(sites[:, 1], return_counts=True)
    assert np.all(counts == round(run['period']/run['dx']))
    with (root/'dual/RunPARTs.csv').open() as stream:
        frames = [r for r in csv.DictReader(stream, delimiter=';') if r['Part'].isdigit()]
    boundaries = np.cumsum([int(r['Steps'].replace(',', '')) for r in frames])
    assert boundaries[0] == 0 and boundaries[-1] == len(warp) == run['steps']
    with (previous/'steps.csv').open() as stream:
        reference = {(r['solver'], int(r['step'])): float(r['pressure_J_kg'])
                     for r in csv.DictReader(stream) if r['region'] == 'wall'}
    windows, layers, first = [], [], []
    traces = [('DualSPHysics', dual, run['initial_dt']),
              ('warpSPH', warp[:, order], float(np.float32(run['initial_dt'])))]
    if (root/'warp-midpoint/summary.json').exists():
        control = root/'warp-midpoint'
        control_run = load_json(control/'summary.json')
        assert run['fluid_initial_sha256'] == control_run['fluid_initial_sha256']
        np.testing.assert_array_equal(np.load(control/'pressure-sites.npz')['sites'], saved['sites'])
        config = load_json(root/'warp/resolvedConfiguration.json')['solverConfig']
        changed = load_json(control/'resolvedConfiguration.json')['solverConfig']
        assert config['timeCentredContinuity'] and not changed['timeCentredContinuity']
        # Region SDFs contain process-specific callable addresses in the manifest.
        for settings in (config, changed):
            for r in settings['regions']:
                r.pop('sdf', None)
        assert dict(config, timeCentredContinuity=False) == changed
        midpoint = np.load(control/'pressure-kicks.npy', mmap_mode='r')
        assert midpoint.shape == warp.shape
        traces.append(('warpSPH midpoint continuity', midpoint[:, order], float(np.float32(run['initial_dt']))))
    for solver, raw, dt in traces:
        raw = raw.reshape(len(raw), len(heights), counts[0], -1)
        np.testing.assert_array_equal(raw[1:, ..., 0], raw[:-1, ..., 1])
        is_warp = solver.startswith('warpSPH')
        force = raw[..., 7] if is_warp else raw[..., 2]+raw[..., 3]
        velocity = (raw[..., 0]+raw[..., 1])/2
        work = dt*np.mean(velocity*force, axis=(1, 2))
        if is_warp:
            snapshots = history if solver == 'warpSPH' else load_json(control/'trajectory.json')
            recorded = [h['work_wall_pressure_J_kg'] for h in snapshots[1:]]
            np.testing.assert_allclose(work, recorded, rtol=1e-10, atol=1e-22)
        overlap = [i for i in range(len(raw)) if (solver, i) in reference]
        if solver in ('DualSPHysics', 'warpSPH'):
            assert len(overlap) == 3162
            np.testing.assert_allclose(work[overlap], [reference[solver, i] for i in overlap], rtol=1e-9, atol=1e-22)
        for name, data in [('pressure', raw[..., 4]), ('acceleration', force), ('velocity', raw[..., 1])]:
            n = np.flatnonzero(np.any(data != 0, axis=(1, 2)))[0]
            first.append(dict(solver=solver, field=name, step=n, start_s=n*dt,
                              rms=np.sqrt(np.mean(data[n]**2)), max_abs=np.max(abs(data[n]))))
        for start, stop in [*zip(boundaries, boundaries[1:]), (boundaries[16], boundaries[-1])]:
            summary, layer = measurements(raw[start:stop], dt, heights, is_warp, run['period'])
            label = dict(solver=solver, first_step=start, stop_step=stop, start_s=start*dt, stop_s=stop*dt)
            windows.append(dict(label, **summary))
            layers.extend(dict(label, **r) for r in layer)
    write_csv(root/'pressure-windows.csv', windows)
    write_csv(root/'pressure-layers.csv', layers)
    write_csv(root/'first-kicks.csv', first)
    plot_onset(root, windows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('previous_work', type=Path)
    args = parser.parse_args()
    compare(args.root, args.previous_work)
