"""Locate work and density-variance production on the eight near-wall material rows."""
import argparse
import csv
import filecmp
from pathlib import Path

import numpy as np

from compare_channel_pressure import measurements, plot_onset, sorted_sites
from compare_channel_work import load_json, write_csv


def dual_rates(root, reference, steps, dx):
    """Sort the two actual interaction sums by step, material row and initial column."""
    frames = sorted((reference/'dual/data').glob('PartCsv_*.csv'))
    assert len(frames) == 21
    assert all(filecmp.cmp(p, root/'dual/data'/p.name, shallow=False) for p in frames)
    with frames[0].open() as stream:
        rows = [r for r in csv.DictReader(stream, delimiter=';') if int(r['Type']) == 3]
    sites = np.array([[float(r['Pos.x [m]']), float(r['Pos.z [m]'])] for r in rows])
    near = np.minimum(sites[:, 1], 1-sites[:, 1]) < 4*dx
    order, sites = sorted_sites(sites[near], dx)
    ids = np.array([int(r['Idp']) for r in rows])[near][order]
    with (root/'dual.log').open() as stream:
        raw = np.loadtxt((line[5:] for line in stream if line.startswith('RATE,')), delimiter=',')
    lookup = {uid: i for i, uid in enumerate(ids)}
    columns = np.array([lookup[int(uid)] for uid in raw[:, 1]])
    by_stage = np.lexsort((raw[:, 2], columns, raw[:, 0]))
    raw = raw[by_stage].reshape(len(range(0, steps, 8)), len(ids), 2, -1)
    np.testing.assert_array_equal(raw[:, 0, 0, 0], np.arange(0, steps, 8))
    np.testing.assert_array_equal(raw[:, :, :, 0], np.broadcast_to(raw[:, :1, :1, 0], raw.shape[:3]))
    np.testing.assert_array_equal(raw[:, :, :, 1], np.broadcast_to(ids[None, :, None], raw.shape[:3]))
    np.testing.assert_array_equal(raw[:, :, :, 2], np.broadcast_to([0, 1], raw.shape[:3]))
    np.testing.assert_array_equal(raw[:, :, 0, 3], raw[:, :, 1, 3])
    values = raw[:, :, :, 3:].sum(axis=2)
    values[..., 0] = raw[:, :, 0, 3].astype('f4')
    return sites, values


def density_statistics(data):
    # Subtract each row's own instantaneous mean before taking any time average.
    fluct = data-data.mean(axis=2, keepdims=True)
    rho, total_c, diffusion, cx, cz, shear, stream_departure = np.moveaxis(fluct, -1, 0)

    def rms(x):
        return np.sqrt(np.mean(x*x))

    result = dict(density_fluctuation_rms_kg_m3=rms(rho),
                  continuity_split_residual_rms = rms(total_c-cx-cz),
                  streamwise_split_residual_rms = rms(cx-shear-stream_departure))
    for label, term in [('continuity', total_c), ('diffusion', diffusion), ('streamwise', cx),
                        ('transverse', cz), ('row_shear', shear), ('streamwise_departure', stream_departure)]:
        result['rms_'+label] = rms(term)
        result['cov_'+label] = np.mean(rho*term)
    return result


def compare(root, prior, control):
    run = load_json(root/'warp/summary.json')
    baseline = load_json(control/'summary.json')
    assert run['fluid_initial_sha256'] == baseline['fluid_initial_sha256']
    assert run['steps'] == baseline['steps'] == 7906 and not run['diverged']
    assert run['shifting'] is False and run['contact'] == 'off'
    hist = load_json(root/'warp/trajectory.json')
    base_hist = load_json(control/'trajectory.json')
    np.testing.assert_array_equal([h['rms_crossflow_wall_band'] for h in hist],
                                  [h['rms_crossflow_wall_band'] for h in base_hist])
    trace = np.load(root/'warp/pressure-kicks.npy', mmap_mode='r')
    warp_rates = np.load(root/'warp/density-rates.npy')
    order, sites = sorted_sites(np.load(root/'warp/pressure-sites.npz')['sites'], run['dx'])
    dual_sites, dual = dual_rates(root, prior, len(trace), run['dx'])
    np.testing.assert_array_equal(sites, dual_sites)
    heights, counts = np.unique(sites[:, 1], return_counts=True)
    np.testing.assert_array_equal(counts, np.full(8, 25))
    with (prior/'pressure-windows.csv').open() as stream:
        windows = [r for r in csv.DictReader(stream) if r['solver'] == 'DualSPHysics']
    with (root/'dual/RunPARTs.csv').open() as stream:
        boundaries = np.cumsum([int(r['Steps'].replace(',', '')) for r in csv.DictReader(stream, delimiter=';')
                                if r['Part'].isdigit()])
    assert boundaries[0] == 0 and boundaries[-1] == len(trace)
    dt = float(np.float32(run['initial_dt']))
    stats, pressure = [], []
    warp_rates = warp_rates[:, order]
    for base in windows:
        a, b = int(base['first_step']), int(base['stop_step'])
        assert a in boundaries and b in boundaries
        start, stop = float(base['start_s']), float(base['stop_s'])
        block = trace[a:b, order].reshape(b-a, 8, 25, 10)
        w, _ = measurements(block, dt, heights, True, run['period'])
        independent = sum(h['work_wall_pressure_J_kg'] for h in hist[a+1:b+1])
        np.testing.assert_allclose(w['pressure_J_kg'], independent, rtol=1e-9, atol=1e-20)
        key = dict(start_s=start, stop_s=stop, first_step=a, stop_step=b)
        for solver, rates, work in [('DualSPHysics', dual, base), ('warpSPH', warp_rates, w)]:
            subset = rates[(a+7)//8:(b+7)//8].reshape(-1, 8, 25, 7)
            stats.append(dict(**key, solver=solver, samples=len(subset), **density_statistics(subset)))
            pressure.append(dict(**key, solver=solver, **{k: float(work[k]) if work[k] != '' else ''
                                                         for k in w if k in base}))
    write_csv(root/'density-windows.csv', stats)
    write_csv(root/'pressure-windows.csv', pressure)
    plot_onset(root, pressure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'prior', 'control'):
        parser.add_argument(name, type=Path)
    opts = parser.parse_args()
    compare(opts.root, opts.prior, opts.control)
