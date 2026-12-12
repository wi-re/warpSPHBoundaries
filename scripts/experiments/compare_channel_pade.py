"""Compare the accepted Padé channel trajectory with the three pressure-onset runs."""

import argparse
import csv
from pathlib import Path

import numpy as np

from compare_channel_pressure import measurements, sorted_sites
from compare_channel_work import load_json, write_csv
from compare_dualsphysics_poiseuille import dual_profiles
from plot_poiseuille import startup


def compare(trial, baseline):
    run = load_json(trial/'summary.json')
    original = baseline/'warp'
    assert not run['diverged'] and run['stop_reason'] is None
    assert run['fluid_initial_sha256'] == load_json(original/'summary.json')['fluid_initial_sha256']
    configs = [load_json(p/'resolvedConfiguration.json') for p in (original, trial)]
    for config in configs:
        del config['spec']['exportRoot']
        for region in config['solverConfig']['regions']:
            region.pop('sdf', None)
    assert configs[0] == configs[1]
    with (baseline/'pressure-windows.csv').open() as stream:
        windows = list(csv.DictReader(stream))
    sites = np.load(trial/'pressure-sites.npz')
    original_sites = np.load(original/'pressure-sites.npz')
    np.testing.assert_array_equal(sites['id'], original_sites['id'])
    np.testing.assert_array_equal(sites['sites'], original_sites['sites'])
    order, cells = sorted_sites(sites['sites'], run['dx'])
    height, counts = np.unique(cells[:, 1], return_counts=True)
    assert np.all(counts == counts[0])
    raw = np.load(trial/'pressure-kicks.npy', mmap_mode='r')
    history = load_json(trial/'trajectory.json')
    dt = float(np.float32(run['initial_dt']))
    assert len(raw) == run['steps'] == 7906
    departures = []
    for name in ('warp', 'warp-midpoint'):
        reference = np.load(baseline/name/'pressure-kicks.npy', mmap_mode='r')
        for col, field in [(4, 'midpoint fluid pressure'), (7, 'midpoint transverse pressure acceleration')]:
            different = np.flatnonzero(np.any(raw[:, :, col] != reference[:, :, col], axis=1))
            first = int(different[0]) if len(different) else None
            departures.append(dict(reference=name, field=field, first_different_kick=first,
                                   kick_start_s=first*dt if first is not None else None))
    write_csv(trial/'first-differences.csv', departures)
    np.testing.assert_array_equal(raw[1:, :, 0], raw[:-1, :, 1])
    work = dt*np.mean((raw[:, :, 0] + raw[:, :, 1])/2*raw[:, :, 7], axis=1)
    np.testing.assert_allclose(work, [h['work_wall_pressure_J_kg'] for h in history[1:]], rtol=1e-10, atol=1e-22)
    for w in [w for w in windows if w['solver'] == 'warpSPH']:
        start, end = int(w['first_step']), int(w['stop_step'])
        interval = raw[start:end, order].reshape(end-start, len(height), counts[0], -1)
        stats, _ = measurements(interval, dt, height, True, run['period'])
        windows.append(dict(w, solver='warpSPH Padé', **stats))
    write_csv(trial/'comparison-windows.csv', windows)

    endpoints = []
    for solver, path in [('DualSPHysics', None), ('warpSPH', original),
                         ('warpSPH midpoint continuity', baseline/'warp-midpoint'), ('warpSPH Padé', trial)]:
        if path is None:
            t, fields = list(dual_profiles(baseline/'dual'))[-1]
            z, u, v = fields.T
            wall = np.minimum(z, run['gap']-z) <= run['support']
            transverse = np.sqrt(np.mean(v*v))
            wall_transverse = np.sqrt(np.mean(v[wall]**2))
        else:
            last = load_json(path/'trajectory.json')[-1]
            profile = load_json(path/'profiles.json')[-1]
            assert profile['t'] == last['t'] and profile['step'] == run['steps']
            t = last['t']
            y, u, _ = np.asarray(profile['samples']).T
            z = y + run['gap']/2
            transverse, wall_transverse = last['rms_crossflow'], last['rms_crossflow_wall_band']
        assert abs(t-10) < .001 and len(z) == run['fluid_count']
        exact = startup(run, t, z)[0]
        combined = [w for w in windows if w['solver'] == solver and float(w['stop_s'])-float(w['start_s']) > 1]
        assert len(combined) == 1
        endpoints.append(dict(solver=solver, time_s=t,
                              wall_pressure_work_8_to_10_uJ_kg=float(combined[0]['pressure_J_kg'])*1e6,
                              rms_streamwise_error_mm_s=1000*np.sqrt(np.mean((u-exact)**2)),
                              rms_transverse_mm_s=1000*transverse, wall_rms_transverse_mm_s=1000*wall_transverse))
    write_csv(trial/'comparison.csv', endpoints)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('baseline', type=Path)
    args = parser.parse_args()
    compare(args.trial, args.baseline)
