"""Run a registered channel scheme and save the same 21 outputs as the native solver."""
import argparse
import csv
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from compare_channel_precision import analytic_errors
from compare_channel_seams import compare_frames
from compare_channel_work import load_json, write_csv
from compare_dualsphysics_poiseuille import dual_profiles
from dualsphysics.stock_options import stock_options
from run_channel_drag import run_channel


def compare(root, prior, scheme, stock_deck):
    boundary = stock_options(ET.parse(stock_deck).getroot()) if scheme == 'DualSPHysics' else None
    run_dir = root / scheme
    with (prior/'dual/RunPARTs.csv').open() as handle:
        records = [r for r in csv.DictReader(handle, delimiter=';') if r['Part'].isdigit()]
    times = np.array([float(r['TimeStep [s]']) for r in records])
    steps = np.cumsum([int(r['Steps'].replace(',', '')) for r in records])
    frame_steps = set(steps)

    def record(ctx, system, step):
        if step in frame_steps:
            state = system.state
            fluid = state.kinds == 0
            np.savez(run_dir/f'fluid-{step:04d}.npz', positions=state.positions[fluid].cpu().numpy(),
                     velocities=state.velocities[fluid].cpu().numpy(), densities=state.densities[fluid].cpu().numpy(),
                     ids=state.UIDs[fluid].cpu().numpy())

    diverged = run_channel(run_dir, 'sampled', 50, 10.001, int(steps[-1]), False, shifting=False,
                           poiseuille=True, contact='off', scheme=scheme, accepted_observer=record, stock=boundary)
    assert not diverged
    run = load_json(run_dir/'summary.json')
    trajectory = load_json(run_dir/'trajectory.json')
    np.testing.assert_allclose([trajectory[i]['t'] for i in steps], times, rtol=0, atol=1e-6)
    compare_frames(run_dir, prior)
    rows = []
    for i in steps[1:]:
        with np.load(run_dir/f'fluid-{i:04d}.npz') as f:
            rows.append(analytic_errors(scheme, run, trajectory[i]['t'], f['positions'][:, 1]+run['gap']/2,
                                        *f['velocities'].T))
    write_csv(run_dir/'analytic-errors.csv', rows)


def score(root, prior):
    base = load_json(root/'deltaSPH/summary.json')
    replica = load_json(root/'DualSPHysics/summary.json')
    for field in ('fluid_initial_sha256', 'period', 'gap', 'dx', 'support', 'drive_scale_nu',
                  'c0', 'body_acceleration', 'eos', 'shifting', 'contact', 'steps', 'initial_dt'):
        assert base[field] == replica[field], field
    rows = []
    for key in ('Native DualSPHysics', 'DualSPHysics', 'deltaSPH'):
        row = dict(solver=key)
        if key.startswith('Native'):
            fields = [analytic_errors(key, base, t, *particles.T)
                      for t, particles in dual_profiles(prior/'dual') if t > 0]
            for component in ('streamwise', 'transverse'):
                row[f'{component}_rmse_vs_native_mm_s'] = 0.
        else:
            with (root/key/'analytic-errors.csv').open() as stream:
                fields = list(csv.DictReader(stream))
            paired = np.genfromtxt(root/key/'fluid-by-distance.csv', delimiter=',', names=True,
                                   encoding='utf-8', dtype=None)
            samples = paired[(paired['step'] > 0) & (paired['region'] == 'all')]
            assert len(samples) == 20
            for component in ('streamwise', 'transverse'):
                row[f'{component}_rmse_vs_native_mm_s'] = np.mean(samples[f'{component}_difference_rms_mm_s']**2)**.5
        assert len(fields) == 20
        for component in ('streamwise', 'transverse'):
            errors = np.array([float(frame[f'{component}_rms_mm_s']) for frame in fields])
            row[f'{component}_rmse_vs_exact_mm_s'] = np.mean(errors**2)**.5
            row[f'{component}_final_rmse_vs_exact_mm_s'] = errors[-1]
        rows.append(row)
    write_csv(root/'comparison.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('native_reference', type=Path)
    parser.add_argument('scheme', choices=('DualSPHysics', 'deltaSPH', 'score'))
    parser.add_argument('--stock-deck', type=Path,
                        default=Path(__file__).with_name('dualsphysics') / 'Poiseuille_Def.xml',
                        help='XML input for the native Poiseuille run (defaults to its versioned definition)')
    args = parser.parse_args()
    if args.scheme == 'score':
        score(args.output, args.native_reference)
    else:
        compare(args.output, args.native_reference, args.scheme, args.stock_deck)
