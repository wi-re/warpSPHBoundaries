"""Compare a DDT1-only channel trajectory to the pressure-work control."""
import argparse
from pathlib import Path

import numpy as np

from compare_channel_work import load_json, write_csv
from plot_poiseuille import startup


def trajectory_metrics(directory):
    run = load_json(directory / 'summary.json')
    history = load_json(directory / 'trajectory.json')
    end = history[-1]
    profile = load_json(directory / 'profiles.json')[-1]
    assert profile['t'] == end['t'] and abs(end['t'] - 10) < .001
    y, u, _ = np.asarray(profile['samples']).T
    exact, _, _ = startup(run, end['t'], y + run['gap']/2)
    window = [r for r in history if 6325 <= r['step'] < 7906]
    np.testing.assert_array_equal([r['step'] for r in window], np.arange(6325, 7906))
    return dict(time_s=end['t'], steps_in_window=len(window),
                wall_pressure_work_8_to_10_uJ_kg=1e6*sum(r['work_wall_pressure_J_kg'] for r in window),
                wall_viscous_work_8_to_10_uJ_kg=1e6*sum(r['work_wall_viscosity_J_kg'] for r in window),
                rms_streamwise_error_mm_s=1000*np.sqrt(np.mean((u-exact)**2)),
                rms_transverse_mm_s=1000*end['rms_crossflow'],
                wall_rms_transverse_mm_s=1000*end['rms_crossflow_wall_band'])


def compare(trial, control):
    run = load_json(trial / 'summary.json')
    baseline = load_json(control / 'summary.json')
    for key in ('fluid_initial_sha256', 'gap', 'support', 'drive', 'drive_scale_nu',
                'initial_dt', 'steps', 'contact', 'shifting', 'viscosity_term', 'eos'):
        assert run[key] == baseline[key], key
    assert not run['diverged'] and run['stop_reason'] is None
    configs = []
    for directory in (control, trial):
        manifest = next(directory.rglob('resolvedConfiguration.json'))
        config = load_json(manifest)['solverConfig']
        for region in config['regions']:
            region.pop('sdf', None)  # Serialized Python function includes its checkout path.
        config.pop('schemeName')
        configs.append(config)
    terms = [c['diffusionParams'].pop('densityDiffusionTerm') for c in configs]
    assert terms == ['fourtakas2019', 'dualsphysicsDDT1'] and configs[0] == configs[1]
    rows = []
    for directory, term in zip((control, trial), terms, strict=True):
        rows.append(dict(term=term, **trajectory_metrics(directory)))
    write_csv(trial / 'comparison.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path)
    parser.add_argument('control', type=Path)
    args = parser.parse_args()
    compare(args.trial, args.control)
