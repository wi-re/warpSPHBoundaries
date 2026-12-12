"""Score release-density and artificial-viscosity controls on matched Lobovský particles."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from compare_channel_work import load_json, write_csv
from compare_lobovsky_reference import compare


def score(root, dual):
    cases = [
        ('Baseline', 'baseline'),
        ('Stock release density', 'initial-density'),
        ('Viscosity denominator', 'denominator'),
        ('Viscosity density weight', 'density-weight'),
        ('Both viscosity terms', 'both-viscosity'),
        ('All three', 'all-three'),
    ]
    baseline = root.parent / 'timestep-replay'
    runs = [(label, (baseline if key == 'baseline' else root / key) / 'fp64') for label, key in cases]
    compare(root, dual, runs=runs)
    with (root / 'comparison.csv').open() as stream:
        pressure = {row['solver']: row for row in csv.DictReader(stream)}
    initial = load_json(baseline / 'fp64/setup.json')
    early = []
    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout='constrained')
    for (label, key), (_, directory) in zip(cases, runs, strict=True):
        setup = load_json(directory / 'setup.json')
        assert all(setup[k] == v for k, v in initial.items() if k != 'initial_fluid')
        for field, checksum in initial['initial_fluid'].items():
            expected_change = field == 'densities' and key in ('initial-density', 'all-three')
            assert (setup['initial_fluid'][field] != checksum) == expected_change
        history = np.genfromtxt(directory.parent / 'matched-fluid-history.csv', delimiter=',', names=True)
        with (root / 'frozen' / key / 'rates.csv').open() as stream:
            stage = {(row['region'], row['quantity']): float(row['error_rms'])
                     for row in csv.DictReader(stream) if row['step'] == '2676' and row['stage'] == 'predictor'}
        sample, = history[history['accepted_steps'] == 2676]
        assert sample['near_bed_count'] == 724
        result = dict(run=label, time_s=sample['time_s'],
                      bed_position_vector_rms_mm=sample['near_bed_position_vector_rms_mm'],
                      bed_velocity_vector_rms_m_s=sample['near_bed_velocity_vector_rms_m_s'])
        for region, prefix in [('near bed', 'common_state'), ('near bed, independently evolved fluid', 'own_state')]:
            for force in ('pressure', 'viscosity'):
                result[f'{prefix}_{force}_accel_component_rms'] = stage[region, f'{force}_m_s2']
        result['impulse_Pa_s'] = pressure[label]['impulse_Pa_s']
        early.append(result)
        line, = ax.semilogy(history['time_s'], history['near_bed_velocity_vector_rms_m_s'],
                            label=label, lw=2 if key in ('baseline', 'all-three') else 1.4)
        ax.plot(sample['time_s'], sample['near_bed_velocity_vector_rms_m_s'], 'o', ms=4, color=line.get_color())
    ax.set(xlim=(0, .45), xlabel='Time after release (s)', ylabel='Near-bed velocity RMS difference (m/s)')
    ax.grid(axis='y', alpha=.25)
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(root / 'bed-velocity-history.png', dpi=160)
    plt.close(fig)
    write_csv(root / 'bed-comparison.csv', early)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('dual', type=Path)
    args = parser.parse_args()
    score(args.root, args.dual)
