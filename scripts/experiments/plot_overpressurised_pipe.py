"""Plot the frozen pressure gradients and the evolved Fig. 3 controls."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def compare(root):
    cases = {report.parent.name: json.loads(report.read_text()) for report in sorted(root.glob('*/summary.json'))}
    baseline = cases['mirror']['first']
    for name, case in cases.items():
        for key in ('lattice', 'pressure', 'support', 'rest_density', 'sound_speed', 'timestep'):
            if case['first'][key] != baseline[key]:
                raise ValueError(f'{name} changes the initial {key}')

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    gradient, speed, drift, pressure = axes.flat
    rows = baseline['rows'][:4]
    for key, label in (('mirror', 'Mirrored wall'), ('eq17', 'Ferrand comparison, Eq. 17'),
                       ('eq23', 'Ferrand, Eq. 23')):
        gradient.plot([row['height_above_floor'] for row in rows],
                      [row['mean_ay'][key] for row in rows], 'o-', label=label)
    gradient.axhline(0., color='.4', lw=.8)
    gradient.set(xlabel='Height above floor (m)', ylabel='Initial normal acceleration (m/s²)')
    gradient.legend(frameon=False)
    metrics = {}
    initial_pressure = abs(baseline['pressure'])
    pressure_scale = 100. / initial_pressure if initial_pressure else 1.
    pressure_unit = '%' if initial_pressure else 'pressure units'
    for name, case in cases.items():
        if case['diverged']:
            metrics[name] = dict(stop=case['stop'], final_time=case['last']['t'])
            continue
        trajectory = json.loads((root / name / 'trajectory.json').read_text())
        t = [row['t'] for row in trajectory]
        values = {key: [row[key] for row in trajectory]
                  for key in ('peak_speed', 'peak_normal_displacement_dx', 'pressure_rms_about_initial')}
        speed.plot(t, values['peak_speed'], label=name)
        drift.plot(t, values['peak_normal_displacement_dx'], label=name)
        pressure_error = [pressure_scale * value for value in values['pressure_rms_about_initial']]
        pressure.plot(t, pressure_error, label=name)
        metrics[name] = dict(initial_peak_acceleration=case['first']['peak_acceleration'],
                             peak_speed=max(values['peak_speed']), final_speed=values['peak_speed'][-1],
                             final_time=t[-1], final_displacement_dx=values['peak_normal_displacement_dx'][-1],
                             final_pressure_rms=values['pressure_rms_about_initial'][-1])
        if initial_pressure:
            metrics[name]['final_pressure_rms_percent'] = pressure_error[-1]
    speed.set(xlabel='Time (s)', ylabel='Peak fluid speed (m/s)')
    drift.set(xlabel='Time (s)', ylabel='Peak wall-normal displacement (Δx)')
    pressure.set(xlabel='Time (s)', ylabel=f'Pressure RMS from initial value ({pressure_unit})')
    for axis, linthresh in ((speed, 1.e-6), (drift, 1.e-6), (pressure, 1.e-5)):
        axis.set_yscale('symlog', linthresh=linthresh)
        axis.set_ylim(bottom=0.)
    speed.legend(frameon=False, fontsize=8, ncol=2)
    for axis in axes.flat:
        axis.grid(alpha=.25)
    fig.savefig(root / 'comparison.png', dpi=160)
    plt.close(fig)
    for failure in sorted(root.glob('*/failure.json')):
        report = json.loads(failure.read_text())
        metrics[failure.parent.name] = dict(stop=report['message'], final_time=report['last'].get('t'))
    (root / 'comparison.json').write_text(json.dumps(metrics, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    compare(parser.parse_args().root)
