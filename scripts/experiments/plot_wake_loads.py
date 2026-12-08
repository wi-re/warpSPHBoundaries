"""Report the accepted velocity kick's pressure and viscous reactions on a 2D cylinder."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def window_stats(time, values, start, end):
    """Integrate over the requested window, interpolating the two end samples."""
    inside = (start < time) & (time < end)
    t = np.r_[start, time[inside], end]
    v = np.r_[np.interp(start, time, values), values[inside], np.interp(end, time, values)]
    dt = np.diff(t)
    mean = np.dot(dt, (v[:-1]+v[1:])*.5)/(end-start)
    variance = np.dot(dt, ((v[:-1]-mean)**2 + (v[:-1]-mean)*(v[1:]-mean)
                           + (v[1:]-mean)**2)/3)/(end-start)
    return dict(mean=mean, std=np.sqrt(variance), rms=np.hypot(mean, np.sqrt(variance)),
                minimum=v.min(), maximum=v.max())


def report(directory, average_from):
    summary = json.loads((directory/'summary.json').read_text())
    params = summary['initialized']
    samples = np.genfromtxt(directory/'forces.csv', delimiter=',', names=True)
    t = samples['force_time']
    if len(t) != summary['steps'] or not np.isfinite(samples.tolist()).all() or not (np.diff(t) > 0).all():
        raise ValueError('Expected one finite, ordered midpoint force per accepted step')
    if not t[0] <= average_from < t[-1]:
        raise ValueError('The averaging interval must start within the measured record')
    scale = .5*params['rho0']*params['speed']**2*params['diameter']
    convection = params['diameter']/params['speed']
    drag = samples['pressure_drag']+samples['viscous_drag']
    lift = samples['pressure_lift']+samples['viscous_lift']
    signals = dict(drag=drag, lift=lift, C_D=drag/scale, C_L=lift/scale,
                   C_D_pressure=samples['pressure_drag']/scale, C_L_pressure=samples['pressure_lift']/scale,
                   C_D_viscous=samples['viscous_drag']/scale, C_L_viscous=samples['viscous_lift']/scale)
    with (directory/'cylinder-loads.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['t_mid_s', 'tU_over_D', 'drag_N_per_m', 'lift_N_per_m', *list(signals)[2:]])
        writer.writerows(zip(t, t/convection, *signals.values(), strict=True))

    middle = .5*(average_from+t[-1])
    windows = {}
    for label, start, end in [('full_record', t[0], t[-1]), ('late', average_from, t[-1]),
                              ('late_first_half', average_from, middle), ('late_second_half', middle, t[-1])]:
        windows[label] = dict(start=float(start), end=float(end),
                              **{key: window_stats(t, values, start, end) for key, values in signals.items()})
    metrics = dict(samples=len(t), force_scale_N_per_m=scale,
                   max_component_force_balance_error_N_per_m=float(samples['force_balance_error'].max()),
                   windows=windows)
    (directory/'load-statistics.json').write_text(json.dumps(metrics, indent=2)+'\n')

    plot_history(t, signals, average_from, directory/'drag-lift.png')
    return metrics


def plot_history(t, signals, average_from, destination):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9.6, 6.4), layout='constrained')
    for axis, symbol in zip(axes, ('D', 'L'), strict=True):
        name = f'C_{symbol}'
        axis.axvspan(average_from, t[-1], color='#edf0f2', zorder=-1)
        for channel, color in [('pressure', '#c66a24'), ('viscous', '#248778')]:
            axis.plot(t, signals[f'{name}_{channel}'], color=color, lw=1, label=channel.capitalize())
        axis.plot(t, signals[name], color='#273e63', lw=.86, label='Total')
        axis.axhline(0, color='#555', lw=.5)
        axis.set_ylabel('Drag coefficient $C_D$' if symbol == 'D' else 'Lift coefficient $C_L$')
        axis.grid(alpha=.2)
    axes[0].set_title('Integrated C4 cylinder wake · pressure and viscous reaction')
    axes[0].legend(loc='upper right', ncols=3)
    axes[1].set_xlabel('Simulation time (s) · shaded interval used for the reported means')
    axes[1].set_xlim(0, t[-1])
    fig.savefig(destination, dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--average-from', type=float, required=True)
    args = parser.parse_args()
    report(args.directory, args.average_from)
