"""Report the accepted velocity kick's pressure and viscous reactions on a 2D cylinder."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal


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


def shedding(time, lift, start):
    """Measure lift cycles from samples in units of D/U."""
    uniform = np.arange(time[0] + .05, time[-1] - .05, .1)
    if len(uniform) < 30:
        return None
    # Average the force within each 0.1 D/U bin before looking for cycles.
    edges = np.searchsorted(time, np.r_[uniform - .05, uniform[-1] + .05])
    counts = np.diff(edges)
    binned = np.interp(uniform, time, lift)
    np.divide(np.diff(np.r_[0, np.cumsum(lift)][edges]), counts, out=binned, where=counts > 0)
    lowpass = signal.butter(4, .5, fs=10, output='sos')
    smoothed = signal.sosfiltfilt(lowpass, binned)
    late = uniform >= start
    if late.sum() < 3 or np.ptp(binned[late]) == 0:
        return None
    peaks, _ = signal.find_peaks(smoothed, distance=30, prominence=.15*np.ptp(smoothed[late]))
    peaks = uniform[peaks[late[peaks]]]
    periods = np.diff(peaks)
    frequencies, power = signal.periodogram(signal.detrend(binned[late]), fs=10, window='hann', nfft=8192)
    band = (frequencies >= 1/np.ptp(uniform[late])) & (frequencies <= .5)
    return dict(lift_half_range=float(.5*np.ptp(smoothed[late])), peak_times=peaks.tolist(),
                periods=periods.tolist(), peak_strouhal=float(1/periods.mean()) if len(periods) >= 2 else None,
                spectral_strouhal=float(frequencies[band][power[band].argmax()]) if band.any() else None)


def report(directory, average_from):
    summary = json.loads((directory/'summary.json').read_text())
    params = summary['initialized']
    samples = np.genfromtxt(directory/'forces.csv', delimiter=',', names=True)
    t = samples['force_time']
    if len(t) != summary['steps'] or not np.isfinite(t).all() or not (np.diff(t) > 0).all():
        raise ValueError('Expected one finite, ordered midpoint force per accepted step')
    if not t[0] <= average_from < t[-1]:
        raise ValueError('The averaging interval must start within the measured record')
    scale = .5*params['rho0']*params['speed']**2*params['diameter']
    convection = params['diameter']/params['speed']
    components = {}
    for channel in ('pressure', 'viscous'):
        drag, lift = samples[f'{channel}_drag'], samples[f'{channel}_lift']
        if np.isnan(drag).all() and np.isnan(lift).all():
            continue
        if not np.isfinite(drag).all() or not np.isfinite(lift).all():
            raise ValueError(f'Incomplete or nonfinite {channel} loads')
        components[f'C_D_{channel}'] = drag/scale
        components[f'C_L_{channel}'] = lift/scale
    if not components:
        raise ValueError('No cylinder loads were measured')
    signals = {}
    if len(components) == 4:
        drag = samples['pressure_drag'] + samples['viscous_drag']
        lift = samples['pressure_lift'] + samples['viscous_lift']
        signals.update(drag=drag, lift=lift, C_D=drag/scale, C_L=lift/scale)
    signals.update(components)
    with (directory/'cylinder-loads.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        columns = {'drag': 'drag_N_per_m', 'lift': 'lift_N_per_m'}
        writer.writerow(['t_mid_s', 'tU_over_D', *(columns.get(name, name) for name in signals)])
        writer.writerows(zip(t, t/convection, *signals.values(), strict=True))

    middle = .5*(average_from+t[-1])
    windows = {}
    for label, start, end in [('full_record', t[0], t[-1]), ('late', average_from, t[-1]),
                              ('late_first_half', average_from, middle), ('late_second_half', middle, t[-1])]:
        windows[label] = dict(start=float(start), end=float(end),
                              **{key: window_stats(t, values, start, end) for key, values in signals.items()})
    check = samples['force_balance_error']
    metrics = dict(samples=len(t), force_scale_N_per_m=scale, windows=windows,
                   shedding={key: shedding(t/convection, signals[key], average_from/convection)
                             for key in ('C_L', 'C_L_pressure') if key in signals})
    if np.isfinite(check).all():
        metrics['max_component_force_balance_error_N_per_m'] = float(check.max())
    (directory/'load-statistics.json').write_text(json.dumps(metrics, indent=2)+'\n')

    plot_history(t, signals, average_from, directory/'drag-lift.png')
    return metrics


def plot_history(t, signals, average_from, destination):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9.6, 6.4), layout='constrained')
    for axis, symbol in zip(axes, ('D', 'L'), strict=True):
        name = f'C_{symbol}'
        axis.axvspan(average_from, t[-1], color='#edf0f2', zorder=-1)
        for key, label, color in [(f'{name}_pressure', 'Pressure', '#c66a24'),
                                  (f'{name}_viscous', 'Viscous', '#248778'),
                                  (name, 'Total', '#273e63')]:
            if key in signals:
                axis.plot(t, signals[key], color=color, lw=1, label=label)
        axis.axhline(0, color='#555', lw=.5)
        axis.set_ylabel('Drag coefficient $C_D$' if symbol == 'D' else 'Lift coefficient $C_L$')
        axis.grid(alpha=.2)
    axes[0].set_title('Cylinder wake loads')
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
