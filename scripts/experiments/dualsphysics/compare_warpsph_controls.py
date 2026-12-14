"""Score measured warpSPH trajectories and the existing native benchmark results."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from compare_obstacle_wakes import REFERENCES
from plot_wake_loads import shedding, window_stats
from run_dambreak import GEOMETRIES


def csv_data(path):
    return np.genfromtxt(path, delimiter=',', names=True, encoding='utf-8', dtype=None)


def rmse(a, b):
    return float(np.sqrt(np.mean((a-b)**2)))


def samples(path):
    data = json.loads((path/'comparison-input.json').read_text())
    rows = data.pop('samples')
    if len(rows) < 2 or not np.all(np.diff([r['time_s'] for r in rows]) > 0):
        raise ValueError(f'Invalid time history in {path}')
    return rows, data


def array(rows, field):
    return np.asarray([r[field] for r in rows])


def reached(x, t, station):
    if x[-1] < station:
        return None
    return float(np.interp(station, x, t))


def compare_dam(case, native, runs, result, fig):
    stock = csv_data(native/'physical-history.csv')
    if case == 'martin-moyce':
        _, _, width, _ = GEOMETRIES[case]
        reference = csv_data(native/'front-stations.csv')
        stations = reference['Z']
        elapsed_scale = np.sqrt(2*9.81/width)
        panel = fig.add_subplot()
        for variable, label in [('lab_1p125inch_T', 'Lab, 1⅛ in'),
                                ('lab_2p25inch_T', 'Lab, 2¼ in')]:
            panel.plot(stations, reference[variable], 'o', fillstyle='none', label=label)
        stock_stations = None
        for label, t, front in [('DualSPHysics', stock['time_s'], stock['overall_front_m']),
                                 *((name, array(rows,'time_s'),
                                    array(rows,'front_m')+.5*result[name]['settings']['dx'])
                                   for name, rows in runs.items())]:
            breach = (stock['min_tank_clearance_m'] < -.015625 if label not in runs
                      else array(runs[label], 'outside') > 0)
            if breach.any():
                i = int(np.flatnonzero(breach)[0])
                result[label]['first_breach_one_spacing_s'] = float(t[i])
                t, front = t[:i], front[:i]
            if not len(t):
                continue
            x, i = np.unique(np.maximum.accumulate(front)/width, return_index=True)
            times = np.array([np.nan if x[-1]<z else np.interp(z,x,t[i]) for z in stations])
            times = (times-times[0])*elapsed_scale
            present = np.isfinite(times)
            panel.plot(stations[present], times[present], '.-', label=label)
            row = result[label]
            row['stations_reached'] = int(present.sum())
            for variable in ['lab_1p125inch_T', 'lab_2p25inch_T']:
                match = present & np.isfinite(reference[variable])
                row[variable+'_rmse'] = rmse(times[match], reference[variable][match]) if match.sum()>1 else None
            if stock_stations is None:
                stock_stations = times
            else:
                match = present & np.isfinite(stock_stations)
                row['native_station_rmse'] = rmse(times[match], stock_stations[match]) if match.sum()>1 else None
            row['last_station_elapsed'] = times[-1] if present[-1] else None
            if label in runs:
                row['first_wall_contact_s'] = reached(x, t[i], (4.-.015625)/width)
        panel.set(xlabel='Front from upstream wall, x/a', ylabel='Elapsed time, Δt √(2g/a)')
        panel.legend()
    else:
        reference = csv_data(native/'experimental-stage.csv')
        panels = fig.subplots(1, 3, sharex=True, sharey=True)
        width = GEOMETRIES[case][2]
        for i, (probe, panel) in enumerate(zip(('left','sill','right'),panels)):
            actual = reference[reference['probe'] == probe]
            panel.plot(actual['time_s'], actual['lab_z_over_L'], '.', color='black', label='Lab')
            for label, t, stage in [('DualSPHysics', stock['time_s'], stock[f'{probe}_stage_m']),
                                     *((name, array(rows,'time_s'), np.array([r['stage_m'][i] or 0. for r in rows]))
                                       for name, rows in runs.items())]:
                compare = (actual['time_s'] >= t[0]) & (actual['time_s'] <= t[-1])
                interp = np.interp(actual['time_s'][compare], t, stage/width)
                result[label][f'{probe}_rmse_over_L'] = rmse(interp, actual['lab_z_over_L'][compare])
                result[label][f'{probe}_lab_samples'] = int(compare.sum())
                if label in runs:
                    native_stage = np.interp(actual['time_s'][compare], stock['time_s'], stock[f'{probe}_stage_m']/width)
                    result[label][f'{probe}_native_rmse_over_L'] = rmse(interp, native_stage)
                panel.plot(t, stage/width, label=label)
            panel.set(title=probe.capitalize(), xlabel='Time (s)')
        panels[0].set_ylabel('Elevation z/L')
        panels[0].legend(fontsize=8)
    for label, rows in runs.items():
        result[label].update(initial_area_m2=rows[0]['area_m2'], last_area_m2=rows[-1]['area_m2'],
                             max_outside_m=max(r['max_outside_m'] for r in rows),
                             max_centres_outside_by_one_spacing=max(r['outside'] for r in rows))
        if case == 'cruchaga':
            result[label]['max_centres_inside_sill'] = max(r['inside_sill'] for r in rows)


def compare_array(native, runs, result, fig):
    t0, t1 = 35., 40.
    reference = 26.4897
    stock = csv_data(native/'history.csv')
    ax, bx = fig.subplots(2, 1, sharex=True)
    ax.plot(stock['t_s'], stock['superficial_u_m_s'], label='DualSPHysics')
    bx.plot(stock['t_s'], stock['drag'], label='DualSPHysics')
    for label, rows in runs.items():
        t, u, momentum = (array(rows, field) for field in ('time_s','mean_u','x_momentum'))
        ax.plot(t, u, label=label)
        mass = rows[0]['fluid']*(1/48)**2
        derivative = np.gradient(momentum, t)
        resistance = np.full_like(u, np.nan)
        np.divide(.03*mass-derivative, .0185*u, out=resistance, where=u>0)
        bx.plot(t, resistance, label=label)
        row = result[label]
        row.update(max_centres_inside=max(r['centres_inside'] for r in rows),
                   min_clearance_m=min(r['min_clearance_m'] for r in rows))
        if t[-1] >= t1-.001:
            us = window_stats(t,u,t0,t1)['mean']
            reaction = .03*mass-np.diff(np.interp([t0,t1], t, momentum))[0]/(t1-t0)
            drag = window_stats(t,resistance,t0,t1)['mean']
            row.update(superficial_u_m_s=us, momentum_reaction_N_m=reaction, drag=drag,
                       relative_to_Sangani_Acrivos=drag/reference-1.)
            channels = np.array([r.get('loads_N_m', [[np.nan]*2]*2) for r in rows])
            loads_supported = [r['loads_measured'] for r in rows if r['time_s']>=t0 and 'loads_measured' in r]
            if loads_supported and np.all(loads_supported):
                row['direct_wall_reaction_N_m'] = window_stats(t,channels[:,:,0].sum(axis=1),t0,t1)['mean']
    bx.axhline(reference, ls='--', color='black', label='Sangani–Acrivos')
    ax.set(ylabel='Superficial speed (m/s)')
    bx.set(xlabel='Time (s)', ylabel='Resistance coefficient', ylim=(0,70))
    ax.legend()
    bx.legend()


def compare_wake(case, native, runs, result, fig):
    start, end = {'circle-re20': (14.,20.), 'circle-re40': (105.,150.),
                  'circle-re100': (60.,120.), 'square-re100': (120.,160.)}[case]
    t, fx, fz = np.loadtxt(native/'probes/total.csv', delimiter=';', skiprows=1, usecols=(1,3,5)).T
    ax, bx = fig.subplots(2, 1, sharex=True)
    ax.plot(t,2*fx,label='DualSPHysics, open streamwise boundaries')
    ax.axhline(REFERENCES[case]['drag'], ls='--', color='black', label='Published')
    bx.plot(t,2*fz,label='DualSPHysics, open streamwise boundaries')
    for label, rows in runs.items():
        t = array(rows, 'time_s')
        row = result[label]
        row.update(max_centres_inside=max(r['centres_inside'] for r in rows),
                   min_clearance_m=min(r['min_clearance_m'] for r in rows),
                   last_probe_neighbours=rows[-1]['wake_neighbours'])
        values = [r for r in rows if 'loads_N_m' in r and all(r['loads_measured'])]
        if len(values) < 2:
            continue
        times = array(values,'time_s')
        loads = 2*array(values,'loads_N_m')
        total = loads.sum(axis=1)
        ax.plot(times,total[:,0], label=f'{label}, periodic with driven seam')
        bx.plot(times,total[:,1], label=f'{label}, periodic with driven seam')
        if times[-1] < end-.01:
            continue
        row.update(total_drag=window_stats(times,total[:,0],start,end)['mean'],
                   pressure_drag=window_stats(times,loads[:,0,0],start,end)['mean'],
                   friction_drag=window_stats(times,loads[:,1,0],start,end)['mean'],
                   lift_std=window_stats(times,total[:,1],start,end)['std'])
        late = [r for r in rows if r['time_s'] >= start]
        row['wake_occupied_late_samples'] = sum(r['wake_neighbours']>0 for r in late)
        row['wake_late_samples'] = len(late)
        if case.endswith('100'):
            row['lift_frequency_diagnostic'] = shedding(times,total[:,1],start)
    ax.set(ylabel='Total drag coefficient')
    bx.set(xlabel='Time (s)', ylabel='Total lift coefficient')
    ax.legend()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('martin-moyce','cruchaga','stokes-array',*REFERENCES))
    parser.add_argument('native', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--run', nargs=2, required=True, action='append', metavar=('LABEL','DIRECTORY'))
    args = parser.parse_args()
    native_file = ('physical-summary.json' if args.case in GEOMETRIES else
                   'summary.json' if args.case == 'stokes-array' else 'comparison.json')
    runs = {}
    result = {'DualSPHysics': json.loads((args.native/native_file).read_text())}
    for name, path in args.run:
        runs[name], result[name] = samples(Path(path))
    config = [result[name]['release']['fluid_sha256'] for name in runs]
    if len(config)>1 and config[0] != config[1]:
        raise ValueError('The recorded warpSPH release fields differ across schemes')
    fig = plt.figure(figsize=(10,4.5 if args.case in GEOMETRIES else 6), layout='constrained')
    if args.case in GEOMETRIES:
        compare_dam(args.case,args.native,runs,result,fig)
    elif args.case == 'stokes-array':
        compare_array(args.native,runs,result,fig)
    else:
        compare_wake(args.case,args.native,runs,result,fig)
    fig.savefig(args.output/'comparison.png', dpi=170)
    plt.close(fig)
    (args.output/'comparison.json').write_text(json.dumps(result, indent=2)+'\n')
