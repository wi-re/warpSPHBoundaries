"""Score FP64 warpSPH trajectories against the two native wall controls."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_wake_loads import window_stats
from measure_refit_wake import WAKE_WINDOWS
from compare_obstacle_wakes import REFERENCES


NATIVE = {'circle-re20': 'cylinder-re20', 'circle-re40': 'cylinder-re40',
          'circle-re100': 'cylinder-re100-archive', 'circle-wide-re100': 'cylinder',
          'square-re100': 'square-re100', 'stokes-array': 'stokes-array/n48'}


def save(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


def read_warp(path):
    # A partially written last row can be present while the full case is running.
    data = path.read_bytes().splitlines(keepends=True)
    rows = [json.loads(line) for line in data if line.endswith(b'\n')]
    t = np.array([r['time_s'] for r in rows])
    if len(rows) == 0 or np.any(np.diff(t) <= 0):
        raise ValueError(f'Invalid saved time sequence in {path}')
    if any(r['fluid'] != rows[0]['fluid'] for r in rows):
        raise ValueError(f'Fluid particle count changed in {path}')
    return rows, t


def common_history(traces, native_time, native_values):
    latest = min(native_time[-1], *(t[-1] for t, _ in traces.values()))
    times = np.arange(.25, latest + 1e-8, .25)
    if len(times) == 0:
        return None
    matched, refit = (np.interp(times, *traces[name]) for name in ('matched', 'refit'))
    native = np.interp(times, native_time, native_values)
    def rms(values):
        return float(np.mean(values**2)**.5)
    return dict(t_start_s=float(times[0]), t_end_s=float(times[-1]), samples=len(times),
                matched_last=float(matched[-1]), refit_last=float(refit[-1]), native_last=float(native[-1]),
                warp_pair_RMS=rms(matched-refit), matched_native_RMS=rms(matched-native),
                refit_native_RMS=rms(refit-native))


def stokes_balance(time, speed, impulse_time, impulse, mass):
    a, b = 35., 40.
    if time[-1] < b - 1e-7:
        raise ValueError('Stokes run did not cover the late window')
    mean_speed = float(window_stats(time, speed, a, b)['mean'])
    net_change = np.diff(np.interp([a,b], impulse_time, impulse)).item()
    reaction = .03*mass - net_change/(b-a)
    return dict(late_superficial_m_s=mean_speed, late_reaction_N_m=float(reaction),
                late_resistance=float(reaction/(.0185*mean_speed)))


def native_stokes_balance(root, hist):
    time = hist['t_s']
    mass = hist['fluid_mass_per_span'][0]
    frames = np.unique(np.clip([np.searchsorted(time, t) + i for t in (35.,40.) for i in (-1,0,1)], 0, len(time)-1))
    impulse = []
    for i in frames:
        u, kind = np.loadtxt(root/'run/data'/f'PartCsv_{i:04d}.csv', skiprows=1, delimiter=';', usecols=(4,8)).T
        fluid = u[kind == 3]
        if not len(fluid):
            raise ValueError(f'No fluid in Stokes frame {i}')
        impulse.append(mass*np.mean(fluid))
    return stokes_balance(time, hist['superficial_u_m_s'], time[frames], impulse, mass)


def plot_stokes(path, series, original, reference):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5,4.15), layout='constrained')
    labels = ('DualSPHysics', 'warpSPH, DualSPHysics scheme', 'warpSPH, alternative')
    for (t,u,drag), label, color, linestyle in zip(series, labels, ('#222222','#1976a4','#cd6100'), ('-','--',':'), strict=True):
        ax.plot(t,u,color=color,linestyle=linestyle,linewidth=1.8,label=label)
        late = t >= 5.
        bx.plot(t[late],drag[late],color=color,linestyle=linestyle,linewidth=1.5,label=label)
    ax.set(xlim=(0,40),xlabel='Time (s)',ylabel='Superficial speed (m/s)')
    ax.legend(frameon=False,fontsize=9)
    bx.axhline(reference,color='#646464',linewidth=1,ls='-.',label='Sangani–Acrivos')
    bx.axvspan(35,40,color='.7',alpha=.12,label='Averaging window')
    bx.set(xlim=(5,40),xlabel='Time (s)',ylabel='Resistance coefficient')
    bx.legend(frameon=False,fontsize=8)
    for panel in (ax,bx):
        panel.grid(alpha=.18)
        panel.spines[['top','right']].set_visible(False)
    fig.suptitle('Periodic Stokes array · '+('original mDBC' if original else 'no-slip mDBC2'))
    fig.savefig(path,dpi=160)
    plt.close(fig)


def native_reference(case, native, original):
    if case == 'stokes-array':
        d = json.loads((native/'summary.json').read_text())
        return dict(field='superficial speed (m/s)', published_resistance=d['reference_drag'],
                    native_late_resistance=d['mean_drag_35_40'], published_window_s=[35.,40.])
    a,b = WAKE_WINDOWS[case][:2]
    ref = REFERENCES['circle-re100' if case == 'circle-wide-re100' else case]['pressure_drag']
    if original:
        measures = json.loads((native/'native-physics.json').read_text())
        return dict(field='pressure drag coefficient', published_pressure_drag=ref,
                    native_late_pressure_drag=measures['mean_pressure_drag'],
                    native_late_total_drag=measures['mean_total_drag'], published_window_s=[a,b])
    d = json.loads((native/'comparison.json').read_text())
    loads = d['force_coefficients_45_to_70'] if case == 'circle-wide-re100' else d['load_coefficients']
    return dict(field='pressure drag coefficient', published_pressure_drag=ref,
                native_late_pressure_drag=loads['pressure']['drag']['mean'], published_window_s=d['window_s'])


def measure_case(case, study, archive, original, output):
    native = study/'original-mdbc'/case if original else archive/NATIVE[case]
    entry = native_reference(case, native, original)
    start,end = entry['published_window_s']
    stokes = case == 'stokes-array'
    if stokes:
        nh = np.genfromtxt(native/'history.csv', names=True, delimiter=',')
        nt, nq = nh['t_s'], nh['superficial_u_m_s']
        mass = nh['fluid_mass_per_span'][0]
        balance = {'native': native_stokes_balance(native,nh)}
        series = [(nt,nq,nh['drag'])]
    else:
        nt, fx = np.loadtxt(native/'run/GaugesForce_Cylinder.csv', delimiter=';', skiprows=1, usecols=(0,2)).T
        nq = 2*fx
        if original:
            entry['native_coverage_s'] = float(nt[-1])
            entry['native_late_pressure_drag_gauge'] = float(window_stats(nt,nq,start,min(end,nt[-1]))['mean'])
    traces = {}
    entry.update(history_files={}, runs={})
    for arm in ('matched','refit'):
        if original:
            run = native/arm
        else:
            run = study/(f'{case}-{arm}-fp64' if stokes else f'{case}-{arm}')
        path = run/'history.jsonl'
        if not path.exists():
            continue
        rows,t = read_warp(path)
        if not all(row['loads_measured'][0] for row in rows[1:]):
            raise ValueError(f'Pressure load unavailable in {path}')
        q = np.array([row['mean_u'] if stokes else 2*row['loads_N_m'][0][0] for row in rows])
        traces[arm] = (t,q)
        entry['history_files'][arm] = str(path.relative_to(study))
        info = {'last_sample_s':float(t[-1]), 'fluid_count':rows[0]['fluid'],
                'min_clearance_m':min(row['min_clearance_m'] for row in rows),
                'max_centres_inside':max(row['centres_inside'] for row in rows)}
        entry['runs'][arm] = info
        if t[-1] < end-1e-7:
            continue
        if stokes:
            impulse = np.array([row['x_momentum'] for row in rows])
            balance[arm] = stokes_balance(t,q,t,impulse,mass)
            drag = np.full_like(q,np.nan)
            np.divide(.03*mass - np.gradient(impulse,t), .0185*q, where=q>0, out=drag)
            series.append((t,q,drag))
            info.update(late_speed_m_s=balance[arm]['late_superficial_m_s'],
                        late_resistance=float(window_stats(t,drag,start,end)['mean']),
                        late_reaction_N_m=balance[arm]['late_reaction_N_m'])
        else:
            late = [row for row in rows if start <= row['time_s'] <= end]
            info.update(late_pressure_drag=float(window_stats(t,q,start,end)['mean']),
                        occupied_late_probe_samples=sum(row['wake_neighbours'] > 0 for row in late),
                        late_probe_samples=len(late))
    if len(traces) == 2:
        common = common_history(traces, nt, nq)
        if common is not None:
            entry['common_history'] = common
    if stokes:
        wall = 'original-mdbc' if original else 'mdbc2'
        save(output/f'stokes-{wall}-balance.json', balance)
        if len(series) == 3:
            plot_stokes(output/f'stokes-{wall}.png', series, original, entry['published_resistance'])
    return entry


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path, help='Directory with the two warpSPH wake run families')
    parser.add_argument('archive', type=Path, help='DualSPHysics published-input survey directory')
    parser.add_argument('--output', type=Path, help='Output directory (default: study)')
    args = parser.parse_args()
    output = args.output or args.study
    for original in (False,True):
        cases = {case:measure_case(case,args.study,args.archive,original,output) for case in NATIVE}
        save((output/'original-mdbc' if original else output)/'comparison.json', cases)
