"""Compare the registered warpSPH benchmark trajectories with the native references."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from warpSPHCases.reference import TC10Reference, gaussianSmooth

from analyze_spheric_sloshing import impacts
from compare_static_cases import constants, eos, hydrostatic_pressure, published_wedge, read_frame


STATIC_CASES = (
    ('ferrand-pipe', 'mdbc-first-step'),
    ('periodic-hydrostatic', 'mdbc'),
    ('english-wedge', 'mdbc-dp20'),
    ('english-wedge', 'mdbc-dp10'),
    ('english-wedge-archive', 'mdbc-dp20'),
    ('english-flat-archive', 'mdbc-dp20'),
)


def load(path):
    return json.loads(path.read_text())


def write_table(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def native_pressure(analysis, run, roll, moving):
    gauge = np.loadtxt(analysis/'gauge_Press.csv', delimiter=';', skiprows=4, usecols=(1, 2))
    support = np.loadtxt(analysis/'gauge_Kcorr.csv', delimiter=';', skiprows=4, usecols=(2,))
    with (run/'RunPARTs.csv').open() as stream:
        accepted = np.array([float(row['TimeStep [s]']) for row in csv.DictReader(stream, delimiter=';')
                             if row['Part'].isdigit()])
    np.testing.assert_allclose(gauge[:, 0], accepted, rtol=1e-5, atol=1e-9)
    if moving:
        x, z = np.loadtxt(analysis/'gauge_Pos.csv', delimiter=';', skiprows=2, usecols=(2, 4)).T
        drive = np.rad2deg(np.arctan2(-.45*z-.093*x, -.45*x+.093*z))
    else:
        # The native acceleration file interpolates sine and cosine independently.
        theta = np.deg2rad(roll[:, 1])
        drive = np.rad2deg(np.arctan2(np.interp(accepted, roll[:, 0], np.sin(theta)),
                                    np.interp(accepted, roll[:, 0], np.cos(theta))))
    return accepted, np.where(support >= .01, gauge[:, 1], 0.), drive, np.zeros_like(accepted)


def measure_peaks(reference, centres, trace, grid, smooth):
    t, p, angle, drift = trace
    rows = impacts(reference, centres, t, p, grid, smooth)
    for row in rows:
        peak = row['peak_time_s']
        row['drive_angle_at_peak_deg'] = float(np.interp(peak, t, angle))
        row['clock_error_at_peak_ms'] = float(np.interp(peak, t, drift))
    return rows


def sloshing(warp, native, reference_dir, roll_path, selected_drive, partial):
    reference = TC10Reference(reference_dir)
    roll = np.loadtxt(roll_path, skiprows=1, usecols=(0, 2))
    output = warp/'sloshing'
    physical = native/'sloshing/physical-dp4'
    moving = {'Native DualSPHysics (adaptive)': physical}
    stationary = {
        'Native DualSPHysics (fixed)': output/'effective-native-fixed',
        'Native DualSPHysics (adaptive)': output/'effective-native',
    }
    for drive, names, native_runs in [
            ('physical', ('deltaSPH-physical-complete', 'DualSPHysics-physical'), moving),
            ('effective-gravity', ('deltaSPH-effective-gravity', 'DualSPHysics-matched-effective-gravity',
                                   'DualSPHysics-effective-gravity'), stationary)]:
        if selected_drive and drive != selected_drive:
            continue
        traces = {}
        histories = {}
        for label, anchor in native_runs.items():
            analysis = anchor/'analysis'
            if partial and not (analysis/'comparison.json').exists():
                continue
            histories[label] = load(analysis/'comparison.json')
            traces[label] = native_pressure(analysis, anchor/('run' if drive == 'physical' else 'cpu-run'),
                                            roll, drive == 'physical')
        completed = []
        for name in names:
            run = output/name
            if partial and not (run/'summary.json').exists():
                continue
            desc = load(run/'summary.json')
            history = load(run/'trajectory.json')
            t = np.array([row['time_s'] for row in history])
            p = np.array([row['gauge93_pa'] for row in history])
            volume = np.array([row['volume_m2'] for row in history])
            assert np.all(np.diff(t) > 0) and len(t) == desc['frames']
            result = dict(**desc, max_volume_departure_percent=float(100*max(abs(volume/volume[0]-1))),
                          max_sampled_outside=max(int(row['outside_count']) for row in history),
                          deepest_clearance_mm=1000*min(row['min_clearance_m'] for row in history))
            dt = desc['dt_s']
            steps = np.arange(desc['steps']+1)
            clock = np.r_[0., np.cumsum(np.full(desc['steps'], dt, dtype='f4'), dtype='f4')].astype('f8')
            indices = np.searchsorted(clock, t-1e-8)
            np.testing.assert_allclose(t, clock[indices], rtol=0., atol=1e-8)
            clock_drift = 1000*(t-steps[indices]*dt)
            if drive == 'physical':
                angle = np.rad2deg([row['theta_rad'] for row in history])
                prescribed = np.interp(t, roll[:, 0], roll[:, 1])
                result['max_angle_error_deg'] = float(max(abs(angle-prescribed)))
            else:
                previous = clock[np.maximum(0, indices-1)]
                angle = np.interp(previous, roll[:, 0], roll[:, 1])
            result['max_clock_error_ms'] = float(max(abs(clock_drift)))
            histories[name] = result
            traces[name] = (t, p, angle, clock_drift)
            completed.append(name)
        if not traces:
            continue
        assert all(histories[completed[0]]['initial_sha256'] == histories[name]['initial_sha256']
                   for name in completed[1:])

        stable_overlap = min(trace[0][-1] for trace in traces.values())
        times = reference.impactTimes[reference.impactTimes+reference.window <= stable_overlap]
        scored = []
        fig, ax = plt.subplots(figsize=(10, 4.3), layout='constrained')
        for label, trace in traces.items():
            t, p = trace[:2]
            grid, smooth = gaussianSmooth(t, p, reference.sigma)
            ax.plot(grid, smooth/1000, label=label)
            for i, result in enumerate(measure_peaks(reference, times, trace, grid, smooth), 1):
                scored.append(dict(case=label, impact=i, **result))
        rp = reference.pMean*100
        ax.plot(reference.tSmooth, reference.pSmooth*.1, label='TC10 experiment', color='.15', ls='--')
        measured = impacts(reference, times, reference.t, rp, reference.tSmooth, reference.pSmooth*100,
                           raw_pressure=reference.pMax*100)
        for row in measured:
            row['drive_angle_at_peak_deg'] = float(np.interp(row['peak_time_s'], roll[:, 0], roll[:, 1]))
            row['clock_error_at_peak_ms'] = 0.
        scored.extend(dict(case='TC10 experiment', impact=i, **row) for i, row in enumerate(measured, 1))
        stem = f'{drive}-partial' if partial else drive
        if scored:
            write_table(output/f'{stem}-impacts.csv', scored)
        ax.set(xlabel='Time (s)', ylabel='Sensor 1 pressure (kPa), 10 ms Gaussian',
               xlim=(0, max(trace[0][-1] for trace in traces.values())))
        ax.legend(frameon=False)
        ax.grid(alpha=.2)
        fig.savefig(output/f'{stem}-pressure.png', dpi=160)
        plt.close(fig)
        (output/f'{stem}-comparison.json').write_text(json.dumps(histories, indent=2)+'\n')


def hydrostatic_speed_windows(label, history):
    time = np.array([float(row['time_s']) for row in history])
    speed = np.array([float(row['rms_speed_m_s']) for row in history])
    for lower, upper in ((0., 1.), (1.5, 2.)):
        grid = np.r_[lower, time[(time > lower) & (time < upper)], upper]
        sampled = np.interp(grid, time, speed)
        start, end = sampled[:-1], sampled[1:]
        integral = np.dot(np.diff(grid), start*start + start*end + end*end) / 3.
        rms = 1000*np.sqrt(integral/(upper-lower))
        yield dict(solver=label, start_s=lower, end_s=upper, rms_speed_mm_s=rms)


def static(warp, native, partial):
    rows = []
    hydrostatic = []
    for case, tag in STATIC_CASES:
        if partial and not all((warp/case/tag/scheme/'summary.json').is_file()
                               for scheme in ('deltaSPH', 'DualSPHysics')):
            continue
        checkpoint = native/case/tag/'run'
        stock = load(native/case/'comparison/comparison.json')[tag]
        # Both warpSPH runs must start from the same full sampled particle fields.
        inputs = []
        pipe = case == 'ferrand-pipe'
        level = .5 if case.startswith('english') else 1.
        props = constants(checkpoint)
        fig, ax = plt.subplots(figsize=(6.4, 4.8), layout='constrained')
        head = props['rhop0']*9.81*level if case.startswith('english') else 1.
        height = level if case.startswith('english') else 1.
        if case == 'english-wedge':
            page = native/case/'english-paper-06.png'
            if page.is_file():
                p, z = published_wedge(page, props['dp'])
                ax.scatter(p, z, color='#171717', s=5, alpha=.15, label='English et al. Fig. 4')
        for scheme in ('Native DualSPHysics', 'deltaSPH', 'DualSPHysics'):
            if scheme == 'Native DualSPHysics':
                final = stock['final']
                frame = max(int(path.stem.split('_')[-1]) for path in (checkpoint/'data').glob('PartCsv_*.csv'))
                _, y, _, _, _, rho = read_frame(checkpoint, frame).T
                p = eos(rho, props['rhop0'], props['b'], props['gamma'])
                if case == 'periodic-hydrostatic':
                    with (native/case/'comparison'/f'{tag}.csv').open() as stream:
                        hydrostatic.extend(hydrostatic_speed_windows(scheme, list(csv.DictReader(stream))))
                data = dict(time_s=final['time_s'], speed_rms_mm_s=1000*final['rms_speed_m_s'],
                            pressure_rms_pa=final['rms_pressure_error_pa'],
                            energy_j_per_m=final['kinetic_energy'],
                            worst_sampled_clearance_mm=1000*stock['minimum_clearance_m'],
                            max_outside=stock['max_count_outside'], fluid_particles=final['fluid_count'])
            else:
                run = warp/case/tag/scheme
                desc = load(run/'summary.json')
                fields = np.load(run/'endpoint.npz')
                history = load(run/'trajectory.json')
                if case == 'periodic-hydrostatic':
                    hydrostatic.extend(hydrostatic_speed_windows(scheme, history))
                final = history[-1]
                y, p = fields['z'], fields['pressure']
                exact = np.full_like(y, 25.) if pipe else hydrostatic_pressure(
                    y, level, 9.81, props['rhop0'], props['b'], props['gamma'])
                inputs.append(desc['initial_sha256'])
                data = dict(time_s=final['time_s'], speed_rms_mm_s=1000*final['rms_speed_m_s'],
                            pressure_rms_pa=float(np.sqrt(np.mean((p-exact)**2))),
                            energy_j_per_m=final['kinetic_energy'],
                            worst_sampled_clearance_mm=1000*min(row['min_clearance_m'] for row in history),
                            max_outside=max(int(row['outside_count']) for row in history),
                            fluid_particles=desc['fluid_count'])
            rows.append(dict(case=case, variant=tag, solver=scheme, **data))
            ax.scatter(p/head, y/height, s=2, alpha=.4, label=scheme)
        assert inputs[0] == inputs[1], (case, tag)
        grid = np.linspace(0, .21 if pipe else level, 201)
        exact = np.full_like(grid, 25.) if pipe else hydrostatic_pressure(
            grid, level, 9.81, props['rhop0'], props['b'], props['gamma'])
        ax.plot(exact/head, grid/height, color='.16', ls='--', lw=1, label='Physical equilibrium')
        ax.set(xlabel='Pressure / hydrostatic head' if case.startswith('english') else 'Pressure (Pa)',
               ylabel='Height / water depth' if case.startswith('english') else 'Height (m)')
        ax.grid(alpha=.2)
        ax.legend(frameon=False, markerscale=2)
        fig.savefig(warp/case/tag/'pressure-comparison.png', dpi=160)
        plt.close(fig)
    if rows:
        filename = 'static-comparison-partial.csv' if partial else 'static-comparison.csv'
        write_table(warp/filename, rows)
    if hydrostatic:
        write_table(warp/'periodic-hydrostatic-speed.csv', hydrostatic)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('native', type=Path)
    parser.add_argument('group', choices=('static', 'sloshing'))
    parser.add_argument('--partial', action='store_true', help='Score available outputs separately')
    parser.add_argument('--drive', choices=('physical', 'effective-gravity'), help='Select one sloshing control')
    parser.add_argument('--reference', type=Path,
                        default=Path('../warpSPHCases/cases/free-surface/sloshing-tank'))
    parser.add_argument('--roll-data', type=Path,
                        default=Path('../warpSPH/examples/sloshingTank/SPHERIC_TestCase10/data_files/lateral_water_1x.txt'))
    args = parser.parse_args()
    if args.group == 'static':
        static(args.output, args.native, args.partial)
    else:
        sloshing(args.output, args.native, args.reference, args.roll_data, args.drive, args.partial)
