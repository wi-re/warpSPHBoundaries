"""Compare the two FP64 density updates on native rest releases and the fixed-step rolling tank."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyze_spheric_sloshing import impacts
from compare_static_cases import constants, eos, hydrostatic_pressure, read_frame
from compare_tank_motion_controls import native, warp
from compare_warp_rest import STATIC_CASES, hydrostatic_speed_windows
from run_refit_rest_controls import CONTROLS
from warpSPHCases.reference import TC10Reference, gaussianSmooth


def read(path):
    return json.loads(path.read_text())


def score_rest(results, archive, cases, *, trajectories=None):
    trajectories = results/'rest-trajectories' if trajectories is None else trajectories
    rows = []
    windows = []
    for case, tag in cases:
        original = tag.endswith('-original')
        run = archive/case/tag.removesuffix('-original')/'run'
        release = read_frame(run, 0)
        if original or case.startswith('english'):
            run = results/'rest'/case/tag/'native-fixed/run'
            np.testing.assert_array_equal(read_frame(run, 0), release)
        if 'Finished execution (code=0)' not in (run/'Run.out').read_text():
            raise ValueError(f'Incomplete native run: {run}')
        with (run/'RunPARTs.csv').open() as stream:
            parts = [r for r in csv.DictReader(stream, delimiter=';') if r['Part'].isdigit()]
        last = parts[-1]
        _, z, uid, vx, vz, rho = read_frame(run, int(last['Part'])).T
        c = constants(run)
        p = eos(rho, c['rhop0'], c['b'], c['gamma'])
        def exact(heights):
            if case == 'ferrand-pipe':
                return np.full_like(heights, 25.)
            return hydrostatic_pressure(heights, .5 if case.startswith('english') else 1.,
                                        9.81, c['rhop0'], c['b'], c['gamma'])

        def result(arm, time, n, square_speed, pressure, height):
            return dict(case=case, setup=tag, arm=arm, end_s=time, fluid_count=n,
                        rms_speed_m_s=float(np.sqrt(np.mean(square_speed))),
                        rms_pressure_error_pa=float(np.sqrt(np.mean((pressure-exact(height))**2))))
        rows.append(result('DualSPHysics', float(last['TimeStep [s]']), len(uid), vx*vx+vz*vz, p, z))
        if case == 'periodic-hydrostatic':
            if original:
                history = []
                for part in parts:
                    frame = read_frame(run, int(part['Part']))
                    speed = np.sqrt(np.mean((frame[:, 3:5]**2).sum(axis=1)))
                    history.append(dict(time_s=float(part['TimeStep [s]']), rms_speed_m_s=float(speed)))
            else:
                with (archive/case/'comparison'/f'{tag}.csv').open() as stream:
                    history = list(csv.DictReader(stream))
            windows.extend(dict(wall_setup=tag, **r) for r in hydrostatic_speed_windows('DualSPHysics', history))
        previous = None
        for arm in ('replica', 'refit-floor'):
            path = trajectories/case/tag/arm
            info = read(path/'summary.json')
            spec = read(path/'caseSpec.json')
            if spec['params']['shifting'] or spec['params']['noPenShift'] != 'off':
                raise ValueError(f'Unexpected contact or shifting: {path}')
            if previous is not None and previous != info['initial_sha256']:
                raise ValueError(f'Unequal initial states: {path}')
            previous = info['initial_sha256']
            step = info['dt_s']
            stop = info['stop_reason'] or info['diverged']
            if not stop and abs(info['end_time_s']-float(last['TimeStep [s]'])) > step*1.01:
                raise ValueError(f'Endpoint mismatch: {path}')
            np.testing.assert_allclose(float(last['DtMin [s]']), step, rtol=1e-7)
            np.testing.assert_allclose(float(last['DtMax [s]']), step, rtol=1e-7)
            with np.load(path/'endpoint.npz') as values:
                np.testing.assert_array_equal(np.sort(values['native_id']), release[:, 2])
                speed2 = (values['velocity_m_s']**2).sum(axis=1)
                row = result(arm, info['end_time_s'], len(speed2), speed2, values['pressure'], values['z'])
                row['failure'] = stop
                if not stop:
                    order = np.argsort(values['native_id'])
                    selected = order[np.searchsorted(values['native_id'][order], uid)]
                    np.testing.assert_array_equal(values['native_id'][selected], uid)
                    du = values['velocity_m_s'][selected] - np.column_stack((vx, vz))
                    dp = values['pressure'][selected] - p
                    row['paired_particles'] = len(selected)
                    row['rms_velocity_difference_to_native_m_s'] = float(np.sqrt(np.mean((du*du).sum(axis=1))))
                    row['rms_pressure_difference_to_native_pa'] = float(np.sqrt(np.mean(dp*dp)))
                rows.append(row)
            if case == 'periodic-hydrostatic' and not stop:
                windows.extend(dict(wall_setup=tag, **r) for r in hydrostatic_speed_windows(arm, read(path/'trajectory.json')))
    return dict(endpoints=rows, periodic_floor_speed_windows=windows)


def score_sloshing(results, prior, reference):
    source = prior/'dual-cpu-fixed80us/analysis'
    clearance = np.loadtxt(source/'clearance.csv', delimiter=',', skiprows=1, usecols=(0, 1)).T
    data = {'DualSPHysics': native(source, clearance)}
    reference = TC10Reference(reference)
    reference_run = results/'sloshing/replica'
    alternative = results/'sloshing/refit-floor-full'
    if read(reference_run/'setup.json')['initial_sha256'] != read(alternative/'setup.json')['initial_sha256']:
        raise ValueError('The rolling tank runs have unequal releases')
    for key, path in (('replica', reference_run), ('refit-floor', alternative)):
        data[key] = warp(path, reference, clearance)
        history = read(path/'trajectory.json')
        t = np.array([r['time_s'] for r in history])
        pressure = np.array([r['gauge93_pa'] for r in history])
        grid, smoothed = gaussianSmooth(t, pressure, reference.sigma)
        windows = reference.impactTimes[reference.impactTimes + reference.window <= t[-1]]
        data[key]['impacts'] = impacts(reference, windows, t, pressure, grid, smoothed)
    native_impacts = read(source/'comparison.json')['impacts']
    data['DualSPHysics']['impacts'] = [r['lab_93mm'] for r in native_impacts]
    data['experiment'] = [r['measured'] for r in native_impacts]
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=('rest', 'sloshing'))
    parser.add_argument('results', type=Path)
    parser.add_argument('--native', type=Path, default=Path('results/dual-case-survey'))
    parser.add_argument('--prior-tank', type=Path, default=Path('results/dualsphysics-wall-alignment'))
    parser.add_argument('--reference', type=Path, default=Path('../warpSPHCases/cases/free-surface/sloshing-tank'))
    args = parser.parse_args()
    cases = (*STATIC_CASES, ('english-wedge', 'dbc-dp10'),
             *((case, f'{tag}-original') for case, tag, _ in CONTROLS))
    data = (score_rest(args.results, args.native, cases) if args.study == 'rest'
            else score_sloshing(args.results, args.prior_tank, args.reference))
    (args.results/f'{args.study}-comparison.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
