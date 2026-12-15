"""Compare Lobovský wall-pressure and surge histories at 5 mm spacing."""
import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

from warpSPHCases.dualsphysics import save_csv
from plot_lobovsky_impact import impulse, smooth_trace
from warpSPHCore.kernels.host_wendland import wendland2_C_d, wendland2_k


def wall_probe(points, density, mass, support, c0):
    # Gauge centre in the laboratory frame, 3 mm above the downstream bed.
    q = np.linalg.norm(points - [1.61, .003], axis=1) / support
    near = q < 1
    if not np.any(near):
        return 0., 0.
    rho = density[near]
    kernel = np.array([wendland2_k(r) for r in q[near]]) * float(wendland2_C_d(2)) / support**2
    weights = (mass / rho) * kernel
    pressure = (1000 * c0**2 / 7) * ((rho/1000)**7 - 1)
    return float(np.average(pressure, weights=weights)), float(weights.sum())


def containment(points, dx):
    x, z = points.T
    clearance = np.minimum.reduce([x, 1.61-x, z, .60-z])
    return dict(end_max_incursion_mm=1000*max(0., -clearance.min()),
                end_fluid_centres_outside_by_one_spacing=int((clearance < -dx).sum()))


def crossed_faces(points, dx):
    x, z = points.T
    distances = (x.min(), 1.61-x.max(), z.min(), .60-z.max())
    return ', '.join(face for face, d in zip(('upstream','downstream','bed','lid'), distances) if d < -dx)


def warp_history(path, native):
    case = json.loads((path/'summary.json').read_text())
    dx = case['dx_m']
    assert not case['diverged'] and case['end_time_s'] >= .7
    assert dx == .005 and not case['shifting'] and case['wall_impulse'] == 'off'
    config = json.loads(next(path.glob('*/resolvedConfiguration.json')).read_text())
    solver = config['solverConfig']
    spec = json.loads((path/'caseSpec.json').read_text())
    assert config['simulationConfig']['dtype'] == 'torch.' + spec['precision']
    assert spec['scheme'] in ('DualSPHysics', 'deltaSPH')
    assert solver['schemeName'] == {'DualSPHysics': 'DualSPHysics', 'deltaSPH': 'Compressible SPH'}[spec['scheme']]
    assert solver['pressureForceTerm'] == 'nonConservative'
    assert solver['restDensity'] == 1000 and solver['eosType'] == 'stiffTait' and solver['polytropicExponent'] == 7
    assert solver['diffusionParams']['approachOnly'] and solver['diffusionParams']['inviscidAlpha'] == .01
    c0 = case['sound_speed_m_s']
    with h5py.File(next(path.glob('*/trajectory.h5'))) as f:
        fluid = f['combinedKinds'][:] == 0
        mass = f['combinedMasses'][:][fluid]
        support = f['combinedSupports'][:][fluid]
        assert np.all(mass == mass[0]) and np.all(support == support[0])
        np.testing.assert_allclose([mass[0], support[0]], [.025, .02], rtol=1e-6)
        assert fluid.sum() == len(native) == 7200
        shift = np.array(case['tank_min_m'])
        initial = f['combinedPositions'][:][fluid].astype(float) - shift

        def order(xz):
            x,z = np.rint(xz/dx-.5).astype(int).T
            return np.lexsort((x,z))

        a, b = order(initial), order(native[:, :2])
        np.testing.assert_array_equal(np.rint(initial[a]/dx-.5), np.rint(native[b,:2]/dx-.5))
        initial_error = f['combinedDensities'][:][fluid][a] - native[b,2]
        init = dict(max_coordinate_difference_m=np.abs(initial[a]-native[b,:2]).max(),
                    initial_density_difference_rms_kg_m3=np.sqrt(np.mean(initial_error**2)))
        samples = [(0., 0., 0., initial[:,0].max()+dx/2)]
        first = dict(first_outside_one_spacing_s=None, first_crossed_face='')
        worst = 0.
        for key in sorted(f['times'], key=lambda k:int(k.removeprefix('frame_'))):
            t = float(f['times'][key][0])
            points = f['positions'][key][:][fluid].astype(float) - shift
            rho = f['densities'][key][:][fluid].astype(float)
            assert np.isfinite(points).all() and np.all(np.isfinite(rho) & (rho>0))
            worst = max(worst, containment(points, dx)['end_max_incursion_mm'])
            if first['first_outside_one_spacing_s'] is None:
                face = crossed_faces(points, dx)
                if face:
                    first = dict(first_outside_one_spacing_s=t, first_crossed_face=face)
            p, coverage = wall_probe(points, rho, mass[0], support[0], c0)
            bed = points[:,1] <= 2*dx
            samples.append((t, p*.001, coverage, points[bed,0].max()+dx/2))
    assert abs(t-.70) < .0003
    return np.array(samples).T, init, {**containment(points, dx), **first, 'max_incursion_mm': worst}


def compare(root, dual, precisions=('fp32', 'fp64'), runs=None, stock_output_times=False):
    native = np.loadtxt(dual/'check-fluid_0000.csv', delimiter=';', skiprows=4, usecols=(0,2,7))
    p, k = [np.loadtxt(dual/f'pressure-wall_{name}.csv', delimiter=';', skiprows=4)
            for name in ('Press', 'Kcorr')]
    np.testing.assert_array_equal(p[:,:2], k[:,:2])
    # Independent check of the offline Warp gauge against MeasureTool on native particle output.
    check = []
    for path in sorted((dual/'snapshots').glob('fluid_[0-9]*.csv')):
        part = int(path.stem.split('_')[-1])
        if .4 <= p[part,1] <= .6 and k[part,2] >= .10:
            values = np.loadtxt(path, delimiter=';', skiprows=4, usecols=(0,2,7))
            obs, vol = wall_probe(values[:,:2], values[:,2], .025, .02, 24.26107994298687)
            check.append(dict(time_s=p[part,1], pressure_error_Pa=obs-p[part,2],
                              kernel_sum_error=vol-k[part,2]))
    assert len(check) > 0
    assert max(abs(row['pressure_error_Pa']) for row in check) < 1.
    assert max(abs(row['kernel_sum_error']) for row in check) < .0001
    save_csv(root/'probe-crosscheck.csv', check)
    labfront = np.genfromtxt(dual/'experimental-front.csv', delimiter=',', names=True)
    labband = np.genfromtxt(dual/'experimental-p1-band.csv', delimiter=',', names=True)
    histories = {'DualSPHysics': (p[:,1], p[:,2]*.001, k[:,2])}
    fronts = {'DualSPHysics': (labfront['time_s'], labfront['dual_m'])}
    last = sorted((dual/'snapshots').glob('fluid_[0-9]*.csv'))[-1]
    assert abs(p[int(last.stem.split('_')[-1]),1]-.7) < .0003
    end = {'DualSPHysics': containment(np.loadtxt(last, delimiter=';', skiprows=4, usecols=(0,2)), .005)}
    history = np.genfromtxt(dual/'physical-history.csv', delimiter=',', names=True)
    crossed = history[history['min_tank_clearance_m'] < -.005]
    first_time, face = None, ''
    if len(crossed):
        first_time = crossed[0]['time_s']
        frame = dual/'snapshots'/f"fluid_{int(crossed[0]['part']):04d}.csv"
        face = crossed_faces(np.loadtxt(frame, delimiter=';', skiprows=4, usecols=(0,2)), .005)
    end['DualSPHysics'].update(first_outside_one_spacing_s=first_time, first_crossed_face=face)
    end['DualSPHysics']['max_incursion_mm'] = max(0., -1000*history['min_tank_clearance_m'].min())
    inits = []
    if runs is None:
        runs = [('warpSPH ' + label.upper(), root/label) for label in precisions]
    for name, directory in runs:
        (t, pressure, kc, front), init, end[name] = warp_history(directory, native)
        histories[name] = (t, pressure, kc)
        fronts[name] = (t, front)
        inits.append(dict(solver=name, **init))
    save_csv(root/'initial-state.csv', inits)

    fig, (ax, fx) = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
    ax.fill_between(labband['time_s'], labband['p025_kPa'], labband['p975_kPa'],
                    color='0.85', label='Lab central 95%')
    ax.plot(labband['time_s'], labband['median_kPa'], color='black', label='Lab median')
    fx.plot(labfront['time_s'], labfront['experiment_m'], color='black', label='Lab')
    output = []
    stock_grid, stock_p = smooth_trace(p[:,1], np.where(k[:,2] >= .10, p[:,2]*.001, 0.), 10.)
    lab_interval = (labband['time_s'] >= .445) & (labband['time_s'] <= .595)
    for name, (t, pressure, kc) in histories.items():
        assert np.all(np.diff(t)>0)
        signal = np.where(kc >= .10, pressure, 0.)
        if stock_output_times:
            sample_times = p[:,1]
            sample_times = sample_times[(sample_times >= t[0]) & (sample_times <= t[-1])]
            signal = np.interp(sample_times, t, signal)
            t = sample_times
        grid, filtered = smooth_trace(t, signal, 10.)
        impact = (grid >= .40) & (grid <= .60)
        arrived = np.flatnonzero((t >= .38) & (signal >= 1.))
        assert len(arrived) > 0
        ft, front = fronts[name]
        residual = np.interp(labfront['time_s'], ft, front) - labfront['experiment_m']
        pressure_residual = filtered[impact] - np.interp(grid[impact], stock_grid, stock_p)
        lab_residual = np.interp(labband['time_s'][lab_interval], grid, filtered) - labband['median_kPa'][lab_interval]
        output.append(dict(solver=name, impulse_Pa_s=1000*impulse(t, signal),
                           arrival_1kPa_s=t[arrived[0]], filtered_peak_kPa=filtered[impact].max(),
                           front_rmse_mm=1000*np.sqrt(np.mean(residual**2)),
                           filtered_pressure_rmse_vs_dual_kPa=np.sqrt(np.mean(pressure_residual**2)),
                           filtered_pressure_rmse_vs_lab_median_kPa=np.sqrt(np.mean(lab_residual**2)), **end[name]))
        ax.plot(grid, filtered, label=name)
        fx.plot(ft, front, label=name)
    save_csv(root/'comparison.csv', output)
    ax.set(xlim=(.39,.61), xlabel='Time after release (s)', ylabel='P1 pressure, 10 ms FWHM (kPa)')
    fx.set(xlim=(0,.455), ylim=(.57,1.67), xlabel='Time after release (s)', ylabel='Bed-front position (m)')
    if len(runs) > 2:
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside lower center', ncol=4, fontsize=8)
    else:
        ax.legend(fontsize=8)
        fx.legend(fontsize=8)
    fig.savefig(root/'impact.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('dual', type=Path)
    parser.add_argument('--precisions', nargs='+', choices=('fp32', 'fp64'), default=('fp32', 'fp64'),
                        help='Recorded warpSPH runs to score in this directory')
    parser.add_argument('--run', nargs=2, action='append', metavar=('LABEL','DIRECTORY'),
                        help='Compare named runs on the same plot and in the same table')
    parser.add_argument('--stock-output-times', action='store_true',
                        help='Sample the coverage-filtered P1 signal at native output times before scoring')
    args = parser.parse_args()
    runs = [(label, Path(directory)) for label, directory in args.run] if args.run else None
    compare(args.root, args.dual, args.precisions, runs, args.stock_output_times)
