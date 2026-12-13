"""Compare DualSPHysics Sensor 1 pressure and containment with TC10 observations."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
import numpy as np
from warpSPHCases.reference import TC10Reference, gaussianSmooth

from analyze_spheric_sloshing import impacts, published_trace


def table(path, columns, header=4):
    return np.loadtxt(path, delimiter=';', skiprows=header, usecols=columns, ndmin=2)


def tool(executable, run, arguments, log):
    with log.open('w') as stream:
        subprocess.run([str(executable), '-dirdata', str(run/'data'), *arguments],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def extract(output, run, tools, last, stationary, clearance_stride=10):
    limit = [f'-last:{last}'] if last is not None else []
    tool(tools/'MeasureTool_linux64', run,
         [*limit, '-threads:4', '-filexml', 'AUTO', '-pointsdef:pt=-.45:0:.093,pt=-.45:0:.091',
          *([] if stationary else ['-trackmk:10']),
          '-onlytype:-all,+fluid', '-kclimit:0.01', '-vars:-all,+press,+kcorr',
          '-savecsv', str(output/'gauge')], output/'measure-tool.log')
    tool(tools/'PartVTK_linux64', run,
         [*limit, '-savestatscsv', str(output/'stats'), '-onlytype:-all,+fluid', '-vars:-all,+rhop,+vol'],
         output/'fluid-stats.log')
    times = table(output/'stats_stats.csv', (0, 1))[:, 1]
    indices = np.arange(0, len(times), clearance_stride)
    samples = np.unique(np.r_[indices, len(times)-1])
    frame_selection = limit if clearance_stride == 1 else ['-files:' + ','.join(map(str, samples))]
    frames = output/'frames'
    frames.mkdir(exist_ok=True)
    tool(tools/'PartVTK_linux64', run,
         [*frame_selection, '-savecsv', str(frames/'fluid'), '-onlytype:-all,+fluid', '-vars:-all,+idp'],
         output/'fluid-frames.log')
    return times, samples


def particle_exclusions(output, run, tools, crossings, last_frame):
    with (run/'RunPARTs.csv').open(newline='') as stream:
        frames = [row for row in csv.DictReader(stream, delimiter=';')
                  if row['Part'].isdigit() and int(row['Part']) <= last_frame]
    lost = {key: sum(int(row[key].replace(',', '')) for row in frames)
            for key in ('NpOut', 'NpOutPos', 'NpOutRho', 'NpOutMov')}
    details = []
    if lost['NpOut']:
        tool(tools/'PartVTKOut_linux64', run, ['-savecsv', str(output/'excluded')], output/'excluded.log')
        frame_time = {int(row['Part']): float(row['TimeStep [s]']) for row in frames}
        with (output/'excluded.csv').open(newline='') as stream:
            for row in csv.DictReader(stream, delimiter=';'):
                if int(row['PartOut']) > last_frame:
                    continue
                particle = int(row['Idp'])
                details.append(dict(particle_id=particle, frame_time_s=frame_time[int(row['PartOut'])],
                                    motive=int(row['Motive']), first_sample_outside=crossings.get(particle)))
        assert len(details) == lost['NpOut']
    return dict(exclusion_counts=lost, excluded_particles=details)


def physical_checks(output, run, tools, motion, times, samples, pos):
    theta = np.deg2rad(np.interp(times, motion[:, 0], motion[:, 1]))
    ct, st = np.cos(theta), np.sin(theta)
    expected_x = -.45*ct - .093*st
    expected_z = -.45*st + .093*ct
    motion_error = 1000*np.max(np.hypot(pos[:, 1] - expected_x, pos[:, 2] - expected_z))
    if motion_error > 0.5:
        raise ValueError(f'Tracked gauge differs from the prescribed roll by {motion_error:.3f} mm')
    with (output/'stats_stats.csv').open() as stream:
        for _ in range(3):
            next(stream)
        names = next(stream).strip().split(';')
    counts, avg_volume = table(output/'stats_stats.csv', (names.index('Count'), names.index('Vol_mean [m^3]'))).T
    clearance = []
    walls = ('left', 'right', 'floor', 'roof')
    crossings = {}
    worst = None
    for i in samples:
        path = output/'frames'/f'fluid_{i:04d}.csv'
        world_x, world_z, ids = table(path, (0, 2, 3)).T
        x, z = ct[i]*world_x+st[i]*world_z, -st[i]*world_x+ct[i]*world_z
        wall_distances = np.array([.45+x, .45-x, z, .508-z])
        sides = wall_distances.argmin(axis=0)
        margins = wall_distances.min(axis=0)
        assert len(np.unique(ids)) == len(ids) == counts[i]
        clearance.append((times[i], margins.min(), np.count_nonzero(margins < 0)))
        deepest = int(margins.argmin())
        for j in np.union1d(np.flatnonzero(margins < 0), [deepest]):
            particle = int(ids[j])
            location = dict(time_s=times[i], particle_id=particle, wall=walls[sides[j]],
                            clearance_mm=1000*margins[j], tank_position_xz_m=[x[j], z[j]])
            if margins[j] < 0:
                crossings.setdefault(particle, location)
            if worst is None or location['clearance_mm'] < worst['clearance_mm']:
                worst = location
    clearance = np.array(clearance)
    np.savetxt(output/'clearance.csv', clearance, fmt='%.9g', delimiter=',',
               header='time_s,min_clearance_m,outside_faceted_tank', comments='')
    volume = counts*avg_volume
    np.savetxt(output/'volume-per-unit-span.csv', np.c_[times, counts, volume], fmt='%.9g', delimiter=',',
               header='time_s,fluid_particles,volume_per_unit_span_m2', comments='')
    run_out = (run/'Run.out').read_text()
    return dict(end_time_s=times[-1], complete=bool(times[-1] >= 7.2 and 'Finished execution (code=0)' in run_out),
                tracked_gauge_max_position_error_mm=motion_error, initial_fluid=int(counts[0]),
                final_fluid=int(counts[-1]), volume_per_span_initial_m2=volume[0],
                volume_per_span_final_change_pct=100*(volume[-1]/volume[0]-1),
                volume_per_span_max_change_pct=100*np.max(np.abs(volume/volume[0]-1)),
                clearance_sample_count=len(clearance),
                worst_signed_clearance_mm=1000*clearance[:, 1].min(),
                worst_sampled_clearance=worst, max_particles_outside_physical_tank=int(clearance[:, 2].max()),
                **particle_exclusions(output, run, tools, crossings, len(times)-1))


def compare(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    times, samples = extract(output, args.run.resolve(), args.tools.resolve(), args.last, args.stationary,
                             args.clearance_stride)
    gauge = table(output/'gauge_Press.csv', (1, 2, 3))
    support = table(output/'gauge_Kcorr.csv', (1, 2, 3))
    if args.stationary:
        pos = np.column_stack((gauge[:, 0], np.full(len(gauge), -.45), np.full(len(gauge), .093)))
    else:
        pos = table(output/'gauge_Pos.csv', (1, 2, 4), header=2)
    assert len(gauge) == len(support) == len(pos) == len(times)
    np.testing.assert_allclose(gauge[:, 0], times, rtol=1e-5, atol=1e-9)
    np.testing.assert_array_equal(gauge[:, 0], support[:, 0])
    np.testing.assert_array_equal(gauge[:, 0], pos[:, 0])
    motion = np.loadtxt(args.roll)
    if args.stationary:
        motion[:, 1] = 0.
    check = physical_checks(output, args.run.resolve(), args.tools.resolve(), motion, times, samples, pos)
    reference = TC10Reference(args.reference_case)
    exp_t, exp_p = reference.tSmooth, reference.pSmooth*100
    centres = reference.impactTimes[reference.impactTimes + reference.window <= times[-1]]
    p = np.where(support[:, 1:] >= .01, gauge[:, 1:], 0.)
    t_pub, p_pub = published_trace(args.published_figure)
    rows = []
    measured = impacts(reference, centres, reference.t, reference.pMean*100, exp_t, exp_p,
                       raw_pressure=reference.pMax*100)
    for index, centre in enumerate(centres):
        selected = np.abs(t_pub - centre) <= reference.window
        visible = np.flatnonzero(selected)
        row = dict(measured=measured[index])
        if len(visible):
            highest = p_pub[visible].max()
            peak_t = t_pub[visible][p_pub[visible] >= highest-15.]
            row.update(published_fig9_peak_edge_pa=float(min(highest, 4000)),
                       published_fig9_peak_clipped=bool(highest >= 3990),
                       published_fig9_peak_pixel_interval_s=[float(peak_t.min()), float(peak_t.max())])
        rows.append(row)
    curves = {}
    for column, name in enumerate(('lab_93mm', 'fig9_91mm')):
        grid, smooth = gaussianSmooth(times, p[:, column], reference.sigma)
        for centre, row, data in zip(centres, rows, impacts(reference, centres, times, p[:, column], grid, smooth),
                                     strict=True):
            window = np.flatnonzero(np.abs(times-centre) <= reference.window)
            data['raw_peak_time_s'] = float(times[window[np.argmax(p[window, column])]])
            row[name] = data
        curves[name] = (grid, smooth)

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 6.4), layout='constrained', sharex=True)
    ax0.plot(exp_t, exp_p/1000, color='.2', label='Experiment')
    ax0.plot(curves['lab_93mm'][0], curves['lab_93mm'][1]/1000, color='#187e90', label='DualSPHysics, 93 mm')
    ax0.set(ylabel='Sensor 1, filtered (kPa)', title='SPHERIC TC10 lateral-water impact (Gaussian σ = 10 ms)')
    ax1.scatter(t_pub, p_pub/1000, color='#a35d22', label='English et al. Fig. 9 (visible pixels)', s=.7)
    ax1.plot(times, p[:, 1]/1000, color='#187e90', label='DualSPHysics, 91 mm')
    ax1.set(ylabel='Sensor 1 as plotted (kPa)', xlabel='Time (s)', xlim=(min(2., times[-1]/2), times[-1]), ylim=(-1, 4))
    for ax in (ax0, ax1):
        ax.legend(loc='upper right', frameon=False)
        ax.grid(alpha=.2)
    fig.savefig(output/'sensor-1.png', dpi=175)
    plt.close(fig)
    summary = dict(**check, impacts=rows, time_filter_sigma_s=reference.sigma,
                   probe_minimum_kernel_volume_sum=.01, raw_numerical_sample_max_spacing_s=float(np.diff(times).max()))
    (output/'comparison.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('output', 'run', 'tools', 'reference_case', 'published_figure', 'roll'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--last', type=int, help='Last completed frame for a partial-run comparison')
    parser.add_argument('--stationary', action='store_true', help='Observe the fixed gauges of the effective-gravity tank')
    parser.add_argument('--clearance-stride', type=int, default=10,
                        help='Measure signed wall clearance every N saved frames, including the final frame')
    args = parser.parse_args()
    if args.clearance_stride < 1:
        parser.error('--clearance-stride must be positive')
    compare(args)
