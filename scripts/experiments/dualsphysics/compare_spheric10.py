"""Compare DualSPHysics Sensor 1 pressure and containment with TC10 observations."""

import argparse
import json
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
import numpy as np
from warpSPHCases.reference import TC10Reference, gaussianSmooth

from analyze_spheric_sloshing import impacts, published_trace


def csv(path, columns, header=4):
    return np.loadtxt(path, delimiter=';', skiprows=header, usecols=columns, ndmin=2)


def tool(executable, run, arguments, log):
    with log.open('w') as stream:
        subprocess.run([str(executable), '-dirdata', str(run/'data'), *arguments],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def extract(output, run, tools, last):
    limit = [f'-last:{last}'] if last is not None else []
    tool(tools/'MeasureTool_linux64', run,
         [*limit, '-threads:4', '-filexml', 'AUTO', '-pointsdef:pt=-.45:0:.093,pt=-.45:0:.091', '-trackmk:10',
          '-onlytype:-all,+fluid', '-kclimit:0.01', '-vars:-all,+press,+kcorr',
          '-savecsv', str(output/'gauge')], output/'measure-tool.log')
    tool(tools/'PartVTK_linux64', run,
         [*limit, '-savestatscsv', str(output/'stats'), '-onlytype:-all,+fluid', '-vars:-all,+rhop,+vol'],
         output/'fluid-stats.log')
    times = csv(output/'stats_stats.csv', (0, 1))[:, 1]
    indices = np.arange(0, len(times), 10)
    samples = np.unique(np.r_[indices, len(times)-1])
    snapshots = ','.join(str(i) for i in samples)
    frames = output/'frames'
    frames.mkdir(exist_ok=True)
    tool(tools/'PartVTK_linux64', run,
         [f'-files:{snapshots}', '-savecsv', str(frames/'fluid'), '-onlytype:-all,+fluid', '-vars:-all,+idp'],
         output/'fluid-frames.log')
    return times, samples


def physical_checks(output, run, motion, times, samples, pos):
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
    counts, avg_volume = csv(output/'stats_stats.csv', (names.index('Count'), names.index('Vol_mean [m^3]'))).T
    clearance = []
    for i in samples:
        path = output/'frames'/f'fluid_{i:04d}.csv'
        world_x, world_z, ids = csv(path, (0, 2, 3)).T
        x, z = ct[i]*world_x+st[i]*world_z, -st[i]*world_x+ct[i]*world_z
        margins = np.minimum.reduce([.45-np.abs(x), z, .508-z])
        assert len(np.unique(ids)) == len(ids) == counts[i]
        clearance.append((times[i], margins.min(), np.count_nonzero(margins < 0)))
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
                max_particles_outside_physical_tank=int(clearance[:, 2].max()))


def compare(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    times, samples = extract(output, args.run.resolve(), args.tools.resolve(), args.last)
    gauge = csv(output/'gauge_Press.csv', (1, 2, 3))
    support = csv(output/'gauge_Kcorr.csv', (1, 2, 3))
    pos = csv(output/'gauge_Pos.csv', (1, 2, 4), header=2)
    assert len(gauge) == len(support) == len(pos) == len(times)
    np.testing.assert_allclose(gauge[:, 0], times, rtol=1e-5, atol=1e-9)
    np.testing.assert_array_equal(gauge[:, 0], support[:, 0])
    np.testing.assert_array_equal(gauge[:, 0], pos[:, 0])
    motion = np.loadtxt(args.roll)
    check = physical_checks(output, args.run, motion, times, samples, pos)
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
        for row, data in zip(rows, impacts(reference, centres, times, p[:, column], grid, smooth), strict=True):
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
    compare(parser.parse_args())
