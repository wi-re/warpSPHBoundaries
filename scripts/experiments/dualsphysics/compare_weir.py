"""Measure DualSPHysics particle outputs against the original weir experiments."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plot_cantero_weir import JET_REACH, LEE_REACH
from triangular_bump_reference import LAB, PROFILES, crossing


G = 9.81
DAL_GAUGES = (0, 2, 4)
# Sparse visible points in Dal et al. (2018), Fig. 3, reading the 763×912 JPEG
# used by plot_triangular_bump. Omit intervals where the curves are obscured
# by overlapping markers. Coordinates refer to original image pixels.
DAL_CALIBRATION = ((83, 749, 238, 24), (91, 755, 558, 343), (82, 749, 861, 646))
DAL_PIXELS = {
    .01: (
        [(200, 125), (260, 126), (335, 122), (410, 127), (505, 128), (536, 129), (571, 80), (588, 98)],
        [(160, 509), (199, 497), (248, 488), (287, 482), (415, 469), (430, 401), (441, 419)],
        [(166, 669), (171, 747), (180, 701), (190, 752), (210, 749), (236, 731), (271, 706)],
    ),
    .005: (
        [(305, 130), (374, 130), (417, 130), (492, 134), (523, 133), (548, 126), (577, 90), (741, 128)],
        [(148, 530), (173, 513), (197, 507), (235, 495), (420, 447), (430, 428), (442, 419)],
        [(162, 754), (167, 728), (175, 790), (260, 731), (349, 726), (435, 714), (724, 746)],
    ),
    .0025: (
        [(117, 83), (137, 109), (168, 123), (309, 137), (423, 143), (525, 148),
         (571, 98), (623, 103), (691, 120), (723, 124)],
        [(126, 546), (152, 526), (196, 509), (240, 493), (294, 484), (375, 480),
         (415, 476), (436, 402), (461, 398), (512, 426), (569, 410), (601, 433)],
        [(150, 829), (155, 809), (164, 803), (228, 770), (256, 747), (278, 718), (306, 702),
         (359, 733), (427, 703), (446, 700), (587, 729), (696, 748)],
    ),
}


def frames(root, included_parts=None):
    with (root/'run/RunPARTs.csv').open() as stream:
        records = [r for r in csv.DictReader(stream, delimiter=';') if r['Part'].isdigit()]
    for frame in records:
        index = int(frame['Part'])
        if included_parts is not None and index not in included_parts:
            continue
        path = root/'run/data'/f'PartCsv_{index:04d}.csv'
        particles = np.loadtxt(path, skiprows=1, delimiter=';', usecols=(0, 2, 3, 4, 6, 7, 8))
        yield float(frame['TimeStep [s]']), particles[particles[:, -1] == 3, :-1], frame


def top_surface(x, z, stations, width, correction):
    # Sort once so a large measured profile does not allocate a station × particle matrix.
    sort = np.argsort(x)
    x, z = x[sort], z[sort]
    starts = np.searchsorted(x, stations-width)
    stops = np.searchsorted(x, stations+width, side='right')
    return np.array([z[a:b].max()+correction if b > a else np.nan
                     for a, b in zip(starts, stops, strict=True)])


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def triangular_profiles(spec):
    output = {}
    for t, (calibration, points) in PROFILES.items():
        left, right, bottom, top = calibration
        px, py = np.asarray(points).T
        output[t] = np.column_stack((spec['gate'] + 14*spec['depth']*(px-left)/(right-left),
                                     spec['depth']*(bottom-py)/(bottom-top)))
    return output


def gauges_plot(root, spec, traces):
    time = np.array([r['time_s'] for r in traces])
    stage = np.array([r['stage_m'] for r in traces])
    dp, h = spec['spacing_m'], spec['depth']
    time_scale = np.sqrt(h/G)
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), sharex=True, sharey=True, layout='constrained')
    stats = []
    for i, (ax, station, lab) in enumerate(zip(axes.flat, spec['gauges'], LAB, strict=True)):
        lab_t, lab_z = np.asarray(lab).T
        lab_t, lab_z = lab_t*time_scale, lab_z*h
        use = (time >= lab_t[0]) & (time <= lab_t[-1])
        delta = stage[use, i] - np.interp(time[use], lab_t, lab_z)
        ax.plot(lab_t, 100*lab_z, '.--', color='0.25', markersize=3, label='Lab, digitized')
        ax.plot(time, 100*stage[:, i], color='#205c85', lw=1.15, label=f'DualSPHysics, {1000*dp:g} mm')
        row = dict(gauge=f'P{i+1}', x_m=station, lab_mae_m=float(np.mean(np.abs(delta))),
                   lab_rmse_m=float(np.sqrt(np.mean(delta**2))),
                   simulated_peak_m=float(stage[use, i].max()), lab_peak_m=float(lab_z.max()))
        if i < 4:
            after, threshold = ((4., .13), (3.5, .13), (3.3, .1375), (2.5, .1375))[i]
            row.update(reflection_threshold_m=threshold, lab_reflection_s=crossing(lab_t, lab_z, after, threshold),
                       simulated_reflection_s=crossing(time, stage[:, i], after, threshold))
        if i in DAL_GAUGES and dp in DAL_PIXELS:
            panel = DAL_GAUGES.index(i)
            left, right, bottom, top = DAL_CALIBRATION[panel]
            px, py = np.asarray(DAL_PIXELS[dp][panel]).T
            pub_t = 60*time_scale*(px-left)/(right-left)
            pub_z = h*(bottom-py)/(bottom-top)
            pub_t, pub_z = pub_t[pub_t <= time[-1]], pub_z[pub_t <= time[-1]]
            error = np.interp(pub_t, time, stage[:, i]) - pub_z
            if error.size:
                row.update(dal_readings=len(error), dal_mae_m=float(np.mean(np.abs(error))),
                           dal_mean_error_m=float(np.mean(error)))
                ax.plot(pub_t, pub_z*100, 's', mfc='none', color='#be602b', markersize=4,
                        label='Dal et al., same spacing')
        stats.append(row)
        ax.set_title(f'P{i+1} · x = {station:.2f} m')
        ax.grid(alpha=.2)
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 0].set_xlim(0., time[-1])
    fig.supylabel('Surface above flume datum (cm)')
    fig.supxlabel('Time after release (s)')
    fig.savefig(root/'gauges.png', dpi=155)
    plt.close(fig)
    (root/'gauge-metrics.json').write_text(json.dumps(stats, indent=2)+'\n')


def profile_fig(root, spec, data):
    fig, axes = plt.subplots(len(data), 1, figsize=(9, 1.55*len(data)+1.2),
                             sharex=True, sharey=True, layout='constrained', squeeze=False)
    bed_x, bed_z = np.array(spec['bed']).T
    for (target, actual, x, lab, surface), ax in zip(data, axes.flat, strict=True):
        ax.fill_between(bed_x, min(bed_z)-.02, bed_z, color='0.85')
        ax.plot(x, lab, 'k.--', markersize=2, lw=1, label='Lab')
        ax.plot(x, surface, color='#205c85', lw=1.2, label='DualSPHysics')
        ax.set_title(f'{target:g} s reference · {actual:.4f} s simulation', loc='left', fontsize=10)
        ax.grid(alpha=.2)
    axes[0, 0].legend(frameon=False, loc='upper right', fontsize=8)
    axes[-1, 0].set_xlabel('Distance along flume (m)')
    fig.supylabel('Surface elevation (m)')
    fig.savefig(root/'profiles.png', dpi=155)
    plt.close(fig)


def compare(root, reference, partvtkout):
    spec = json.loads((root/'spec.json').read_text())
    dp = spec['spacing_m']
    triangular = spec['case'] == 'triangular'
    bed_x, bed_z = np.asarray(spec['bed']).T
    stations = np.asarray(spec['gauges'])
    gauge_bed = np.interp(stations, bed_x, bed_z)
    profiles = triangular_profiles(spec) if triangular else {
        float(t): np.array(v)[:, :2] for t, v in json.loads(reference.read_text())['profiles'].items()
    }
    targets = sorted(t for t in profiles if t <= spec['duration_s'])
    trace, observed, profile_metrics = [], [], []
    for time, particles, counts in frames(root):
        x, z, ids, u, w, rho = particles.T
        assert np.isfinite(particles).all() and len(np.unique(ids)) == len(ids)
        assert np.all(rho > 0)
        assert len(ids) == int(counts['NpfSim'].replace(',', ''))
        inside = (x >= 0) & (x < spec['length'])
        clearance = z[inside] - np.interp(x[inside], bed_x, bed_z)
        elevation = top_surface(x, z, stations, dp, dp/2)
        elevation = np.fmax(elevation, gauge_bed)
        inside_mass_area = float(1000*dp**2*np.sum(1/rho[inside]))
        trace.append(dict(time_s=time, stage_m=elevation.tolist(), count=len(x),
                          bed_below_centres=int((clearance < 0).sum()),
                          bed_below_one_spacing=int((clearance < -dp).sum()),
                          minimum_bed_clearance_m=float(clearance.min()),
                          beyond_right=int((x >= spec['length']).sum()), beyond_left=int((x < 0).sum()),
                          farthest_x_m=float(x.max()), density_min_kg_m3=float(rho.min()),
                          density_max_kg_m3=float(rho.max()), in_flume_area_m2=inside_mass_area,
                          excluded_position=int(counts['NpOutPos'].replace(',', '')),
                          excluded_density=int(counts['NpOutRho'].replace(',', '')),
                          excluded_motion=int(counts['NpOutMov'].replace(',', ''))))
        if targets and time >= targets[0]:
            target = targets.pop(0)
            lab_x, lab_z = profiles[target].T
            wet = top_surface(x, z, lab_x, dp, dp/2)
            common = np.isfinite(wet)
            bed = np.interp(lab_x, bed_x, bed_z)
            surface = np.fmax(wet, bed)
            error = surface - lab_z
            observed.append((target, time, lab_x, lab_z, surface))
            row = dict(target_s=target, frame_s=time, stations=len(lab_x), stations_with_nearby_fluid=int(common.sum()),
                       mae_m=float(np.mean(np.abs(error))), rmse_m=float(np.sqrt(np.mean(error**2))))
            if not triangular:
                jet = (lab_x >= JET_REACH[0]) & (lab_x <= JET_REACH[1])
                lee = (lab_x >= LEE_REACH[0]) & (lab_x <= LEE_REACH[1])
                physical_window = np.fmax(top_surface(x, z, lab_x, .02, dp/2), bed)
                physical_window_error = physical_window - lab_z
                row.update(jet_bias_m=float(np.mean(error[jet])) if jet.any() else None,
                           lee_bias_m=float(np.mean(error[lee])) if lee.any() else None,
                           common_window_mae_m=float(np.mean(np.abs(physical_window_error))),
                           common_window_lee_bias_m=float(np.mean(physical_window_error[lee])) if lee.any() else None)
            profile_metrics.append(row)

    assert not targets and trace[-1]['time_s'] >= spec['duration_s']
    summary = dict(initial=trace[0], final=trace[-1],
                   deepest_interior_bed_clearance_m=min(r['minimum_bed_clearance_m'] for r in trace),
                   max_centres_more_than_dp_below_bed=max(r['bed_below_one_spacing'] for r in trace),
                   excluded_by_position=sum(r['excluded_position'] for r in trace),
                   excluded_by_density=sum(r['excluded_density'] for r in trace),
                   excluded_by_motion=sum(r['excluded_motion'] for r in trace))
    removed = trace[0]['count']-trace[-1]['count']
    assert removed == summary['excluded_by_position']+summary['excluded_by_density']+summary['excluded_by_motion']
    if removed:
        excluded = root/'excluded.csv'
        log = root/'excluded.log'
        with log.open('w') as stream:
            subprocess.run([str(partvtkout.resolve()), '-dirdata', str(root/'run/data'),
                            '-savecsv', str(excluded), '-onlynew'], stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
        x, z, motive, ids = np.loadtxt(excluded, skiprows=1, delimiter=';',
                                      usecols=(0, 2, 4, 5), ndmin=2).T
        assert len(ids) == len(np.unique(ids)) == removed
        assert np.count_nonzero(motive == 1) == summary['excluded_by_position']
        summary['exclusion_coordinates'] = dict(x_min_m=float(x.min()), x_max_m=float(x.max()),
                                                z_min_m=float(z.min()), z_max_m=float(z.max()),
                                                past_outlet_and_below_cut=int(np.count_nonzero(
                                                    (x >= spec['length']) & (z <= -2.))))
    if triangular:
        gauges_plot(root, spec, trace)
        save_csv(root/'gauges.csv', [
            dict(time_s=r['time_s'], **{f'P{i+1}_m': stage for i, stage in enumerate(r['stage_m'])})
            for r in trace
        ])
        lab_t, lab_z = np.asarray(LAB[-1]).T
        threshold = gauge_bed[-1] + .005
        summary['lab_crest_wetting_5mm_s'] = crossing(
            lab_t*np.sqrt(spec['depth']/G), lab_z*spec['depth'], 0., threshold)
        summary['crest_wetting_5mm_s'] = crossing(
            np.array([r['time_s'] for r in trace]), np.array([r['stage_m'][-1] for r in trace]), 0., threshold)
    save_csv(root/'flow-history.csv', [{k: v for k, v in r.items() if k != 'stage_m'} for r in trace])
    save_csv(root/'profile-metrics.csv', profile_metrics)
    (root/'physics.json').write_text(json.dumps(summary, indent=2)+'\n')
    profile_fig(root, spec, observed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--reference', type=Path, default=Path('results/cantero-weir-s1e2/sampled/reference.json'))
    parser.add_argument('--partvtkout', type=Path, default=Path('../DualSPHysics/bin/linux/PartVTKOut_linux64'))
    arguments = parser.parse_args()
    compare(arguments.run, arguments.reference, arguments.partvtkout)
