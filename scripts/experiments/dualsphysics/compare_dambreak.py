"""Reduce stock DualSPHysics dam-break outputs to physical and published comparisons."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from run_dambreak import END_TIMES, GAUGE_HEIGHTS, GEOMETRIES

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_lobovsky_recording import FIGURE_SHAPE, PANELS, digitize_panel
from plot_lobovsky_impact import MEASURED_PEAKS, impulse, smooth_trace


def write_rows(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def part_rows(root):
    with (root/'run/RunPARTs.csv').open() as stream:
        return [row for row in csv.DictReader(stream, delimiter=';') if row['Part'].isdigit()]


def snapshots(root, bindir, spacing, case):
    rows = part_rows(root)
    times = np.array([float(row['TimeStep [s]']) for row in rows])
    assert abs(times[-1] - END_TIMES[case]) < .001 and np.all(np.diff(times) > 0)
    parts = np.array([int(row['Part']) for row in rows])
    requested = np.arange(0, times[-1]+0.0025, .005)
    indices = np.unique([*np.abs(times[:, None]-requested).argmin(axis=0), len(times)-1])
    positions = ','.join(map(str, parts[indices]))
    args = ['-dirdata', 'run/data', f'-files:{positions}', '-threads:2', '-savecsv',
            'snapshots/fluid', '-onlytype:-all,fluid', '-vars:-all,+idp,+rhop,+vel']
    with (root/'snapshots.log').open('w') as log:
        subprocess.run([bindir/'PartVTK_linux64', *args], cwd=root, stdout=log, stderr=subprocess.STDOUT,
                       check=True)
    data = []
    length, height, reservoir, _ = GEOMETRIES[case]
    for i in indices:
        part = parts[i]
        state = np.loadtxt(root/f'snapshots/fluid_{part:04d}.csv', delimiter=';', skiprows=4, usecols=(0, 2, 3, 4, 6, 7))
        x, z, ids, vx, vz, density = state.T
        assert np.isfinite(state).all() and np.all(density > 0)
        assert len(state) == int(rows[i]['NpfSim'].replace(',', '')) == len(np.unique(ids))
        if i == 0:
            initial = set(ids)
        assert set(ids) <= initial
        clearance = np.minimum.reduce([x, length-x, z] +
                                      ([height-z] if case in ('lobovsky', 'martin-moyce') else [])).min()
        bed = z <= 2*spacing
        result = dict(time_s=times[i], part=part, fluid=len(state),
                      sum_mass_kg_per_m=len(state)*1000*spacing**2,
                      sum_volume_m2=np.sum(1000*spacing**2/density),
                      front_m=(x[bed].max()+spacing/2) if np.any(bed) else np.nan,
                      overall_front_m=x.max()+spacing/2,
                      right_wall_runup_m=max(z[x >= length-2*spacing], default=0.)+spacing/2,
                      ceiling_band_count=int(np.count_nonzero(z >= height-spacing)),
                      max_speed_m_s=np.hypot(vx, vz).max(), min_tank_clearance_m=clearance)
        if case == 'cruchaga':
            for key, xp in [('left', 0), ('sill', 2.5*reservoir), ('right', length)]:
                near = np.abs(x - xp) <= 2*spacing
                result[f'{key}_stage_m'] = z[near].max()+spacing/2 if np.any(near) else 0.
            depth = np.minimum.reduce([x-2.25*reservoir, 2.75*reservoir-x, z, reservoir/2-z])
            result['inside_sill'] = int(np.count_nonzero(depth > 0))
            result['deepest_sill_m'] = max(depth.max(), 0.)
        data.append(result)
    write_rows(root/'physical-history.csv', data)
    volume = np.array([r['sum_volume_m2'] for r in data])
    change = 100*(volume/volume[0] - 1)
    excluded = {
        name: sum(int(row[key].replace(',', '')) for row in rows)
        for name, key in [('density', 'NpOutRho'), ('position', 'NpOutPos'), ('motion', 'NpOutMov')]
    }
    assert len(initial)-data[-1]['fluid'] == sum(excluded.values())
    summary = dict(end_s=times[-1], steps=sum(int(row['Steps'].replace(',', '')) for row in rows),
                   frames=len(parts), initial_fluid=len(initial), final_fluid=data[-1]['fluid'],
                   excluded_density=excluded['density'], excluded_position=excluded['position'],
                   excluded_motion=excluded['motion'],
                   minimum_tank_clearance_mm=1000*min(r['min_tank_clearance_m'] for r in data),
                   relative_volume_change_final_percent=change[-1],
                   relative_volume_change_min_percent=change.min(), relative_volume_change_max_percent=change.max())
    if any(excluded.values()):
        with (root/'exclusions.log').open('w') as log:
            subprocess.run([bindir/'PartVTKOut_linux64', '-dirdata', 'run/data', '-savecsv', 'excluded',
                            '-onlynew', '-saveresume', 'exclusions.csv'], cwd=root, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        x, z, reason = np.loadtxt(root/'excluded.csv', delimiter=';', skiprows=1,
                                  usecols=(0, 2, 4), ndmin=2).T
        assert len(x) == sum(excluded.values())
        summary.update(position_excluded_above_lid_or_crest=int(np.count_nonzero((reason == 1) & (z >= height))),
                       position_excluded_over_right_crest=int(np.count_nonzero(
                           (reason == 1) & (x > length) & (z >= height))))
    return data, summary


def lobovsky_p1_reference(ascii_data):
    time_scale = np.sqrt(.30/9.81)
    pressure_scale = 997*9.81*.30/1000
    trials = sorted(ascii_data.glob('Fig21_h30_sensor1_pressure_th_*.dat'))
    assert len(trials) == 99
    arrivals, peaks, impulses, filtered_peaks, filtered = [], [], [], [], []
    for path in trials:
        t, signal = np.loadtxt(path, comments=('#', '%')).T
        t, signal = t*time_scale, signal*pressure_scale
        event = (t >= .40) & (t <= .60)
        hits = np.flatnonzero(event & (signal >= 1.))
        assert len(hits) and t[hits[0]-1] < t[hits[0]]
        i = hits[0]
        arrivals.append(np.interp(1., signal[i-1:i+1], t[i-1:i+1]))
        peaks.append(signal[event].max())
        impulses.append(1000*impulse(t, signal))
        grid, pressure = smooth_trace(t, signal, 10.)
        if filtered:
            np.testing.assert_array_equal(t_filtered, grid)
        t_filtered = grid
        filtered.append(pressure)
        filtered_peaks.append(pressure[(grid >= .40) & (grid <= .60)].max())
    distribution = {}
    for key, values in [('arrival_1kPa_s', arrivals), ('raw_peak_kPa', peaks),
                        ('filtered_peak_kPa', filtered_peaks), ('impulse_Pa_s', impulses)]:
        distribution[f'lab_{key}_p025_med_p975'] = np.percentile(values, [2.5, 50, 97.5]).tolist()
    return t_filtered, np.percentile(filtered, [2.5, 50, 97.5], axis=0), distribution, len(trials)


def compare_pressure(root, figure13, ascii_data):
    image = np.asarray(Image.open(figure13).convert('RGB'))
    assert image.shape[:2] == FIGURE_SHAPE
    fig, panels = plt.subplots(2, 2, figsize=(11, 7), sharex=True, layout='constrained')
    rows = []
    for probe in ('wall', 'inside'):
        values = np.loadtxt(root/f'pressure-{probe}_Press.csv', delimiter=';', skiprows=4)
        support = np.loadtxt(root/f'pressure-{probe}_Kcorr.csv', delimiter=';', skiprows=4)
        np.testing.assert_array_equal(values[:, 0:2], support[:, 0:2])
        t = values[:, 1]
        for gauge, axis in enumerate(panels.flat):
            ref_t, ref_p = digitize_panel(image, PANELS[gauge], 0.70)
            ref_t, ref_p = ref_t[np.isfinite(ref_p)], ref_p[np.isfinite(ref_p)]
            visible = (ref_t >= 0.44) & (ref_t <= 0.65)
            ref_t, ref_p = ref_t[visible], ref_p[visible]
            med, low, high = np.array(MEASURED_PEAKS[gauge])/10
            plot_bounds = (0.38, 0.70)
            raw = values[:, gauge+2]/1000
            ksum = support[:, gauge+2]
            impact = (t >= 0.40) & (t <= 0.60)
            for threshold in (0.05, 0.10, 0.20, 0.30):
                reported = np.where(ksum >= threshold, raw, 0.)
                peak = np.flatnonzero(impact)[np.argmax(reported[impact])]
                arrival = np.flatnonzero((t >= .38) & (reported >= 1))
                filtered_t, filtered = smooth_trace(t, reported, 10.)
                filtered_window = (filtered_t >= .4) & (filtered_t <= .6)
                error = np.interp(ref_t, filtered_t, filtered)-ref_p
                rows.append(dict(probe=probe, gauge=gauge+1, minimum_kernel_sum=threshold,
                                 arrival_1kPa_s=t[arrival[0]] if len(arrival) else None,
                                 sampled_peak_kPa=reported[peak], peak_time_s=t[peak], peak_kernel_sum=ksum[peak],
                                 filtered_peak_kPa=filtered[filtered_window].max(), lab_median_peak_kPa=med,
                                 lab_p025_peak_kPa=low, lab_p975_peak_kPa=high,
                                 signed_impulse_Pa_s=1000*impulse(t, reported),
                                 filtered_rmse_vs_isph_kPa=np.sqrt(np.mean(error*error)),
                                 visible_isph_columns=len(ref_t)))
                if threshold == .10:
                    axis.plot(filtered_t, filtered, label=f'DualSPHysics {probe}, 10 ms')
            if probe == 'wall':
                axis.plot(ref_t, ref_p, '.', color='0.15', ms=2, label='Simone et al., visible 2026 ISPH')
                axis.vlines(.686, low, high, color='#9a3662', lw=4, label='Lab raw peak 95% interval')
                axis.plot(.686, med, 'o', color='#9a3662', ms=5)
                axis.set(xlim=plot_bounds, title=f'P{gauge+1}, {1000*GAUGE_HEIGHTS[gauge]:g} mm')
                axis.set_ylabel('Gauge pressure (kPa)')
    panels[0, 0].legend(fontsize=8, frameon=False)
    for axis in panels[-1]:
        axis.set_xlabel('Time after release (s)')
    fig.savefig(root/'pressure-comparison.png', dpi=160)
    plt.close(fig)
    write_rows(root/'pressure-comparison.csv', rows)
    if ascii_data is None:
        return
    lab_t, (lab_low, lab_med, lab_high), distribution, trials = lobovsky_p1_reference(ascii_data)
    lab_arrival = distribution['lab_arrival_1kPa_s_p025_med_p975']
    tail = (lab_t >= .445) & (lab_t <= .595)
    write_rows(root/'experimental-p1-band.csv', [
        dict(time_s=t, p025_kPa=p025, median_kPa=p50, p975_kPa=p975)
        for t, p025, p50, p975 in zip(lab_t, lab_low, lab_med, lab_high, strict=True)
    ])
    lab_results = dict(lab_trials=trials, filtered_p1_comparison_interval_s=[.445, .595], **distribution)
    fig, ax = plt.subplots(figsize=(7, 4.5), layout='constrained')
    ax.fill_between(lab_t, lab_low, lab_high, color='#e2b6c7', alpha=.8, label='Lab 95% band')
    ax.plot(lab_t, lab_med, color='#9a3662', label='Lab timewise median')
    ax.axvspan(lab_arrival[0], lab_arrival[-1], color='#e2b6c7', alpha=.6, label='Lab 1 kPa arrival band')
    for probe in ('wall', 'inside'):
        pressure = np.loadtxt(root/f'pressure-{probe}_Press.csv', delimiter=';', skiprows=4)
        support = np.loadtxt(root/f'pressure-{probe}_Kcorr.csv', delimiter=';', skiprows=4)
        p1 = np.where(support[:, 2] >= .10, pressure[:, 2]/1000, 0.)
        time, filtered = smooth_trace(pressure[:,1], p1, 10.)
        fit = np.interp(lab_t, time, filtered)
        lab_results[f'{probe}_tail_filtered_rmse_kPa'] = np.sqrt(np.mean((fit[tail]-lab_med[tail])**2))
        lab_results[f'{probe}_tail_fraction_in_lab_band'] = np.mean(
            (fit[tail] >= lab_low[tail]) & (fit[tail] <= lab_high[tail]))
        ax.plot(time, filtered, label=f'DualSPHysics {probe}, 10 ms')
    ax.set(xlim=(.4, .6), xlabel='Time after release (s)', ylabel='P1 gauge pressure (kPa)')
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(root/'experimental-p1.png', dpi=160)
    plt.close(fig)
    (root/'experimental-p1.json').write_text(json.dumps(lab_results, indent=2)+'\n')


def compare_lobovsky_front(root, data, summary, spacing, ascii_data):
    t = np.array([r['time_s'] for r in data])
    front = np.array([r['front_m'] for r in data])
    fit = (t > np.sqrt(.30/9.81)) & (front < 1.61 - 3*spacing)
    summary['lab_front_speed_over_sqrt_gh'] = 1.56
    summary['front_speed_over_sqrt_gh'] = np.polyfit(t[fit], front[fit], 1)[0]/np.sqrt(9.81*.30)
    if ascii_data is None:
        return
    lab_t, lab_x = np.loadtxt(ascii_data/'Fig12_01_ETSIN_Front_Dressler_Martin_2.dat').T
    lab_t, lab_x = lab_t*np.sqrt(.30/9.81), lab_x*.30+.60
    simulated = np.interp(lab_t, t, front)
    summary['preimpact_front_rmse_mm'] = 1000*np.sqrt(np.mean((lab_x-simulated)**2))
    write_rows(root/'experimental-front.csv',
               [dict(time_s=a, experiment_m=b, dual_m=c) for a, b, c in zip(lab_t, lab_x, simulated, strict=True)])
    fig, ax = plt.subplots(figsize=(7, 4.5), layout='constrained')
    ax.plot(lab_t, lab_x, label='Lobovský H300 bed front')
    ax.plot(t, front, label='DualSPHysics bed front')
    ax.set(xlim=(0, .47), xlabel='Time after release (s)', ylabel='Front location from upstream wall (m)')
    ax.legend(frameon=False)
    fig.savefig(root/'experimental-front.png', dpi=160)
    plt.close(fig)


def compare_martin_moyce(root, data, summary):
    # Martin and Moyce (1952), Table 2. Both published mean columns for the
    # Z stations shared with the local 4 m tank and with each other.
    distance = np.array([1.44, 1.89, 2.33, 2.78, 3.22, 3.67, 4.11, 4.56, 5.00, 5.44, 5.89])
    small = np.array([1.19, 1.58, 1.91, 2.23, 2.58, 2.91, 3.26, 3.60, 3.92, 4.26, 4.61])
    large = np.array([1.19, 1.63, 1.98, 2.32, 2.65, 2.97, 3.33, np.nan, 4.02, np.nan, 4.44])
    length, _, a, _ = GEOMETRIES['martin-moyce']
    t = np.array([r['time_s'] for r in data])
    x = np.maximum.accumulate([r['front_m'] for r in data]) / a
    # Z is the front distance from the upstream wall over a. T is time
    # multiplied by sqrt(2g/a). Shift the first shared station to zero.
    unique, first = np.unique(x, return_index=True)
    assert unique[-1] >= distance[-1]
    sim = np.interp(distance, unique, t[first])*np.sqrt(2*9.81/a)
    sim -= sim[0]
    small -= small[0]
    large -= large[0]
    rows = [dict(Z=z, DualSPHysics_T=t, lab_1p125inch_T=s, lab_2p25inch_T=l)
            for z, t, s, l in zip(distance, sim, small, large, strict=True)]
    write_rows(root/'front-stations.csv', rows)
    summary.update(station_rmse_T_small=np.sqrt(np.mean((sim-small)**2)),
                   station_rmse_T_large=np.sqrt(np.nanmean((sim-large)**2)),
                   station_rmse_seconds_small=np.sqrt(np.mean((sim-small)**2))*np.sqrt(a/(2*9.81)),
                   first_wall_contact_s=next(r['time_s'] for r in data if r['overall_front_m'] >= length-.015625),
                   max_runup_m=max(r['right_wall_runup_m'] for r in data),
                   max_ceiling_band_count=max(r['ceiling_band_count'] for r in data))
    fig, ax = plt.subplots(figsize=(6.8, 4.4), layout='constrained')
    ax.plot(distance, sim, '.-', label='DualSPHysics')
    ax.plot(distance, small, 'o', fillstyle='none', label='Lab, a = 1⅛ in')
    ax.plot(distance, large, 's', fillstyle='none', label='Lab, a = 2¼ in')
    ax.set(xlabel='Front distance from upstream wall, x/a',
           ylabel='Elapsed time from first station, Δt √(2g/a)')
    ax.legend(frameon=False)
    fig.savefig(root/'front-stations.png', dpi=160)
    plt.close(fig)


def compare_sill(root, data, summary, paper_fig, lab_slide):
    length, height, reservoir, _ = GEOMETRIES['cruchaga']
    t = np.array([r['time_s'] for r in data])
    summary['max_sill_intrusion_mm'] = 1000*max(r['deepest_sill_m'] for r in data)
    summary['max_particles_in_sill'] = max(r['inside_sill'] for r in data)
    summary['first_particles_past_sill_s'] = t[np.flatnonzero(
        [r['overall_front_m'] >= 2.75*reservoir for r in data])[0]]

    # Cruchaga slide 17 at the supplied 1430-by-1105 rendering. Coordinates
    # are the centers of the horizontal and vertical axes, calibrated using
    # t=0, t=2 s, z/L=0 and z/L=2.5.
    image = np.asarray(Image.open(lab_slide).convert('RGB'), dtype=np.int16)
    assert image.shape[:2] == (1105, 1430)
    axes = [(172, 719, 505, 209), (779, 1326, 731, 438), (172, 719, 899, 605)]
    fig, panels = plt.subplots(1, 3, figsize=(11, 4), sharex=True, sharey=True, layout='constrained')
    stage_rows = []
    for ax, key, extent in zip(panels, ('left', 'sill', 'right'), axes, strict=True):
        x0, x2, y0, y25 = extent
        top = y0-round((y0-y25)*2.12/2.5)
        last = round(x0 + (x2-x0)*t[-1]/2)
        crop = image[top:y0, x0:last]
        red = (crop[:, :, 0] > 145) & (crop[:, :, 0]-crop[:, :, 1] > 80) & (crop[:, :, 0]-crop[:, :, 2] > 80)
        time, lab = [], []
        for col, mask in enumerate(red.T):
            hits = np.flatnonzero(mask)
            if not len(hits) or hits[-1]-hits[0] > 8:
                continue
            time.append(2*col/(x2-x0))
            lab.append((y0-top-np.median(hits))*2.5/(y0-y25))
        stage = np.array([r[f'{key}_stage_m'] for r in data])/reservoir
        simulated = np.interp(time, t, stage)
        summary[f'{key}_wall_stage_rmse_over_L'] = np.sqrt(np.mean((simulated-lab)**2))
        summary[f'{key}_wall_stage_compared_columns'] = len(lab)
        stage_rows.extend(dict(probe=key, time_s=ti, lab_z_over_L=pl, dual_z_over_L=ps)
                          for ti, pl, ps in zip(time, lab, simulated, strict=True))
        ax.plot(t, stage, label='DualSPHysics')
        ax.plot(time, lab, '.', ms=2, color='#a73e53', label='Experimental mean, digitized')
        ax.set(title={'left': 'Upstream wall', 'sill': 'Over sill centre', 'right': 'Downstream wall'}[key],
               xlabel='Time after release (s)')
    panels[0].set_ylabel('Water surface elevation, z/L')
    panels[0].legend(frameon=False, fontsize=8)
    fig.savefig(root/'experimental-stage.png', dpi=155)
    plt.close(fig)
    write_rows(root/'experimental-stage.csv', stage_rows)

    # Vargas et al. Fig. 4, case 2(c), page 9 rendered at 180 dpi.
    published = np.asarray(Image.open(paper_fig).convert('RGB'), dtype=np.int16)
    assert published.shape[:2] == (1980, 1530)
    frames = ((.2, 379, 449), (.4, 458, 529), (.6, 538, 609),
              (.8, 618, 689), (1., 699, 769), (1.2, 778, 849))
    rows = []
    fig, panels = plt.subplots(2, 3, figsize=(10, 7), layout='constrained', sharex=True, sharey=True)
    for (time, top, floor), ax in zip(frames, panels.flat, strict=True):
        # The published raster has about 1.4% of tank height per pixel.
        # Threshold cyan, excluding the grey physical sill and thin gate.
        crop = published[top+1:floor, 850:926]
        cyan = ((crop[:, :, 0] < 110) & (crop[:, :, 1] > 150) &
                (crop[:, :, 2] > 145) & (crop[:, :, 1] - crop[:, :, 0] > 80))
        iy, ix = np.nonzero(cyan)
        px, py = (ix+.5)/cyan.shape[1], (cyan.shape[0]-iy-.5)/(floor-top)
        frame = min(data, key=lambda r: abs(r['time_s']-time))
        cloud = np.loadtxt(root/f"snapshots/fluid_{frame['part']:04d}.csv",
                           delimiter=';', skiprows=4, usecols=(0, 2))
        x, z = cloud.T
        occupancy, x_edges, z_edges = np.histogram2d(x/length, z/height, bins=cyan.shape[::-1],
                                                    range=((0, 1), (0, 1)))
        observed_x, observed_z = np.nonzero(occupancy)
        observed_x = (x_edges[observed_x] + x_edges[observed_x+1])/2
        observed_z = (z_edges[observed_z] + z_edges[observed_z+1])/2
        ax.scatter(px, py, s=2, color='0.65', label='Published DualSPHysics raster')
        ax.scatter(x/length, z/height, s=1, color='#187295', alpha=.5, label='DualSPHysics 5.4')
        ax.set(title=f'{time:.1f} s', xlim=(0, 1.01), ylim=(0, 1))
        rows.append(dict(published_time_s=time, simulation_time_s=frame['time_s'],
                         published_p99_height_over_tank=np.quantile(py, .99),
                         observed_p99_height_over_tank=np.quantile(observed_z, .99),
                         published_p99_front_over_tank=np.quantile(px, .99),
                         observed_p99_front_over_tank=np.quantile(observed_x, .99)))
    for ax in panels[-1]:
        ax.set_xlabel('Distance along tank / tank length')
    for ax in panels[:, 0]:
        ax.set_ylabel('Elevation / tank height')
    panels[0, 0].legend(frameon=False, fontsize=7, loc='upper left')
    fig.savefig(root/'published-frames.png', dpi=160)
    plt.close(fig)
    write_rows(root/'published-frames.csv', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--bindir', type=Path, default=Path('../DualSPHysics/bin/linux'))
    parser.add_argument('--case', choices=('lobovsky', 'martin-moyce', 'cruchaga'), default='lobovsky')
    parser.add_argument('--spacing', type=float, required=True)
    parser.add_argument('--figure13', type=Path)
    parser.add_argument('--lobovsky-ascii', type=Path)
    parser.add_argument('--vargas-figure4', type=Path)
    parser.add_argument('--cruchaga-slide17', type=Path)
    options = parser.parse_args()
    if options.case == 'cruchaga' and not (options.vargas_figure4 and options.cruchaga_slide17):
        parser.error('cruchaga requires --vargas-figure4 and --cruchaga-slide17')
    root = options.output.resolve()
    data, summary = snapshots(root, options.bindir.resolve(), options.spacing, options.case)
    if options.case == 'lobovsky':
        summary['first_contact_within_spacing_s'] = next(
            row['time_s'] for row in data if row['front_m'] >= 1.61 - options.spacing)
        compare_lobovsky_front(root, data, summary, options.spacing, options.lobovsky_ascii)
        if options.figure13:
            compare_pressure(root, options.figure13, options.lobovsky_ascii)
    elif options.case == 'martin-moyce':
        compare_martin_moyce(root, data, summary)
    else:
        compare_sill(root, data, summary, options.vargas_figure4, options.cruchaga_slide17)
    (root/'physical-summary.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    main()
