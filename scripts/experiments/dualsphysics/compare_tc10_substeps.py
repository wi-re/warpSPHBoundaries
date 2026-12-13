"""Check the requested substep updates and compare the three rolling tank trajectories."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from compare_tank_motion_controls import native, warp
from compare_tc10_warp_wall_motion import max_norm, rotate
from render_tc10_wall_videos import FACES, Frames, distances, nearest, render
from warpSPHCases.reference import TC10Reference


def check_stages(history, roll, dt):
    accepted = np.array([row['time_s'] for row in history[1:]])
    angular_slopes = np.diff(np.deg2rad(roll[:, 1])) / np.diff(roll[:, 0])
    stages = {}
    for stage in (0, 1):
        rows = np.array([row[f'motion_stage_{stage}'] for row in history[1:]])
        times = rows[:, 0]
        angle = np.deg2rad(np.interp(times, *roll.T))
        cells = (roll[:, 0].searchsorted(times, side='right') - 1).clip(0, len(angular_slopes)-1)
        wall = rotate(rows[:, 13:15], angle)
        ghost = rotate(rows[:, 15:17], angle)
        velocity = np.column_stack((-wall[:, 1], wall[:, 0])) * angular_slopes[cells, None]
        errors = dict(time_s=float(np.max(abs(times - (accepted - dt * (1 - stage/2))))),
                      wall_position_m=max_norm(rows[:, 3:5] - wall),
                      ghost_position_m=max_norm(rows[:, 5:7] - ghost),
                      ghost_offset_m=max_norm(rows[:, 11:13] - (wall - ghost)),
                      wall_velocity_m_s=max_norm(rows[:, 7:9] - velocity),
                      paired_ghost_velocity_m_s=max_norm(rows[:, 9:11] - velocity),
                      density_after_fit_vs_force_input_kg_m3=float(rows[:, 18].max()))
        if max(errors.values()) > 2e-10:
            raise ValueError(f'Stage {stage} failed the wall check: {errors}')
        stages[stage] = dict(max_errors=errors,
                             max_change_from_refitting_kg_m3=float(rows[:, 17].max()),
                             recorded_steps=len(rows))
    values = np.array([row['integration_errors'] for row in history[1:]])
    residuals = dict(zip(('midpoint_x_m', 'midpoint_v_m_s', 'midpoint_rho_kg_m3',
                          'accepted_additive_rho_kg_m3'), values.max(axis=0).tolist(), strict=True))
    if max(residuals.values()) > 1e-9:
        raise ValueError(f'Fluid integrator failed its update check: {residuals}')
    return dict(wall_stages=stages, maximum_fluid_residuals=residuals)


def bulk_metrics(times, centre, dual_centre):
    x = centre[:, 0]
    return dict(horizontal_excursion_mm=float(1000 * np.ptp(x)),
                rms_difference_from_dual_xz_mm=(1000*np.sqrt(np.mean((centre-dual_centre)**2, axis=0))).tolist(),
                xz_at_4_24_s_mm=(1000*centre[nearest(times, 4.24)]).tolist())


def escape_details(run, support):
    times = run.times[1]
    minimum = np.array([r['min_clearance_m'] for r in run.history])
    beyond = np.flatnonzero(minimum < -support)
    if not len(beyond):
        return None
    first = int(beyond[0])
    _, ids, _, gaps = run.read(1, first)
    tracked_id = int(ids[gaps.argmin()])
    crossing = first
    for i in range(first - 1, -1, -1):
        _, ids, _, gaps = run.read(1, i)
        if gaps[ids == tracked_id].item() >= 0:
            break
        crossing = i
    pos, ids, _, _ = run.read(1, crossing)
    at_crossing = pos[ids == tracked_id]
    pos, ids, _, gaps = run.read(1, len(times) - 1)
    worst_pos, worst_ids, _, worst_gaps = run.read(1, int(minimum.argmin()))
    deepest = int(worst_gaps.argmin())
    return dict(first_beyond_support_id=tracked_id, first_beyond_support_s=times[first],
                start_of_that_crossing_s=times[crossing],
                face_at_crossing=FACES[int(distances(at_crossing).argmin())],
                tracked_final_clearance_m=gaps[ids == tracked_id].item(),
                final_count_beyond_one_support=int((gaps < -support).sum()),
                deepest_id=int(worst_ids[deepest]),
                face_at_deepest=FACES[int(distances(worst_pos[deepest:deepest+1]).argmin())])


def compare_search_boxes(path, run):
    """Compare coordinates by persistent particle ID over all saved common times."""
    first_beyond_support = None
    first_out_of_grid = None
    first_different = None
    largest_rms_before_search_exit = 0.
    with h5py.File(path/'fluid-centres.h5') as old:
        for i in range(len(old) - 1):
            g, other = old[str(i)], run.file[str(i)]
            t = float(g.attrs['time_s'])
            if t != other.attrs['time_s']:
                raise ValueError(f'Different time at shared output {i}')
            pos = g['tank_position'][:][np.argsort(g['uid'][:])]
            wider = other['tank_position'][:][np.argsort(other['uid'][:])]
            gaps = distances(pos).min(axis=1)
            if gaps.min() < -.016 and first_beyond_support is None:
                first_beyond_support = t
            angle = np.full(len(pos), g.attrs['angle_rad'])
            lab = rotate(pos, angle)
            if first_out_of_grid is None and np.any((lab < [-.75,-.35]) | (lab > [.75,.768])):
                first_out_of_grid = t
            rms = float(np.sqrt(np.mean(np.sum((pos-wider)**2, axis=1))))
            if first_out_of_grid is None:
                largest_rms_before_search_exit = max(largest_rms_before_search_exit, rms)
            if rms and first_different is None:
                first_different = t
    return dict(last_common_time_s=t, first_coordinate_difference_s=first_different,
                max_position_vector_rms_before_original_search_exit_m=largest_rms_before_search_exit,
                last_common_position_vector_rms_m=rms,
                original_first_beyond_one_support_s=first_beyond_support,
                original_first_outside_search_box_s=first_out_of_grid,
                original_final_outside=int((gaps<0).sum()), original_final_farthest_m=-gaps.min())


class WarpComparison:
    """Display both warpSPH runs at the same simulation time."""
    def __init__(self, previous, alternative):
        self.runs = (previous, alternative)
        self.times = [run.times[1] for run in self.runs]

    def read(self, solver, frame):
        return self.runs[solver].read(1, frame)


class RecordedPositions:
    """Read the particle frames that survived an interrupted run."""
    def __init__(self, file):
        self.file = file
        self.ids = file['native_ids'][:]
        self.times = (None, np.array([file[str(i)].attrs['time_s'] for i in range(len(file)-1)]))

    def read(self, solver, i):
        frame = self.file[str(i)]
        pos = frame['tank_position'][:]
        return pos, self.ids[frame['uid'][:]], frame.attrs['angle_rad'], distances(pos).min(axis=1)


def original_box_video(root):
    output = root/'substep-alternative/original-search-domain'
    with h5py.File(root/'containment-videos/warp-frame-replay/fluid-centres.h5') as previous, \
            h5py.File(output/'run/fluid-centres.h5') as alternative:
        pair = WarpComparison(RecordedPositions(previous), RecordedPositions(alternative))
        render(pair, output, False, labels=('warpSPH · previous', 'warpSPH · alternative'),
               overview_caption='Identical search box  ·  FP64  ·  0.5× speed',
               overview_end=pair.times[1][-1])


def plot_containment(output, previous, alternative):
    fig, (depth, count) = plt.subplots(2, 1, figsize=(9.4, 5.7), sharex=True,
                                       layout='constrained', gridspec_kw={'height_ratios': [2, 1]})
    data = [('DualSPHysics', previous.times[0], previous.native_gaps, previous.native_counts)]
    for label, run in (('Previous warpSPH', previous), ('Alternative warpSPH', alternative)):
        data.append((label, run.times[1], [r['min_clearance_m'] for r in run.history],
                     [r['outside_count'] for r in run.history]))
    for (label, t, gap, outside), color in zip(data, ('#707479', '#26699c', '#af3525'), strict=True):
        depth.plot(t, np.maximum(0, -1000*np.asarray(gap)), color=color, lw=1.2, label=label)
        count.step(t, outside, color=color, lw=1, where='post')
    depth.set_yscale('symlog', linthresh=2)
    depth.set_ylabel('Farthest centre beyond a face (mm)')
    depth.legend(loc='upper left', frameon=False)
    depth.axhline(16, color='#747474', lw=.8, ls=':')
    depth.text(.12, 17.5, '16 mm kernel support', fontsize=9, color='#515151')
    count.set_ylabel('Centres outside')
    count.set_xlabel('Simulation time (s)')
    count.set_xlim(0, 7.2)
    for ax in (depth, count):
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', lw=.4, alpha=.3)
    depth.set_title('SPHERIC rolling tank · wall crossings', loc='left', fontweight='bold')
    fig.savefig(output/'wall-crossings.png', dpi=150)
    plt.close(fig)


def compare(root, reference_dir, movie):
    dual = root/'dual-cpu-fixed80us'
    previous = root/'motion-ablation/warp-measured-held'
    recorded = root/'containment-videos/warp-frame-replay'
    output = root/'substep-alternative'
    new = output/'run'
    a = Frames(dual, recorded, previous)
    b = Frames(dual, new, new)
    try:
        info, old_info = (json.loads((path/'summary.json').read_text()) for path in (new, previous))
        if info['initial_sha256'] != old_info['initial_sha256'] or info['steps'] != old_info['steps']:
            raise ValueError('Release or step count differs')
        roll = np.loadtxt(dual/'TC10_Roll.dat')
        stage_check = check_stages(b.history, roll, info['dt_s'])
        times, x, z = np.loadtxt(dual/'analysis/stats_stats.csv', skiprows=4, delimiter=';', usecols=(1,5,11)).T
        angle = np.deg2rad(np.interp(times, *roll.T))
        dual_centre = rotate(np.column_stack((x,z)), -angle)
        benchmark = TC10Reference(reference_dir)
        clearance = a.times[0], a.native_gaps
        native_data = json.loads((dual/'analysis/comparison.json').read_text())
        result = dict(stage_checks=stage_check, dt_s=info['dt_s'], steps=info['steps'],
                      measured_peaks_kpa=[r['measured']['filtered_peak_pa']/1000 for r in native_data['impacts']],
                      dual=native(dual/'analysis', clearance))
        shorter_run = output/'original-search-domain/run'
        if shorter_run.exists():
            result['search_box_check'] = compare_search_boxes(shorter_run, b)
        result['dual']['bulk'] = bulk_metrics(times, dual_centre, dual_centre)
        for key, run, path in (('previous', a, previous), ('alternative', b, new)):
            result[key] = warp(path, benchmark, clearance)
            result[key]['escape'] = escape_details(run, info['support_m'])
            centres = [run.file[str(nearest(run.times[1], t))]['tank_position'][:].mean(axis=0) for t in times]
            result[key]['bulk'] = bulk_metrics(times, np.array(centres), dual_centre)
        # A few freely falling particles can pull the arithmetic mean
        # away from the water in the tank. The median tracks the main body.
        movie_times = np.linspace(0, 7.2, 361)
        median_x = {}
        for key, run, solver in (('dual', a, 0), ('previous', a, 1), ('alternative', b, 1)):
            median_x[key] = np.array([np.median(run.read(solver, nearest(run.times[solver], t))[0][:,0])
                                      for t in movie_times])
            result[key]['bulk']['horizontal_median_excursion_mm'] = float(1000*np.ptp(median_x[key]))
            result[key]['bulk']['horizontal_median_rms_vs_dual_mm'] = float(
                1000*np.sqrt(np.mean((median_x[key]-median_x['dual'])**2)))
            pos, _, _, _ = run.read(solver, nearest(run.times[solver], 4.24))
            left = pos[:, 0] < 0
            result[key]['left_splash_at_4_24_s'] = dict(highest_mm=1000*pos[left,1].max(),
                centres_within_20mm_of_roof=int(np.count_nonzero(left & (pos[:,1] >= .488))))
        data = json.dumps(result, indent=2, allow_nan=False)
        (output/'comparison.json').write_text(data+'\n')
        print(data, flush=True)
        plot_containment(output, a, b)
        if movie:
            render(WarpComparison(a,b), output, False, labels=('warpSPH · previous', 'warpSPH · alternative'),
                   overview_caption='FP64  ·  measured tank roll  ·  0.5× speed')
    finally:
        a.file.close()
        b.file.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('alignment_results', type=Path)
    parser.add_argument('reference_case', type=Path)
    parser.add_argument('--movie', action='store_true')
    parser.add_argument('--original-box-video', action='store_true', help='Render the saved part of the interrupted run')
    args = parser.parse_args()
    if args.original_box_video:
        original_box_video(args.alignment_results)
    else:
        compare(args.alignment_results, args.reference_case, args.movie)
