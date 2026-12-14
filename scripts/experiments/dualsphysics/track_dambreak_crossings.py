"""Identify deep dam-break crossings and the lifetime of each native counterpart."""

import argparse
import csv
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from compare_dambreak import part_rows
from compare_dambreak_velocities import paired_frames, wall_crossings
from compare_weir import save_csv


WALLS = ('left', 'right', 'floor', 'lid')


def aligned_positions(release, ids, positions):
    indices = np.searchsorted(release, ids)
    np.testing.assert_array_equal(release[indices], ids)
    if len(np.unique(indices)) != len(indices):
        raise ValueError('Repeated particle ID')
    aligned = np.full((len(release), 2), np.nan)
    aligned[indices] = positions
    return aligned


def track(case, native, warp):
    dp = float(ET.parse(native/'DamBreak.xml').find('execution/constants/dp').get('value'))
    output_times = {int(row['Part']): float(row['TimeStep [s]']) for row in part_rows(native)}
    with (native/'excluded.csv').open() as stream:
        exclusions = {int(row['Idp']): row for row in csv.DictReader(stream, delimiter=';')}
    native_positions, warp_positions, times = [], [], []
    for part, time, ids, position, _, native_ids, native_position, _ in paired_frames(native, warp):
        if part == 0:
            release = np.sort(native_ids)
        native_positions.append(aligned_positions(release, native_ids, native_position))
        warp_positions.append(aligned_positions(release, ids, position))
        times.append(time)
    native_positions, warp_positions = np.array(native_positions), np.array(warp_positions)
    times = np.array(times)
    native_depth, _ = wall_crossings(native_positions.reshape(-1, 2), case)
    warp_depth, wall = wall_crossings(warp_positions.reshape(-1, 2), case)
    shape = warp_positions.shape[:2]
    native_depth, warp_depth, wall = (field.reshape(shape) for field in (native_depth, warp_depth, wall))
    crossings = []
    for col in np.flatnonzero(np.nanmax(warp_depth, axis=0) > dp):
        wd, nd = warp_depth[:, col], native_depth[:, col]
        first = np.flatnonzero(wd > 0)[0]
        deep = np.flatnonzero(wd > dp)[0]
        worst = np.nanargmax(wd)
        both = np.isfinite(wd) & np.isfinite(nd)
        worst_common = np.nanargmax(np.where(both, wd, np.nan))
        delta = wd-nd
        widest = np.nanargmax(delta)
        last = np.flatnonzero(both)[-1]
        particle = int(release[col])
        row = dict(native_id=particle, first_crossing_at_s=times[first], first_crossing_wall=WALLS[wall[first, col]],
                   first_over_spacing_s=times[deep], first_over_spacing_wall=WALLS[wall[deep, col]],
                   first_over_spacing_bracket_start_s=times[max(0, deep-1)], worst_warp_m=wd[worst],
                   time_worst_s=times[worst], wall_worst=WALLS[wall[worst, col]],
                   native_same_time_m=nd[worst] if both[worst] else None,
                   exclusion_time_lower_s=None, exclusion_time_upper_s=None, exclusion_position_x_m=None,
                   exclusion_position_z_m=None, reason=None,
                   worst_warp_before_exclusion_m=wd[worst_common],
                   native_depth_when_warp_worst_before_exclusion_m=nd[worst_common],
                   time_of_worst_warp_before_exclusion_s=times[worst_common],
                   max_warp_minus_native_depth_while_both_retained_m=delta[widest],
                   time_of_max_difference_while_both_retained_s=times[widest],
                   warp_depth_at_max_difference_m=wd[widest], native_depth_at_max_difference_m=nd[widest],
                   last_common_sample_s=times[last], warp_last_common_depth_m=wd[last],
                   native_last_common_depth_m=nd[last], warp_final_crossing_m=wd[-1])
        if particle in exclusions:
            removed = exclusions[particle]
            part = int(removed['PartOut'])
            row.update(exclusion_time_lower_s=output_times[part-1], exclusion_time_upper_s=output_times[part],
                       exclusion_position_x_m=float(removed['Pos.x [m]']),
                       exclusion_position_z_m=float(removed['Pos.z [m]']),
                       reason='position' if removed['Motive'] == '1' else removed['Motive'])
        crossings.append(row)
    if not crossings:
        return
    crossings.sort(key=lambda row: row['worst_warp_m'], reverse=True)
    save_csv(warp.parent/f'{warp.name}-escape-identities.csv', crossings)
    tracks = []
    worst_indices = np.sort(np.searchsorted(release, [row['native_id'] for row in crossings[:5]]))
    for i, time in enumerate(times):
        for j in worst_indices:
            wx, wz = warp_positions[i, j]
            nx, nz = native_positions[i, j]
            tracks.append(dict(time_s=time, native_id=release[j], warp_x_m=wx, warp_z_m=wz,
                               warp_depth_m=warp_depth[i, j], native_x_m=nx, native_z_m=nz,
                               native_depth_m=native_depth[i, j]))
    save_csv(warp.parent/f'{warp.name}-deepest-tracks.csv', tracks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('marrone', 'martin-moyce'))
    parser.add_argument('native', type=Path)
    parser.add_argument('warp', type=Path)
    args = parser.parse_args()
    track(args.case, args.native, args.warp)
