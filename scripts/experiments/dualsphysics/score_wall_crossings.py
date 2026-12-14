"""Count distinct fluid centres that cross a wall and follow each to the last saved frame."""

import argparse
import json
from pathlib import Path

from compare_dambreak_velocities import paired_frames, wall_crossings


def outcomes(trajectory, case, spacing):
    crossed = set()
    returned = set()
    first_crossing = None
    for time, ids, positions in trajectory:
        depth, _ = wall_crossings(positions, case)
        inside = set(ids[depth == 0])
        beyond = set(ids[depth > spacing])
        if first_crossing is None and beyond:
            first_crossing = time
        returned.update(crossed & inside)
        crossed.update(beyond)
    present = set(ids)
    return {
        'first_sample_beyond_spacing_s': first_crossing,
        'distinct_ever_beyond_spacing': len(crossed),
        'returned_inside_at_least_once': len(returned),
        'at_end_inside': len(crossed & inside),
        'at_end_outside': len((crossed & present) - inside),
        'at_end_missing': len(crossed - present),
        'end_outside_including_smaller_crossings': int((depth > 0).sum()),
    }


def compare(case, native, matched, alternative, spacing):
    frames = list(paired_frames(native, matched))
    report = {'spacing_m': spacing, 'saved_times_s': [row[1] for row in frames]}
    report['DualSPHysics'] = outcomes(((r[1], r[5], r[6]) for r in frames), case, spacing)
    report['warpSPH_rational'] = outcomes(((r[1], r[2], r[3]) for r in frames), case, spacing)
    alternative_frames = list(paired_frames(native, alternative))
    if [row[1] for row in alternative_frames] != report['saved_times_s']:
        raise ValueError('Both warpSPH runs must have the same saved times')
    report['warpSPH_midpoint_addition'] = outcomes(((r[1], r[2], r[3]) for r in alternative_frames),
                                                   case, spacing)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('martin-moyce', 'marrone'))
    for name in ('native', 'matched', 'alternative', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--spacing', type=float, required=True, help='Particle spacing in metres')
    args = parser.parse_args()
    report = compare(args.case, args.native, args.matched, args.alternative, args.spacing)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
