"""Check the wall particle sampled by tc10_midpoint_geometry.patch at both force evaluations."""
import argparse
import json
from pathlib import Path

import numpy as np


def stages(path):
    with path.open() as stream:
        rows = [line.rstrip().split(',') for line in stream if line.startswith('TC10WALL,')]
    stages = {stage: np.array([[float(r[1]), float(r[2]), *map(float, r[4:])] for r in rows if r[3] == stage])
              for stage in ('predictor', 'corrector')}
    for stored in stages.values():
        np.testing.assert_array_equal(stored[:, 0], np.r_[0, 1, 2, np.arange(1000, 90001, 1000)])
    return stages['predictor'], stages['corrector']


def rotate(point, angle):
    x, z = point.T
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((c*x - s*z, s*x + c*z), axis=-1)


def max_length(vectors):
    return float(np.linalg.norm(vectors, axis=1).max())


def compare(held_log, midpoint_log, angle_file):
    original, held = stages(held_log)
    initial, midpoint = stages(midpoint_log)
    np.testing.assert_array_equal(original, held)
    np.testing.assert_array_equal(initial, original)
    np.testing.assert_array_equal(midpoint[:, 4:6], held[:, 4:6])
    time, angle = np.loadtxt(angle_file).T
    dt = 80e-6
    def radians(t):
        return np.deg2rad(np.interp(t, time, angle))
    t = initial[:, 1]
    before = rotate(initial[0, 2:4], radians(np.maximum(t-dt, 0)))
    start = rotate(initial[0, 2:4], radians(t))
    delta = radians(t+dt/2) - radians(t)
    return dict(steps_sampled=len(t), last_step=int(initial[-1, 0]), particle_id=0,
                control_corrector_vs_predictor_position_m=max_length(held[:, 2:4] - original[:, 2:4]),
                predictor_difference_between_runs_m=max_length(initial[:, 2:4] - original[:, 2:4]),
                corrector_difference_in_wall_velocity_m_s=max_length(midpoint[:, 4:6] - held[:, 4:6]),
                maximum_corrector_displacement_m=max_length(midpoint[:, 2:4] - initial[:, 2:4]),
                maximum_midpoint_position_error_m=max_length(midpoint[:, 2:4] - rotate(initial[:, 2:4], delta)),
                maximum_midpoint_position_error_vs_file_m=max_length(midpoint[:, 2:4] - rotate(initial[0, 2:4], radians(t+dt/2))),
                maximum_corrector_normal_error_m=max_length(midpoint[:, 6:8] - rotate(initial[:, 6:8], delta)),
                predictor_max_position_error_vs_file_m=max_length(initial[:, 2:4] - start),
                preceding_secant_vs_predictor_velocity_m_s=max_length(initial[:, 4:6] - (start-before)/dt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('held_log', 'midpoint_log', 'angle_file'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.held_log, args.midpoint_log, args.angle_file), indent=2, allow_nan=False))
