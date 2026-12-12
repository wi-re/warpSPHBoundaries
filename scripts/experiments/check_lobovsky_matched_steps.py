"""Compare fluid particles by release-site identity at recorded DualSPHysics output steps."""
import argparse
from pathlib import Path

import h5py
import numpy as np

from compare_channel_work import load_json, write_csv


def read_particles(path):
    raw = np.loadtxt(path, delimiter=';', skiprows=4, usecols=(0, 2, 3, 4, 6, 7))
    return raw[raw[:, 2].argsort()]


def match_release_sites(f, setup, released):
    def cell(points):
        return np.rint(points / setup['dx_m'] - 0.5).astype(int)

    fluid = np.flatnonzero(f['combinedKinds'][:] == 0)
    sites = cell(f['combinedPositions'][:][fluid] - setup['tank_min_m'])
    by_site = dict(zip(map(tuple, sites), fluid, strict=True))
    order = np.array([by_site[tuple(k)] for k in cell(released[:, :2])])
    assert len(np.unique(order)) == len(fluid) == len(released) == 7200
    return order


def check(root, dual):
    directory = root / 'fp64'
    setup = load_json(directory / 'setup.json')
    origin = np.array(setup['tank_min_m'])
    schedule = np.genfromtxt(root / 'accepted-dt.csv', delimiter=',', names=True)
    end_times = schedule['time_s'] + schedule['dt_s']
    history = np.genfromtxt(dual / 'physical-history.csv', delimiter=',', names=True)

    released = read_particles(dual / 'snapshots/fluid_0000.csv')
    with h5py.File(next(directory.glob('*/trajectory.h5'))) as f:
        order = match_release_sites(f, setup, released)
        support = f['combinedSupports'][:][order]
        assert len(f['times']) == len(end_times)
        rows = []
        for sample in history[1:]:
            t = sample['time_s']
            step = int(np.argmin(np.abs(end_times - t)))
            key = f'frame_{step:05d}'
            assert abs(float(f['times'][key][0]) - t) < 1e-12
            particles = read_particles(dual / 'snapshots' / f"fluid_{int(sample['part']):04d}.csv")
            np.testing.assert_array_equal(particles[:, 2], released[:, 2])
            position = f['positions'][key][:][order] - origin - particles[:, :2]
            velocity = f['velocities'][key][:][order] - particles[:, 3:5]
            density = f['densities'][key][:][order] - particles[:, 5]
            near_bed = particles[:, 1] < support
            speed_error_sq = (velocity**2).sum(axis=1)
            rows.append(dict(time_s=t, accepted_steps=step+1,
                             position_vector_rms_mm=1000*np.sqrt(np.mean((position**2).sum(axis=1))),
                             velocity_vector_rms_m_s=np.sqrt(np.mean(speed_error_sq)),
                             density_rms_kg_m3=np.sqrt(np.mean(density**2)), near_bed_count=int(near_bed.sum()),
                             near_bed_velocity_vector_rms_m_s=np.sqrt(np.mean(speed_error_sq[near_bed])),
                             near_bed_position_vector_rms_mm=1000*np.sqrt(np.mean((position[near_bed]**2).sum(axis=1))),
                             near_bed_velocity_error_share=speed_error_sq[near_bed].sum()/speed_error_sq.sum()))
    write_csv(root/'matched-fluid-history.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('dual', type=Path)
    args = parser.parse_args()
    check(args.root, args.dual)
