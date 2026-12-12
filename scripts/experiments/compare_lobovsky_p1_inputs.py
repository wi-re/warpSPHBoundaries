"""Evaluate P1 after swapping matched particles' positions or densities between saved states."""
import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

from check_lobovsky_matched_steps import match_release_sites, read_particles
from compare_channel_work import load_json, write_csv
from compare_lobovsky_reference import wall_probe


def compare(warp, dual, snapshots, out):
    setup = load_json(warp / 'setup.json')
    release = read_particles(dual / 'snapshots/fluid_0000.csv')
    with (dual / 'run/RunPARTs.csv').open() as f:
        records = [r for r in csv.DictReader(f, delimiter=';') if r['Part'].isdigit()]
    for part, record in enumerate(records):
        assert int(record['Part']) == part
    steps = np.cumsum([int(r['Steps']) for r in records])
    gauge = np.loadtxt(dual / 'pressure-wall_Press.csv', skiprows=4, delimiter=';')
    coverage = np.loadtxt(dual / 'pressure-wall_Kcorr.csv', skiprows=4, delimiter=';')
    rows = []
    with h5py.File(next(warp.glob('*/trajectory.h5'))) as f:
        order = match_release_sites(f, setup, release)
        masses, radii = (f[key][:][order] for key in ('combinedMasses', 'combinedSupports'))
        assert np.all(masses == masses[0]) and np.all(radii == radii[0])
        for path in sorted(snapshots.glob('fluid_[0-9]*.csv')):
            part = int(path.stem.split('_')[-1])
            particles = read_particles(path)
            np.testing.assert_array_equal(particles[:, 2], release[:, 2])
            key = f'frame_{steps[part]-1:05d}'
            time = float(f['times'][key][0])
            assert abs(time - float(records[part]['TimeStep [s]'])) < 1e-12
            positions = {'DualSPHysics': particles[:, :2],
                         'warpSPH': f['positions'][key][:][order] - setup['tank_min_m']}
            densities = {'DualSPHysics': particles[:, 5], 'warpSPH': f['densities'][key][:][order]}
            for x_name, x in positions.items():
                count = np.count_nonzero(np.linalg.norm(x - [1.61, .003], axis=1) < radii[0])
                for rho_name, rho in densities.items():
                    p, k = wall_probe(x, rho, masses[0], radii[0], setup['sound_speed_m_s'])
                    if x_name == rho_name == 'DualSPHysics':
                        assert abs(p - gauge[part, 2]) < 1. and abs(k - coverage[part, 2]) < .0001
                    rows.append(dict(part=part, time_s=time, positions=x_name, densities=rho_name,
                                     fluid_in_support=count, kernel_sum=k, underlying_kPa=p/1000,
                                     reported_kPa=p/1000 if k >= .10 else 0.))
    assert rows
    write_csv(out, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('warp', 'dual', 'snapshots', 'out'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    compare(args.warp, args.dual, args.snapshots, args.out)
