"""Compare transverse speeds at equal completed step counts in the channel DDT runs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from compare_dualsphysics_poiseuille import dual_profiles


def frames(path):
    with (path / 'RunPARTs.csv').open() as stream:
        frames = [r for r in csv.DictReader(stream, delimiter=';') if r['Part'].isdigit()]
    step = 0
    for frame, (time, particles) in zip(frames, dual_profiles(path), strict=True):
        step += int(frame['Steps'].replace(',', ''))
        yield step, time, particles


def compare(mode1, mode3, warp, output):
    run = json.loads((warp / 'summary.json').read_text())
    history = {row['step'] + 1: row for row in json.loads((warp / 'trajectory.json').read_text())}
    for path, name in ((mode1, 'Molteni and Colagrossi 2009'), (mode3, 'Fourtakas et al 2019 (full)')):
        log = (path / 'Run.out').read_text().splitlines()
        assert f'DensityDiffusion="{name}"' in log and 'Shifting="None"' in log
    assert run['shifting'] is False and run['contact'] == 'off'
    assert (mode1 / 'data/PartCsv_0000.csv').read_bytes() == (mode3 / 'data/PartCsv_0000.csv').read_bytes()
    rows = []
    for first, third in zip(frames(mode1), frames(mode3), strict=True):
        step, time, a = first
        assert (step, time) == third[:2]
        measured = history[step]
        row = dict(step=step, dual_time_s=time, warp_time_s=measured['t'])
        for name, particles in [('dual1', a), ('dual3', third[2])]:
            assert len(particles) == run['fluid_count']
            height, _, normal_speed = particles.T
            wall = np.minimum(height, run['gap'] - height) <= run['support']
            row[name + '_all_mm_s'] = 1000 * np.sqrt(np.mean(normal_speed**2))
            row[name + '_wall_mm_s'] = 1000 * np.sqrt(np.mean(normal_speed[wall]**2))
        row['warp_all_mm_s'] = 1000 * measured['rms_crossflow']
        row['warp_wall_mm_s'] = 1000 * measured['rms_crossflow_wall_band']
        rows.append(row)
    with output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('mode1', 'mode3', 'warp', 'output'):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    compare(args.mode1, args.mode3, args.warp, args.output)
