"""Compare bounded Taylor–Green native wall pairs with warpSPH force inputs.

Patch the CPU source with observe_mdbc2_free_slip.patch and run one step.
The native labels 2 and 3 identify symplectic predictor and corrector.
The --prepare mode exports the exact native fluid state for a common-state
warp replay using observe_warp_mdbc2_velocities.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def read_rows(log, label, stage):
    prefix = f'{label},{stage},'
    with log.open() as stream:
        return np.loadtxt((line[len(prefix):] for line in stream if line.startswith(prefix)), delimiter=',')


def prepare(native, log, output, stage):
    rows = read_rows(log, 'FLUID', stage)
    rows = rows[np.argsort(rows[:, 0])]
    initial = native / 'run/data/PartCsv_0000.csv'
    data = np.loadtxt(initial, delimiter=';', skiprows=1, usecols=range(9))
    fluid = np.flatnonzero(data[:, 8] == 3)
    indices = fluid[np.argsort(data[fluid, 3])]
    np.testing.assert_array_equal(data[indices, 3], rows[:, 0])
    data[indices[:, None], [0, 2, 4, 6, 7]] = rows[:, 1:]
    (output/'run/data').mkdir(parents=True)
    for rel in ('spec.json', 'CaseRotating.xml', 'run/Run.out', 'run/RunPARTs.csv', 'run/CfgInit_NormalsGhost.vtk'):
        (output / rel).symlink_to((native / rel).resolve())
    with initial.open() as stream:
        header = stream.readline().strip()
    np.savetxt(output/'run/data/PartCsv_0000.csv', data, delimiter=';', fmt='%.17g',
               header=header, comments='')


def rms(values):
    return float(np.sqrt(np.mean(np.sum(values**2, axis=-1))))


def compare(log, samples, stage, frozen):
    walls = read_rows(log, 'WALL', stage)
    pairs = read_rows(log, 'PAIR', stage)
    fluid = read_rows(log, 'FLUID', stage)
    fluid = fluid[np.argsort(fluid[:, 0])]
    by_wall = {int(row[0]): row for row in walls}
    warp = np.load(samples / f'force-inputs-{0 if frozen else stage-2}.npz')
    by_position = {tuple(x): i for i, x in enumerate(warp['wall'])}
    np.testing.assert_equal(len(by_position), len(walls))
    forces = np.array([by_wall[i] for i in pairs[:, 1].astype(int)])
    # Native arithmetic is FP32: infer the actual pair reference by subtracting
    # the recorded relative velocity from the recorded query fluid velocity.
    vel = pairs[:, 2:4]
    native_checks = {}
    for name, cols, offset in [('continuity', (4,6), 9), ('viscosity', (6,8), 11)]:
        implied = vel - pairs[:, cols[0]:cols[1]]
        native_checks[name + '_pair_minus_buffer_max_m_s'] = float(
            np.linalg.norm(implied - forces[:, offset:offset+2], axis=1).max())
    result = {'native_force_pairs': len(pairs), 'native_fluid_particles':len(fluid),
              'native_pair_check': native_checks}
    ids = np.argsort(warp['uid'])
    result['fluid_input'] = {
        'position_max_m': float(np.linalg.norm(warp['fluid_position'][ids] - fluid[:, 1:3], axis=1).max()),
        'velocity_max_m_s': float(np.linalg.norm(warp['fluid_velocity'][ids] - fluid[:, 3:5], axis=1).max()),
        'density_max_kg_m3': float(np.abs(warp['fluid_density'][ids] - fluid[:, 5]).max())}
    rates = read_rows(log, 'WALL_RATE', stage)
    rates = rates[np.argsort(rates[:, 0])]
    np.testing.assert_array_equal(rates[:, 0], fluid[:, 0])
    touched = np.isin(fluid[:, 0], pairs[:, 0])
    native_rate = rates[touched, 1]
    delta = warp['wall_continuity_rate'][ids][touched] - native_rate
    result['fluid_receiving_wall_pairs'] = {
        'count': int(touched.sum()),
        'native_wall_continuity_rms_kg_m3_s': float(np.sqrt(np.mean(native_rate**2))),
        'wall_continuity_difference_rms_kg_m3_s': float(np.sqrt(np.mean(delta**2))),
        'wall_continuity_difference_max_kg_m3_s': float(np.abs(delta).max())}
    for population, source in [('reconstructed_walls', walls), ('force_input_walls', np.unique(forces, axis=0))]:
        indices = [by_position[tuple(x)] for x in source[:, 1:3]]
        offset = source[:, 13:15]
        normal = offset / np.linalg.norm(offset, axis=1)[:, None]
        warp_offset = warp['ghost'][indices] - warp['wall'][indices]
        n_warp = warp_offset / np.linalg.norm(warp_offset, axis=1)[:, None]
        stats = {
            'wall_count':len(indices),
            'wall_position_max_m':float(np.abs(warp['wall'][indices]-source[:,1:3]).max()),
            'ghost_position_max_m':float(np.abs(warp['ghost'][indices]-source[:,3:5]).max()),
            'unit_normal_max':float(np.abs(n_warp - normal).max()),
            'native_material_wall_speed_max_m_s':float(np.linalg.norm(source[:,7:9],axis=1).max())}
        for key, start in [('ghost_mean',5), ('continuity',9), ('viscosity',11)]:
            delta = warp[key][indices] - source[:,start:start+2]
            norm = (delta*normal).sum(1)
            tang = delta[:,0]*normal[:,1]-delta[:,1]*normal[:,0]
            stats[key] = {'vector_rms_m_s':rms(delta), 'normal_rms_m_s':float(np.sqrt(np.mean(norm**2))),
                          'tangent_rms_m_s':float(np.sqrt(np.mean(tang**2))),
                          'vector_max_m_s':float(np.linalg.norm(delta,axis=1).max())}
        result[population] = stats
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('input', type=Path, help='Native case for preparation, warp observer output for scoring')
    parser.add_argument('output', type=Path)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--stage', choices=(2,3), type=int, required=True)
    parser.add_argument('--frozen', action='store_true', help='Read release snapshot from an exact-state replay')
    args = parser.parse_args()
    if args.prepare:
        prepare(args.input, args.log, args.output, args.stage)
    else:
        result = compare(args.log, args.input, args.stage, args.frozen)
        args.output.write_text(json.dumps(result,indent=2)+'\n')
