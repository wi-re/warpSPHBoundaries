"""Compare the three DDT1 channel runs on identical particles, forces and timestep."""
import argparse
import csv
from pathlib import Path

from compare_channel_ddt1 import trajectory_metrics
from compare_channel_work import load_json, write_csv


def compare(root, baseline, dual):
    rows = []
    controls = []
    for label, directory in [('drift continuity', baseline), ('explicit midpoint', root/'midpoint'),
                             ('symplectic', root/'symplectic')]:
        report = load_json(directory/'summary.json')
        assert report['steps'] == 7906 and not report['diverged'] and report['stop_reason'] is None
        doc = load_json(next(directory.rglob('resolvedConfiguration.json')))
        solver = doc['solverConfig']
        assert solver.pop('timeCentredContinuity') == (label == 'drift continuity')
        assert solver['diffusionParams']['densityDiffusionTerm'] == 'dualsphysicsDDT1'
        for region in solver['regions']:
            region.pop('sdf', None)
        controls.append((solver, report['fluid_initial_sha256'], report['initial_dt'], report['shifting'],
                         report['contact'], report['drive'], report['eos'], report['viscosity_term']))
        rows.append(dict(solver=label, **trajectory_metrics(directory)))
    assert controls[0] == controls[1] == controls[2]
    with dual.open() as stream:
        reference, = (r for r in csv.DictReader(stream) if r['solver'] == 'DualSPHysics')
    rows.append({key: reference.get(key, '') for key in rows[0]})
    write_csv(root/'comparison.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'baseline', 'dual'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    compare(args.root, args.baseline, args.dual)
