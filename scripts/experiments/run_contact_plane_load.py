"""Run the contact-centred MLS pressure pair with mirrored wall continuity."""
import argparse
from pathlib import Path
import json

from experiment_solver import experiment_solver

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('square','spin','tank','floor','wake'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--duration', type=float, default=.5)
    parser.add_argument('--source', type=Path, help='Directory containing the original case export and checkpoints')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with experiment_solver(changes=('mls-contact-pressure.patch',),
                           extra_modules=('warpSPH.modules.pressure.elementWall',)):
        from check_pressure_plane_load import evolve, finite
        record = evolve(args.case, args.output, 'mls_contact', args.duration, 'cuda:0', args.video, args.source)
        (args.output/'loads.json').write_text(json.dumps(finite(record), indent=2, allow_nan=False))
