"""Compare tank pressure reconstructions on the registered periodic disc wake."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

from run_pcbi_tank import experiment_solver

BASE = ('pcbi-tank.patch',)
LOCAL = BASE + ('pcbi-tank-floor-only.patch',)
CONTACT = LOCAL + ('wake-contact.patch',)
VOLUME = ('wake-volume-pressure.patch',)
MODELS = {
    'wall': LOCAL,
    'mirror': LOCAL,
    'whole': BASE + ('wake-whole.patch',),
    'contact': CONTACT,
    'contact-sum': CONTACT + ('wake-contact-sum.patch',),
    'contact-difference': CONTACT + ('wake-contact-difference.patch',),
    'control': (),
    'scale': VOLUME,
    'product': VOLUME,
    'affine-volume': VOLUME,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        'wall and whole use the affine arc trace near the wall or throughout the fluid. '
        'contact and contact-difference use the closest-point increment with and without '
        'the moment inverse. contact-sum uses that fit in the ordinary wall pressure sum. '
        'mirror evolves the matched reflected pressure and density operators. '
        'scale and product normalize the fluid weight, the latter with its product rule. '
        'affine-volume integrates the pressure increment across the occupied support.'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--until', type=float, default=0.6)
    parser.add_argument('--model', choices=MODELS, default='wall')
    parser.add_argument('--kernel', choices=('Wendland4', 'Wendland2'), default='Wendland4')
    args = parser.parse_args()
    changes = MODELS[args.model]
    if changes == VOLUME and args.kernel != 'Wendland2':
        parser.error('The registered analytic disc occupancy is available only for Wendland2')
    if not changes:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    output = args.output.resolve()
    with experiment_solver(changes=changes) if changes else nullcontext() as solver:
        from check_cylinder_element_wake import measure
        if changes == VOLUME:
            from wake_volume_pressure import VOLUME_MODELS
            solver.volume_pressure = VOLUME_MODELS[args.model]
        pairing = nullcontext({})
        if args.model == 'mirror':
            from run_paired_tank import paired_operators
            pairing = paired_operators(solver, 'mirror', output)
        with pairing as stages:
            measure('elementDisc', output, args.until, local_only=True, kernel=args.kernel, pressure_model=args.model)
    path = output / 'summary.json'
    receipt = json.loads(path.read_text())
    receipt.update(pressure_model=args.model, kernel=args.kernel, **stages)
    path.write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
