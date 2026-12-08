"""Compare tank pressure reconstructions on the registered periodic disc wake."""

import argparse
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import sys
from unittest.mock import patch

from run_pcbi_tank import experiment_solver

BASE = ('pcbi-tank.patch',)
LOCAL = BASE + ('pcbi-tank-floor-only.patch',)
CONTACT = LOCAL + ('wake-contact.patch',)
VOLUME = ('wake-volume-pressure.patch',)
MODELS = {
    'wall': LOCAL,
    'mirror': ('wake-mirror.patch',),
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
    parser.add_argument('--box-diameters', type=int, nargs=2, metavar=('L', 'H'),
                        help='Domain dimensions in diameters, retaining the registered dx and inlet distance.')
    parser.add_argument('--wall-loads', action='store_true', help='Measure the mirrored cylinder reaction.')
    parser.add_argument('--morris-nu', type=float, help='Use physical Morris viscosity (kinematic viscosity in m²/s).')
    parser.add_argument('--plot-interval', type=int, default=40)
    shift = parser.add_mutually_exclusive_group()
    shift.add_argument('--integrated-shift', action='store_true',
                       help='Complete the raw particle shift over the disc and bypass the wall projection.')
    shift.add_argument('--gradient-shift', action='store_true',
                       help='Ablate the wall tensile term only. The fluid shift retains its tensile term.')
    args = parser.parse_args()
    if args.wall_loads and args.model != 'mirror':
        parser.error('--wall-loads requires --model mirror')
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
            pairing = paired_operators(solver, 'mirror', output, measure_loads=args.wall_loads)
        with pairing as stages, ExitStack() as hooks:
            terms = ()
            if args.integrated_shift or args.gradient_shift:
                from warpSPH.systems import weaklyCompressible
                from warpSPHBoundaries.fluxbridge import Term
                from integrated_shift import complete_particle_shift
                terms = (Term.kernel_gradient,)
                if args.integrated_shift:
                    terms += (Term.kernel_tensile_gradient,)
                hooks.enter_context(complete_particle_shift(weaklyCompressible,
                                                          include_tensile_wall=args.integrated_shift))
                hooks.enter_context(patch('warpSPH.modules.shifting.elementWall.elementWallShift',
                                          lambda boundary, state, domain, shift: shift))
            measure('elementDisc', output, args.until, local_only=True, kernel=args.kernel,
                    pressure_model=args.model, additional_wall_terms=terms, box_diameters=args.box_diameters,
                    measure_loads=args.wall_loads, plot_interval=args.plot_interval, morris_nu=args.morris_nu)
    path = output / 'summary.json'
    receipt = json.loads(path.read_text())
    receipt.update(pressure_model=args.model, kernel=args.kernel, integrated_shift=args.integrated_shift,
                   gradient_only_wall_shift=args.gradient_shift, wall_loads=args.wall_loads, **stages)
    path.write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
