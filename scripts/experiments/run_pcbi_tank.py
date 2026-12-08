"""Run the contact-pressure gradient experiment in an isolated copy of the δ-SPH step."""

import argparse
from contextlib import ExitStack, contextmanager
from importlib.util import find_spec, spec_from_file_location
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


@contextmanager
def experiment_solver(*, whole_tank=False, changes=None, extra_modules=()):
    patches = Path(__file__).resolve().parent
    package = Path(find_spec('warpSPH').origin).parent
    solver_name = 'warpSPH.schemes.weaklyCompressible.deltaSPH'
    with TemporaryDirectory(prefix='pcbi-solver-') as scratch:
        files = {}
        for name in (solver_name, *extra_modules):
            relative = Path(*name.split('.')[1:]).with_suffix('.py')
            target = Path(scratch) / 'src/warpSPH' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(package / relative, target)
            files[name] = target
        if changes is None:
            changes = ['pcbi-tank.patch']
            if not whole_tank:
                changes.append('pcbi-tank-floor-only.patch')
        for change in changes:
            subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-i', str(patches / change)],
                           cwd=scratch, check=True)

        # An editable package can take precedence over PYTHONPATH. Select only the
        # isolated experiment files; all other modules use the installed environment.
        class ExperimentSolver:
            def find_spec(self, fullname, path=None, target=None):
                if fullname in files:
                    return spec_from_file_location(fullname, files[fullname])

        finder = ExperimentSolver()
        sys.meta_path.insert(0, finder)
        sys.path.insert(0, str(patches.parent))
        try:
            from warpSPH.schemes.weaklyCompressible import deltaSPH
            for name, file in files.items():
                if name not in sys.modules or Path(sys.modules[name].__file__) != file:
                    raise RuntimeError(f'The experiment did not load the patched {name}')
            yield deltaSPH
        finally:
            sys.meta_path.remove(finder)
            sys.path.remove(str(patches.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--until', required=True, type=float, help='Simulated end time in seconds')
    parser.add_argument('--whole-tank', action='store_true',
                        help='Replace the surface-aware pressure force everywhere, including at the free surface')
    parser.add_argument('--kick-audit', action='store_true', help='Measure both stages of just the first step')
    parser.add_argument('--shifting', action='store_true', help='Enable the registered case particle shifting')
    parser.add_argument('--position-jitter', type=float, default=0.,
                        help='Initial Gaussian position noise, per-coordinate standard deviation in support radii')
    parser.add_argument('--jitter-seed', type=int, default=42)
    parser.add_argument('--floor-square-side', type=float, default=0.,
                        help='Side length in metres of a centred, floor-attached square')
    parser.add_argument('--integrated-shift', action='store_true',
                        help='Complete the particle shift over the floor and bypass geometric wall projection.')
    parser.add_argument('--no-video', action='store_true', help='Run without rendering frames or encoding a video')
    parser.add_argument('--export-interval', type=float,
                        help='Export particle coordinates and fields as a VTK time series at this interval (seconds)')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--kernel', choices=('Wendland2', 'Wendland4'), help='Override the registered case kernel')
    parser.add_argument('--precision', choices=('float32', 'float64'), default='float32')
    args = parser.parse_args()
    if args.position_jitter < 0:
        parser.error('--position-jitter must be nonnegative')
    if not 0. <= args.floor_square_side < 1.:
        parser.error('--floor-square-side must be nonnegative and below the water depth (1 m)')

    with experiment_solver(whole_tank=args.whole_tank), ExitStack() as hooks:
        from check_periodic_hydrostatic_tank import run_tank
        terms = ()
        if args.integrated_shift:
            from warpSPH.systems import weaklyCompressible
            from warpSPHBoundaries.fluxbridge import Term
            from integrated_shift import complete_particle_shift
            hooks.enter_context(complete_particle_shift(weaklyCompressible))
            hooks.enter_context(patch('warpSPH.modules.shifting.elementWall.elementWallShift',
                                      lambda boundary, state, domain, shift: shift))
            terms = (Term.kernel_gradient, Term.kernel_tensile_gradient)
        run_tank(args.output.resolve(), args.until, element_diagnostic=True, local_only=True,
                 kick_audit=args.kick_audit, render=not args.no_video, device=args.device, precision=args.precision,
                 export_interval=args.export_interval, shifting=args.shifting or args.integrated_shift,
                 additional_wall_terms=terms, position_jitter=args.position_jitter, jitter_seed=args.jitter_seed,
                 floor_square_side=args.floor_square_side, kernel=args.kernel)
        receipt = args.output / 'summary.json'
        report = json.loads(receipt.read_text())
        report.update(pressure_model=('Reconstructed gradient throughout' if args.whole_tank
                                      else 'Reconstructed gradient at floor'), precision=args.precision, device=args.device,
                      integrated_shift=args.integrated_shift)
        receipt.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
