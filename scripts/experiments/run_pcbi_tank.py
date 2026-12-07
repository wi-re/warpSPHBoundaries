"""Run the contact-pressure gradient experiment in an isolated copy of the δ-SPH step."""

import argparse
from importlib.util import find_spec, spec_from_file_location
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--until', required=True, type=float, help='Simulated end time in seconds')
    parser.add_argument('--whole-tank', action='store_true',
                        help='Replace the surface-aware pressure force everywhere, including at the free surface')
    parser.add_argument('--kick-audit', action='store_true', help='Measure both stages of just the first step')
    parser.add_argument('--shifting', action='store_true', help='Enable the registered case particle shifting')
    parser.add_argument('--no-video', action='store_true', help='Run without rendering frames or encoding a video')
    parser.add_argument('--export-interval', type=float,
                        help='Export particle coordinates and fields as a VTK time series at this interval (seconds)')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--precision', choices=('float32', 'float64'), default='float32')
    args = parser.parse_args()

    patches = Path(__file__).resolve().parent
    package = Path(find_spec('warpSPH').origin).parent
    solver_name = 'warpSPH.schemes.weaklyCompressible.deltaSPH'
    with TemporaryDirectory(prefix='pcbi-tank-') as scratch:
        solver = Path(scratch) / 'deltaSPH.py'
        shutil.copyfile(package / 'schemes/weaklyCompressible/deltaSPH.py', solver)
        changes = ['pcbi-tank.patch']
        if not args.whole_tank:
            changes.append('pcbi-tank-floor-only.patch')
        for change in changes:
            subprocess.run(['patch', '--batch', '--fuzz=0', str(solver), str(patches / change)], check=True)

        # An editable package can take precedence over PYTHONPATH. Select only the
        # isolated solver file; all other modules use the installed environment.
        class ExperimentSolver:
            def find_spec(self, fullname, path=None, target=None):
                if fullname == solver_name:
                    return spec_from_file_location(fullname, solver)

        sys.meta_path.insert(0, ExperimentSolver())
        sys.path.insert(0, str(patches.parent))
        from check_periodic_hydrostatic_tank import deltaSPH, run_tank

        if Path(deltaSPH.__file__) != solver:
            raise RuntimeError('The tank did not load the experimental pressure step')
        run_tank(args.output.resolve(), args.until, element_diagnostic=True, local_only=True,
                 kick_audit=args.kick_audit, render=not args.no_video, device=args.device, precision=args.precision,
                 export_interval=args.export_interval, shifting=args.shifting)
        receipt = args.output / 'summary.json'
        report = json.loads(receipt.read_text())
        report.update(pressure_model=('Reconstructed gradient throughout' if args.whole_tank
                                      else 'Reconstructed gradient at floor'), precision=args.precision, device=args.device)
        receipt.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
