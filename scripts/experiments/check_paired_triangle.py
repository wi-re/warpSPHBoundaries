"""Transfer the tank's reconstructed pressure and its continuity pairing to periodic triangle flow."""
import argparse
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

from run_paired_tank import paired_operators
from run_pcbi_tank import experiment_solver


def run(output, paired, until, polygonal, sampled):
    # The sampled control uses warpSPH's particle solver without the analytic-wall experiment.
    with experiment_solver(changes=[] if sampled else None) as solver:
        import run_triangle_decay as triangle
        options = partial(triangle.run, velocityScale=26., velocityAlarmFactor=.99, velocityAlarmStopRatio=1.)
        with patch.object(triangle, 'run', options), (
            paired_operators(solver, paired, output) if paired else nullcontext()
        ):
            triangle.simulate(output, 'sampled' if sampled else 'analytic', until, disable_shifting=True, frame_stride=40,
                              pressure_force_term='Antuono', polygonal=polygonal)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--paired', choices=['transpose', 'acoustic', 'all-fit', 'interior-fit', 'transpose-sum', 'mirror', 'mirror-acoustic', 'incoming-mirror'])
    p.add_argument('--polygonal', action='store_true')
    p.add_argument('--until', type=float, default=1.)
    p.add_argument('--sampled', action='store_true')
    args = p.parse_args()
    if args.sampled and (args.paired or args.polygonal):
        p.error('The sampled control uses particle walls.')
    if args.paired in ('acoustic', 'mirror-acoustic', 'incoming-mirror') and not args.polygonal:
        p.error('The acoustic pressure increment is implemented for individual polygon edges.')
    run(args.output.resolve(), args.paired, args.until, args.polygonal, args.sampled)
