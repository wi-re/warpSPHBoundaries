"""Freeze an independent cylinder volume-shell reference for fluid baselines."""
import argparse
import json
from pathlib import Path

from warpSPHBoundaries.fluxbridge.contract import KERNELS
from warpSPHBoundaries.fluxbridge.cylinder_reference import invariants


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/
                        'tests/fixtures/fluxbridge-cylinder-v1.json')
    args = parser.parse_args()
    geometry = [(-.02, .02), (0., .02), (.1, .02), (.999999, .02), (1., .02),
                (-.5, .5), (-.5+1e-9, .5), (-.2, .5), (-1e-8, .5), (0., .5),
                (1e-8, .5), (.2, .5), (.4999, .5),
                (-1., 1.), (-.999999, 1.), (0., 1.), (.999999, 1.),
                (-1.01, 2.), (-1., 2.), (-.999999, 2.), (-.2, 2.), (0., 2.), (.2, 2.),
                (-.2, 100.), (0., 100.), (.2, 100.), (0., 1e4)]
    cases = []
    for kernel in KERNELS:
        for d, r in geometry:
            values, estimate = invariants(d, r, kernel)
            cases.append(dict(kernel=kernel, distance=d, radius=r,
                              invariants=values.tolist(), reference_error_estimate=estimate))
        print(kernel, 'complete', flush=True)
    report = dict(schema=1, reference='independent volume shells; 50-digit axial '
                  'monomial primitives and adaptive fp64 vector radial quadrature',
                  outer_tolerance=2e-12, cases=cases)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(args.output)


if __name__ == '__main__':
    main()
