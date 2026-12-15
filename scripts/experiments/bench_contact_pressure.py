"""Time the contact MLS, analytic pair force and reaction reduction on the channel scaling sweep."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from experiment_solver import experiment_solver


def benchmark(geometry, levels, repeats):
    import warp as wp
    from warpSPH.modules.pressure import elementWall
    from warpSPHCore import KernelFunctions, SupportScheme
    from warpSPHCore.radiusSearch import buildCompactHashMap
    from bench_continuity_wall import measure

    wp.init()
    pressure = elementWall.pressureWallAcceleration
    records = []
    for level in levels:
        grid = None
        fit_status = None

        def measured(boundary, state, config, scheme, *args):
            nonlocal grid, fit_status
            if grid is None:
                grid = buildCompactHashMap(state.positions, state.positions, state.supports, state.supports,
                                           config.domain.periodic, config.domain, SupportScheme.Scatter)
            acceleration = pressure(boundary, state, config, scheme, *args, fluidGrid=grid)
            fit_status = acceleration.fit_status
            return acceleration

        with patch.object(elementWall, 'pressureWallAcceleration', measured):
            record = measure(1 / level, 'cuda:0', repeats, KernelFunctions.Wendland4, geometry, term='pressure')
        record['rejected_contacts'] = int(fit_status[0])
        records.append(record)
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--levels', nargs='+', type=int, default=[32, 64, 128, 256])
    parser.add_argument('--repeats', type=int, default=20)
    args = parser.parse_args()
    with experiment_solver(changes=('mls-contact-pressure.patch',),
                           extra_modules=('warpSPH.modules.pressure.elementWall',)):
        results = {kind: benchmark(kind, args.levels, args.repeats) for kind in ('triangles', 'discs')}
    args.output.write_text(json.dumps(results, indent=2))
