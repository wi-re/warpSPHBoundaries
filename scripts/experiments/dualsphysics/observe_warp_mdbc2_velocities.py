"""Read force input arrays at the first two bounded Taylor–Green RHS evaluations."""
import argparse
from pathlib import Path
import runpy
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    sys.meta_path[:] = [f for f in sys.meta_path if type(f).__module__ != '_warpSPH_editable']
    sys.path.insert(0, str(args.source.resolve()))
    from warpSPH.modules.momentum import inconsistent
    from warpSPH.modules.deltaSPH import velocityDissipation
    from warpSPH.modules.mdbc.velocity import _shepardFluidVelocity
    import torch

    fields = {}
    stage = -1
    original_continuity = inconsistent.warpOperation
    original_viscosity = velocityDissipation.computeVelocityDiffusionDeltaSPH

    def numpy(tensor):
        return tensor.detach().cpu().numpy().copy()

    def continuity(state, props, **kwargs):
        nonlocal stage
        value = original_continuity(state, props, **kwargs)
        if props.operationMode.name == 'BoundaryToFluid' and stage < 1:
            stage += 1
            fields.clear()
            wall = torch.where(state.kinds == 1)[0]
            fluid = torch.where(state.kinds == 0)[0]
            ghost = state.ghostIndices[wall]
            # Sample the identical state using the solver's fluid-to-ghost interpolation.
            # This is diagnostic and does not feed the solver.
            from types import SimpleNamespace
            config = SimpleNamespace(kernel=props.kernel, domain=kwargs['domain'])
            weighted, weight = _shepardFluidVelocity(state, config, kwargs['adjacency'])
            ghost_mean = weighted[ghost] / torch.where(weight[ghost] != 0, weight[ghost], 1)[:, None]
            velocity = kwargs.get('referenceValues')
            if velocity is None:
                velocity = kwargs['queryValues']
            fields.update(wall=numpy(state.positions[wall]), ghost=numpy(state.positions[ghost]),
                          ghost_mean=numpy(ghost_mean), weight=numpy(weight[ghost]),
                          continuity=numpy(velocity[wall]), fluid_position=numpy(state.positions[fluid]),
                          fluid_velocity=numpy(state.velocities[fluid]), fluid_density=numpy(state.densities[fluid]),
                          uid=numpy(state.UIDs[fluid]), wall_continuity_rate=numpy(-state.densities[fluid] * value[fluid]))
        return value

    def viscosity(state, **kwargs):
        value = original_viscosity(state, **kwargs)
        if kwargs['operationProperties'].operationMode.name == 'BoundaryToFluid' and fields:
            wall = torch.where(state.kinds == 1)[0]
            fields['viscosity'] = numpy(kwargs['referenceVelocities'][wall])
            np.savez(args.output / f'force-inputs-{stage}.npz', **fields)
        return value

    inconsistent.warpOperation = continuity
    velocityDissipation.computeVelocityDiffusionDeltaSPH = viscosity
    driver = Path(__file__).with_name('run_warp_matched.py')
    sys.argv = [str(driver), str(args.native), str(args.output), 'DualSPHysics', '--source', str(args.source),
                '--until', '0.0004', '--device', args.device]
    runpy.run_path(str(driver), run_name='__main__')


if __name__ == '__main__':
    main()
