"""Measure the first wall contribution to continuity in bounded Taylor–Green flow.

Use the native bounded Taylor–Green initial particles and a warpSPH src directory.
The tank walls are stationary. The reference uses that material velocity on the
same fluid state and neighbours as the observed base delta-SPH force evaluation.
"""
import argparse
from copy import copy
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

import run_warp_matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args()
    sys.meta_path[:] = [f for f in sys.meta_path if type(f).__module__ != '_warpSPH_editable']
    sys.path.insert(0, str(args.source.resolve()))
    from warpSPHCore import OperationDirection
    import warpSPH.schemes.weaklyCompressible.deltaSPH as rhs
    from warpSPH.modules.deltaSPH import velocityDissipation

    values = {}
    momentum = rhs.computeMomentum
    viscosity = velocityDissipation.computeVelocityDiffusionDeltaSPH

    def rms(field):
        return field.square().mean().sqrt().item()

    def observe_momentum(state, config, scheme, adjacency, **kwargs):
        if 'fluid_rows' not in values:
            wall, fluid = state.kinds == 1, state.kinds == 0
            stationary = copy(state)
            stationary.velocities = state.velocities.clone()
            stationary.velocities[wall] = 0
            direction = OperationDirection.BoundaryToFluid
            actual, reference = [momentum(s, config, scheme, adjacency, operationMode=direction)[fluid]
                                 for s in (state, stationary)]
            values.update(wall_rows=int(wall.sum()), fluid_rows=int(fluid.sum()),
                          continuity_wall_rms_ms=rms(state.velocities[wall].norm(dim=1)),
                          wall_density_rate_difference_rms=rms(actual - reference),
                          reference_wall_density_rate_rms=rms(reference))
        return momentum(state, config, scheme, adjacency, **kwargs)

    def observe_viscosity(state, *pos, **kwargs):
        if 'viscous_wall_rms_ms' not in values:
            field = kwargs['referenceVelocities'][state.kinds == 1].detach().cpu()
            torch.save(field, args.output / 'viscous-wall.pt')
            values['viscous_wall_rms_ms'] = rms(field.norm(dim=1))
        return viscosity(state, *pos, **kwargs)

    command = ['run_warp_matched', str(args.native), str(args.output), 'deltaSPH',
               '--source', str(args.source), '--device', 'cpu', '--until', '0.0004']
    with (patch.object(rhs, 'computeMomentum', observe_momentum),
          patch.object(velocityDissipation, 'computeVelocityDiffusionDeltaSPH', observe_viscosity),
          patch.object(sys, 'argv', command)):
        run_warp_matched.main()
    (args.output / 'terms.json').write_text(json.dumps(values, indent=2) + '\n')


if __name__ == '__main__':
    main()
