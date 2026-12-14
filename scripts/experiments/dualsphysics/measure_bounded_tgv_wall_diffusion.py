"""Measure the base Fourtakas density rate at release in bounded Taylor–Green flow.

Compare the same operator on the same fluid rows, first with fluid neighbours
and then including reconstructed wall densities. The smooth continuation of the
published case's initial pressure is a reference for this release stage only.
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
    if json.loads((args.native / 'spec.json').read_text())['case'] != 'green':
        parser.error('the reference field is for the bounded Taylor–Green case')
    sys.meta_path[:] = [f for f in sys.meta_path if type(f).__module__ != '_warpSPH_editable']
    sys.path.insert(0, str(args.source.resolve()))
    from warpSPHCore import OperationDirection
    from warpSPH.modules.deltaSPH import stages
    from warpSPH.modules.deltaSPH.densityDiffusion import computeScalarFieldDiffusion
    from warpSPH.enumTypes import DensityDiffusionScheme

    actual = stages.computeDensityDiffusion
    values = {}

    def observe(state, config, scheme, adjacency, *pos, **kwargs):
        fluid_rate = actual(state, config, scheme, adjacency, *pos, **kwargs)
        if values:
            return fluid_rate
        mode = scheme.diffusionParams.densityDiffusionTerm
        assert mode == DensityDiffusionScheme.fourtakas2019 and not scheme.gravityConfig.active
        fluid, wall = state.kinds == 0, state.kinds == 1
        scale = scheme.diffusionParams.densityDelta * state.supports / 2 * scheme.fluid.fixedSoundSpeed

        def wall_rate(view):
            raw = computeScalarFieldDiffusion(view, config, adjacency, mode,
                operationMode=OperationDirection.BoundaryToFluid, c0=scheme.fluid.fixedSoundSpeed,
                rho0=scheme.fluid.restDensity)
            return (scale * raw)[fluid]

        # Same analytic pressure and Tait inversion as initialize_taylor_green.cpp.
        rho0, c0, gamma = scheme.fluid.restDensity, scheme.fluid.fixedSoundSpeed, scheme.fluid.polytropicExponent
        pressure = -0.25 * torch.cos(2 * torch.pi * state.positions).sum(dim=1)
        reference_density = rho0 * (1 + gamma * pressure / (rho0 * c0**2)) ** (1 / gamma)
        # The initializer writes FP32 density and the imported CSV rounds it again.
        fluid_input_error = (state.densities[fluid] - reference_density[fluid]).abs().max().item()
        torch.testing.assert_close(state.densities[fluid], reference_density[fluid],
                                   rtol=torch.finfo(torch.float32).eps, atol=0)
        reference = copy(state)
        reference.densities = torch.where(wall, reference_density, state.densities)
        reconstructed, continuation = wall_rate(state), wall_rate(reference)
        def rms(field):
            return field.square().mean().sqrt().item()
        values.update(fluid_input_max_error=fluid_input_error, fluid_rows=int(fluid.sum()), fluid_rate_rms=rms(fluid_rate[fluid]),
                      changed_fluid_rows=int(torch.count_nonzero(reconstructed)),
                      with_reconstructed_walls_rms=rms(fluid_rate[fluid] + reconstructed),
                      reconstructed_wall_rate_rms=rms(reconstructed),
                      omitted_wall_error_rms=rms(continuation),
                      reconstructed_wall_error_rms=rms(reconstructed - continuation))
        return fluid_rate

    command = ['run_warp_matched', str(args.native), str(args.output), 'deltaSPH',
               '--source', str(args.source), '--device', 'cpu', '--until', '0.0004']
    with patch.object(stages, 'computeDensityDiffusion', observe), patch.object(sys, 'argv', command):
        run_warp_matched.main()
    (args.output / 'wall-diffusion.json').write_text(json.dumps(values, indent=2) + '\n')


if __name__ == '__main__':
    main()
