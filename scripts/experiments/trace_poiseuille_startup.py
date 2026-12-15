"""Record each sampled-wall RHS evaluation through the onset of channel crossflow."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys

from run_channel_drag import run_channel
from experiment_solver import experiment_solver


def trace_startup(output, steps):
    import torch
    from warpSPH.modules.momentum import computeMomentum
    from warpSPH.configurations.compute import neighborSearchOptions
    from warpSPHCore import SupportScheme, buildVerletList

    output.mkdir(parents=True, exist_ok=True)
    with experiment_solver(changes=[]) as solver, (output / 'startup-stages.csv').open('w') as stream:
        writer = None
        initial_x = initial_ids = None

        def observe(frame, event, result):
            nonlocal writer, initial_x, initial_ids
            if event != 'return' or frame.f_code is not solver._deltaSPH_rhs.__code__ or result is None:
                return
            stage = frame.f_locals
            state = stage['currentState']
            fluid = state.kinds == 0
            wall = state.kinds == 1
            distance = 0.5 - state.positions[fluid, 1].abs()
            # Remove the transverse velocity in a disposable replay of continuity.
            # This retains all actual particle locations, weights, and wall rows.
            velocity = state.velocities.clone()
            velocity[:, 1] = 0
            shear_rate = computeMomentum(replace(state, velocities=velocity), stage['config'],
                                         stage['schemeConfig'], stage['adjacency'])[fluid]
            # Put the rows back at their original streamwise phase, retaining
            # their stage velocities, densities and transverse coordinates.
            if initial_x is None:
                initial_x = state.positions[:, 0].clone()
                initial_ids = state.UIDs.clone()
            if not torch.equal(initial_ids, state.UIDs):
                raise ValueError('The startup replay needs the original row identity.')
            positions = state.positions.clone()
            positions[:, 0] = initial_x
            aligned = replace(state, velocities=velocity, positions=positions)
            config = stage['config']
            pairs = buildVerletList(aligned, config.domain, verletScale=config.verletScale,
                                    supportMode=SupportScheme.SuperSymmetric,
                                    **neighborSearchOptions(config))
            aligned_rate = computeMomentum(aligned, config, stage['schemeConfig'], pairs)[fluid]
            pressure_y = stage['dvdt_pressure'][fluid, 1]
            accel_row = pressure_y.abs().argmax()
            values = dict(time_s=stage['currentSystem'].t,
                          max_abs_vy=state.velocities[fluid, 1].abs().max(),
                          max_abs_density_delta=(state.densities[fluid] - 1).abs().max(),
                          max_abs_fluid_pressure=state.pressures[fluid].abs().max(),
                          max_abs_wall_pressure=state.pressures[wall].abs().max(),
                          max_abs_continuity=stage['drhodt'][fluid].abs().max(),
                          max_abs_streamwise_continuity=shear_rate.abs().max(),
                          max_abs_realigned_streamwise_continuity=aligned_rate.abs().max(),
                          max_abs_transverse_continuity=(stage['drhodt'][fluid] - shear_rate).abs().max(),
                          max_abs_density_diffusion=stage['drhodt_diss'][fluid].abs().max(),
                          max_abs_pressure_ay=pressure_y[accel_row].abs(),
                          distance_at_max_pressure_ay=distance[accel_row],
                          max_abs_viscous_ay=stage['dvdt_diss'][fluid, 1].abs().max())
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=values)
                writer.writeheader()
            writer.writerow(dict(zip(values, torch.stack(list(values.values())).tolist(), strict=True)))

        previous = sys.getprofile()
        sys.setprofile(observe)
        try:
            diverged = run_channel(output, 'sampled', 50, 20., steps, False, shifting=False, poiseuille=True)
            if writer is None:
                raise RuntimeError('The sampled-wall run returned no RHS measurements.')
            return diverged
        finally:
            sys.setprofile(previous)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=64)
    args = parser.parse_args()
    sys.exit(trace_startup(args.output.resolve(), args.steps))
