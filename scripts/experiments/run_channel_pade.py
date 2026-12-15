"""Run the unshifted channel with a Padé fluid density corrector on every accepted step."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from run_channel_drag import run_channel
from experiment_solver import experiment_solver


def run(output):
    import torch
    from warpSPH.systems.weaklyCompressible import WeaklyCompressibleSystem

    finalize = WeaklyCompressibleSystem.finalize
    checks = dict(steps=0, fluid_updates=0, different_from_dual=0, different_from_midpoint=0,
                  max_dual_difference_ulp=0)

    def correct_density(system, initial, dt, returns, updates, weights, *args, **kwargs):
        assert weights == [0, 1]
        start = initial.state.densities
        mid = returns[-1][1].densities
        rate = updates[-1].drhodt
        fluid = system.state.kinds == 0
        change = dt * rate
        # Start at the rounded explicit midpoint density and evaluate the residual
        # of the Padé equation about it. The small difference dt*rate - advance
        # is a single fused multiply-add, so its product is not rounded first.
        guess = start + change
        advance = guess - start
        residual = torch.addcmul(-advance, dt, rate) + (change / mid) * ((start - mid) + 0.5 * advance)
        corrected = guess + residual / (1 - 0.5 * change / mid)
        system.state.densities = torch.where(fluid, corrected, system.state.densities)
        result = finalize(system, initial, dt, returns, updates, weights, *args, **kwargs)

        # Observe the saved result after the normal boundary and density finalization.
        observed = torch.stack((start, mid, rate, system.state.densities))[:, fluid].detach().cpu().numpy()
        rho_n, rho_m, rate_m, accepted = observed
        eps = -(rate_m.astype('f8') / rho_m) * float(dt)
        reference = (rho_n.astype('f8') * (2 - eps) / (2 + eps)).astype('f4')
        midpoint = rho_n + np.float32(float(dt)) * rate_m
        assert np.all(accepted > 0) and np.all(np.isfinite(accepted))
        ulps = np.abs(accepted.view('i4').astype('i8') - reference.view('i4'))
        checks['steps'] += 1
        checks['fluid_updates'] += len(accepted)
        checks['different_from_dual'] += int(np.count_nonzero(ulps))
        checks['different_from_midpoint'] += int(np.count_nonzero(accepted != midpoint))
        checks['max_dual_difference_ulp'] = max(checks['max_dual_difference_ulp'], int(ulps.max()))
        return result

    with patch.object(WeaklyCompressibleSystem, 'finalize', correct_density):
        run_channel(output, 'sampled', 50, 10.001, 7906, False, poiseuille=True, shifting=False,
                    contact='off', work_steps=(0, 7906), pressure_trace=True)
    assert checks['steps'] == 7906 and checks['fluid_updates'] == 7906 * 1250
    (output / 'density-check.json').write_text(json.dumps(checks, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with experiment_solver(changes=[]):
        run(args.output.resolve())
