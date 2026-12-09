"""Advance the existing constant- and affine-reconstruction diagnostics with their paired density drift."""
import argparse
from contextlib import contextmanager, ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from warpSPH.modules.momentum import inconsistent
from warpSPH.schemes.weaklyCompressible import deltaSPH
from warpSPHCore import GradientScheme, WarpOperation
from warpSPHCore.linalg.pinv import applyPinv

from audit_square_pressure_pair import fit_rate, operations, product_force, product_rate, product_weights
from check_square_box_pressure import experiment


@contextmanager
def pressure_pair(mode, matched=True):
    # Observe the existing RHS and density-drift entry points, as in run_paired_tank.
    assemble = deltaSPH.assembleUpdate
    midpoint = None
    paired_rate = None
    drift_calls = 0

    def assembled(state, pressure, forcing, gravity, dissipation, contact, continuity, diffusion):
        nonlocal midpoint, paired_rate
        stage = sys._getframe(1).f_locals
        cfg, scheme, adj, wall = (stage[k] for k in ('config', 'schemeConfig', 'adjacency', 'boundary'))
        op, _, fluid_rate, mirror_rate = operations(state, cfg, scheme, adj, wall)
        rho, p = state.densities, state.pressures
        if mode == 'product':
            beta, gb, S, _, _ = product_weights(state, cfg, op, scheme, wall)
            aw = stage['wallPressure']
            pressure = product_force(rho, p, pressure-aw, aw, beta, gb, S, op)
            def rate(v):
                return product_rate(v, rho, beta, gb, S, op, fluid_rate, mirror_rate)
        else:
            # With contact pressure continued by the fitted slope, its affine trace
            # cancels algebraically on a full-rank stencil (checked in the frozen audit).
            moment = op(WarpOperation.Covariance)
            rhs = op(WarpOperation.Gradient, p, GradientScheme.Difference)
            pressure = -applyPinv(rhs.unsqueeze(1), moment).squeeze(1) / rho[:, None]
            gs = op(WarpOperation.Gradient, torch.ones_like(p))
            def rate(v):
                return fit_rate(v, rho, moment, gs, fluid_rate)
        midpoint, paired_rate = state.positions, rate
        if matched:
            continuity = rate(state.velocities)
        return assemble(state, pressure, forcing, gravity, dissipation, contact, continuity, diffusion)

    def drift(state, config, schemeConfig, adjacency, boundaryAdjacency=None):
        nonlocal drift_calls
        if state.positions is not midpoint:
            raise RuntimeError('Pressure and density drift must use the same stage positions')
        drift_calls += 1
        return paired_rate(state.velocities)

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(deltaSPH, 'assembleUpdate', assembled))
        if matched:
            hooks.enter_context(patch.object(inconsistent, 'computeMomentum', drift))
        if mode == 'affine_fit':
            # This force has no independently measured pressure reaction. Leave
            # the stage pressure load unmeasured rather than emitting the mirror load.
            hooks.enter_context(patch.object(deltaSPH, 'pressureWallAcceleration',
                                             lambda boundary, state, *args, **kwargs: torch.zeros_like(state.velocities)))
        counts = {}
        yield counts
        counts['drift_calls'] = drift_calls


def evolve(root, mode, duration, matched):
    with pressure_pair(mode, matched) as counts:
        summary = experiment(root / mode, 'analytic', 1.05, duration, video=True, shifting=True, speed_max=.1)
    drift_calls = counts['drift_calls']
    if matched:
        assert drift_calls == summary['steps']
    print(mode, summary['steps'], drift_calls, summary['maximum'], summary['last'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--until', type=float, default=5.)
    parser.add_argument('--mirror-continuity', action='store_true', help='Keep the original stage and midpoint continuity for the pressure-only control.')
    args = parser.parse_args()
    root = args.output.resolve()
    if args.mirror_continuity:
        root = root / 'mirror-continuity'
    for mode in ('product', 'affine_fit'):
        evolve(root, mode, args.until, not args.mirror_continuity)
