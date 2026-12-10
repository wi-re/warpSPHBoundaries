"""Advance the normalized pressure diagnostic with its paired density drift."""
import argparse
from contextlib import contextmanager, ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

from warpSPH.modules.momentum import inconsistent
from warpSPH.schemes.weaklyCompressible import deltaSPH

from audit_square_pressure_pair import operations, product_force, product_rate, product_weights
from check_square_box_pressure import experiment


@contextmanager
def pressure_assembly(transform):
    """Replace pressure and continuity at the same assembly point in a benchmark."""
    assemble = deltaSPH.assembleUpdate

    def assembled(state, pressure, forcing, gravity, dissipation, contact, continuity, diffusion):
        pressure, continuity = transform(sys._getframe(1).f_locals, state, pressure, continuity)
        return assemble(state, pressure, forcing, gravity, dissipation, contact, continuity, diffusion)

    with patch.object(deltaSPH, 'assembleUpdate', assembled):
        yield


@contextmanager
def product_pressure_pair(matched=True):
    # Observe the existing RHS and density-drift entry points, as in run_paired_tank.
    midpoint = None
    paired_rate = None
    drift_calls = 0

    def transform(stage, state, pressure, continuity):
        nonlocal midpoint, paired_rate
        cfg, scheme, adj, wall = (stage[k] for k in ('config', 'schemeConfig', 'adjacency', 'boundary'))
        op, _, fluid_rate, mirror_rate = operations(state, cfg, scheme, adj, wall)
        rho, p = state.densities, state.pressures
        beta, gb, S, _, _ = product_weights(state, cfg, op, scheme, wall)
        aw = stage['wallPressure']
        pressure = product_force(rho, p, pressure-aw, aw, beta, gb, S, op)

        def rate(v):
            return product_rate(v, rho, beta, gb, S, op, fluid_rate, mirror_rate)

        midpoint, paired_rate = state.positions, rate
        if matched:
            continuity = rate(state.velocities)
        return pressure, continuity

    def drift(state, config, schemeConfig, adjacency, boundaryAdjacency=None):
        nonlocal drift_calls
        if state.positions is not midpoint:
            raise RuntimeError('Pressure and density drift must use the same stage positions')
        drift_calls += 1
        return paired_rate(state.velocities)

    with ExitStack() as hooks:
        hooks.enter_context(pressure_assembly(transform))
        if matched:
            hooks.enter_context(patch.object(inconsistent, 'computeMomentum', drift))
        counts = {}
        yield counts
        counts['drift_calls'] = drift_calls


def evolve(root, duration, matched):
    with product_pressure_pair(matched) as counts:
        summary = experiment(root / 'product', 'analytic', 1.05, duration, video=True, shifting=True, speed_max=.1)
    drift_calls = counts['drift_calls']
    if matched:
        assert drift_calls == summary['steps']
    print('product', summary['steps'], drift_calls, summary['maximum'], summary['last'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--until', type=float, default=5.)
    parser.add_argument('--mirror-continuity', action='store_true', help='Keep the original stage and midpoint continuity for the pressure-only control.')
    args = parser.parse_args()
    root = args.output.resolve()
    if args.mirror_continuity:
        root = root / 'mirror-continuity'
    evolve(root, args.until, not args.mirror_continuity)
