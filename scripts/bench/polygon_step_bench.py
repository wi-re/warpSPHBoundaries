"""Particle-edge CSR, indexed classification and cached polygon moment timings.

python scripts/bench/polygon_step_bench.py --edges 2048 --device cpu
No measured-stage host readback, upload, compilation or capacity allocation.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import warp as wp

from warpSPHBoundaries.fluxbridge.backends.warp import PolygonEvaluator
from solid_step_bench import timed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--precision', choices=['float32', 'float64'], default='float64')
    parser.add_argument('--kernel', choices=['w2', 'w4'], default='w2')
    parser.add_argument('--shape', choices=['polygon', 'rectangle'], default='polygon')
    parser.add_argument('--solid', choices=['inside', 'outside'], default='inside')
    parser.add_argument('--edges', type=int, default=2048)
    parser.add_argument('--particles', type=int, default=4096)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.edges < 3 or min(args.particles, args.repeats) < 1:parser.error('positive counts and at least three edges required')
    angle = np.arange(args.edges)*2*np.pi/args.edges
    points = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    if args.shape == 'rectangle':points = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    rng = np.random.default_rng(812)
    q = rng.uniform(-1.2, 1.2, (args.particles, 2));h = rng.uniform(.02, .04, len(q))
    start = time.perf_counter()
    e = PolygonEvaluator(points, solid=args.solid, device=args.device, precision=args.precision, kernel=args.kernel)
    vector = wp.vec2f if args.precision == 'float32' else wp.vec2d
    x = wp.array(q, dtype=vector, device=args.device);r = wp.array(h, dtype=e.api.real, device=args.device)
    trial = e.simulation(len(q), len(q)*min(len(points), 64)).update(x, r)
    count = trial.check()
    capacity = int(np.ceil(1.25*count))+len(q)
    s = e.simulation(len(q), capacity).update(x, r)
    c = wp.ones(len(q), dtype=e.api.real, device=args.device)
    g = wp.ones(len(q), dtype=vector, device=args.device)
    ind = wp.array(s.adjacency.indicator.numpy(), dtype=wp.float64, device=args.device)
    s.contract(c, g);s.check()
    expected = s.aggregate.numpy().copy()
    warmup = time.perf_counter()-start
    result = dict(device=str(e.device), warp_version=wp.__version__, precision=args.precision, kernel=args.kernel,
                  solid=args.solid, shape=args.shape, particles=len(q), edges=len(points), live_pairs=count,
                  exhaustive_edge_pairs=len(q)*len(points), pair_capacity=capacity, workspace_bytes=s.array_bytes,
                  static_array_bytes=e.array_bytes, classification_grid_cells=e.cells**2,
                  edge_free_cells=int((e.occupied.numpy() == 0).sum()), setup_and_warmup_seconds=warmup,
                  adjacency_and_indicator=timed(lambda: s.adjacency.update(x, r), e.device, args.repeats),
                  full_update=timed(lambda: s.update(x, r), e.device, args.repeats),
                  supplied_indicator_update=timed(lambda: s.update(x, r, indicator=ind), e.device, args.repeats),
                  cached_contraction=timed(lambda: s.contract(c, g), e.device, args.repeats, iterations=20),
                  notes='Synchronized wall-clock samples; BVH internal memory additional; no fluid solve')
    s.check();np.testing.assert_array_equal(s.aggregate.numpy(), expected)
    text = json.dumps(result, indent=2);print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True);args.output.write_text(text+'\n')


if __name__ == '__main__':main()
