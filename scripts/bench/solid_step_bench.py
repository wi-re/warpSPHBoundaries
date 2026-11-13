"""Time adjacency, a complete solid stage, and cached pressure contractions.

Example: python scripts/bench/solid_step_bench.py --device cpu --dimension 3
All reported timings include Python dispatch and device synchronization at the
sample boundary. Compilation, capacity sizing, and uploads are outside timing.
The baseline is the previous device-BVH -> host CSR -> device evaluation path.
"""
import argparse
from itertools import permutations, product
import json
from pathlib import Path
import time

import numpy as np
import warp as wp

from warpSPHBoundaries.fluxbridge.backends.warp import SolidEvaluator


def slab(d, cells):
    """Disjoint Freudenthal simplices in a horizontal solid slab."""
    sizes = np.array([cells, max(1, cells//6)] + ([cells] if d == 3 else []))
    low = np.array([-1., -.3] + ([-1.] if d == 3 else []))
    high = np.array([1., 0.] + ([1.] if d == 3 else []))
    width = (high-low)/sizes
    elements = []
    for cell in product(*(range(n) for n in sizes)):
        for order in permutations(range(d)):
            vertices = [low + np.array(cell)*width]
            for axis in order:
                vertices.append(vertices[-1] + np.eye(d)[axis]*width)
            elements.append(vertices)
    return np.array(elements)


def timed(function, device, repeats, iterations=1):
    samples = []
    for _ in range(repeats):
        wp.synchronize_device(device)
        start = time.perf_counter()
        for _ in range(iterations):function()
        wp.synchronize_device(device)
        samples.append((time.perf_counter()-start)*1000/iterations)
    return dict(median_ms=float(np.median(samples)), min_ms=min(samples), samples_ms=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--dimension', type=int, choices=[2, 3], default=2)
    parser.add_argument('--precision', choices=['float32', 'float64'], default='float64')
    parser.add_argument('--kernel', choices=['w2', 'w4'], default='w2')
    parser.add_argument('--particles', type=int, default=4096)
    parser.add_argument('--cells', type=int, default=12)
    parser.add_argument('--pair-capacity', type=int)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if min(args.particles, args.cells, args.repeats) < 1:parser.error('positive counts required')
    d = args.dimension
    rng = np.random.default_rng(810)
    q = rng.uniform(-1., 1., (args.particles, d));q[:, 1] = rng.uniform(0., .6, len(q))
    h = rng.uniform(.2, .3, len(q))
    vertices = slab(d, args.cells)
    start = time.perf_counter()
    e = SolidEvaluator(vertices, device=args.device, precision=args.precision, kernel=args.kernel, bundle='lean', search='device')
    x = wp.array(q, dtype={(2, 'float64'): wp.vec2d, (3, 'float64'): wp.vec3d,
                           (2, 'float32'): wp.vec2f, (3, 'float32'): wp.vec3f}[d, args.precision], device=args.device)
    r = wp.array(h, dtype=e.api.real, device=args.device)
    # One explicit diagnostic snapshot sizes a pool with headroom; not a hot-loop step.
    reference = e.prepare(x.numpy(), r.numpy()).evaluate()
    expected = reference.aggregate.numpy()
    capacity = args.pair_capacity if args.pair_capacity is not None else int(np.ceil(reference.pair_count*1.25))+len(q)
    s = e.simulation(len(q), capacity)
    c = wp.ones(len(q), dtype=e.api.real, device=args.device)
    g = wp.ones(len(q), dtype=s.vector, device=args.device)
    s.update(x, r);s.contract(c, g)
    count = s.check()
    np.testing.assert_allclose(s.aggregate.numpy(), expected, atol=1e-10 if args.precision == 'float64' else 1e-5, rtol=1e-5)
    warmup_seconds = time.perf_counter()-start
    result = dict(device=str(e.device), warp_version=wp.__version__, dimension=d, precision=args.precision,
                  kernel=args.kernel, bundle='lean', particles=len(q), elements=len(vertices), pairs=count,
                  pair_capacity=capacity, workspace_bytes=s.array_bytes,
                  static_search_array_bytes=e.search.array_bytes,
                  setup_and_warmup_seconds=warmup_seconds,
                  adjacency=timed(lambda: s.adjacency.update(x, r), e.device, args.repeats),
                  stage=timed(lambda: s.update(x, r), e.device, args.repeats),
                  cached_contraction=timed(lambda: s.contract(c, g), e.device, args.repeats, iterations=20),
                  notes='CPU/CUDA synchronized wall-clock samples; no fluid solve; BVH internal memory additional')
    # Legacy host callers already own host arrays. Exclude artificial input readback from its timing.
    host_q, host_h = x.numpy(), r.numpy()
    result['legacy_stage'] = timed(lambda: e.prepare(host_q, host_h).evaluate(), e.device, args.repeats)
    s.check()
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text+'\n')


if __name__ == '__main__':main()
