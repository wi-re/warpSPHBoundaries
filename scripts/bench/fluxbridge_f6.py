"""Whole resident paths and native allocator peaks, one fresh worker per cell.

This is diagnostic execution, not a timing benchmark. Fixtures/readback/peak
sampling synchronize explicitly outside the guarded canonical phases. Reuse F5
for throughput/accuracy; no guard or memory-tracker overhead enters those rates.
"""
import argparse
import gc
import hashlib
import json
from math import isqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp
from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.validation.execution import AllocationPeak, CudaPool, ResidentExecution


def sources():
    import warpSPHBoundaries, warpSPHCore
    result = {}
    for module in (warpSPHBoundaries, warpSPHCore):
        root = Path(module.__file__).resolve().parents[2]
        files = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted((root / 'src').rglob('*.py'))}
        result[module.__name__] = dict(root=str(root), files=files)
    result['driver'] = dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    return result


def run(args):
    from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
    device = wp.get_device(args.device)
    real = getattr(wp, args.precision)
    vec = wp.vec3 if real == wp.float32 else wp.vec3d
    n = args.count
    if n % 32 or n < 32:
        raise ValueError('use the established 32-particles-per-element workload')
    e = n // 32
    side = isqrt(e) + 1
    eid = np.arange(e)
    corners = np.column_stack((eid % side, eid // side)) * 4
    local = np.column_stack((.25 + .002 * (np.arange(32) % 8), .25 + .004 * (np.arange(32) // 8)))
    vertices = (corners[:, None, :] + [[[0., 0.], [2., 0.], [0., 2.]]]).astype(args.precision)
    query = (corners[:, None, :] + local).reshape(n, 2).astype(args.precision)
    # Physical fixture uploads are explicit, typed input loading, not part of
    # physical construction/preparation. Track their memory in a separate phase.
    host = dict(vertices=vertices, query=query, query3=np.pad(query, ((0, 0), (0, 1))))
    calls = {}
    launches = {}
    def guarded(label, fn, allocations=False):
        with ResidentExecution(device, allocations=allocations, precision=args.precision) as guard:
            result = fn()
        calls.setdefault(label, {}).update({(r['path'], r['symbol'], r['line']): r for r in guard.receipt()})
        launches[label] = list(guard.launches.values())
        return result

    def inputs():
        data = SimpleNamespace(
            v=wp.array(host['vertices'], dtype=real, device=device),
            q2=wp.array(host['query'], dtype=real, device=device),
            q=wp.array(host['query3'], dtype=vec, device=device),
            h=wp.ones(n, dtype=real, device=device),
            domain=SimpleNamespace(dim=2, min=wp.full(2, -2., dtype=real, device=device),
                max=wp.full(2, side * 4 + 2., dtype=real, device=device), periodic=wp.zeros(2, dtype=bool, device=device)))
        if args.operator in ('value', 'jet'):
            data.coeff = wp.full((e, len(fb.monomials(2, args.degree)), 2), .02, dtype=real, device=device)
        if args.operator in ('point', 'affine'):
            # Diagonal positive Bernstein controls and nonconstant Lagrange us.
            d = np.broadcast_to(np.eye(2), (e, 10, 2, 2)).copy().astype(args.precision)
            us = np.broadcast_to(np.linspace(.01, .2, 20).reshape(1, 10, 2), (e, 10, 2)).copy().astype(args.precision)
            data.D = wp.array(d, dtype=real, device=device)
            data.us = wp.array(us, dtype=real, device=device)
            data.u = wp.full((n, 2), .3, dtype=real, device=device)
            data.mass = wp.full(n, .7, dtype=real, device=device)
            data.L = wp.full((n, 2, 2), .1, dtype=real, device=device)
            data.element_body = wp.zeros(e, dtype=int, device=device)
            data.centers = wp.zeros((1, 2), dtype=real, device=device)
        return data

    def construct(data):
        slots = makeHashMapSlots(n, data.domain, data.h[:1], device=device)
        grid = slots.update_device(data.q2, data.h)
        geo = fb.Geometry(data.v, 2)
        search = fb.DeviceSearch(geo, particle_grid=grid, cell_width=slots.hCell,
                                support_bound=slots.radius, cell_capacity=e * 64, device=device)
        opts = dict(precision=args.precision, device=device, search=search, kernel=args.kernel)
        if args.operator == 'raw':
            owner = fb.Evaluator(geo, [fb.Request(a) for a in fb.monomials(2, args.degree)], **opts)
        elif args.operator in ('value', 'jet'):
            field = fb.PolynomialField(geo, data.coeff, degree=args.degree)
            owner = fb.FieldEvaluator(field, differential=args.operator == 'jet', hessian=args.operator == 'jet', **opts)
        else:
            cls = fb.AffineResistanceMaterial if args.operator == 'affine' else fb.ResistanceMaterial
            material = cls(geo, data.D, data.us, resistance_degree=3, velocity_degree=3, precompute=args.precompute)
            owner = material.compile(**opts)
        return slots, geo, owner, search

    def prepare(data, state):
        slots, geo, owner, search = state
        options = dict(transpose=True) if args.cache or args.operator == 'jet' else {}
        if args.window:
            b = owner.prepare_streamed_device(data.q, data.h, query_capacity=args.window,
                                             pair_capacity=min(n, args.window), **options)
        else:
            b = owner.prepare_device(data.q, data.h, pair_capacity=n, **options)
        # Publicly requested coefficient-load outputs are allocated here, never
        # during the warmed action. They are not integration scratch.
        if args.operator == 'jet':
            data.loads = {k: wp.full(v.shape, .13, dtype=v.dtype, device=device) for k, v in b.results.items()}
            data.vol = wp.full(n, .7, dtype=real, device=device)
            data.out = wp.empty_like(owner.coefficients)
        elif args.cache:
            data.loads = wp.full(b.values.shape, .13, dtype=real, device=device)
            data.vol = wp.full(n, .7, dtype=real, device=device)
            data.out = wp.empty_like(owner.coefficients)
        if args.body:
            data.body = b.prepare_body_loads(data.element_body, 1, torque=True)
        return b

    def action(data, b):
        if args.operator == 'affine':
            b.apply_device(data.u, data.mass, data.L)
        elif args.operator == 'point':
            b.apply_device(data.u, data.mass)
        elif args.operator == 'jet':
            if args.window:
                b.launch()
                b.transpose_device(data.loads, data.vol, data.out)
            else:
                b.launch(loads=data.loads, volumes=data.vol, coefficient_loads=data.out)
        else:
            b.launch()
            if args.cache:
                b.transpose_device(data.loads, data.vol, data.out)
        if args.body:
            data.body.apply_device(data.centers)

    # Compile every selected kernel, release its physical data, then measure a
    # new construction. JIT/code/context storage is not tensor allocator scratch.
    warm_data = inputs()
    warm_state = construct(warm_data)
    warm_batch = prepare(warm_data, warm_state)
    action(warm_data, warm_batch)
    wp.synchronize_device(device)
    del warm_data, warm_state, warm_batch
    gc.collect()
    wp.synchronize_device(device)
    pool = CudaPool(device) if device.is_cuda else None
    if pool:
        pool.reset_high()
    report = dict(source=sources(), device=str(device), device_name=device.name, precision=args.precision,
                  warp=wp.__version__, operator=args.operator, degree=args.degree, kernel=args.kernel,
                  count=n, elements=e, cache=args.cache, precompute=args.precompute, window=args.window,
                  body=args.body, phases={})
    def sample(label, tracker):
        wp.synchronize_device(device)  # Explicit diagnostic boundary only.
        report['phases'][label] = dict(native=tracker.snapshot(), cuda_pool=pool.snapshot() if pool else None)
    with AllocationPeak() as tracker:
        sample('baseline', tracker)
        data = inputs()
        sample('input_loading', tracker)
        state = guarded('construction', lambda: construct(data))
        sample('construction', tracker)
        b = guarded('preparation', lambda: prepare(data, state))
        sample('preparation', tracker)
        guarded('first_action', lambda: action(data, b))
        sample('first_action', tracker)
        before = tracker.snapshot()['allocation_count']
        slots, geo, owner, search = state
        def complete():
            slots.update_device(data.q2, data.h)
            geo.update_device(data.v)
            search.rebuild_device()
            if args.operator in ('point', 'affine'):
                owner.update_device(data.D, data.us)
            elif args.operator in ('value', 'jet'):
                owner.update_coefficients_device(data.coeff)
            if not args.window:
                b.update_device(data.q, data.h)
            action(data, b)
        guarded('warmed_complete', complete, allocations=True)
        guarded('warmed_repeat', complete, allocations=True)
        sample('warmed_complete', tracker)
        assert tracker.snapshot()['allocation_count'] == before, 'warmed complete path allocated'
        b.check()
        slots.check()
        if args.body:
            data.body.check()
        # Diagnostics remain outside the guard. Numerical accuracy and physical
        # identities are independently covered by the acceptance regression set.
        report['interactions'] = n if args.window else b.batch.neighbors.check() if args.operator in ('point', 'affine') else b.neighbors.check()
    report['calls'] = {k: list(v.values()) for k, v in calls.items()}
    report['launches'] = launches
    report['accepted_execution'] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(output=str(args.output), phases=report['phases'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cpu')
    p.add_argument('--precision', choices=['float32', 'float64'], default='float32')
    p.add_argument('--operator', choices=['raw', 'value', 'jet', 'point', 'affine'], required=True)
    p.add_argument('--degree', type=int, choices=range(10), default=3)
    p.add_argument('--kernel', choices=['cubic', 'w2', 'w4', 'w6'], default='cubic')
    p.add_argument('--count', type=int, default=4096)
    p.add_argument('--cache', action='store_true')
    p.add_argument('--precompute', action='store_true')
    p.add_argument('--window', type=int, default=0)
    p.add_argument('--body', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.body and args.operator not in ('point', 'affine'):
        p.error('--body requires a material operator')
    if args.cache and args.operator != 'value':
        p.error('--cache requires ordinary polynomial values')
    run(args)
