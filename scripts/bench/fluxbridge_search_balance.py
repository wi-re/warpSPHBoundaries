"""Measure shared particle hashing and wall adjacency at SPH lattice occupancy.

NumPy fixture generation, independent pair checks and readback are diagnostics,
outside all timed/enforced runtime calls. Never import this driver in production.
Eight large triangles and tessellations describe the same rectangular walls.
Cell-factor changes the producer cell width; the actual query support bound
stays fixed. The fluid hash is shared, not rebuilt once for each wall consumer.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import warp as wp

from warpSPHBoundaries.fluxbridge import DeviceAdjacency, DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.validation.execution import AllocationPeak, CudaPool, ResidentExecution
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots


def walls(segments, precision):
    vertices = []
    for i in range(segments):
        a, b = i / segments, (i + 1) / segments
        rectangles = [(a, b, -.05, 0.), (a, b, 1., 1.05),
                      (-.05, 0., a, b), (1., 1.05, a, b)]
        for x0, x1, y0, y1 in rectangles:
            vertices.extend([[[x0, y0], [x1, y0], [x0, y1]],
                             [[x1, y0], [x1, y1], [x0, y1]]])
    return np.asarray(vertices, dtype=precision)


def slope(segments, precision):
    """A right-triangular solid, uniformly tessellated without thin triangles."""
    vertices = []
    for i in range(segments):
        for j in range(segments - i):
            vertices.append([[i, j], [i + 1, j], [i, j + 1]])
            if i + j < segments - 1:
                vertices.append([[i + 1, j], [i + 1, j + 1], [i, j + 1]])
    return np.asarray(vertices, dtype=precision) / np.dtype(precision).type(segments)


def measure(call, device, repeats):
    for _ in range(2):
        call()
    wp.synchronize_device(device)
    samples = []
    if device.is_cuda:
        begin, end = wp.Event(device, enable_timing=True), wp.Event(device, enable_timing=True)
    for _ in range(repeats):
        start = perf_counter()
        if device.is_cuda:
            wp.record_event(begin)
        call()
        if device.is_cuda:
            wp.record_event(end)
        wp.synchronize_device(device)
        samples.append(wp.get_event_elapsed_time(begin, end) if device.is_cuda else 1e3 * (perf_counter() - start))
    return dict(milliseconds=statistics.median(samples), samples_ms=samples)


def profile(call, device):
    """Separate instrumented sample; not a substitute for whole-call timing."""
    original, observed = wp.launch, []

    def launch(kernel, dim, *args, **kwargs):
        if device.is_cuda:
            a, b = wp.Event(device, enable_timing=True), wp.Event(device, enable_timing=True)
            wp.record_event(a)
        else:
            a = b = None
        start = perf_counter()
        result = original(kernel, dim, *args, **kwargs)
        elapsed = 1e3 * (perf_counter() - start)
        if b is not None:
            wp.record_event(b)
        observed.append((kernel.module.name, kernel.key, str(dim), a, b, elapsed))
        return result

    wp.launch = launch
    try:
        call()
    finally:
        wp.launch = original
    wp.synchronize_device(device)
    rows = [dict(module=m, kernel=k, dimensions=d,
                 milliseconds=wp.get_event_elapsed_time(a, b) if a is not None else t)
            for m, k, d, a, b, t in observed]
    grouped = defaultdict(float)
    for row in rows:
        grouped[row['module'] + ':' + row['kernel']] += row['milliseconds']
    return dict(launches=len(rows), stages=rows, grouped_ms=dict(grouped))


def verify_pairs(vertices, positions, supports, adjacency):
    """Independent AABB/support definition, exact forward and reverse IDs."""
    dtype = positions.dtype.type
    margin = dtype(64 * np.finfo(dtype).eps)
    expected_q, expected_e = [], []
    for e, tri in enumerate(vertices):
        delta = np.maximum(dtype(0), np.maximum(tri.min(axis=0) - positions,
                                               positions - tri.max(axis=0))) / supports[:, None]
        hits = np.flatnonzero((delta * delta).sum(axis=1) <= dtype(1) + margin)
        expected_q.append(hits)
        expected_e.append(np.full(len(hits), e, dtype=np.int32))
    qi, ei = np.concatenate(expected_q), np.concatenate(expected_e)
    key = qi.astype(np.int64) * len(vertices) + ei
    key.sort()
    live = adjacency.check()
    aq, ae = adjacency.query.numpy()[:live], adjacency.element.numpy()[:live]
    np.testing.assert_array_equal(aq.astype(np.int64) * len(vertices) + ae, key)
    np.testing.assert_array_equal(adjacency.shift.numpy()[:live], 0)
    if adjacency.build_reverse:
        indices = adjacency.reverse.numpy()[:live]
        order = np.argsort(ei.astype(np.int64) * len(positions) + qi, kind='stable')
        np.testing.assert_array_equal(ae[indices].astype(np.int64) * len(positions) + aq[indices],
                                      (ei.astype(np.int64) * len(positions) + qi)[order])
    return dict(pairs=live, active_queries=int(np.count_nonzero(np.diff(adjacency.offsets.numpy()))))


def run(side, segments, factor, precision, device, repeats, reverse, profiling, layout='box'):
    real = getattr(wp, precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    coordinate = (np.arange(side, dtype=np.dtype(precision)) + .5) / side
    x, y = np.meshgrid(coordinate, coordinate, indexing='xy')
    q = np.column_stack((x.ravel(), y.ravel())).astype(precision)
    if layout == 'slope':
        q = q[q[:, 0] + q[:, 1] > 1.]
    h = np.full(len(q), 2.6 / side, dtype=precision)
    v = walls(segments, precision) if layout == 'box' else slope(segments, precision)
    array = lambda value, dtype=real: wp.array(value, dtype=dtype, device=device)
    domain = SimpleNamespace(dim=2, min=array([0., 0.]), max=array([1., 1.]), periodic=array([False, False], wp.bool))
    slots = makeHashMapSlots(len(q), domain, array([factor * h[0]]), device=device)
    q2, radius = array(q), array(h)
    positions = array(np.pad(q, ((0, 0), (0, 1))), vec)
    grid = slots.update_device(q2, radius)
    geometry = Geometry(array(v), 2)
    # Bound task capacity from the known benchmark geometry/domain, outside time.
    width = float(slots.hCell.numpy()[0])
    cells = slots.numCells.numpy()
    starts = np.maximum(0, np.floor((v.min(axis=1) - float(h[0])) / width) - 1).astype(np.int64)
    ends = np.minimum(cells - 1, np.floor((v.max(axis=1) + float(h[0])) / width) + 1).astype(np.int64)
    tasks = int(np.prod(np.maximum(0, ends - starts + 1), axis=1).sum())
    search = DeviceSearch(geometry, particle_grid=grid, cell_width=slots.hCell,
                          support_bound=array([h[0]]), cell_capacity=max(1, tasks + 8), device=device)
    # A single diagonal triangle has an AABB covering the whole fluid region.
    # Size this diagnostic's pair capacity from its independent box definition,
    # before allocating/timing the runtime; no runtime scalar readback is used.
    capacity = 32 * side + 64 * segments
    if layout == 'slope':
        capacity = 0
        for tri in v:
            delta = np.maximum(0., np.maximum(tri.min(axis=0) - q, q - tri.max(axis=0))) / h[:, None]
            capacity += int(np.count_nonzero((delta * delta).sum(axis=1) <= 1. + 64 * np.finfo(precision).eps))
    adjacency = DeviceAdjacency(search, len(q), max(1, capacity), build_reverse=reverse)
    adjacency.update(positions, radius)
    checked = verify_pairs(v, q, h, adjacency)
    solid_distance = np.min(np.column_stack((q, 1. - q)), axis=1)
    if layout == 'slope':
        solid_distance = (q[:, 0] + q[:, 1] - 1.) / np.sqrt(2.)
    solid_support_queries = int(np.count_nonzero(solid_distance <= h))
    assert search.check() <= tasks + 8
    evaluator = Evaluator(geometry, [Request((0, 0))], kernel='w2', precision=precision, device=device, search=search)
    batch = evaluator.bind_device(adjacency)
    output = wp.empty((len(q), 1), dtype=real, device=device)
    status = wp.empty(1, dtype=int, device=device)

    def producer():
        slots.update_device(q2, radius)

    def neighbors():
        adjacency.update(positions, radius)

    def action():
        batch.launch(out=output, status=status)

    def boundary():
        neighbors()
        action()

    def whole():
        producer()
        boundary()

    calls = dict(hash=producer, adjacency=neighbors, scalar=action, boundary=boundary, whole=whole)
    costs = {name: measure(call, device, repeats) for name, call in calls.items()}
    pool = CudaPool(device) if device.is_cuda else None
    if pool:
        pool.reset_high()
    with AllocationPeak() as peak:
        with ResidentExecution(device, allocations=True, precision=precision):
            whole()
        wp.synchronize_device(device)
        allocated = peak.snapshot()
    assert int(status.numpy()[0]) == 0
    assert np.isfinite(output.numpy()).all()
    table = slots.sortedCellTable.numpy()
    occupied = table[table[:, 2] > 0]
    population = {int(key): int(count) for key, _, count in occupied}
    task_cells = search.work_cells.numpy()[:search.check()]
    keys = task_cells[:, 0].astype(np.int64) + int(cells[0]) * task_cells[:, 1]
    visits = np.fromiter((population.get(int(key), 0) for key in keys), dtype=np.int64)
    row = dict(side=side, particles=len(q), elements=len(v), segments=segments, layout=layout,
               precision=precision, device=str(device), cell_factor=factor, cell_width=width,
               support=float(h[0]), reverse=reverse, **checked,
               solid_support_queries=solid_support_queries, pair_capacity=adjacency.pair_capacity,
               occupied_cells=len(occupied), maximum_cell_population=int(occupied[:, 2].max()),
               mean_cell_population=float(occupied[:, 2].mean()), cell_tasks=len(task_cells),
               occupied_tasks=int(np.count_nonzero(visits)), particle_visits_per_count_or_fill=int(visits.sum()),
               costs=costs, adjacency_bytes=adjacency.array_bytes, search_bytes=search.array_bytes,
               hash_bytes=slots.array_bytes, warmed_allocations=allocated, cuda_pool=pool.snapshot() if pool else None,
               input_sha256=hashlib.sha256(v.tobytes() + q.tobytes() + h.tobytes()).hexdigest())
    for cost in costs.values():
        cost['million_particles_per_second'] = len(q) / cost['milliseconds'] / 1e3
        cost['million_interactions_per_second'] = checked['pairs'] / cost['milliseconds'] / 1e3
    if profiling:
        row['profiles'] = {name: profile(call, device) for name, call in calls.items() if name in ('hash', 'adjacency')}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precisions', default='float32,float64')
    parser.add_argument('--sides', default='128,512,1024')
    parser.add_argument('--segments', default='1,32')
    parser.add_argument('--layout', choices=['box', 'slope'], default='box')
    parser.add_argument('--cell-factors', default='1,2,4')
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if (any(x < 8 for x in map(int, args.sides.split(',')))
            or any(x < 1 for x in map(int, args.segments.split(',')))
            or any(x < 1 for x in map(float, args.cell_factors.split(',')))
            or args.repeats < 1):
        parser.error('sides >= 8, segments/repeats >= 1 and cell factors >= 1 required')
    root = Path(__file__).resolve().parents[2]
    if args.output.resolve().is_relative_to(root):
        parser.error('generated measurements must be outside the checkout')
    device = wp.get_device(args.device)
    files = [Path(__file__), root / 'src/warpSPHBoundaries/fluxbridge/_resident_search.py',
             root / 'src/warpSPHBoundaries/fluxbridge/_integer_ops.py']
    import warpSPHCore.radiusSearch.compactHash._warp_slots as core
    files.extend([Path(core.__file__), Path(core.__file__).with_name('_warp_integer.py')])
    result = dict(arguments=vars(args) | {'output': str(args.output)}, device_name=device.name, warp=wp.__version__,
                  head=subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
                  source={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, rows=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for precision in args.precisions.split(','):
        for side in map(int, args.sides.split(',')):
            for segments in map(int, args.segments.split(',')):
                for factor in map(float, args.cell_factors.split(',')):
                    row = run(side, segments, factor, precision, device, args.repeats, args.reverse, args.profile, args.layout)
                    result['rows'].append(row)
                    args.output.write_text(json.dumps(result, indent=2) + '\n')
                    print(precision, side, segments, factor, 'pairs', row['pairs'],
                          {k: round(v['milliseconds'], 4) for k, v in row['costs'].items()}, flush=True)


if __name__ == '__main__':
    main()
