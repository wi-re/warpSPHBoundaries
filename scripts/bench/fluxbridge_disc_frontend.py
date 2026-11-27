"""Measure public disc occupancy and support area with spaced particles and a resident Core hash."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import warp as wp
import warpSPHCore

from fluxbridge_direct_adoption import resources
from fluxbridge_disc_scalar import oracle
from fluxbridge_particle_hash import typed_core_grid
from fluxbridge_primal import audit, provenance, timed
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.validation.execution import AllocationPeak, CudaPool, ResidentExecution


PRECISIONS = ("float32", "float64")
LAYOUTS = ("sparse", "many")
COUNTS = {"cpu": (4096, 16384, 65536), "cuda": (65536, 262144, 1048576)}


def setup_time(call, device):
    wp.synchronize_device(device)
    start = perf_counter()
    result = call()
    wp.synchronize_device(device)
    return result, (perf_counter()-start)*1000.


def fixture(count, layout, precision, profiles):
    # Each tile contains a distinct unit-spaced particle lattice. Only nearby
    # particles interact in the sparse case. In the many-disc case the same
    # total particle count produces sixteen times as many objects.
    side = 16 if layout == "sparse" else 4
    per_disc = side**2
    if count < per_disc or count % per_disc:
        raise ValueError(f"particle count must be a positive multiple of {per_disc}")
    discs = count//per_disc
    columns = int(np.ceil(np.sqrt(discs)))
    tile = np.column_stack((np.arange(discs)%columns, np.arange(discs)//columns))*side
    local = np.column_stack((np.arange(per_disc)%side, np.arange(per_disc)//side))
    # Binary fractions preserve a common machine-rounded independent reference
    # even when the geometry is translated across a large particle batch.
    offset = np.array([side/2-.625, side/2-.375])
    radius = 1.3125
    q = (tile[:, None, :]+local[None, :, :]).reshape(count, 2).astype(precision)
    centers = (tile+offset).astype(precision)
    radii = np.full(discs, radius, dtype=precision)
    h = np.ones(count, dtype=precision)
    distance = np.linalg.norm(local-offset, axis=1)
    near = distance < radius+1
    assert np.all(offset+radius+1-side < 0) and np.all(offset-radius-1 > -1)
    # Integrate the independent circular shells, once per translation pattern.
    expected = np.array([[oracle(radius, d, 256, profile) for profile in profiles] for d in distance])
    coarse = np.array([[oracle(radius, d, 128, profile) for profile in profiles] for d in distance])
    return q, h, centers, radii, np.tile(expected, (discs, 1)), np.tile(near, discs), float(np.max(abs(expected-coarse)))


def action_resources(call, device):
    if not device.is_cuda:
        return []
    original = wp.launch
    launches = {}

    def tracked(kernel, *args, **kwargs):
        launches[kernel] = kwargs.get("block_dim", kernel.module.options["block_dim"])
        return original(kernel, *args, **kwargs)

    try:
        wp.launch = tracked
        call()
    finally:
        wp.launch = original
    return [{"kernel": kernel.key, **resources(kernel, device, block)} for kernel, block in launches.items()]


def rates(action, device, repeats, count, live):
    record = timed(action, device, repeats)
    record["million_pairs_per_second"] = live/(record["median_ms"]*1000)
    record["million_queries_per_second"] = count/(record["median_ms"]*1000)
    if record["device_event_ms"]:
        event = median(record["device_event_ms"])
        record["event_million_pairs_per_second"] = live/(event*1000)
        record["event_million_queries_per_second"] = count/(event*1000)
    return record


def warmed_audit(action, device, precision, pool):
    wp.synchronize_device(device)
    if pool:
        pool.reset_high()
        before = pool.snapshot()
    with AllocationPeak() as tracker:
        with ResidentExecution(device, allocations=True, precision=precision) as execution:
            action()
        wp.synchronize_device(device)
        native = tracker.snapshot()
    return dict(api=audit(action, device), native=native, launches=execution.launches,
                pool=dict(before=before, after=pool.snapshot()) if pool else None)


def case(device, precision, layout, count, repeats, profiles):
    q, h, centers, radii, truth, candidates, oracle_difference = fixture(count, layout, precision, profiles)
    real = getattr(wp, precision)
    vec = wp.vec3 if precision == "float32" else wp.vec3d
    upper = tuple(q.max(axis=0).astype(float)+3)
    core, core_ms = setup_time(lambda: typed_core_grid(q, h, device, precision, domain_max=upper), device)
    grid, width, bound, _, slots = core
    slots.check()
    q2d = wp.array(q, dtype=real, device=device)
    q3d = wp.array(np.pad(q, ((0, 0), (0, 1))), dtype=vec, device=device)
    support = wp.array(h, dtype=real, device=device)
    center = wp.array(centers, dtype=real, device=device)
    radius = wp.array(radii, dtype=real, device=device)
    live = int(candidates.sum())
    geometry, geometry_ms = setup_time(lambda: Geometry.discs(center, radius), device)
    search, search_ms = setup_time(
        lambda: DeviceSearch(geometry, particle_grid=grid, cell_width=width, support_bound=bound,
                             cell_capacity=len(radii)*64, device=device), device)
    evaluator, evaluator_ms = setup_time(
        lambda: Evaluator(geometry, [Request((0, 0), profile=p) for p in profiles], precision=precision, device=device, search=search), device)
    batch, batch_ms = setup_time(lambda: evaluator.prepare_device(q3d, support, pair_capacity=live), device)
    _, first_mass_ms = setup_time(batch.launch, device)
    batch.check()
    if batch.neighbors.check() != live:
        raise AssertionError("public search and independent exhaustive tiles disagree")

    def update():
        batch.update_device(q3d, support)

    def complete():
        update()
        batch.launch()

    def producer_complete():
        slots.update_device(q2d, support)
        complete()

    def geometry_complete():
        geometry.update_device(center, radius)
        search.rebuild_device()
        complete()

    complete()
    producer_complete()
    geometry_complete()
    timings = {}
    audits = {}
    pool = CudaPool(device) if device.is_cuda and device.is_mempool_enabled else None
    for name, call in (("mass", batch.launch), ("update", update), ("complete", complete),
                       ("with_core", producer_complete), ("with_geometry", geometry_complete)):
        timings[name] = rates(call, device, repeats, count, live)
        audits[name] = warmed_audit(call, device, precision, pool)
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as graph:
            producer_complete()
        def replay():
            wp.capture_launch(graph.graph)
        timings["captured_with_core"] = rates(replay, device, repeats, count, live)
        audits["captured_with_core"] = warmed_audit(replay, device, precision, pool)
    compiled_resources = action_resources(batch.launch, device)
    batch.check()
    actual = batch.values.numpy().astype(float)
    scaled = np.max(abs(actual-truth)/(1+abs(truth)))
    positive = truth > 0.
    budget = 1e-5 if precision == "float32" else 1e-10
    checked_audits = all(not any(v["api"][k] for k in ("allocations", "allocator_calls", "readbacks", "synchronizations"))
                         and not any(v["native"].values())
                         and (v["pool"] is None or v["pool"]["before"]["used_bytes"]
                              == v["pool"]["after"]["used_peak_bytes"] == v["pool"]["after"]["used_bytes"])
                         for v in audits.values())
    passed = (scaled <= budget and oracle_difference <= budget/10
              and np.all(actual[positive] > 0.) and np.all(actual[~positive] == 0.)
              and checked_audits and not batch.pairs.size and not batch.work.size)
    return dict(precision=precision, profiles=profiles, workload=layout, queries=count, discs=len(radii), interactions=live,
                passed=bool(passed), max_scaled_error=float(scaled), oracle_refinement=oracle_difference,
                budgets=budget, cell_tasks=search.check(), timing=timings, audit=audits,
                first_use_ms=dict(core=core_ms, geometry=geometry_ms, search=search_ms,
                                  evaluator=evaluator_ms, batch=batch_ms, first_mass=first_mass_ms),
                storage_bytes=dict(geometry=geometry.array_bytes, search=search.array_bytes,
                                   search_build_scratch=search.build_scratch_bytes, batch=batch.bytes,
                                   core=slots.array_bytes, evaluator=evaluator.static_bytes,
                                   retained_pairs=batch.pairs.capacity, mass_workspace=batch.work.capacity),
                compiled_mass_resources=compiled_resources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device")
    parser.add_argument("output", type=Path)
    parser.add_argument("--profiles", nargs="+", choices=("kernel", "support"), default=["kernel"])
    parser.add_argument("--counts", nargs="+", type=int)
    parser.add_argument("--precision", nargs="+", choices=PRECISIONS, default=PRECISIONS)
    parser.add_argument("--workload", nargs="+", choices=LAYOUTS, default=LAYOUTS)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    device = wp.get_device(args.device)
    counts = args.counts or COUNTS["cuda" if device.is_cuda else "cpu"]
    core = Path(warpSPHCore.__file__).resolve().parents[2]
    hashes = {str(path.relative_to(core)): sha256(path.read_bytes()).hexdigest()
              for path in sorted((core/"src").rglob("*.py"))}
    report = dict(source=provenance(), device=str(device), hardware=device.name,
                  warp=wp.__version__, core_source_files=hashes, rows=[])
    for precision in args.precision:
        for layout in args.workload:
            for count in counts:
                row = case(device, precision, layout, count, args.repeats, args.profiles)
                report["rows"].append(row)
                args.output.write_text(json.dumps(report, indent=2)+"\n")
                t = row["timing"]
                print(precision, layout, count, row["interactions"], row["max_scaled_error"],
                      *(round(t[k]["million_pairs_per_second"], 4)
                        for k in ("mass", "complete", "with_core", "with_geometry")), flush=True)
    if not all(row["passed"] for row in report["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
