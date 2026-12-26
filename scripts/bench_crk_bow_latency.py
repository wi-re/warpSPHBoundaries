"""Production wall-kernel latency at t=0 of the registered reflected bowShock.

Record the actual typed Warp launches in one unmodified RHS. Replay each
bound launch on eager and CUDA graph paths, excluding output resets, view
packing, search and other solver work. Report full row counts, listed and
visited elements, and the effects of support clipping separately. This is
single-case latency evidence.

    python scripts/bench_crk_bow_latency.py --precision float32
    python scripts/bench_crk_bow_latency.py --precision float64
"""

import argparse
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from warpSPHBootstrap import bootstrap

from bench_crk_reflected_latency import measure_replay
from driver_support import ROOT


# Warp definitions load only after the script bootstraps Core's precision.
def _diagnostic_kernel():
    import warp as wp
    from warpSPHBoundaries import fluxbridge as fb
    from warpSPHCore.dataTypes.adjacency_t import adjacencyData, gridData
    from warpSPHCore.radiusSearch.grid_util import getIndexRange
    from warpSPHCore.wp_type_config import offset_t, scalar_t
    from warpSPH.modules.crk.reflected import reflectedDisplacement

    @wp.kernel(enable_backward=False)
    def count_work(rows: fb.InteractionRows, gas: adjacencyData, grid: gridData,
                   use_adjacency: bool, offsets: int, gather: bool, traction: bool, kernel: int,
                   depth: wp.array(dtype=scalar_t),
                   counts: wp.array2d(dtype=wp.int32)):
        i = wp.tid()
        visits = fb.interaction_count(rows, i)
        eligible = int(0)
        contributing = int(0)
        map_visits = int(0)
        donor_visits = int(0)
        donor_reach = int(0)
        active_images = int(0)
        for edge in range(visits):
            hit = fb.element_interaction(rows, i, edge)
            if traction:
                if hit.active:
                    eligible += 1
                    if wp.length(fb.kernel_gradient(rows, i, hit, kernel)) > scalar_t(0):
                        contributing += 1
                continue
            before = active_images
            eligible_maps = int(0)
            for mode in range(fb.image_count(rows)):
                geometry = fb.image_geometry(rows, hit, mode)
                if not geometry.active or (gather and geometry.distance >= rows.supports[i] + depth[0]):
                    continue
                eligible_maps += 1
                for offset in range(offsets):
                    first, count = getIndexRange(i, offset, use_adjacency, gas, grid, rows, rows.domain)
                    if first < offset_t(0):
                        continue
                    for j in range(count):
                        donor_visits += 1
                        address = first + offset_t(j)
                        donor = int(gas.neighborList[address] if use_adjacency else grid.sortIndex[address])
                        support = rows.supports[i] if gather else rows.supports[donor]
                        if geometry.distance >= support + depth[0]:
                            continue
                        donor_reach += 1
                        active, unused, image = reflectedDisplacement(geometry, rows, donor, support)
                        if active:
                            active_images += 1
            map_visits += eligible_maps
            eligible += int(eligible_maps > 0)
            contributing += int(active_images > before)
        counts[i, 0] = visits
        counts[i, 1] = eligible
        counts[i, 2] = contributing
        counts[i, 3] = map_visits
        counts[i, 4] = donor_visits
        counts[i, 5] = donor_reach
        counts[i, 6] = active_images

    return count_work


OPERATORS = {
    "_complete_owen": "owen",
    "_complete_gather": "gather",
    "_complete_moments_2d": "moments",
    "_accumulate_density_2d": "density-accumulate",
    "_finish_density": "density-finish",
    "_complete_velocity_gradient_2d": "velocity-gradient",
    "_surface_traction": "traction",
}


def record_launches(device, precision):
    import warp as wp
    from warpSPH.cases.compressibleWalls.bowShock import bowShockCase as case
    from warpSPH.modules.compressibleWall import crkTraction
    from warpSPH.modules.crk import reflected, reflectedScatter
    from warpSPH.runner import CaseSpec, prepareContext
    from warpSPH.runner.runner import _requireElementBodies, _requireElementTerms
    from warpSPHIntegrators.state.lifecycle import evaluate_stage, initializeSystem

    spec = CaseSpec(scheme="CRKSPH", params=dict(case.params, wallRepresentation="reflected"), **case.defaults)
    context = prepareContext(case, spec.merged(device=device, precision=precision,
                                               supportMode="KernelMeanSymmetric"))
    system = case.buildSystem(context)
    _requireElementBodies(context, system)
    _requireElementTerms(context, system)
    timestep = context.config.dt
    configuration = dict(config=context.config, schemeConfig=context.schemeConfig)
    weights = tuple(map(float, context.integrator.function.butcherTableau.b))
    initializeSystem(system, timestep, stageWeights=weights, **configuration)
    stage = system.initializeNewState(**configuration)
    stage.t = system.t
    launches = []
    launch_kernel = wp.launch
    modules = {item.__name__ for item in (crkTraction, reflected, reflectedScatter)}

    def observe(kernel, dim, inputs=(), outputs=(), *args, **kwargs):
        name = kernel.func.__name__
        operator = OPERATORS.get(name) if kernel.func.__module__ in modules else None
        if operator is None:
            return launch_kernel(kernel, dim, inputs, outputs, *args, **kwargs)
        arrays = (inputs[1],) if operator == "density-finish" else outputs
        status = wp.to_torch(inputs[0] if operator == "density-finish" else inputs[0].status)
        tensors = tuple(wp.to_torch(array) for array in arrays)
        seeds = tuple(tensor.clone() for tensor in tensors)
        result = launch_kernel(kernel, dim, inputs, outputs, *args, **kwargs)
        expected = tuple(tensor.clone() for tensor in tensors)
        if operator == "gather":
            operator = "gather-mass-clamp" if inputs[-2] else "gather-count"
        launches.append(SimpleNamespace(operator=operator, dim=dim, inputs=inputs,
                                        status=status, tensors=tensors, seeds=seeds, expected=expected,
                                        submit=lambda: launch_kernel(kernel, dim, inputs, outputs, *args, **kwargs)))
        return result

    with patch.object(wp, "launch", observe):
        _, (_, _, boundary, _) = evaluate_stage(0, system, stage, timestep, context.stepFunction,
                                                 stageIndex=0, **configuration)
    if boundary.status.any().item():
        raise RuntimeError("Registered bowShock initial RHS returned invalid wall status.")
    seen = {launch.operator for launch in launches}
    required = set(OPERATORS.values()) - {"gather"} | {"gather-mass-clamp", "gather-count"}
    if seen != required:
        raise RuntimeError(f"Incomplete production stage recording. Missing {required - seen}, extra {seen - required}")
    return launches


def workload(launch, counter, device):
    from math import prod

    import torch
    import warp as wp
    from warpSPHCore.autograd.stream import torchWarpStream
    from warpSPHCore.dataTypes.adjacency_t import adjacencyData, gridData

    full_rows = launch.dim if isinstance(launch.dim, int) else prod(launch.dim)
    if launch.operator == "density-finish":
        return dict(geometry=None, full_rows=full_rows, listed_query_elements=0, query_element_visits=0)

    rows, *inputs = launch.inputs
    kind = "discs" if rows.points.shape[1] == 1 else "polygons"
    traction = launch.operator == "traction"
    gather = launch.operator.startswith("gather") or launch.operator == "owen"
    if traction:
        kernel = inputs[0]
        gas, grid, use_adjacency, offsets = adjacencyData(), gridData(), True, 0
    elif launch.operator.startswith("gather"):
        kernel, _, use_adjacency, gas, grid, offsets = inputs[:6]
    elif gather:
        kernel, use_adjacency, gas, grid, offsets = inputs[:5]
    else:
        gas, kernel = inputs[:2]
        grid, use_adjacency, offsets = gridData(), True, 1

    columns = ("query_element_visits", "eligible_query_elements", "contributing_query_elements",
               "eligible_image_maps", "donor_visits", "donor_support_tests_passed", "active_images")
    counts = torch.empty((full_rows, len(columns)), dtype=torch.int32, device=device)
    with torchWarpStream(device):
        depth = None if traction else inputs[-1]
        wp.launch(counter, full_rows, inputs=[rows, gas, grid, use_adjacency, offsets, gather, traction, kernel, depth],
                  outputs=[wp.from_torch(counts)], device=wp.device_from_torch(device))
    total = dict(zip(columns, counts.sum(dim=0).tolist(), strict=True))
    listed = int(wp.to_torch(rows.csr.numNeighbors).sum().item())
    if listed != total["query_element_visits"] or total["contributing_query_elements"] <= 0:
        raise RuntimeError(f"Unexpected active row counts for {launch.operator} on {kind}: {total}")
    if launch.operator == "moments":
        moment_images = (launch.expected[-1] - launch.seeds[-1]).sum().item()
        if total["active_images"] != moment_images:
            raise RuntimeError("Independent visit counters disagree with the production moment count.")
    if traction:
        total = {key: total[key] for key in columns[:3]}
    return dict(geometry=kind, full_rows=full_rows, listed_query_elements=listed, **total)


def replay(launch, device, inspect_only, repeats, summarize):
    import torch
    from warpSPHCore.autograd.stream import torchWarpStream

    # Other recorded launches can consume the stage's final version of an
    # output. In particular, the gather count becomes volume in place.
    final_values = tuple(tensor.clone() for tensor in launch.tensors)

    def call():
        with torchWarpStream(device):
            launch.submit()

    def reset():
        for tensor, seed in zip(launch.tensors, launch.seeds):
            tensor.copy_(seed)

    def validate():
        if launch.status.item() != 0:
            raise RuntimeError(f"Replayed {launch.operator} set invalid wall status.")
        for index, (actual, expected) in enumerate(zip(launch.tensors, launch.expected)):
            tolerance = 0.0
            if launch.operator == "traction" and index == 2:
                # Atomic element reactions can sum in another order.
                tolerance = 256 * torch.finfo(expected.dtype).eps * expected.abs().max().item()
            torch.testing.assert_close(actual, expected, rtol=0.0, atol=tolerance)

    try:
        if inspect_only:
            reset()
            call()
            validate()
            yield {}
        else:
            for mode, elapsed, submitted, completed in measure_replay(call, reset, validate,
                                                                      device, repeats, summarize):
                yield dict(mode=mode, stream_us=elapsed, submission_us=submitted, completion_us=completed)
    finally:
        for tensor, final in zip(launch.tensors, final_values):
            tensor.copy_(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=80)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inspect-only", action="store_true", help="Validate recording and counts without timing.")
    args = parser.parse_args()

    bootstrap(precision=args.precision, setArchList=False)
    import torch
    import warpSPHCore

    device = torch.device(args.device)
    if device.type != "cuda" and not args.inspect_only:
        parser.error("Only CUDA latency is measured.")
    if args.repeats < 1:
        parser.error("Repeats must be positive.")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    core_root = Path(inspect.getfile(warpSPHCore)).resolve().parents[2]
    sys.path.insert(0, str(core_root / "scripts" / "benchmarks"))
    from _single_device import summarize

    counter = _diagnostic_kernel()
    records = []
    for sequence, launch in enumerate(record_launches(args.device, args.precision), 1):
        work = workload(launch, counter, device)
        for timing in replay(launch, device, args.inspect_only, args.repeats, summarize):
            record = dict(sequence=sequence, operator=launch.operator, **work, **timing)
            if timing:
                median = timing["completion_us"]["median"]
                record["million_full_rows_per_second"] = work["full_rows"] / median
                record["million_query_element_visits_per_second"] = work["query_element_visits"] / median
            records.append(record)
            print(record, flush=True)

    output = args.output or (ROOT / "results" / "crk-bow-latency" / f"{args.precision}-{device.type}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {
        "listed_query_elements": "Live entries in the query to element CSR",
        "query_element_visits": "Entries read by the operator, before live geometric filtering",
        "eligible_query_elements": "Elements with an eligible image map or an overlapping traction support",
        "contributing_query_elements": "Elements with an active donor image or a nonzero traction gradient",
        "eligible_image_maps": "Maps surviving the query-side prefilter, including corners",
        "donor_visits": "Gas candidates visited across all eligible maps, before donor-radius filtering",
        "donor_support_tests_passed": "Visited gas candidates within the map's support-distance bound",
        "active_images": "Reflected donors inside the live gather or scatter support",
    }
    output.write_text(json.dumps(dict(case="bowShock", precision=args.precision, device=args.device,
                                      gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                                      repeats=args.repeats, counts=counts, results=records), indent=2) + "\n")


if __name__ == "__main__":
    main()
