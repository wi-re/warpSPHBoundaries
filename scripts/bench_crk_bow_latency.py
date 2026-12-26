"""Production wall-kernel latency at t=0 of registered 2D reflected cases.

Record the actual typed Warp launches in startup and one unmodified RHS. Replay each
bound launch on eager and CUDA graph paths, excluding output resets, view
packing, search and other solver work. Report full row counts, listed and
visited elements, and the effects of support clipping separately. This is
single-case latency evidence.

    python scripts/bench_crk_bow_latency.py --precision float32
    python scripts/bench_crk_bow_latency.py --precision float64
    python scripts/bench_crk_bow_latency.py --case sodCylinder --precision float32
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
    from warpSPHCore.kernels.kernel import sphKernel_
    from warpSPHCore.radiusSearch.grid_util import getIndexRange
    from warpSPHCore.wp_type_config import offset_t, scalar_t
    from warpSPH.modules.crk.reflected import reflectedDisplacement
    from warpSPH.modules.crk.reflectedScatter import scatterReach
    from warpSPH.modules.meshless.walls import _wall_approach

    @wp.kernel(enable_backward=False)
    def count_work(rows: fb.InteractionRows, gas: adjacencyData, grid: gridData,
                   use_adjacency: bool, offsets: int, gather: bool, traction: bool, cfl: bool,
                   weighted: bool, kernel: int, depth: wp.array(dtype=scalar_t),
                   deficient: wp.array(dtype=wp.bool), velocity: wp.array2d(dtype=scalar_t),
                   wall_velocity: wp.array2d(dtype=scalar_t), counts: wp.array2d(dtype=wp.int32)):
        i = wp.tid()
        if deficient and deficient[i]:
            return
        visits = fb.interaction_count(rows, i)
        eligible = int(0)
        contributing = int(0)
        map_visits = int(0)
        donor_visits = int(0)
        donor_reach = int(0)
        active_images = int(0)
        weighted_images = int(0)
        polygon_share_calls = int(0)
        polygon_outside_support = int(0)
        scatter_bound_visits = int(0)
        reach = scalar_t(wp.inf)
        if not (traction or cfl):
            if gather:
                reach = rows.supports[i] + depth[0]
            else:
                reach = scatterReach(rows, gas, i, visits, depth[0])
                if visits > 1 or (visits == 1 and fb.image_count(rows) > 1):
                    scatter_bound_visits = gas.numNeighbors[i]
        for edge in range(visits):
            hit = fb.element_interaction(rows, i, edge)
            if traction:
                if hit.active:
                    eligible += 1
                    if wp.length(fb.kernel_gradient(rows, i, hit, kernel)) > scalar_t(0):
                        contributing += 1
                continue
            if cfl:
                if hit.active:
                    eligible += 1
                    if _wall_approach(rows, hit, velocity, wall_velocity, i) > scalar_t(0):
                        contributing += 1
                continue
            before = weighted_images if weighted else active_images
            eligible_maps = int(0)
            for mode in range(fb.image_count(rows)):
                geometry = fb.image_geometry(rows, hit, mode)
                if not geometry.active or geometry.distance >= reach:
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
                        active, displacement, image = reflectedDisplacement(geometry, rows, donor, support)
                        if geometry.element >= 4:
                            if wp.dot(displacement, displacement) >= support * support:
                                polygon_outside_support += 1
                            else:
                                polygon_share_calls += 1
                        if active:
                            active_images += 1
                            if weighted and image.jacobian * sphKernel_(displacement, support, kernel) > scalar_t(0):
                                weighted_images += 1
            map_visits += eligible_maps
            eligible += int(eligible_maps > 0)
            contributing += int((weighted_images if weighted else active_images) > before)
        counts[i, 0] = visits
        counts[i, 1] = eligible
        counts[i, 2] = contributing
        counts[i, 3] = map_visits
        counts[i, 4] = donor_visits
        counts[i, 5] = donor_reach
        counts[i, 6] = active_images
        counts[i, 7] = weighted_images
        counts[i, 8] = polygon_share_calls
        counts[i, 9] = polygon_outside_support
        counts[i, 10] = scatter_bound_visits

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


MESHLESS_OPERATORS = {
    "_complete_moments": "meshless_moments",
    "_complete_gradients": "meshless_gradients",
    "_limit_wall_dt": "wall_cfl",
}


def record_launches(device, precision, scheme="CRKSPH", order=None, nx=None, *, case_name="bowShock"):
    import warp as wp
    from warpSPH.cases import importCase
    from warpSPH.modules.compressibleWall import crkTraction
    from warpSPH.modules.crk import reflected, reflectedScatter
    from warpSPH.modules.meshless import walls
    from warpSPH.runner import CaseSpec, prepareContext
    from warpSPH.runner.runner import _requireElementBodies, _requireElementTerms
    from warpSPHIntegrators.state.lifecycle import evaluate_stage, initializeSystem

    case = importCase(case_name)
    params = dict(case.params, wallRepresentation="reflected")
    if case_name == "sodCylinder":
        params["obstacleShape"] = "polygon"
    meshless = scheme in ("MFM", "MFV")
    spec = CaseSpec(scheme=scheme, params=params, **case.defaults)
    options = (dict(schemeOverrides={'order': order, 'closure': 'none'}) if meshless
               else dict(supportMode="KernelMeanSymmetric"))
    if nx is not None:
        options["nx"] = nx
    context = prepareContext(case, spec.merged(device=device, precision=precision, execution="eager", **options))
    configuration = dict(config=context.config, schemeConfig=context.schemeConfig)
    launches = []
    launch_kernel = wp.launch
    modules = {item.__name__ for item in (crkTraction, reflected, reflectedScatter)}
    phase = "startup"

    def observe(kernel, dim, inputs=(), outputs=(), *args, **kwargs):
        name = kernel.func.__name__
        module = kernel.func.__module__
        if meshless:
            operator = MESHLESS_OPERATORS.get(name) if module == walls.__name__ else None
            if module == crkTraction.__name__ and name == "_surface_traction":
                operator = "traction"
        else:
            operator = OPERATORS.get(name) if module in modules and phase == "rhs" else None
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
        launches.append(SimpleNamespace(operator=operator, dim=dim, inputs=inputs, phase=phase,
                                        status=status, tensors=tensors, seeds=seeds, expected=expected,
                                        submit=lambda: launch_kernel(kernel, dim, inputs, outputs, *args, **kwargs)))
        return result

    with patch.object(wp, "launch", observe):
        system = case.buildSystem(context)
        _requireElementBodies(context, system)
        _requireElementTerms(context, system)
        timestep = context.config.dt
        if meshless:
            temporal = context.integrator.temporal
            weights = (1.,) if temporal == "hancock" else (.5, .5)
            configuration.update(conservedIntegration=True, temporalScheme=temporal)
            rhs_dt = timestep if temporal == "hancock" else 0.
        else:
            weights = tuple(map(float, context.integrator.function.butcherTableau.b))
            rhs_dt = timestep
        initializeSystem(system, timestep, stageWeights=weights, **configuration)
        stage = system.initializeNewState(**configuration)
        stage.t = system.t
        phase = "rhs"
        _, (_, _, boundary, _) = evaluate_stage(0, system, stage, rhs_dt, context.stepFunction,
                                                 stageIndex=0, **configuration)
    if boundary.status.any().item():
        raise RuntimeError(f"Registered {case.name} initial RHS returned invalid wall status.")
    if meshless:
        required = {"meshless_moments", "wall_cfl", "traction"}
        if order == 2:
            required.add("meshless_gradients")
        seen = {(launch.operator, geometry_kind(launch.inputs[0])) for launch in launches}
        kinds = ("polygons",) if case_name == "sodCylinder" else ("discs", "polygons")
        required = {(name, kind) for name in required for kind in kinds}
    else:
        seen = {launch.operator for launch in launches}
        required = set(OPERATORS.values()) - {"gather"} | {"gather-mass-clamp", "gather-count"}
    if seen != required:
        raise RuntimeError(f"Incomplete production recording. Missing {required - seen}, extra {seen - required}")
    return launches, context.spec.nx


def geometry_kind(rows):
    return "discs" if rows.points.shape[1] == 1 else "polygons"


def workload(launch, counter, device):
    from math import prod

    import torch
    import warp as wp
    from warpSPHCore.autograd.stream import torchWarpStream
    from warpSPHCore.dataTypes.adjacency_t import adjacencyData, gridData

    full_rows = launch.dim if isinstance(launch.dim, int) else prod(launch.dim)
    if launch.operator == "density-finish":
        return dict(geometry=None, full_rows=full_rows, listed_query_elements=0, query_element_visits=0,
                    active_query_elements=0)

    rows, *inputs = launch.inputs
    traction = launch.operator == "traction"
    cfl = launch.operator == "wall_cfl"
    weighted = launch.operator in ("meshless_moments", "meshless_gradients")
    gather = launch.operator.startswith("gather") or launch.operator == "owen" or weighted
    depth, deficient, velocity, wall_velocity = None, None, None, None
    if traction or cfl:
        kernel = inputs[0] if traction else 0
        gas, grid, use_adjacency, offsets = adjacencyData(), gridData(), True, 0
        if cfl:
            velocity, wall_velocity = inputs[2:4]
    elif weighted:
        kernel, depth, use_adjacency, gas, grid, offsets = inputs[:6]
        if launch.operator == "meshless_gradients":
            deficient = inputs[-1]
    else:
        depth = inputs[-1]
        if launch.operator.startswith("gather"):
            kernel, _, use_adjacency, gas, grid, offsets = inputs[:6]
        elif gather:
            kernel, use_adjacency, gas, grid, offsets = inputs[:5]
        else:
            gas, kernel = inputs[:2]
            grid, use_adjacency, offsets = gridData(), True, 1

    columns = ("query_element_visits", "eligible_query_elements", "contributing_query_elements",
               "eligible_image_maps", "donor_visits", "donor_support_tests_passed",
               "active_images", "positive_weight_images", "polygon_share_calls", "polygon_outside_support",
               "scatter_bound_donor_visits")
    counts = torch.zeros((full_rows, len(columns)), dtype=torch.int32, device=device)
    with torchWarpStream(device):
        wp.launch(counter, full_rows,
                  inputs=[rows, gas, grid, use_adjacency, offsets, gather, traction, cfl, weighted,
                          kernel, depth, deficient, velocity, wall_velocity],
                  outputs=[wp.from_torch(counts)], device=wp.device_from_torch(device))
    total = dict(zip(columns, counts.sum(dim=0).tolist(), strict=True))
    listed = int(wp.to_torch(rows.csr.numNeighbors).sum().item())
    visits = total["query_element_visits"]
    kind = geometry_kind(rows)
    if visits > listed or (deficient is None and visits != listed) or total["eligible_query_elements"] <= 0:
        raise RuntimeError(f"Unexpected query-element counts for {launch.operator} on {kind}: {total}")
    if launch.operator in ("moments", "meshless_moments"):
        moment_images = (launch.expected[-1] - launch.seeds[-1]).sum().item()
        key = "positive_weight_images" if weighted else "active_images"
        if total[key] != moment_images:
            raise RuntimeError("Visit counters disagree with the production moment count.")
    if traction or cfl:
        total = {key: total[key] for key in columns[:3]}
    else:
        if not weighted:
            del total["positive_weight_images"]
        if gather:
            del total["scatter_bound_donor_visits"]
        if kind != "polygons" or rows.points.shape[0] <= 4:
            del total["polygon_share_calls"], total["polygon_outside_support"]
    active = total["contributing_query_elements"]
    if cfl:
        total["approaching_query_elements"] = total.pop("contributing_query_elements")
        total["limited_rows"] = (launch.expected[0] < launch.seeds[0]).sum().item()
        active = total["eligible_query_elements"]
    if active == 0:
        raise RuntimeError(f"No active query-element pairs for {launch.operator} on {kind}.")
    return dict(geometry=kind, full_rows=full_rows, listed_query_elements=listed,
                active_query_elements=active, **total)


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
    parser.add_argument("--case", choices=("bowShock", "sodCylinder"), default="bowShock",
                        help="sodCylinder uses the registered triangular obstacle.")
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

    folder = "crk-sod-polygon-latency" if args.case == "sodCylinder" else "crk-bow-latency"
    output = args.output or (ROOT / "results" / folder / f"{args.precision}-{device.type}.json")
    run_benchmark("CRKSPH", None, None, args.precision, device, args.repeats, args.inspect_only, output, summarize,
                  case_name=args.case)


def run_benchmark(scheme, order, nx, precision, device, repeats, inspect_only, output, summarize, *, case_name="bowShock"):
    import torch

    counter = _diagnostic_kernel()
    records = []
    launches, actual_nx = record_launches(str(device), precision, scheme, order, nx, case_name=case_name)
    for sequence, launch in enumerate(launches, 1):
        work = workload(launch, counter, device)
        for timing in replay(launch, device, inspect_only, repeats, summarize):
            record = dict(sequence=sequence, operator=launch.operator, recorded_phase=launch.phase, **work, **timing)
            if timing:
                median = timing["completion_us"]["median"]
                record["million_full_rows_per_second"] = work["full_rows"] / median
                record["million_query_element_visits_per_second"] = work["query_element_visits"] / median
                record["million_active_query_elements_per_second"] = work["active_query_elements"] / median
            records.append(record)
            print(record, flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {
        "listed_query_elements": "Live entries in the query-to-element CSR",
        "query_element_visits": "Entries read by the operator, before live geometric filtering",
        "eligible_query_elements": "Elements with an eligible image map or an overlapping live support",
        "active_query_elements": "Distinct query-element pairs with an active image (positive weight for meshless), "
                                 "a nonzero traction gradient, or live support overlap for wall CFL",
        "contributing_query_elements": "Elements with an active image or a nonzero traction gradient",
        "eligible_image_maps": "Maps surviving the query-side prefilter, including corners",
        "donor_visits": "Gas candidates visited across all eligible maps, before donor-radius filtering",
        "scatter_bound_donor_visits": "Gas candidates visited once per row to bound live scatter support",
        "donor_support_tests_passed": "Visited gas candidates within the map's support-distance bound",
        "active_images": "Reflected donors inside the live gather or scatter support",
        "positive_weight_images": "Clipped images with positive meshless kernel weight",
        "polygon_share_calls": "Convex polygon images requiring shares inside the exact live support",
        "polygon_outside_support": "Convex polygon images rejected before evaluating the area share",
        "approaching_query_elements": "Overlapping CFL entries with positive wall-relative closing speed",
        "limited_rows": "Rows whose timestep decreased during this discretization's CFL launch",
    }
    output.write_text(json.dumps(dict(case=case_name, scheme=scheme, order=order, nx=actual_nx,
                                      precision=precision, device=str(device),
                                      gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                                      workload="registered startup and initial stage, finite-case latency",
                                      repeats=repeats, counts=counts, results=records), indent=2) + "\n")


if __name__ == "__main__":
    main()
