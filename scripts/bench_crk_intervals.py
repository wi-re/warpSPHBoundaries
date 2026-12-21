"""CUDA scaling of the B7 interval operators on repeated closedBox wall rows.

The workload repeats the same eight active queries from the registered
initial geometry at dx=0.005 m and H=4 dx. Placement and CSR construction
precede timing. Each launch uses the shared evaluator, live support test,
analytic term, and a reduction and store per particle.

    warpSPHCore_PRECISION=float32 python scripts/bench_crk_intervals.py --device cuda:0
    warpSPHCore_PRECISION=float64 python scripts/bench_crk_intervals.py --device cuda:0
"""

import argparse
import json
import sys
from types import SimpleNamespace

import torch
import warp as wp
from warpSPHCore._models import DomainDescription
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import get_torch_precision, scalar_t

from warpSPHBoundaries import fluxbridge as fb

from driver_support import ROOT


vec7 = wp.types.vector(length=7, dtype=scalar_t)


@wp.kernel(enable_backward=False)
def _occupancy(rows: fb.InteractionRows1D, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    total = scalar_t(0)
    for j in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, j)
        if hit.active:
            total += fb.interval_occupancy(rows, hit, rows.supports[i])
    out[i, 0] = total


@wp.kernel(enable_backward=False)
def _support_integrals(rows: fb.InteractionRows1D, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    mass, norm = scalar_t(0), scalar_t(0)
    for j in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, j)
        if hit.active:
            occupancy, gradient_norm = fb.interval_support_integrals(rows, hit, rows.supports[i])
            mass += occupancy
            norm += gradient_norm
    out[i, 0] = mass
    out[i, 1] = norm


@wp.kernel(enable_backward=False)
def _moments(rows: fb.InteractionRows1D, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    values = vec7(scalar_t(0))
    for j in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, j)
        if hit.active:
            terms = fb.interval_moments(rows, hit, rows.supports[i])
            values += vec7(terms.I0, terms.I1, terms.I2, terms.D0, terms.D1, terms.D2, terms.U)
    for k in range(7):
        out[i, k] = values[k]


OPERATORS = {
    "occupancy": (_occupancy, 1),
    "support-integrals": (_support_integrals, 2),
    "crk-moments": (_moments, 7),
}


def _closed_box(device):
    nx, layers, length = 200, 16, 1.0
    dx = length / nx
    dtype = get_torch_precision()
    cells = torch.arange(nx, device=device, dtype=dtype)
    centres = (cells + 0.5) * dx - 0.5 * length
    edges = torch.arange(nx + 1, device=device, dtype=dtype) * dx - 0.5 * length
    near_wall = torch.cat((centres[layers:layers + 4], centres[-layers - 4:-layers]))
    walls = torch.stack((edges[[layers, 0]], edges[[-layers - 1, -1]])).reshape(2, 2, 1)
    bodies = tuple(SimpleNamespace(discretization=fb.Discretization("intervals", row))
                   for row in walls.split(1))
    domain = DomainDescription(edges[:1], edges[-1:], torch.zeros(1, device=device, dtype=torch.bool), 1)
    fb.require_terms(bodies, (fb.Term.CRK_MOMENTS,), KernelFunctions.B7, domain)
    groups = fb.ElementGroups(bodies, device=str(device))
    identity = torch.eye(2, device=device, dtype=dtype).repeat(2, 1, 1)
    groups.update(identity)
    return near_wall, groups["intervals"], domain, 4 * dx


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--levels", type=int, nargs="+", default=list(range(10, 21)))
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument("--resources", action="store_true")
    args = parser.parse_args()
    device = wp.get_device(args.device)
    if not device.is_cuda:
        parser.error("Interval throughput is measured on CUDA.")

    sys.path.insert(0, str(ROOT.parent / "warpSPHCore" / "scripts" / "benchmarks"))
    from _single_device import measure

    precision = scalar_t.__name__
    batch_levels = "_".join(map(str, args.levels))
    folder = ROOT / "results" / "crk-interval-throughput" / f"{precision}-{str(device).replace(':', '')}-{batch_levels}"
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    torch_device = wp.device_to_torch(device)
    with torch.cuda.device(torch_device):
        near_wall, group, domain, H = _closed_box(torch_device)
        for level in args.levels:
            count = 2**level
            positions = near_wall.repeat((count + near_wall.numel() - 1) // near_wall.numel())[:count, None]
            supports = torch.full_like(positions[:, 0], H)
            adjacency = fb.build_adjacency(group, positions, supports, domain, capacity=None)
            status = wp.to_torch(adjacency.status)
            if status.item() != 0 or adjacency.csr.numEdges != count:
                raise RuntimeError("Expected one active interval per repeated near-wall query.")
            for name, (kernel, width) in OPERATORS.items():
                out = positions.new_empty((count, width))
                out_view = wp.from_torch(out)

                def launch():
                    fb.evaluate({"intervals": adjacency}, positions, supports, domain, status=status,
                                operation={"intervals": kernel}, outputs=(out_view,))
                    return out

                def validate(result):
                    if not torch.isfinite(result).all().item() or not (result[:, 0] > 0).all().item():
                        raise RuntimeError(f"{name} produced invalid or empty interval terms.")

                timing = measure(launch, torch_device, warmup=3, repeats=args.repeats, calls=args.calls,
                                 validate=validate)
                stream_ms = timing["stream_ms"]["median"]
                rate = count / stream_ms / 1000
                records.append(dict(operator=name, queries=count, interactions=count,
                                    output_bytes_per_query=width * out.element_size(),
                                    million_interactions_per_second=rate, **timing))
                print(f"{precision} {name} N={count} {stream_ms:.4f} ms {rate:.3f} M interactions/s",
                      flush=True)
        if args.resources:
            from kernel_resources import capture

            for name, (kernel, _) in OPERATORS.items():
                out_dir = folder / name
                out_dir.mkdir(exist_ok=True)
                capture(kernel, device, 256, out_dir)
    info = {"precision": precision, "device": device.name, "architecture": device.arch, "results": records}
    (folder / "throughput.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
