"""Replay one Owen support update with frozen gas geometry and alternate wall terms.

The CSV gives missing dimensionless Psi0H by zero-based exported frame, original
trajectory row, wall normal and branch. The output stores [time, branches] for each
frame. Each branch is [name, rows] in gas-roster order. Rows contain new support,
gas-only gather mass density and, for mirror only, the missing reflected gather
mass-density contribution. Each numerical result is an exact [numerator,
denominator] pair. The separate CRK support-volume clamp is not applied.
"""

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

from export_crk_support import open_replay
from export_crk_reflection import exact

ANALYTIC_BRANCHES = ("fixed", "count", "scale", "density")


def read_coefficients(path):
    by_frame = defaultdict(list)
    with Path(path).open(newline="") as stream:
        table = csv.DictReader(stream)
        required = {"frame", "time", "row", "normal", "branch", "x", "H", "psi_h"}
        if not required.issubset(table.fieldnames or ()):
            raise ValueError(f"Missing coefficient CSV columns: {sorted(required - set(table.fieldnames or ()))}")
        for record in table:
            by_frame[int(record["frame"])].append(record)
    return by_frame


def completed_statistics(frame, gas_stat, coefficients, faces, original_rows):
    import torch

    slots = {row: offset for offset, row in enumerate(original_rows)}
    positions = frame.gas.positions[:, 0].tolist()
    supports = frame.gas.supports.tolist()
    incident = {
        (row, normal)
        for row, x, h in zip(original_rows, positions, supports, strict=True)
        for normal, face in faces.items()
        if abs(x - face) < h
    }
    addends = {branch: [0.0] * len(positions) for branch in ANALYTIC_BRANCHES}
    seen = set()
    for record in coefficients:
        row, normal, branch = int(record["row"]), float(record["normal"]), record["branch"]
        if row not in slots or normal not in faces or branch not in addends:
            raise ValueError(f"Unknown gas row, wall normal, or branch at {frame.key}: {record}")
        offset = slots[row]
        if (float(record["time"]) != frame.time or float(record["x"]) != positions[offset]
                or float(record["H"]) != supports[offset]):
            raise ValueError(f"Coefficient time, x or H disagrees with archive at {frame.key}: {record}")
        key = (row, normal, branch)
        if key in seen:
            raise ValueError(f"Duplicate coefficient at {frame.key}: {record}")
        seen.add(key)
        psi_h = float(record["psi_h"])
        if not math.isfinite(psi_h) or psi_h < 0.0 or ((row, normal) not in incident and psi_h != 0.0):
            raise ValueError(f"Invalid missing Psi0H coefficient at {frame.key}: {record}")
        addends[branch][offset] += psi_h
    missing = {(row, normal, branch) for row, normal in incident for branch in ANALYTIC_BRANCHES} - seen
    if missing:
        raise ValueError(f"Missing {len(missing)} incident coefficients at {frame.key}: {sorted(missing)[:5]}")
    return {
        branch: gas_stat + torch.as_tensor(values, dtype=gas_stat.dtype, device=gas_stat.device)
        for branch, values in addends.items()
    }


def replay_updates(trajectory, coefficients, destination, device, endpoints):
    by_frame = read_coefficients(coefficients)
    with open_replay(trajectory, device) as replay:
        import torch
        from warpSPH.modules.adaptiveSupport.optimalSupportOwen import (
            evaluateOptimalSupportOwen, nH_to_n_h, updateSupportFromPsi,
        )
        from warpSPH.modules.adaptiveSupport.owenLUT import computeOwen
        from warpSPHCore import OperationProperties, SupportScheme, WarpOperation, warpOperation

        config = replay.context.config
        scheme = replay.context.schemeConfig
        archived = replay.data["config/schemeConfig"].attrs
        if scheme.adaptiveSupportIterations != 1 or archived["adaptiveSupportIterations"] != 1:
            raise ValueError(f"Expected exactly one Owen support iteration; "
                             f"replay={scheme.adaptiveSupportIterations}, "
                             f"archive={archived['adaptiveSupportIterations']}")
        table = computeOwen(
            config.kernel, dim=config.domain.dim, nMin=2.0, nMax=6.0, nLUT=2**12,
            table=archived["owenTable"],
        )
        target = nH_to_n_h(config.targetNeighbors, dim=config.domain.dim)
        density_properties = OperationProperties(
            kernel=config.kernel, operation=WarpOperation.Density, supportMode=SupportScheme.Gather
        )
        faces = dict(zip((-1, 1), replay.faces.tolist(), strict=True))
        original_rows = replay.gas_indices.tolist()
        output = []
        bounds_hits = defaultdict(int)
        control_error = dict.fromkeys(("gas", "sampled"), 0.)

        def density(state, reference=None):
            return warpOperation(
                state, density_properties, domain=config.domain,
                adjacency=replay.adjacency(state, reference), referenceParticles=reference,
            )

        for number, frame in enumerate(replay.frames(endpoints=endpoints)):
            _, gas_stat = replay.statistics(frame.gas)
            _, reflected_stat = replay.reflected_statistics(frame.gas)
            _, sampled_stat = replay.statistics(frame.sampled)
            statistics = completed_statistics(
                frame, gas_stat, by_frame.pop(number, ()), faces, original_rows
            )
            statistics.update(mirror=gas_stat + reflected_stat,
                              sampled=sampled_stat[replay.gas_indices], gas=gas_stat)
            branches = []
            for branch, stat in statistics.items():
                supports = frame.sampled.supports if branch == "sampled" else frame.gas.supports
                lower, upper = supports.min(), supports.max()
                h = updateSupportFromPsi(table, stat, target, frame.gas.supports, lower, upper)
                bounds_hits[branch] += ((h == 0.25 * lower) | (h == 4.0 * upper)).sum().item()
                if branch in control_error:
                    # Exercise the complete stock solve separately on both control rosters.
                    control = frame.sampled if branch == "sampled" else frame.gas
                    _, expected, *_ = evaluateOptimalSupportOwen(
                        replace(control), config, scheme, supportScheme=SupportScheme.Gather,
                        validateOnce=True, computeDensity=False)
                    if branch == "sampled":
                        expected = expected[replay.gas_indices]
                    error = (expected - h).abs().max().item()
                    if not math.isfinite(error):
                        raise ArithmeticError("Invalid support in the stock Owen comparison")
                    control_error[branch] = max(control_error[branch], error)
                updated = replace(frame.gas, supports=h)
                fields = [h, density(updated)]
                if branch == "mirror":
                    incident, reflected = replay.reflected_queries(updated)
                    reflected_density = torch.zeros_like(h)
                    if incident.numel():
                        reflected_density[incident] = density(reflected, reference=updated)
                    fields.append(reflected_density)
                rows = [[exact(value) for value in row]
                        for row in zip(*(field.tolist() for field in fields), strict=True)]
                branches.append([branch, rows])
            output.append([exact(frame.time), branches])

        if by_frame:
            raise ValueError(f"Unexpected coefficient frame indices: {sorted(by_frame)}")
        with Path(destination).open("w") as stream:
            json.dump(output, stream, separators=(",", ":"))
    print("Maximum absolute differences from stock Owen", control_error, file=sys.stderr)
    print(f"Wrote {len(output)} frames to {destination}. Bound hits {dict(bounds_hits)}.", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("coefficients", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--endpoints", action="store_true", help="replay only the first and last frames")
    args = parser.parse_args()
    replay_updates(args.trajectory, args.coefficients, args.destination, args.device, args.endpoints)
