"""Compare public Warp interpolation on a saved sampled run with Maple 81.

Offline diagnostic only. Each frame stands alone, including the reference
volume calculation. This does not add an endpoint to the simulation.
"""

import csv
import math
from itertools import groupby
from pathlib import Path
import sys

import h5py
from warpSPHBootstrap import bootstrap


def describe_traces(rows):
    """Find the longest run of opposite signs without a velocity cutoff."""
    for normal in (-1, 1):
        samples = [row for row in rows if int(row["normal"]) == normal]

        def opposite(row):
            u = float(row["approach_linear"])
            return u < 0 < float(row["approach_min"]) or u > 0 > float(row["approach_max"])

        runs = (list(chunk) for disagrees, chunk in groupby(samples, key=opposite) if disagrees)
        longest = max(runs, key=len, default=[])
        print("normal", normal, "donors", sorted({int(row["donors"]) for row in samples}),
              "min linear p", min(float(row["p_linear"]) for row in samples),
              "min linear rho", min(float(row["rho_linear"]) for row in samples))
        negative = [row for row in samples if float(row["power_mixed"]) < 0]
        worst = min(samples, key=lambda row: float(row["power_mixed"]))
        print("normal", normal, "negative mixed power", len(negative), "of", len(samples),
              "minimum", worst["power_mixed"], "time", worst["time"],
              "matched at same time", worst["power_mean"], "incident p", worst["p_mean"],
              "star p", worst["star_mean"])
        if longest:
            peak = max(longest, key=lambda row: abs(float(row["approach_linear"])))
            print("Longest reversal in exported frames", len(longest),
                  longest[0]["time"], longest[-1]["time"], "peak", peak)


def check(trajectory, log):
    with h5py.File(trajectory, "r") as data:
        frames = sorted(data["times"])
        precision = data["positions"][frames[0]].dtype.name
        runtime = bootstrap(precision=precision)
        print(runtime)
        import torch
        from warpSPH.modules.compressibleWall import wallRiemannState
        from warpSPH.modules.eos import idealGasEOS
        from warpSPHCore import (
            DomainDescription, KernelFunctions, OperationDirection, OperationProperties,
            ParticleState, SupportScheme, WarpOperation, warpOperation,
        )
        from warpSPHCore.crk import computeCRKFactors

        device = runtime.device
        kernel = KernelFunctions.B7
        full = OperationDirection.TrueAllToToAll
        gas = OperationDirection.FluidToFluid
        gather = OperationProperties(kernel=kernel, supportMode=SupportScheme.Gather,
                                     operation=WarpOperation.Interpolate, operationMode=full)
        scatter = OperationProperties(kernel=kernel, supportMode=SupportScheme.Scatter,
                                      operation=WarpOperation.Interpolate, operationMode=gas)

        def field(values):
            return torch.as_tensor(values, device=device, dtype=runtime.dtype)

        domain = DomainDescription(field([-1]), field([1]), torch.zeros(1, device=device, dtype=torch.bool), 1)
        faces = field([[-0.92], [0.92]])
        directions = field([-1, 1])
        kinds = torch.as_tensor(data["combinedKinds"][:], device=device, dtype=torch.int32)
        masses = field(data["combinedMasses"][:])
        ones = torch.ones_like(masses)
        unit = torch.ones_like(directions)
        labels = ("p_mean", "p_linear", "rho_mean", "rho_linear", "approach_mean", "approach_linear")
        labels += ("star_mean", "star_linear", "power_mean", "power_mixed", "power_linear")
        lines = Path(log).read_text().splitlines()
        if lines[-1] != f"PASS inspected {len(frames)} exported states at both endpoints":
            raise ValueError("Incomplete Maple run")
        rows = list(csv.DictReader(lines[1:-1]))
        maxima = dict.fromkeys(labels, 0.0)
        relative = dict.fromkeys(labels[:4], 0.0)
        worst_mixed = {n: (math.inf, None) for n in (-1, 1)}
        if len(frames) < 2 or len(rows) != 2 * len(frames):
            raise ValueError("Expected both endpoints at every time")
        describe_traces(rows)
        for index, key in enumerate(frames):
            x, h, rho, u, v = (field(data[name][key][:]) for name in
                               ("positions", "supports", "densities", "internalEnergies", "velocities"))
            source = ParticleState(x, h, masses, kinds, rho)
            # The endpoint has no mass in the force model. Only its position
            # enters the scatter fit. Core also asks for a query gather radius.
            query = ParticleState(faces, h.max().repeat(2), unit, torch.zeros_like(kinds[:2]), unit)
            qvol, _, crk = computeCRKFactors(query, domain, kernel, operationMode=gas,
                                             referenceState=source, referenceVolumeMode=full)
            # The public factors call does not return source volumes.
            volumes = warpOperation(source, gather, domain, queryValues=ones, referenceValues=ones,
                                    queryVolumes=ones, referenceVolumes=ones).reciprocal()

            def sample(values, correction=None):
                return warpOperation(query, scatter, domain, referenceParticles=source,
                                     queryValues=unit, referenceValues=values, queryVolumes=qvol,
                                     referenceVolumes=volumes, crkState=correction)

            total = sample(ones)
            pressure = idealGasEOS(None, u, None, rho, data.attrs["gamma"])[2]
            results = torch.stack((sample(pressure) / total, sample(pressure, crk),
                                   sample(rho) / total, sample(rho, crk),
                                   directions * sample(v[:, 0]) / total, directions * sample(v[:, 0], crk)), dim=1)
            # Compare the pressure response and the two velocity contractions
            # on the same traces. The stored trajectory is never advanced.
            pm, pl, rm, rl, am, al = results.unbind(dim=1)
            sm = wallRiemannState(rm, pm, am, data.attrs["gamma"])[1]
            sl = wallRiemannState(rl, pl, al, data.attrs["gamma"])[1]
            powers = torch.stack((sm, sl, (sm - pm) * am, (sm - pm) * al, (sl - pl) * al), dim=1)
            for side, values in enumerate(torch.cat((results, powers), dim=1).tolist()):
                row = rows[2 * index + side]
                if (row["time"] != f'{data["times"][key][0]:.10f}' or
                        int(row["normal"]) != 2 * side - 1 or row["relative_schur"] == "singular"):
                    raise ValueError(f"Missing or mismatched Maple trace at {key}")
                n = int(row["normal"])
                if values[labels.index("power_mixed")] < worst_mixed[n][0]:
                    worst_mixed[n] = (values[labels.index("power_mixed")], row["time"])
                for name, value in zip(labels, values, strict=True):
                    expected = float(row[name])
                    if not math.isfinite(value) or not math.isfinite(expected):
                        raise ValueError(f"Nonfinite {name} at {key}")
                    error = abs(value - expected)
                    maxima[name] = max(maxima[name], error)
                    if name in relative:
                        relative[name] = max(relative[name], error / abs(expected))
        print("Device minimum mixed power and time", worst_mixed)
        print("Compared", len(rows), "endpoint states")
        print("Maximum absolute errors", maxima)
        print("Maximum relative pressure and density errors", relative)


if __name__ == "__main__":
    check(*sys.argv[1:])
