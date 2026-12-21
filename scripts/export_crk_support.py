"""Replay Warp Owen support statistics on accepted CRKSPH trajectories.

Output is [case, precision, [left_face, right_face], frames]; each frame is
[time, rows] and each row is [original_index, x, H, rho, m, v, gas_Psi0,
gas_Psi0H, sampled_Psi0, sampled_Psi0H, reflected_Psi0, reflected_Psi0H].
The row index is zero-based and
other scalars are exact [numerator, denominator] pairs. The two statistics
use Gather at recorded H and the existing SuperSymmetric Verlet search.
They are H * sum(W) and H^2 * sum(abs(grad W)) in 1D, with self included
and no mass, density, or volume weighting. The reflected terms are the
missing-side discrete donor contributions alone, evaluated at reflected
queries against the original gas reference particles.

Load the same Warp dependencies as the archived case, plus the boundary
repository's scripts directory for the existing reflection validator.
"""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path

import h5py
from export_crk_reflection import check_control, exact
from warpSPHBootstrap import bootstrap


@dataclass
class Frame:
    key: str
    time: float
    gas: object
    sampled: object
    gas_velocities: object
    gas_energies: object


class Replay:
    def __init__(self, case, context, precision, data, meta, initial):
        import torch

        self.case = case
        self.context = context
        self.precision = precision
        self.data = data
        self.keys = meta["frameKeys"]
        self.kinds = meta["static"]["kinds"]
        self.masses = initial.masses
        self.gas_indices = torch.nonzero(self.kinds == 0, as_tuple=True)[0]
        wall = 0.5 * context.spec.L - context.spec.param("wallLayers") * context.config.dx
        self.faces = torch.tensor(
            [-wall, wall], device=context.config.device, dtype=context.config.dtype
        )

    def frames(self, endpoints=False):
        import torch
        from warpSPHCore import ParticleState

        keys = (self.keys[0], self.keys[-1]) if endpoints else self.keys
        gas = self.gas_indices
        for key in keys:
            x, h, rho, velocity, energies = (
                torch.as_tensor(self.data[name][key][:], device=self.context.config.device)
                for name in ("positions", "supports", "densities", "velocities", "internalEnergies")
            )
            yield Frame(
                key=key,
                time=float(self.data["times"][key][0]),
                gas=ParticleState(x[gas], h[gas], self.masses[gas], self.kinds[gas], rho[gas]),
                sampled=ParticleState(x, h, self.masses, self.kinds, rho),
                gas_velocities=velocity[gas],
                gas_energies=energies[gas],
            )

    def adjacency(self, state, reference=None):
        from warpSPH.configurations.compute import neighborSearchOptions
        from warpSPHCore import SupportScheme, buildVerletList

        config = self.context.config
        return buildVerletList(
            state, config.domain, verletScale=config.verletScale,
            supportMode=SupportScheme.SuperSymmetric, referenceParticles=reference,
            **neighborSearchOptions(config)
        )

    def statistics(self, state, reference=None):
        from warpSPH.modules.adaptiveSupport.wp_psi0 import computePsi0Warp
        from warpSPHCore import OperationProperties, SupportScheme

        config = self.context.config
        return computePsi0Warp(
            state, OperationProperties(kernel=config.kernel, supportMode=SupportScheme.Gather),
            config.domain, adjacency=self.adjacency(state, reference), referenceParticles=reference
        )

    def reflected_queries(self, gas):
        """Indices and reflected queries for rows whose current support reaches a face."""
        import torch
        from warpSPHCore import ParticleState

        distance, face_index = (gas.positions - self.faces).abs().min(dim=1)
        incident = torch.nonzero(distance < gas.supports, as_tuple=True)[0]
        face = self.faces[face_index[incident], None]
        return incident, ParticleState(
            2 * face - gas.positions[incident], gas.supports[incident],
            gas.masses[incident], gas.kinds[incident], gas.densities[incident],
        )

    def reflected_statistics(self, gas):
        import torch

        incident, reflected = self.reflected_queries(gas)
        reflected_psi = torch.zeros_like(gas.supports)
        reflected_psi_h = torch.zeros_like(gas.supports)
        if incident.numel():
            reflected_psi[incident], reflected_psi_h[incident] = self.statistics(reflected, reference=gas)
        return reflected_psi, reflected_psi_h


def check_closed_box(data, case):
    for attributes, expected in (
        (data.attrs, dict(scheme="CRKSPH", gamma=case.params["gamma"], p0=case.params["p0"],
                          rho0=case.params["rho0"], wallLayers=case.params["wallLayers"],
                          adaptiveSupportScheme="Owen")),
        (data["config/config"].attrs,
         dict(dim=1, kernel="B7", dx=case.defaults["L"] / case.defaults["nx"],
              nx=case.defaults["nx"], supportMode="KernelMeanSymmetric")),
    ):
        for key, value in expected.items():
            if attributes[key] != value:
                raise ValueError(f"Expected {key}={value} in the registered closed-box control")
    n, wall = case.defaults["nx"], case.params["wallLayers"]
    if data["combinedKinds"][:].tolist() != [1] * wall + [0] * (n - 2 * wall) + [1] * wall:
        raise ValueError("Unexpected sampled wall layout")


@contextmanager
def open_replay(trajectory, device):
    trajectory = Path(trajectory)
    if trajectory.name != "trajectory.h5":
        raise ValueError("Expected the original trajectory.h5 with its adjacent caseSpec.json")
    with h5py.File(trajectory, "r") as data:
        precision = next(iter(data["positions"].values())).dtype.name
    bootstrap(precision=precision)

    import torch
    from warpSPH.cases.compressibleWalls.closedBox import closedBoxCase
    from warpSPH.cases.compressibleWalls.shockReflection import shockReflectionCase
    from warpSPH.io.importIO import loadTrajectory
    from warpSPH.native import backend
    from warpSPH.runner import CaseSpec, prepareContext
    from warpSPHCore._backend import BACKEND

    if BACKEND != "warp" or backend() != "warp":
        raise ValueError("The replay requires the Warp search and operators")
    spec = CaseSpec.fromDict(json.loads(trajectory.with_name("caseSpec.json").read_text()))
    cases = {case.defaults["caseName"]: case for case in (closedBoxCase, shockReflectionCase)}
    case = cases[spec.caseName]
    if spec.precision != precision:
        raise ValueError("Case precision differs from accepted trajectory fields")
    context = prepareContext(case, spec.merged(device=device, neighborBackend="warp"))
    data, meta = loadTrajectory(trajectory.parent, device, extraFields=case.extraFields)
    with data:
        if case is shockReflectionCase:
            check_control(data)
        else:
            check_closed_box(data, case)
        scheme = data["config/schemeConfig"].attrs
        if (scheme["owenMaterialWeights"] or scheme["owenTable"] != "lattice"
                or scheme["supportSolveOnGrid"]):
            raise ValueError("Expected the unweighted lattice Owen solve on a Verlet list")
        if len(meta["frameKeys"]) < 2:
            raise ValueError("Expected at least two accepted frames")
        config = data["config/config"].attrs
        if (config["targetNeighbors"] != 8 or config["supportVolumeClamp"] != "walls"
                or scheme["crkEvolution"] != "summation" or scheme["crkDensityPolicy"] != "legacy"):
            raise ValueError("Expected the archived 1D wall bound and legacy CRK summation")
        if (context.config.targetNeighbors != config["targetNeighbors"]
                or context.config.supportMode.name != config["supportMode"]
                or context.config.verletScale != config["verletScale"]):
            raise ValueError("Replay support settings differ from the archived configuration")

        # The static mass dataset in these archives is float32, even when
        # the saved accepted fields are float64. Gas mass stays fixed.
        # Recover it with the registered initializer at the run precision.
        # The sampled state retains these initial wall masses. The unweighted
        # Owen operator does not use the mutable wall donor masses.
        initial = case.buildSystem(context).state
        static = meta["static"]
        for name in ("kinds", "UIDs"):
            if not torch.equal(getattr(initial, name), static[name]):
                raise ValueError(f"The registered initial {name} differ from the stored roster")
        if not torch.equal(initial.masses.to(dtype=static["masses"].dtype), static["masses"]):
            raise ValueError("The registered initial masses disagree at the archive precision")
        x0 = torch.as_tensor(data["combinedPositions"][:], device=device)
        if not torch.equal(initial.positions.to(dtype=x0.dtype), x0):
            raise ValueError("The registered initial positions disagree at the archive precision")
        yield Replay(case, context, precision, data, meta, initial)


def export(trajectory, destination, device, endpoints):
    import sys

    with open_replay(trajectory, device) as replay:
        print(f"{replay.case.name} {replay.precision} replay on {device}", file=sys.stderr)
        indices = replay.gas_indices.tolist()
        faces = [exact(face) for face in replay.faces.tolist()]
        frames = []
        for frame in replay.frames(endpoints=endpoints):
            gas_psi, gas_psi_h = replay.statistics(frame.gas)
            sampled_psi, sampled_psi_h = replay.statistics(frame.sampled)
            reflected_psi, reflected_psi_h = replay.reflected_statistics(frame.gas)
            fields = (
                frame.gas.positions[:, 0], frame.gas.supports, frame.gas.densities,
                frame.gas.masses, frame.gas_velocities[:, 0], gas_psi, gas_psi_h,
                sampled_psi[replay.gas_indices], sampled_psi_h[replay.gas_indices],
                reflected_psi, reflected_psi_h,
            )
            rows = [[i, *(exact(value) for value in row)] for i, *row in
                    zip(indices, *(field.tolist() for field in fields), strict=True)]
            frames.append([exact(frame.time), rows])
        with Path(destination).open("w") as out:
            json.dump([replay.case.name, replay.precision, faces, frames], out, separators=(",", ":"))
        print(f"Wrote {len(frames)} frames with {len(indices)} gas rows each to {destination}",
              file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--endpoints", action="store_true", help="replay only the first and last frames")
    args = parser.parse_args()
    export(args.trajectory, args.destination, args.device, args.endpoints)
