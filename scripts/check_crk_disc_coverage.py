"""Inspect two Maple 108 witnesses in the registered initial bow-shock gas.

Run from the paired source checkouts. This is a static diagnostic only.
The sampled system is never advanced and no image model is installed.
"""
import argparse
import json
from pathlib import Path

from export_crk_reflection import exact
from warpSPHBootstrap import bootstrap


def inspect_initial_lists(precision, destination):
    runtime = bootstrap(precision=precision)
    from warpSPH.cases.compressibleWalls.bowShock import bowShockCase as case
    from warpSPH.runner import CaseSpec, prepareContext
    from warpSPHCore import SupportScheme, buildVerletList

    spec = CaseSpec(scheme="CRKSPH", params=dict(case.params), **case.defaults)
    ctx = prepareContext(case, spec.merged(device=str(runtime.device), precision=precision,
                                           supportMode="KernelMeanSymmetric"))
    state = case.buildSystem(ctx).state
    gas = state.kinds == 0
    h = state.supports[gas]
    print(runtime, "gas", len(h), "support range", h.min().item(), h.max().item())

    # Recover interior lattice coordinates on the actual retained roster.
    cells = (state.positions + state.positions.new_tensor([0, ctx.param("height") / 2])) / ctx.config.dx
    cells = (cells - 0.5).round().long()

    def index(i, j):
        match = gas & (cells[:, 0] == i) & (cells[:, 1] == j)
        return match.nonzero().item()

    pairs = [(index(31, 87), index(28, 90)), (index(58, 101), index(57, 105))]
    geometry = state.positions.new_tensor([ctx.param(key) for key in ("startX", "startY", "radius")])
    coordinates = []
    for row, donor in pairs:
        coordinates.append(list(map(exact, [*state.positions[row].tolist(), *state.positions[donor].tolist(),
                                            state.supports[row].item(), state.supports[donor].item()])))
        print("query", row, state.positions[row].tolist(), "donor", donor, state.positions[donor].tolist())
    lists = []
    for scale in (1.0, ctx.config.verletScale):
        adjacency = buildVerletList(state, ctx.config.domain, verletScale=scale,
                                    supportMode=SupportScheme.SuperSymmetric)
        membership = []
        for row, donor in pairs:
            start = int(adjacency.edgeOffsets[row])
            stop = start + int(adjacency.numNeighbors[row])
            membership.append(bool((adjacency.paddedJ[start:stop] == donor).any()))
        print("scale", scale, "donors present", membership)
        lists.append([exact(scale), list(map(int, membership))])
        del adjacency
    destination.write_text(json.dumps([case.name, precision, list(map(exact, geometry.tolist())),
                                       coordinates, lists]) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("precision", choices=("float32", "float64"))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    inspect_initial_lists(args.precision, args.destination)
