"""Export the actual gas and sampled solid coordinates for Maple 97."""

import argparse
import json
from pathlib import Path

from export_crk_reflection import exact
from warpSPHBootstrap import bootstrap


def export(precision, device, destination):
    bootstrap(precision=precision)
    from warpSPH.cases.compressibleWalls.closedBox import closedBoxCase as case
    from warpSPH.runner import CaseSpec, prepareContext

    spec = CaseSpec(scheme="CRKSPH", params=dict(case.params, wallRepresentation="sampled"), **case.defaults)
    ctx = prepareContext(case, spec.merged(device=device, precision=precision, supportMode="KernelMeanSymmetric"))
    state = case.buildSystem(ctx).state
    layers = ctx.param("wallLayers")
    if state.kinds.tolist() != [1] * layers + [0] * (spec.nx - 2 * layers) + [1] * layers:
        raise ValueError("Expected the registered sampled closedBox roster")
    face = (0.5 * spec.L - layers * ctx.config.dx)
    if not (state.supports == state.supports[0]).all():
        raise ValueError("The raw fit comparison requires uniform source and query supports")
    coordinates = state.positions[:, 0].tolist()
    inputs = []
    for side, ordered in ((-1, coordinates), (1, coordinates[::-1])):
        wall = state.positions.new_tensor(side * face).item()
        inputs.append([side, exact(wall), list(map(exact, ordered[layers:layers + 4])),
                       exact(state.supports[0].item()), list(map(exact, ordered[:layers][::-1]))])
    destination.write_text(json.dumps([device, precision, inputs]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("float32", "float64"), required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.precision, args.device, args.destination)
