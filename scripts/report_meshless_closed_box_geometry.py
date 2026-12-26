"""Compare Core's gas-only meshless volumes with the initial closedBox cells."""

import argparse
import json

from warpSPHBootstrap import bootstrap


def report(precision):
    bootstrap(precision=precision, setArchList=False)
    import warp as wp
    from warpSPH.cases.compressibleWalls.closedBox import closedBoxCase as case
    from warpSPH.rigidBody.elements import placeElementBodies
    from warpSPH.runner import CaseSpec, prepareContext
    from warpSPHCore.mfm import MeshlessWarp

    params = dict(case.params, wallRepresentation='reflected')
    spec = CaseSpec(scheme='CRKSPH', params=params, **case.defaults)
    context = prepareContext(case, spec.merged(device='cpu', precision=precision,
                                               supportMode='KernelMeanSymmetric'))
    state = case.buildSystem(context).state
    config = context.config
    dx = config.dx
    layers = context.param('wallLayers')
    if state.positions.shape != (spec.nx - 2 * layers, 1) or state.kinds.any():
        raise ValueError('Expected the registered closedBox gas-only interval state')
    intervals = placeElementBodies(state).groups['intervals']
    faces = wp.to_torch(intervals.world_points)[:, 0, 0].sort().values
    x = state.positions[:, 0]
    gaps = (x - faces[0]).minimum(faces[1] - x)
    geometry = MeshlessWarp.build(state.positions, state.supports, config.domain, config.kernel,
                                  closure='none', storeI=False)

    volume = geometry.volume
    affected = gaps < state.supports
    deep = gaps > 2 * state.supports

    def region(mask):
        selected = volume[mask]
        return dict(rows=selected.numel(), mean_volume=selected.mean().item(),
                    min_volume=selected.min().item(), max_volume=selected.max().item(),
                    min_neighbors=geometry.num_nbrs[mask].min().item(),
                    max_neighbors=geometry.num_nbrs[mask].max().item())

    def row(index):
        return dict(x=x[index].item(), gap=gaps[index].item(), support=state.supports[index].item(),
                    volume=volume[index].item(), relative_cell_error=(volume[index] / dx - 1).item(),
                    neighbors_including_self=geometry.num_nbrs[index].item(),
                    deficient=geometry.deficient[index].item())

    return dict(case=case.name, device='cpu', precision=precision, kernel=config.kernel.name,
                nx=spec.nx, wall_layers_per_face=layers, gas_rows=x.numel(),
                cell_volume=dx, wall_faces=faces.tolist(), overlapping_support=region(affected),
                deep_interior=region(deep),
                left=[row(index) for index in range(5)], right=[row(-1 - index) for index in range(5)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precision', choices=('float32', 'float64'), default='float64')
    print(json.dumps(report(parser.parse_args().precision), indent=2))
