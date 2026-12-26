"""Compare gas-only and reflected meshless geometry on the initial closedBox."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

from warpSPHBootstrap import bootstrap


def lattice_volumes(positions, supports, endpoints):
    """Evaluate the B7 basis and reflected volume sum of Maple 105 exactly."""
    x = list(map(Fraction, positions.tolist()))
    h = list(map(Fraction, supports.tolist()))
    donors = x.copy()
    for face, outer in endpoints.tolist():
        face, outer = Fraction(face), Fraction(outer)
        low, high = sorted((face, outer))
        for position in x:
            reflected = 2*face - position
            if low <= reflected <= high:
                donors.append(reflected)

    knots = ((1, 1), (Fraction(5, 7), -7), (Fraction(3, 7), 21), (Fraction(1, 7), -35))
    volumes = []
    for position, support in zip(x, h, strict=True):
        count = Fraction(0)
        for donor in donors:
            distance = abs(position - donor)
            if distance < support:
                q = distance / support
                count += sum(coefficient * (knot - q)**6 for knot, coefficient in knots if q < knot)
        volumes.append(support / (Fraction(823543, 92160)*count))
    return volumes


def report(precision):
    bootstrap(precision=precision, setArchList=False)
    import torch
    import warp as wp
    from warpSPH.cases.compressibleWalls.closedBox import closedBoxCase as case
    from warpSPH.rigidBody.elements import placeElementBodies
    from warpSPH.runner import CaseSpec, prepareContext
    from warpSPHCore.mfm import MeshlessWarp

    def initial_state(scheme, **options):
        params = dict(case.params, wallRepresentation='reflected')
        spec = CaseSpec(scheme=scheme, params=params, **case.defaults)
        context = prepareContext(case, spec.merged(device='cpu', precision=precision, **options))
        state = case.buildSystem(context).state
        layers = context.param('wallLayers')
        if state.positions.shape != (spec.nx - 2*layers, 1) or state.kinds.any():
            raise ValueError('Expected the registered closedBox gas-only interval state')
        intervals = placeElementBodies(state).groups['intervals']
        endpoints = wp.to_torch(intervals.world_points)[:, :, 0]
        return context, state, endpoints

    context, state, endpoints = initial_state('CRKSPH', supportMode='KernelMeanSymmetric')
    spec = context.spec
    config = context.config
    dx = config.dx
    layers = context.param('wallLayers')
    p0 = context.param('p0')
    faces = endpoints[:, 0].sort().values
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

    record = dict(case=case.name, device='cpu', precision=precision, kernel=config.kernel.name,
                  nx=spec.nx, wall_layers_per_face=layers, gas_rows=x.numel(),
                  cell_volume=dx, wall_faces=faces.tolist(), overlapping_support=region(affected),
                  deep_interior=region(deep),
                  left=[row(index) for index in range(5)], right=[row(-1 - index) for index in range(5)])

    # For quiescent gas the prescribed thermal energy per original cell
    # is p0*dx/(gamma-1). The pressure on the B7 volume is p0*dx/V.
    cell = Fraction(str(spec.L)) / spec.nx
    lattice = lattice_volumes(x, state.supports, endpoints)
    expected_volume = torch.tensor([float(value) for value in lattice], dtype=torch.float64)
    expected_pressure = torch.tensor([float(Fraction(p0)*cell/value) for value in lattice], dtype=torch.float64)
    record['lattice_reference'] = dict(continuum_cell_volume=dx, continuum_pressure=p0,
                                       b7_full_lattice_count=1 - 2**-21)
    record['reflected'] = {}
    for scheme in ('MFM', 'MFV'):
        _, gas, wall = initial_state(scheme, schemeOverrides={'order': 1, 'closure': 'none'})
        for actual, baseline in ((gas.positions, state.positions), (gas.supports, state.supports),
                                 (wall, endpoints), (gas.masses, state.masses)):
            torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
        live_volume = gas.masses.double() / gas.densities.double()
        live_pressure = gas.pressures.double()
        if not (torch.isfinite(live_volume).all() and torch.isfinite(live_pressure).all()):
            raise ValueError(f'{scheme} returned non-finite initial volume or pressure')
        fields = dict(volume=live_volume, pressure=live_pressure,
                      lattice_volume=expected_volume, lattice_pressure=expected_pressure,
                      relative_cell_error=live_volume / dx - 1, relative_pressure_error=live_pressure / p0 - 1,
                      relative_lattice_volume_error=live_volume / expected_volume - 1,
                      relative_lattice_pressure_error=live_pressure / expected_pressure - 1)
        errors = {name: value for name, value in fields.items() if name.startswith('relative_')}

        def metrics(mask):
            return dict(rows=int(mask.sum()), mean_volume=live_volume[mask].mean().item(),
                        mean_pressure=live_pressure[mask].mean().item(),
                        **{f'max_abs_{name}': value[mask].abs().max().item() for name, value in errors.items()})

        def reflected_row(index):
            return dict(x=x[index].item(), gap=gaps[index].item(),
                        **{name: value[index].item() for name, value in fields.items()})

        record['reflected'][scheme] = dict(all_gas=metrics(torch.ones_like(affected)),
                                            overlapping_support=metrics(affected), deep_interior=metrics(deep),
                                            left=[reflected_row(index) for index in range(5)],
                                            right=[reflected_row(-1 - index) for index in range(5)])
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--precision', choices=('float32', 'float64'), default='float64')
    parser.add_argument('--output', type=Path, help='Write JSON separately from runtime messages.')
    args = parser.parse_args()
    result = json.dumps(report(args.precision), indent=2) + '\n'
    if args.output is None:
        print(result, end='')
    else:
        args.output.write_text(result)
