"""Boundary-centred pressure input to the isolated δ-SPH pressure-pair experiment."""
from typing import Any

import torch
import warp as wp
from warpSPH.modules.liu import determinantThresholdFor
from warpSPH.modules.liu._warp_mat import computeLiuMatrices_Func_Adjacency
from warpSPHCore import OperationDirection, OperationProperties, SupportScheme
from warpSPHCore.autograd.operator_spec import SPHContext
from warpSPHCore.autograd.prepared import PreparedLauncher
from warpSPHCore.wp_type_config import scalar_t
from warpSPHCore.math.wp_distance import project_mod
from warpSPHBoundaries.fluxbridge.types.geometry import mat33, vec2

vec3 = wp.types.vector(length=3, dtype=scalar_t)


def contact_inputs(state, config, fluid_grid):
    """Borrow the stage fluid grid; its cell traversal takes an array of query positions."""
    if fluid_grid is None:
        raise ValueError('Contact MLS requires the live particle search grid')
    props = OperationProperties(kernel=config.kernel, operationMode=OperationDirection.FluidToFluid,
                                supportMode=SupportScheme.Scatter)
    bindings = PreparedLauncher(SPHContext(state, props, config.domain, adjacency=fluid_grid, reference=state))
    bindings._prepare_warp()
    scratch = wp.empty(len(state.positions), dtype=vec2, device=str(state.positions.device))
    count = torch.zeros(1, dtype=torch.int32, device=state.positions.device)
    first = state.positions.new_zeros(4)
    inputs = (*bindings.prefix, scratch, scalar_t(determinantThresholdFor(config.kernel)),
              wp.from_torch(count), wp.from_torch(first))
    return inputs, (count, first)


@wp.func
def contact_pressure(i: int, position: vec2, pressures: wp.array(dtype=scalar_t),
                     query: Any, reference: Any, domain: Any, use_adjacency: bool, adjacency: Any,
                     grid: Any, correction: Any, kernel: Any, points: wp.array(dtype=vec2),
                     determinant_threshold: scalar_t, failures: wp.array(dtype=wp.int32), first: wp.array(dtype=scalar_t)):
    # Each thread owns one location and reuses it for consecutive bodies.
    chart = position
    for axis in range(2):
        if domain.periodicity[axis]:
            chart[axis] = project_mod(position[axis], domain.domainMin[axis], domain.domainMax[axis])
    points[i] = chart
    _, rhs, moment, neighbours = computeLiuMatrices_Func_Adjacency(
        i, domain.dim, 0, 1, query, reference, correction, domain, use_adjacency,
        adjacency, grid, grid.numOffsets, kernel, points, pressures, vec3(0), mat33(0), scalar_t(0))
    if neighbours > 4 and wp.abs(wp.determinant(moment)) >= determinant_threshold:
        return (wp.inverse(moment) * rhs)[0]
    previous = wp.atomic_add(failures, 0, 1)
    if previous == 0:
        first[0] = chart[0]
        first[1] = chart[1]
        first[2] = scalar_t(neighbours)
        first[3] = wp.determinant(moment)
    return scalar_t(wp.nan)


def check_affine_contact(result, config, scheme, name):
    """Compare the coupled query with a known wall pressure on the same stage."""
    import importlib.util
    from dataclasses import replace
    from pathlib import Path

    import warpSPH
    from warpSPH.modules.pressure.elementWall import pressureWallAcceleration
    from warpSPH.rigidBody.loads import BodyLoadChannel, newStageLoads, reduceStageLoads
    from warpSPHCore.math import periodic_difference

    # Load the unchanged Taylor contact evaluator from the installed checkout.
    path = Path(warpSPH.__file__).parent / 'modules' / 'pressure' / 'elementWall.py'
    spec = importlib.util.spec_from_file_location('warpSPH.modules.pressure._reference_contact', path)
    reference = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = reference
    spec.loader.exec_module(reference)

    _, adjacency, state, boundary = result[:4]
    g = state.positions.new_tensor([0. if name == 'floor' else .7, -.3])
    origin = state.positions.new_zeros(2)
    if name == 'wake':
        origin = state.bodyPoses[0, :2]
    domain = config.domain
    relative = periodic_difference(state.positions, origin, domain.periodic, domain.max - domain.min)
    manufactured = replace(state, pressures=2 + relative @ g)
    actual_load = newStageLoads(manufactured)
    exact_load = newStageLoads(manufactured)
    actual = pressureWallAcceleration(boundary, manufactured, config, scheme, None, actual_load,
                                      fluidGrid=adjacency.hashMap)
    expected = reference.pressureWallAcceleration(
        boundary, manufactured, config, replace(scheme, elementMirrorPressure=False),
        g.expand_as(state.positions), exact_load)
    reduceStageLoads(actual_load, manufactured, boundary)
    reduceStageLoads(exact_load, manufactured, boundary)
    channel = BodyLoadChannel.pressure
    error = (actual - expected).norm(dim=1).max()
    scale = expected.norm(dim=1).max()
    check = dict(rejected=int(actual.fit_status[0]), max_wall_acceleration_error=float(error),
                 max_reference_wall_acceleration=float(scale),
                 body_wrenches=actual_load.bodies[:, channel].tolist(),
                 reference_body_wrenches=exact_load.bodies[:, channel].tolist())
    return check
