"""Time the registered wake wall stages and its dense Michel characteristic."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch
import warp as wp

from warpSPH.cases.boundaries.cylinderWake import cylinderWakeCase
from warpSPH.runner import run
from warpSPH.runner.caseSpec import CaseSpec

from chain_resources import resources


def measure(device, precision, shape):
    torch.set_num_threads(1)
    case = cylinderWakeCase
    spec = CaseSpec(scheme=case.scheme, params=case.params | {'shape': shape}).merged(**case.defaults).merged(
        nSteps=1, device=device, precision=precision, plot=False, store=False,
        video=False, show=False, quiet=True, progress=False)
    run_result = run(case, spec)
    state = run_result.state.state
    scheme = run_result.ctx.schemeConfig
    wall = scheme._fluxbridgeWall
    assert state.positions.dtype == getattr(torch, precision) and wall.precision == precision
    assert wall.batch.pairs.capacity == wall.batch.work_storage.capacity == 0
    output = torch.zeros_like(state.supports)
    sign = torch.ones_like(output)
    positions = (state.positions, state.positions.clone())

    def synchronize():
        if state.positions.is_cuda:
            wp.synchronize_device(wall.device)
            torch.cuda.synchronize(state.positions.device)

    rows = []

    def record(label, action, count, queries, repeats):
        for _ in range(3):
            action()
        synchronize()
        samples = []
        for _ in range(5):
            start = time.perf_counter()
            for _ in range(repeats):
                action()
            synchronize()
            samples.append((time.perf_counter() - start) / repeats)
        seconds = statistics.median(samples)
        rows.append(dict(operation=label, queries=queries, interactions=count,
                         us=seconds*1e6, M_interactions_s=count/seconds/1e6))

    def update():
        # Alternate identical resident inputs to trigger a real stage refresh.
        state.positions = positions[0] if state.positions is positions[1] else positions[1]
        wall.update(state)

    def contractions():
        wall.pressure(state.pressures, sign, state.densities)
        viscosity = wall.viscosity(state, False)
        wall.shift(state, .2, volumeWeighted=True)
        scheme._fluxbridgeObstacleLoad.update(state, wall.outputs['pressure'], wp.from_torch(viscosity))

    def characteristic():
        return wall.characteristic(state, fluid=output)

    def complete():
        update()
        contractions()
        characteristic()

    wall.update(state)
    active = int(wall.near_wp.numpy().sum())
    pairs = int(wall.batch.offsets.numpy()[-1])
    for label, action, count in (
        ('update_search_moments_contact', update, pairs), ('moments', wall.batch.launch, pairs),
        ('characteristic', characteristic, active), ('pressure_viscosity_shift_load', contractions, active),
        ('complete_wall', complete, pairs),
    ):
        record(label, action, count, wall.n, 8 if state.positions.is_cuda else 3)
    wall.batch.check()

    # Replicate actual active wall rows. Report the ghost and geometry throughput
    # separately from the sparse case, where most particles are far from a wall.
    active_rows = wp.to_torch(wall.near_wp).nonzero().flatten()
    live_offsets = wp.to_torch(wall.batch.offsets)
    geometry = wall.geometry
    if shape == 'disk':
        from warpSPHBoundaries.fluxbridge._disc_sector import kernels
        directional = kernels(precision, True).directional
    else:
        from warpSPHBoundaries.fluxbridge._device_polygon import kernels
        directional = kernels(precision).directional
    sizes = (8192, 65536, 524288, 1048576, 4194304) if state.positions.is_cuda else (8192, 65536)
    torch_device = state.positions.device
    for n in sizes:
        indices = active_rows[torch.arange(n, device=torch_device) % active]

        def repeated(array):
            return array.index_select(0, indices).contiguous()

        start = live_offsets[indices]
        counts = live_offsets[indices+1]-start
        offsets = torch.empty(n+1, dtype=live_offsets.dtype, device=torch_device)
        offsets[0] = 0
        torch.cumsum(counts, dim=0, out=offsets[1:])
        pair_count = int(offsets[-1])
        source_rows = torch.repeat_interleave(start-offsets[:-1], counts, output_size=pair_count)
        source_rows += torch.arange(pair_count, dtype=source_rows.dtype, device=torch_device)
        elements = wp.to_torch(wall.batch.pe).index_select(0, source_rows.long())
        shifts = wp.to_torch(wall.batch.shifts).index_select(0, source_rows.long())
        q = repeated(wp.to_torch(wall.batch.q))
        velocity = repeated(state.velocities)
        support = repeated(state.supports)
        values = repeated(wp.to_torch(wall.batch.values))
        distance = repeated(wp.to_torch(wall.distance))
        normal = repeated(wp.to_torch(wall.normal))
        axes = wp.empty(n, dtype=wall.k.vec, device=wall.device)
        result = torch.zeros_like(support)
        q, normal, shifts = (wp.from_torch(t, dtype=wall.k.vec) for t in (q, normal, shifts))
        support, distance = (wp.from_torch(t) for t in (support, distance))
        status = wall.batch.status
        ghost_args = [wp.from_torch(velocity), support, distance, normal, wp.from_torch(values),
                      wall.k.real(wall.wm), status, axes]
        common = [wp.from_torch(offsets), wp.from_torch(elements), shifts, axes]
        if shape == 'disk':
            direction_args = [q, support, geometry.centers, geometry.radii, *common]
        else:
            direction_args = [q, support, geometry.facets, None, *common, distance, False]
        direction_args.extend((status, wp.from_torch(result)))

        def launch():
            wp.launch(wall.k.fixed_ghost_velocity, n, ghost_args, device=wall.device)
            wp.launch(directional, n, direction_args, device=wall.device)

        record('dense_characteristic', launch, pair_count, n, 20 if state.positions.is_cuda else 5)
        torch.testing.assert_close(result, repeated(output), rtol=0, atol=0)
        assert torch.isfinite(result).all() and float(result.max()) > 0
    report = dict(device=device, precision=precision, shape=shape, particles=wall.n,
                  live_pairs=pairs, active_particles=active, results=rows)
    if state.positions.is_cuda:
        kernel = directional
        block, = [block for context, block in kernel.module.execs if context == wall.device.context]
        report['geometry_kernel'] = resources(kernel, str(wall.device), block)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device')
    parser.add_argument('precision', choices=('float32', 'float64'))
    parser.add_argument('shape', choices=('disk', 'square'))
    parser.add_argument('--output', type=Path)
    options = parser.parse_args()
    body = json.dumps(measure(options.device, options.precision, options.shape), indent=2)
    if options.output:
        options.output.write_text(body + '\n')
    print(body)
