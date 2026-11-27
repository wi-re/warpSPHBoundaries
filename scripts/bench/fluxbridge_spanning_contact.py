"""Prepared and complete world contact on one periodic two-strip channel."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp

from fluxbridge_direct_adoption import resources
from fluxbridge_search_balance import measure
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.fluxbridge._device_rigid_contact import kernels
from warpSPHBoundaries.validation.execution import AllocationPeak, CudaPool, ResidentExecution
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots


def run(side, precision, device, *, polygon=False, audit=False):
    real = getattr(wp, precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d

    def array(data, dtype=real):
        return wp.array(np.asarray(data), dtype=dtype, device=device)

    coords = (np.arange(side, dtype=precision) + .5)/side
    x, y = np.meshgrid(coords, coords)
    count = x.size
    world = array(np.column_stack((x.ravel(), y.ravel())))
    h = array(np.full(count, 2.6/side, dtype=precision))
    flags = array([True, False], wp.bool)
    domain = SimpleNamespace(dim=2, min=array([0, 0]), max=array([1, 1]), periodic=flags)
    index = makeHashMapSlots(count, domain, array([2.6/side]), device=device)
    grid = index.update_device(world, h)
    rectangles = np.asarray([[[-.5, lo], [.5, lo], [.5, hi], [-.5, hi]] for lo, hi in [(-.05, 0), (1, 1.05)]])
    triangle_ids = [[0, 1, 2], [0, 2, 3]]
    sides = array([0, 1, 4, 5, 6, 7, 10, 11], int)
    seams = array([[3, 1], [7, 5]], int)
    if polygon:
        vertices = array(np.stack((rectangles,np.roll(rectangles,-1,axis=1)),axis=2).reshape(-1,2,2))
        geometry = Geometry.polygon(vertices,periodic_seams=seams)
    else:
        vertices = array(rectangles[:, triangle_ids].reshape(-1,3,2))
        geometry = Geometry(vertices,2,boundary_sides=sides,periodic_seams=seams)
    search = DeviceSearch(geometry, particle_grid=grid, cell_width=index.hCell, support_bound=index.radius,
                          frame=(array([.5, 0]), array(np.eye(2))), periodic=flags,
                          image_capacity=16, cell_capacity=32*side+256, device=device)
    evaluator = Evaluator(geometry, [Request((0, 0))], precision=precision, search=search, device=device)
    status = wp.empty(1, dtype=int, device=device)
    query = wp.empty(count, dtype=vec, device=device)
    search.local_queries_device(world, out=query, status=status)
    batch = evaluator.prepare_device(query, h, pair_capacity=32*side+256)
    distance = wp.empty(count, dtype=real, device=device)
    normal, point, velocity = [wp.empty_like(query) for _ in range(3)]
    feature, body = [wp.empty(count, dtype=int, device=device) for _ in range(2)]
    overlap = wp.empty(count, dtype=wp.bool, device=device)
    linear, angular = array([.5, 0]), array([0])

    def contact():
        batch.rigid_contact_device(distance, normal, feature, world_point=point, wall_velocity=velocity,
                                   linear_velocity=linear, angular_velocity=angular, body_id=3, status=status,
                                   world_positions=world, body_ids=body, solid_support=overlap)

    def hash_update():
        index.update_device(world, h)

    def query_update():
        search.local_queries_device(world, out=query, status=status)

    def adjacency_update():
        batch.update_device(query, h)

    def complete():
        hash_update()
        query_update()
        adjacency_update()
        contact()

    complete()
    batch.check()
    assert not status.numpy()[0]
    expected = np.minimum(y, 1-y).ravel()
    below = y.ravel() <= .5
    tol = 1.e-5 if precision == 'float32' else 1.e-10
    np.testing.assert_allclose(distance.numpy(), expected, atol=tol)
    np.testing.assert_allclose(normal.numpy()[:, 1], np.where(below, 1, -1), atol=tol)
    np.testing.assert_allclose(point.numpy()[:, :2], np.column_stack((x.ravel(), ~below)), atol=tol)
    np.testing.assert_allclose(velocity.numpy()[:, 0], .5, atol=tol)
    np.testing.assert_array_equal(feature.numpy(), np.where(below, 2, 4))
    np.testing.assert_array_equal(body.numpy(), 3)
    np.testing.assert_array_equal(overlap.numpy(), expected < h.numpy())
    actions = [hash_update, query_update, adjacency_update, contact, complete]
    times = {action.__name__: measure(action, device, 5) for action in actions}
    row = dict(device=str(device), precision=precision, queries=count, physical_sides=4, polygon=polygon,
               integral_pairs=batch.neighbors.check(), timings=times,
               prepared_M_sides_s=4*count/1000/times['contact']['milliseconds'],
               complete_M_sides_s=4*count/1000/times['complete']['milliseconds'],
               geometry_bytes=geometry.array_bytes, batch_bytes=batch.bytes, search_bytes=search.array_bytes,
               extra_workspace_bytes=0, output_bytes=sum(a.capacity for a in (distance, normal, point, velocity, feature, body, overlap)))
    if polygon:
        axes = wp.zeros(count,dtype=vec,device=device)
        angles = wp.full(count,wp.pi,dtype=real,device=device)
        area = wp.empty_like(h)
        def sector():
            batch.sector_area_device(axes,angles,area)
        batch.launch()
        sector()
        batch.check()
        ratio = np.minimum(expected/h.numpy(),1.)
        reference = h.numpy()**2*(np.arccos(ratio)-ratio*np.sqrt(1-ratio**2))
        np.testing.assert_allclose(area.numpy(),reference,atol=tol,rtol=tol)
        row['timings']['integral'] = measure(batch.launch,device,5)
        row['timings']['sector'] = measure(sector,device,5)
        row['integral_M_pairs_s'] = row['integral_pairs']/1000/row['timings']['integral']['milliseconds']
        row['sector_M_authored_sides_s'] = 8*count/1000/row['timings']['sector']['milliseconds']
    if audit:
        pool = CudaPool(device) if device.is_cuda else None
        wp.synchronize_device(device)
        if pool:
            pool.reset_high()
        with AllocationPeak() as memory:
            with ResidentExecution(device,allocations=True,precision=precision) as execution:
                geometry.update_device(vertices)
                search.rebuild_device()
                complete()
            wp.synchronize_device(device)
            row['warmed_execution'] = dict(launches=list(execution.launches.values()),
                                           native=memory.snapshot(),pool=pool.snapshot() if pool else None)
        batch.check()
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            contact()
        row['capture'] = measure(lambda: wp.capture_launch(capture.graph), device, 5)
        kernel = kernels(precision, not polygon, True, True, True)[0]
        row['resources'] = resources(kernel, device, kernel.module.options.get('block_dim', 256))
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device')
    parser.add_argument('output',type=Path)
    parser.add_argument('side',nargs='+',type=int)
    parser.add_argument('--polygon',action='store_true')
    parser.add_argument('--audit',action='store_true')
    args = parser.parse_args()
    device = wp.get_device(args.device)
    with wp.ScopedDevice(device), args.output.open('w') as output:
        for side in args.side:
            for precision in ('float32', 'float64'):
                row = run(side, precision, device, polygon=args.polygon, audit=args.audit)
                print(json.dumps(row), file=output, flush=True)
                print(side, precision, row['prepared_M_sides_s'], row['complete_M_sides_s'], flush=True)
