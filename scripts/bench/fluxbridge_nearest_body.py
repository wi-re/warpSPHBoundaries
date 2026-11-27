"""Measure nearest-surface contact between two finite plates in a unit channel.

Example: python scripts/bench/fluxbridge_nearest_body.py cuda:0 /tmp/nearest.jsonl 128 512 1024 2048
All host fixture construction, readback and independent checks are outside timing.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import DeviceSearch, DeviceAdjacency, Evaluator, Geometry, Request
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
from fluxbridge_search_balance import measure
from fluxbridge_direct_adoption import resources
from warpSPHBoundaries.fluxbridge._device_rigid_contact import kernels

def run(side, prec, dev):
    real = getattr(wp, prec)
    vec = wp.vec3 if prec == 'float32' else wp.vec3d

    def ar(x, dtype=real):
        return wp.array(np.asarray(x), dtype=dtype, device=dev)

    coord = (np.arange(side, dtype=prec) + 0.5) / side
    x, y = np.meshgrid(coord, coord)
    p = np.column_stack((x.ravel(), y.ravel()))
    n = len(p)
    world_positions = ar(p)
    h = ar(np.full(n, 2.6 / side, dtype=prec))
    domain = SimpleNamespace(dim=2, min=ar([0, 0]), max=ar([1, 1]), periodic=ar([False, False], wp.bool))
    index = makeHashMapSlots(n, domain, ar([2.6 / side]), device=dev)
    grid = index.update_device(world_positions, h)
    v = np.array([[0, -0.05], [1, -0.05], [1, 0], [0, 0]])
    geo = Geometry(ar(v[[[0, 1, 2], [0, 2, 3]]]), 2, boundary_sides=ar([0, 1, 4, 5], wp.int32))
    status = wp.empty(1, dtype=int, device=dev)

    def bind(center, rotation):
        search = DeviceSearch(
            geo, particle_grid=grid, cell_width=index.hCell, support_bound=index.radius,
            cell_capacity=32 * side + 256, frame=(ar(center), ar(rotation)), device=dev,
        )
        adj = DeviceAdjacency(search, n, 32 * side + 256, build_reverse=False)
        q = wp.empty(n, dtype=vec, device=dev)

        def update():
            search.local_queries_device(world_positions, out=q, status=status)
            adj.update(q, h)
        update()
        batch = Evaluator(geo, [Request((0, 0))], precision=prec, kernel='w2', search=search, device=dev).bind_device(adj)
        batch.check()
        return batch, update

    bottom, update_bottom = bind([0, 0], np.eye(2))
    top, update_top = bind([1, 1], -np.eye(2))
    distance = wp.empty(n, dtype=real, device=dev)
    normal, point, velocity = [wp.empty(n, dtype=vec, device=dev) for _ in range(3)]
    ids, feat = [wp.empty(n, dtype=int, device=dev) for _ in range(2)]
    solid = wp.empty(n, dtype=wp.bool, device=dev)
    zero = ar([0])
    lower_velocity = ar([0.5, 0])
    upper_velocity = ar([-0.5, 0])
    outputs = dict(body_ids=ids, status=status, solid_support=solid, wall_velocity=velocity, world_point=point)

    def action():
        bottom.rigid_contact_device(
            distance, normal, feat, linear_velocity=lower_velocity, angular_velocity=zero, body_id=9,
            additional_bodies=((top, 3, upper_velocity, zero),), world_positions=world_positions, **outputs,
        )

    def one_body():
        bottom.rigid_contact_device(distance, normal, feat, linear_velocity=lower_velocity, angular_velocity=zero, body_id=9, **outputs)

    def prepare():
        index.update_device(world_positions, h)
        update_bottom()
        update_top()

    def step():
        prepare()
        action()

    step()
    bottom.check()
    top.check()
    assert not status.numpy()[0]
    lower = p[:, 1] < 0.5
    expected = np.minimum(p[:, 1], 1 - p[:, 1])
    tol = 1e-05 if prec == 'float32' else 1e-10
    np.testing.assert_allclose(distance.numpy(), expected, atol=tol, rtol=tol)
    np.testing.assert_equal(ids.numpy(), np.where(lower, 9, 3))
    np.testing.assert_equal(solid.numpy(), expected < h.numpy())
    np.testing.assert_allclose(point.numpy(), np.stack((p[:, 0], 1.0 - lower, np.zeros(n)), axis=1), atol=tol, rtol=tol)
    np.testing.assert_allclose(normal.numpy(), np.stack((np.zeros(n), 2.0 * lower - 1.0, np.zeros(n)), axis=1), atol=tol)
    np.testing.assert_allclose(velocity.numpy(), np.stack((lower - 0.5, np.zeros(n), np.zeros(n)), axis=1), atol=tol)
    timings = {k: measure(f, dev, 5) for k, f in [('single', one_body), ('nearest', action), ('prepare', prepare), ('complete', step)]}
    row = dict(
        queries=n, device=str(dev), precision=prec, contact_side_tests=8 * n, timings=timings,
        nearest_Mq_s=n / 1000 / timings['nearest']['milliseconds'],
        complete_Mq_s=n / 1000 / timings['complete']['milliseconds'], extra_workspace_bytes=0,
    )
    if dev.is_cuda:
        with wp.ScopedCapture(device=dev) as capture:
            action()
        row['captured_ms'] = measure(lambda: wp.capture_launch(capture.graph), dev, 5)
        k = kernels(prec, True, True)[0]
        row['resources'] = resources(k, dev, k.module.options.get('block_dim', 256))
    return row


if __name__ == '__main__':
    dev = wp.get_device(sys.argv[1])
    path = Path(sys.argv[2])
    with wp.ScopedDevice(dev), path.open('w') as out:
        for side in map(int, sys.argv[3:]):
            for prec in ['float32', 'float64']:
                row = run(side, prec, dev)
                out.write(json.dumps(row) + '\n')
                out.flush()
                print('RESULT', side, prec, row['nearest_Mq_s'], flush=True)
