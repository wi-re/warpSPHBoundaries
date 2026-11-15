# FluxBridge device preparation and search

**F2 implementation in progress; acceptance remains open.** The APIs below
describe uncommitted implementation, not qualified general support. The
artificial period-1e6/support-.225 probe was not grounded in an intended workload
and is withdrawn as an acceptance blocker, not repaired by changing precision
or introducing a coordinate representation. The pose updater transforms each element and
rebuilds preparation; this does not yet implement Scene's existing body-local
rigid-frame design. Core's existing periodic arithmetic and Scene's frame
ownership must guide the correction; no new coordinate representation is
accepted by this document.

F2 extends the existing particle-hash pipeline. It adds no geometry evaluator,
native dispatch or AD implementation. Data and arithmetic remain in the supplied
ordinary FP32/FP64 type on Warp CPU or CUDA. Numerical status stays on device;
`check()` is an explicit synchronizing diagnostic.

## Supported preparation

| Geometry input | Preparation/search | Analytic evaluation |
|---|---|---|
| `Geometry(vertices, 2)`, `(E,3,2)` | Triangle vertices, oriented edges, origins, conditioning, bounds | Existing 2D triangle area terms only |
| `Geometry(vertices, 3)`, `(E,4,3)` | Tetrahedron vertices, origins, conditioning, bounds | Rejected before allocation; later primal milestone |
| `Geometry(vertices, 3, measure="surface")`, `(E,3,3)` | Surface triangle vertices, origins, conditioning, bounds | Rejected before allocation; later primal milestone |

Other representations remain their ordered geometry milestones. The 3D objects
do not manufacture integration facets or enable historical 3D evaluators.
Degenerate/nonfinite/nonrepresentable or poorly conditioned elements invalidate
preparation. Triangle guards are preserved; 3D uses a normalized Frobenius
condition bound (limits 1e4 FP32 / 1e8 FP64) without widening arithmetic.

## Explicit geometry and frame updates

`geometry.update_device(vertices)` snapshots same-layout current coordinates and
rebuilds preparation in the existing arrays. `update_pose_device(reference,
rotation, translation)` applies per-element rigid transforms to typed reference
vertices, with rotation `(E,D,D)` and translation `(E,D)`. Rotations must be finite,
orthogonal and orientation-preserving. Invalid poses invalidate geometry; there
is no affine or host substitution. Coordinates/queries share one physical frame.
This does not pack Scene/Body state or rotate material tensors automatically.

Updates advance device generations, also on CUDA graph replay. Use this order:

1. Update geometry/poses, and update the particle producer when particles or its
   domain change.
2. Call `search.rebuild_device()` after geometry, domain, width, support bound or
   periodic flags change. It rebuilds image/cell tasks in retained storage.
3. Update adjacency with `batch.update_device(queries, supports)` (or
   `adjacency.update`). This snapshots current queries and rebuilds forward and
   stable reverse CSR. Particle-only changes need no element-task rebuild.
4. Refresh geometry-dependent coefficients, then run the requested action.

Search rebuild alone cannot validate old coefficients. A compiled material's
explicit `update_device` refreshes its bases, controls and products; unchanged
geometry reuses the retained basis. A packed field evaluator accepts explicitly
recomputed coefficients through `update_coefficients_device`. Independent source
fields/products retain their own snapshots. Stale geometry/search/coefficients
gate consumers with status 7 and NaNs. Topology, layout or borrowed-buffer address
changes require new dependent objects and captured graphs.

Core's existing typed `makeHashMapSlots` specialization supports 2D/3D and
periodic wrapping. `slots.update_domain_device(low, high, periodic, radius)`
snapshots same-layout parameters, recomputes selected-type cell parameters and
rebuilds current particles. FluxBridge does not call a host grid builder.

## Periodic images and deterministic adjacency

Opt in at search construction with a same-device bool array `periodic: (D,)`,
typed `domain_max: (D,)` (defaults to the grid's `qMax`) and explicit
`image_capacity`. A periodic Core grid without this search opt-in is invalid;
omitting images cannot silently produce a nonperiodic answer. The retired host
`periods` argument remains rejected.

```python
search = DeviceSearch(
    geometry, particle_grid=grid, cell_width=slots.hCell,
    support_bound=slots.radius, device=geometry.device,
    periodic=slots.periodicT, image_capacity=image_capacity,
    cell_capacity=cell_capacity,
)
adjacency = DeviceAdjacency(search, query_count, pair_capacity)
adjacency.update(queries, supports)
```

For each element, device integer schedules enumerate exactly the relevant
lattice images of its support-expanded bounding box. Each image visits its
whole cell range through the existing compact hash. Query support/AABB distance
filters candidates. The implementation also enumerates supports larger than a
period and multiple images of one element. That extension is unaccepted: its
synthetic bound-2.4 test exceeds Scene's support < half-period contract, and no
intended workload justified extending it. Ordinary seam-crossing candidates
remain required. Period lengths need
not be integer multiples of cell width. Periodic coordinates are wrapped in the
selected type by both producer and consumer.

An interaction contains a query, original element and physical image translation
`shift`. Integration uses `query - shift` against original geometry. Forward rows
sort by element, then lexicographic shift; reverse rows preserve forward order
stably. Periodic density/gradient integration is tested independently. Periodic
body loads reject: their image/torque conventions remain F4 work.

Capacities independently bound images, element-cell tasks and query-element-image
pairs. Overflow produces no consumable partial CSR: live pairs become zero and
actions are gated. Status 8 names image capacity; status 3 names cell/pair capacity;
status 4 invalid numerical data/parameters; status 5 stale/corrupt particle-grid
data; status 7 stale prepared dependencies. Valid updates/rebuilds recover using
the same storage. Array sizes/capacities must be static integers, never extracted
from device tensors. Cell axes fit int32 (at most 2^24 in FP32); linear cell keys
must fit int64. Nonrepresentable periodic image indices/wrapping also reject.

Retained image/range/scan buffers have a specific consumer: the next geometry or
domain rebuild. Retained cell tasks serve particle-only updates. Floating image
translations use three scalars per image; there are no saved moments, weights or
hundreds of floating intermediates per candidate in F2 search. Every warmed
update/rebuild reuses its buffers without allocation, readback or synchronization.
These rules do not accept the existing F5 material scratch allocation or F6
whole-driver peak-memory gate.
