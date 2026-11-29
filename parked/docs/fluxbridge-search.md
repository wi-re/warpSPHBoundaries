# FluxBridge device preparation and search

Searches run on world geometry. Rigid bodies keep their geometry in body
coordinates; `BodySet` writes the world geometry from the body frames (see the
[entry point](fluxbridge-frontend.md#entry-point-body-sets-and-named-terms)).
Preparation/search covers 2D triangles and 3D tetrahedra/surface triangles;
analytic actions remain 2D only.

F2 extends the existing particle-hash pipeline. It adds no geometry evaluator,
native dispatch or AD implementation. Data and arithmetic remain in the supplied
ordinary FP32/FP64 type on Warp CPU or CUDA. Numerical status stays on device;
`check()` is an explicit synchronizing diagnostic.

For current cost interpretation, read the [particle-occupancy and cell-width
comparison](fluxbridge-search-cost.md). It separates Core hashing from boundary
adjacency, corrects the repeated-position consumer fixture's search interpretation,
and measures realistic box/inclined-solid workloads without changing F2 support.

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

## Explicit geometry updates

`geometry.update_device(vertices)` snapshots same-layout coordinates and rebuilds
geometry preparation in the existing arrays. Dependent searches rebuild with
`search.rebuild_device()`; `BodySet.update_device` and the body-set evaluator do
this for moved bodies. Updates follow explicit stream order:

1. Update the Core producer when particles or its domain change; move bodies.
2. Rebuild search after geometry, domain, cell or support changes.
   Particle-only changes reuse the element tasks.
3. Update adjacency and batches, then launch.

Geometry/search/compiled-coefficient dependencies use device generations, also
on graph replay. Stale consumers gate with status 7 and NaNs. Topology, layout
or borrowed-buffer address changes require new dependent objects and captured
graphs. Explicit `check()` and readback diagnostics synchronize.

**Storage is sized like Core's particle CSR.** Each rebuild counts, scans and
reads the totals of periodic images and element-cell tasks, and each adjacency
update counts query-element pairs. Rigid projection counts the distinct
bodies in each sorted query row and sizes its coefficients and reverse index
from that scanned total. These arrays follow Core's
`CapacityPolicy` (`radiusSearchOnCompactHashMap`): a rebuild keeps its buffers
while the count fits. There are no capacity arguments; the deprecated
field/material chain alone still passes a fixed pair count.

Core's existing typed `makeHashMapSlots` specialization supports 2D/3D and
periodic wrapping. `slots.update_domain_device(low, high, periodic, radius)`
snapshots same-layout parameters, recomputes selected-type cell parameters and
rebuilds current particles. FluxBridge does not call a host grid builder.

## Periodic images and deterministic adjacency

Opt in at search construction with a same-device bool array `periodic: (D,)`
and typed `domain_max: (D,)` (defaults to the grid's `qMax`). A periodic Core grid without this search opt-in is invalid;
omitting images cannot silently produce a nonperiodic answer. The retired host
`periods` argument remains rejected.

```python
search = DeviceSearch(
    geometry, particle_grid=grid, cell_width=slots.hCell,
    support_bound=slots.radius, device=geometry.device,
    periodic=slots.periodicT,
)
adjacency = search.workspace(query_count)
adjacency.update(queries, supports)
```

For each element, device integer schedules enumerate exactly the relevant
lattice images of its support-expanded bounding box. Each image visits its
whole cell range through the existing compact hash. Query support/AABB distance
filters candidates. As in `Scene.Periodic.checkSupport`, the support bound must
be strictly below half every periodic extent. Oversized supports invalidate the
search on device; valid parameter updates recover in the same storage. Period
lengths need not be integer multiples of cell width. Producer and consumer call
Core's existing `project_mod`, now source-typed for FP32/FP64 and preserving
already-in-domain coordinates verbatim. Candidate distance uses `query - shift`
against original bounds, matching integration's coordinate order. No alternate
coordinate representation, precision conversion or iterative evaluation is used.

An interaction contains a query wrapped into the domain, an original element
and its whole-period image translation `shift`; integration uses
`query - shift`. Forward rows sort by element, then lexicographic shift;
reverse rows are stable. Compact polygons take their winding number and sector
area over the neighbouring images. Supply one source tile per period, not
overlapping preduplicated copies. Mixed periodic axes are respected; x-periodic
top/bottom channel walls do not acquire y images.

Counts beyond the int32 index range set status 8 (images) or 3 (tasks, fixed
pair counts); status 4 marks invalid numerical data/parameters, status 5
stale/corrupt particle-grid data and status 7 stale prepared dependencies.
Valid updates/rebuilds recover. Cell axes fit int32 (at most 2^24 in FP32); linear cell keys
must fit int64. Nonrepresentable periodic image indices/wrapping also reject.

Retained image/range/scan buffers have a specific consumer: the next geometry or
domain rebuild. Retained cell tasks serve particle-only updates. Floating image
translations use three scalars per image; there are no saved moments, weights or
hundreds of floating intermediates per candidate in F2 search. Every warmed
update/rebuild reuses its buffers without allocation, readback or synchronization.
These rules do not accept the existing F5 material scratch allocation or F6
whole-driver peak-memory gate.

## Measured preparation/search cost

Matched frozen sources: Boundaries `db8e1b6` / Core `dcb14a7` before the correction,
and exact after-source hashes in the [temporary evidence table](/tmp/f2-periodic-contract/summary.md).
Raw source snapshots, driver hashes, samples, scaling, stages and storage remain
outside the checkout. Nine samples per timing; serial CPU/CUDA runs on Ultra 9
285K / RTX PRO 6000 Blackwell. Rates count actual query-element-image interactions,
millions/s. These are preparation/search costs, not analytic action rates.

E=4096; largest CPU N=49152/I=43008, CUDA N=1048576/I=917504. Supports are 1;
periods 256 (2D) and 64 (3D). Ordinary seam queries require nonzero image shifts.
Complete includes coordinate snapshot/preparation, Core producer, image/cell-task
rebuild and forward/stable reverse CSR. No rigid-body transform is timed.

| Device/type | Geometry | CSR before → after M/s | Complete before → after M/s | Captured after M/s | Retained MiB |
|---|---|---:|---:|---:|---:|
| CPU FP32 | 2D | 2.594 → 2.716 | 1.714 → 1.819 | — | 15.48 |
| CPU FP64 | 2D | 2.742 → 2.784 | 1.816 → 1.816 | — | 19.06 |
| CPU FP32 | 3D | 1.289 → 1.254 | 0.845 → 0.835 | — | 26.84 |
| CPU FP64 | 3D | 1.280 → 1.278 | 0.840 → 0.840 | — | 30.56 |
| CUDA FP32 | 2D | 1698.478 → 1702.613 | 722.690 → 746.608 | 810.699 | 229.10 |
| CUDA FP64 | 2D | 1362.932 → 1358.219 | 661.499 → 667.210 | 675.955 | 282.24 |
| CUDA FP32 | 3D | 1197.611 → 1213.476 | 632.154 → 651.666 | 686.179 | 248.08 |
| CUDA FP64 | 3D | 919.181 → 915.307 | 521.518 → 519.552 | 525.908 | 308.99 |

Retained storage includes geometry, search, adjacency, Core producer and input
coordinates. Storage/launch counts match before/after; every stage audit reports
zero allocations, allocator calls, readbacks or synchronization. Largest complete
calls issue 63–64 CPU / 109–110 CUDA launches and 14 device copies. GPU scaling
uses 65536/262144/1048576 queries; complete rates still rise at the largest size,
so these are achieved rates, not a plateau or isolated peak. Small paired changes
are not evidence of a statistically established speedup.

CPU 3D complete at 0.835/0.840 M/s remains suspicious: 884736 cell tasks serve
43008 actual interactions. Instrumented task publication costs about 10.2 ms,
count 10.4–10.6 ms and fill 11.4–11.5 ms. The task/empty-cell work dominates;
there is no integration in this timing. This remains a measured bottleneck.
