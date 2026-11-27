# FluxBridge device preparation and search

**F2 preparation/search gate closed for the inputs and frame domain below.** Same-layout coordinate/domain updates,
ordinary periodic candidates and body-local rigid frames have CPU/CUDA checks in
FP32/FP64. Preparation/search covers 2D triangles and 3D tetrahedra/surface
triangles; analytic actions remain 2D only. No per-element pose updater remains.
The current [frame/wall contract](fluxbridge-frames.md) also covers domain-spanning
periodic wall tiles, rank-two tensor transforms and world body loads. The
artificial extreme probes reviewed in HANDOFF are not acceptance requirements.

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

## Explicit geometry and frame updates

`geometry.update_device(vertices)` snapshots same-layout coordinates and rebuilds
geometry preparation in the existing arrays. Use it for changed local geometry;
its dependent search and polynomial coefficients then require explicit refresh.
Rigid motion uses the existing Scene convention: keep geometry in a body's local
frame, and transform queries into that frame. FluxBridge does not import Scene.

```python
# All arrays already have the selected dtype/device. One search per body shares
# the same world particle hash with searches for other bodies.
search = DeviceSearch(
    local_geometry, particle_grid=grid, cell_width=slots.hCell,
    support_bound=slots.radius, cell_capacity=cell_capacity,
    device=local_geometry.device, frame=(center, rotation),
    # Supply periodic=slots.periodicT and image_capacity for periodic domains.
)
# Existing planar Scene.Pose may pack prepared device cosine/sine inputs:
pose.copy_frame_device(center, rotation, pose_status)
search.update_frame_device(center, rotation)
search.local_queries_device(world_positions, out=local_queries, status=status)
batch.update_device(local_queries, supports)
```

`center: (D,)` and `rotation: (D,D)` are typed Warp arrays. The search owns their
snapshots. `Scene.Pose.copy_frame_device` accepts its existing device `center`
and prepared `cs=(cosine,sine)` (Warp arrays or zero-copy Torch views). It requires
no host angle/trigonometry or numerical Torch calls. Scene's adapter is planar;
3D callers supply their existing typed proper rotation directly. Invalid or
nonfinite frames reject on device; metadata mismatches reject before work.

`local_queries` is a caller-owned selected-type Warp vec3 array `(N,)`; its z
component is zero in 2D. `status`/`pose_status` are separate int32 `(1,)` arrays.
The query conversion is `R^T (world-center)`, with Core's existing minimum-image
displacement on periodic axes. Coefficients, requests, velocities, velocity
gradients, resistance tensors and action outputs all remain in the geometry
frame. No implicit physical-field rotation or output assembly is introduced.
Use `search.vectors_to_local_device(values, out=..., status=...)` and
`vectors_to_world_device` for explicit vector conversions into caller-owned
scalar `(N,D)` arrays. Rank-two tensor conversions and world body-load reduction use the same frame;
see [their explicit contracts](fluxbridge-frames.md). No solver or general F4
qualification is installed.

Frame updates rebuild world AABBs and cell/image tasks from local bounds. They
leave local vertices, facets, conditioning, origins and field/material bases
unchanged. Added retained storage is two vec3 bounds per element plus D+D²
frame scalars, never per-interaction pose or moment storage. No world vertex
snapshot is manufactured. Old adjacency/results become stale even on graph
replay; old local queries must be recomputed before adjacency can recover.
Multiple searches share one world hash while keeping independent body frames.

Updates follow explicit stream order:

1. Change local geometry if needed; refresh its geometry-dependent coefficients.
   For rigid motion, pack/update only the body frame. Update the Core producer
   when particles or its domain change.
2. Rebuild search after geometry/domain/cell/support changes. A frame update
   already rebuilds that search. Particle-only changes reuse element tasks.
3. Convert world queries for framed searches; update adjacency/batches and run
   the requested action. Unframed searches consume world coordinates directly.

Geometry/search/compiled-coefficient dependencies use device generations, also
on graph replay. Search rebuild alone cannot validate old coefficients. Stale
consumers gate with status 7 and NaNs; the adjacency diagnostic also checks its
saved search generation. Topology, layout or borrowed-buffer address changes
require new dependent objects and captured graphs. Explicit `check()` and
readback diagnostics synchronize; warmed execution does not.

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
filters candidates. As in `Scene.Periodic.checkSupport`, the support bound must
be strictly below half every periodic extent. Oversized supports invalidate the
search on device; valid parameter updates recover in the same storage. Period
lengths need not be integer multiples of cell width. Producer and consumer call
Core's existing `project_mod`, now source-typed for FP32/FP64 and preserving
already-in-domain coordinates verbatim. Candidate distance uses `query - shift`
against original bounds, matching integration's coordinate order. No alternate
coordinate representation, precision conversion or iterative evaluation is used.

For unframed search, an interaction contains a query, original element and
physical image translation `shift`; integration uses `query - shift`. Forward
rows sort by element, then lexicographic shift; reverse rows are stable.

Framed search keeps the nearest-centre query coordinates and converts each
element-image translation into that query's body frame. Compact interactions
retain zero effective shift; domain-spanning source tiles retain nonzero local
shifts where needed. The compact body-size rejection is removed. Supply one
source tile per period, not overlapping preduplicated copies. Mixed periodic
axes are respected; x-periodic top/bottom channel walls do not acquire y images.
[Independent channel checks and world load conventions](fluxbridge-frames.md)
cover seam crossings, proper rotations, moving tiles and graph replay.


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


## Initial body-local frame comparison (historical source)

Measured preparation/search sources are frozen under
[/tmp/f2-frames/final-evidence](/tmp/f2-frames/final-evidence/summary.md);
the source/receipt manifest, command lists, validation sources and raw samples
are adjacent. Boundaries runtime SHA256 is
`43ee466bf74de7f98f17df26054791a443588e2a785f6e20c439ade340e384c4`;
Core runtime SHA256 is
`4f629491de400fdf203e50589f7a86b8f941457cfcc17b90c824c3d0347e2ce3`.
This is the continuation after checkpoints db8e1b6/dcb14a7, not native evidence.
The only post-measurement runtime change adds the preallocation rejection of
framed body-load construction, which the F2 timings never call; no compiled
kernel changes. Its exact patch/snapshot and 160 passing CPU/CUDA frame/body-load
regressions are in the same evidence directory. Final Boundaries runtime SHA256:
`852e7b3afcb0f297aabcf048c1b568f16105aae632f83949822aa9d5bf1f499c`.

The maintained benchmark is `scripts/bench/fluxbridge_search_foundation.py`.
Compare `--frame world` and `--frame local`, with `--periodic`, E=4096,
support=1 and a proper 90-degree rotation. Both modes use identical world
particles, 1/8 empty rows and exact matched forward/reverse candidates. A right
angle makes world/local AABB work identical; arbitrary rotations are checked by
independent accuracy tests. CPU N=3072/12288/49152; CUDA
N=65536/262144/1048576. Nine repetitions; CPU and CUDA measured serially.
Largest I is 43,008 CPU / 917,504 CUDA. Rates below count actual interactions,
millions/s. CUDA events and complete wall timing are reported separately.

| Device/type | Dim | World rebuild wall M/s | Local frame wall M/s | Local CUDA event M/s | Local captured event M/s | Local CSR M/s | Retained world/local MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU FP32 | 2 | 1.807 | 1.821 | — | — | 2.814 | 16.60/16.70 |
| CPU FP64 | 2 | 1.812 | 1.764 | — | — | 2.702 | 21.31/21.49 |
| CPU FP32 | 3 | 0.854 | 0.860 | — | — | 1.325 | 28.15/28.25 |
| CPU FP64 | 3 | 0.852 | 0.848 | — | — | 1.310 | 33.18/33.37 |
| CUDA FP32 | 2 | 725.333 | 628.470 | 705.373 | 802.957 | 1686.787 | 253.10/253.19 |
| CUDA FP64 | 2 | 598.865 | 553.129 | 597.994 | 657.057 | 1346.293 | 330.24/330.43 |
| CUDA FP32 | 3 | 629.673 | 599.343 | 601.708 | 664.011 | 1250.305 | 276.08/276.18 |
| CUDA FP64 | 3 | 519.671 | 482.354 | 488.150 | 516.110 | 940.436 | 364.99/365.18 |

The world control starts from already supplied device world vertices; it does
not include generating those vertices for a changed rigid pose. The structured
fixture repeats query locations per element as N increases; it is a matched
search-throughput workload, not a measured production SPH occupancy distribution.
No numerical policy or new design requirement is derived from that fixture.

Local frame updates are slower on CUDA in this preparation/search comparison:
about 4–10% by device events, and 5–13% by complete wall time. They preserve local
geometry/bases/material coefficients; this benchmark does **not** time rebuilding
those coefficients and establishes no whole-material speedup. It also does not
measure analytic integration. The earlier billions/s CSR rates remain present:
1.687/1.346 billion/s for 2D FP32/FP64, and 1.250/0.940 billion/s for 3D.

| Device/type | Dim | Frame update M/s | Core producer M/s | Query conversion M/s | CSR M/s |
|---|---:|---:|---:|---:|---:|
| CPU FP32 | 2 | 15.499 | 8.912 | 96.257 | 2.814 |
| CPU FP64 | 2 | 14.579 | 8.539 | 94.805 | 2.702 |
| CPU FP32 | 3 | 3.767 | 8.338 | 75.610 | 1.325 |
| CPU FP64 | 3 | 3.748 | 8.298 | 78.884 | 1.310 |
| CUDA FP32 | 2 | 3865.193 | 1530.234 | 14145.041 | 1686.787 |
| CUDA FP64 | 2 | 3760.262 | 1467.875 | 9278.964 | 1346.293 |
| CUDA FP32 | 3 | 3769.655 | 1557.753 | 14180.020 | 1250.305 |
| CUDA FP64 | 3 | 3612.448 | 1358.605 | 8505.488 | 940.436 |

Stage rates use the same interaction count to normalize costs; the frame update
itself works on E elements, not I pairs. GPU complete local event scaling is:

- 2D float32: 51.4 → 207.5 → 705.4 M/s.
- 2D float64: 53.1 → 208.6 → 598.0 M/s.
- 3D float32: 48.4 → 183.5 → 601.7 M/s.
- 3D float64: 46.7 → 179.6 → 488.2 M/s.

The largest GPU run is still faster than the smaller runs; no plateau or peak
throughput is claimed. CPU 3D is suspiciously below one million/s: 884,736 live
cell tasks for 43,008 interactions take about 50 ms complete. Frame/search
rebuild costs 11.4–11.5 ms, Core producer 5.2 ms, local query conversion
0.55–0.57 ms and CSR 32.5–32.8 ms. Instrumented task publication/count/fill each
cost about 10–11.5 ms. This is cell-task enumeration/traversal cost, not a host
numerical fallback. Its optimization remains F5.

The frame path retains only 96 KiB FP32 / 192 KiB FP64 extra element bounds at
E=4096, plus 6 (2D) or 12 (3D) frame scalars. Caller-owned local queries occupy
12N/24N bytes; those and all producer/search/adjacency/reference/input allocations
are included above. Each retained body batch has its own N-query snapshot/CSR;
sharing the world hash does not eliminate that per-batch storage. Bounded
multi-body streaming and whole-driver peak memory remain F4/F6 work. No per-pair
pose/moment scratch was added. CPU complete uses 67 launches instead of 63–64;
CUDA uses 113 instead of 109–110, and device copies increase from 14 to 17.
Every measured warm stage and complete call records zero allocation, readback
and synchronization calls. Graph replay is checked independently.

Nsight Compute 2026.3, N=262144, E=4096, separate profiled runs:

| Dim/type | Bounds regs/occupancy % | Query regs/occupancy % | Verify regs/occupancy % | Local load/store sectors |
|---|---:|---:|---:|---:|
| 2D float32 | 33/16.62 | 29/85.99 | 40/86.37 | 0/0 in all three |
| 2D float64 | 38/16.54 | 38/71.05 | 42/67.97 | 0/0 in all three |
| 3D float32 | 40/16.61 | 40/87.13 | 40/85.38 | 0/0 in all three |
| 3D float64 | 54/16.52 | 40/69.90 | 48/66.50 | 0/0 in all three |

The bounds kernel has only 16 blocks, explaining its roughly 16.5% occupancy.
Zero measured local traffic is confined to these profiled F2 kernels; it makes
no register/spill claim for material integration or other kernels.

Acceptance evidence: 174 F2 frame/search tests pass inside the final broader
CPU/CUDA run (348 pass, two unchanged strict P3 FP32 product failures).
Independent candidate/reverse rows are exact; refined area oracles check
density/gradient, P1 fields, point/affine force/reaction/power/gradient loads and
work at unchanged 1e-5 FP32 / 1e-10 FP64 budgets. Core typed slots pass 24 tests.
Both emitted-code audits compile 175 modules with zero opposite-precision
instructions; source checks cover 63 F1 and 33 F2 definitions, including Core
and the Scene Pose adapter. The excluded historical provider-compatibility test
still fails on its removed FieldPlan/native bridge import; that bridge was not
repaired. This historical source predates spanning-wall image handling and tensor/world
body-load conversions. [Current qualification and measured complete actions](fluxbridge-frames.md)
supersede those restrictions. F3 products, F5 material scratch and F6 whole-path/
peak-memory requirements remain separate open gates.
