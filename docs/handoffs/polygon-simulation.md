# Polygon boundary simulation path

`PolygonEvaluator` adds a persistent 2D particle–edge path alongside the
triangle/tet `SolidEvaluator`. It supports simple nonconvex polygons, disjoint
holes, and exterior domain walls. No triangulation or finite wall thickness is
required. The output labels and cached pressure contractions match `SolidStep`.
No warpSPH provider dispatch or fluid boundary condition has been changed.

## Rectangle domain and arbitrary polygon usage

```python
import warp as wp
from warpSPHBoundaries.fluxbridge import PolygonEvaluator

# Fluid inside this rectangle; solid outside it.
wall = PolygonEvaluator.box((0., 0.), (2., 1.), solid='outside',
                            device='cpu', kernel='w2', bundle='lean')
step = wall.simulation(query_count=2, pair_capacity=8)
x = wp.array([[.1, .1], [1., .5]], dtype=wp.vec2d, device='cpu')
h = wp.array([.3, .3], dtype=wp.float64, device='cpu')
step.update(x, h)
step.check()                       # explicit synchronizing diagnostic
moments = step.aggregate            # [channel, particle], mutable device array

coefficient = wp.ones(2, dtype=wp.float64, device='cpu')
gradient = wp.zeros(2, dtype=wp.vec2d, device='cpu')
term = step.contract(coefficient, gradient)  # coefficient*G + Cov@gradient
```

`PolygonEvaluator(points, holes=(hole_points, ...), solid='inside', ...)` accepts
`[V,2]` loops. Input winding is normalized so solid is always on the left of
each directed edge. Holes must be disjoint and lie inside the outer loop. All
loops must be simple and mutually nonintersecting; intersection/nesting checks
are a caller contract. Duplicate closing vertices should be omitted. Geometry
is frozen and prepared once; rebuild after moving/deforming a mesh.

C2/C4 and all five solid bundles are available: `density`, `pressure`, `lean`,
`wcsph`, `wcsph_extended`. `lean` caches lambda/G/Cov for incompressible solves.
The physical units, Cov order and `lap` convention match the
[solid kernel handoff](solid-simplex-wcsph.md). Native fp64 is the default.
`precision='float32'` expects vec2f positions/float32 supports and rounds geometry
to fp32 before preparation; edge flux uses protected two-float arithmetic.
Search, orientation predicates and row assembly use fp64 in both modes. This
polygon pipeline is therefore not an all-fp32 path. Input coordinate precision
still limits translated or very small geometry.

For Torch input, use `wp.from_torch(positions, dtype=wp.vec2d)` and
`wp.from_torch(supports)` (or vec2f/float32). Reuse the resulting views with
in-place updates and the appropriate stream ordering. There is no per-update
host conversion, fingerprint, pair-coordinate expansion or Warp-array allocation.
Array addresses and particle count/capacity remain fixed for graph replay.
CUDA capture requires warmup; its conditional test has not run on this CPU-only
host. Separate workspaces are required for concurrent streams or snapshots.

## Compact flux plus solid indicator

The density identity is

```
lambda(x) = solid_indicator(x) + sum(compact_edge_correction(x, edge, h)).
```

The full exterior angular flux is replaced by the solid indicator, so distant
edges can be pruned. The new kernel reuses the straight-edge recurrence from
the solid-triangle generator with this explicit change. It does not prune faces
from the existing regular-flux triangle/tet kernels.

The indicator also contributes to the diagonal of Cov. Full support inside the
solid gives lambda=1, G=0, Cov=identity; full support in fluid gives zeros.
Other supplied bundle channels have zero full-support corrections. The same
particle–edge topology serves all channels, with only the live segment portion
integrated inside the support.

If the entire polygon bounding box fits strictly inside a particle's support,
the kernel uses the **unsplit regular flux** and adds only the background
contribution. This avoids forming `1 - nearly 1` for a small contained solid.
It works for holes and exterior complements too. Tests include squares as small
as 1e-6 times the support. Small higher moments can still have poor relative
accuracy when their true value approaches zero; these tests bound absolute
roundoff relative to mass. This is not a universal conditioning/error guarantee
for arbitrary slender polygons or sub-resolution input.

## Search and classification

Static preparation stores edge endpoints, tangents, normals, corner solid-angle
fractions, a conservative fp32 BVH, y-bin crossing lists and a uniform cell
classification cache. BVH boxes are outward-rounded relative to a local origin;
segment geometry and classification predicates use fp64.

Per update:

1. Snapshot and validate particle positions and positive supports on device.
2. Traverse the BVH per particle, with a normalized point–segment distance test.
   Count only segments within support, including a conservative roundoff margin.
3. Scan counts into CSR offsets; reject insufficient global capacity on device.
4. Traverse again, fill pairs and heapsort each row by edge ID.
5. Classify the solid at the particle: outside the polygon bounding box use the
   background, in edge-free cells use cached winding, otherwise use crossings
   from that y-bin. Exact boundary placements use 1/2 on edge interiors and the
   precomputed solid-angle fraction at vertices, including holes/reflex corners.
6. Evaluate live edge corrections and assemble moments deterministically in CSR
   order, without floating-point atomics.

The normal-distance sign and indicator use the same support-normalized,
separately rounded cross-product predicate. This prevents mismatched jumps at
collinear and near-boundary placements. Corner classification does not require
a full scan of the polygon. Cell occupancy uses conservative edge bounding
boxes; the cache is independent of the support radius and remains reusable as
supports change. Degenerate, collinear-edge and extreme coordinate inputs can
still be limited by the documented floating-point predicate, rather than an
exact adaptive orientation test.

`wall.adjacency(N, capacity)` exposes the search/classification workspace without
flux evaluation. Its `query` and `element` arrays are particle/edge indices,
`offsets` is int64 CSR, and `indicator` holds fp64 solid fractions. Only the first
`offsets[N]` entries are live. `contained` marks the bounding-box containment
branch. Adjacency storage is approximately `60*N + 8*capacity + 20` bytes;
`array_bytes` reports actual array capacity. Static geometry and flux/cache
buffers are additional; BVH internal allocations are not included. Static and
workspace array budgets are checked against 1 GiB separately.

### Caller-supplied classification

```python
# Caller already knows classification at the CURRENT positions:
solid_fraction = wp.array([0., 0.], dtype=wp.float64, device='cpu')
step.update(x, h, indicator=solid_fraction)
```

This bypasses winding/cell lookup while retaining input validation and the
containment check. Supply the solid fraction, not the fluid fraction. It must
be in [0,1]: 0/1 away from the boundary, 1/2 on a straight edge and the solid-angle
fraction at a vertex. Fractions are snapshotted into workspace storage. Changing
positions or supplying stale/incorrect classification is the caller's
responsibility; range checks cannot detect a wrong but finite indicator.

Status is 0 on success, 3 on pair-capacity overflow and 4 on invalid particle
input or supplied indicator. Failed updates skip flux and zero aggregates;
subsequent contractions also return zeros. These are failure outputs, not a
valid wall solve. Consumers must gate on status or call `check()` at an explicit
synchronization point. `check()` reports required capacity on overflow; recreate
the workspace and repeat the update. Tail capacity is unspecified and must not
be consumed. A successful update after failure recovers normally.

Geometry moments remain valid through pressure iterations, even as coefficients
and MLS gradients change. Rebuild after particle motion, support changes or
reordering; solver density/diagonal/preconditioner quantities have their own
invalidation rules described in the [simulation handoff](solid-simplex-simulation.md).

Periodic images are not implemented for this polygon path. Tiling exterior
complements by addition would double-count the background, so that extension
needs an explicit periodic topology/background contract. Body transforms,
body IDs/reaction scatter and the consuming warpSPH provider adapter also remain
outstanding.

## Verification and benchmark

```bash
python -m pytest tests/fluxbridge/test_polygon_step.py -q
python scripts/bench/polygon_step_bench.py --edges 2048 --device cpu
python scripts/bench/polygon_step_bench.py --shape rectangle --solid outside
# On a GPU host, repeat --device cuda:0 with both precisions.
```

Tests compare complete moments against Scene's edge formulation and independent
whole-triangle flux for rectangles. They exercise concavity, holes, exterior
complements, boundary/corner fractions, translations, motion, varying supports,
all bundles, both kernels/precisions, contained tiny solids, supplied indicators,
exact segment selection, overflow/recovery and no hot-path allocation/readback.
A conditional CUDA capture/replay test covers moved classification.

The benchmark reports raw synchronized wall-clock samples, static/workspace
array bytes, selected pairs, indexed versus supplied classification, and cached
contraction time. Setup, uploads, capacity sizing, compilation and validation
are excluded from measured stages. Output can be saved with `--output path.json`.
These measure this library stage, not a fluid solve or an established GPU speedup.

Initial CPU medians (2026-10-27, Warp 1.17.0, C2 fp64 lean, 4096 particles,
supports 0.02–0.04, five samples) were:

| boundary | selected / possible pairs | adjacency + indicator | full update | supplied indicator update | cached contraction |
|---|---:|---:|---:|---:|---:|
| 2048-edge regular polygon | 4257 / 8388608 | 0.73 ms | 1.07 ms | 0.99 ms | 0.019 ms |
| rectangle exterior | 338 / 16384 | 0.38 ms | 0.54 ms | 0.48 ms | 0.019 ms |

The polygon used 1928 cached edge-free cells out of 2116 and approximately
1.10 MB of workspace plus 0.51 MB of static arrays. These figures show the local
work selected by the search; the possible-pair count is not a measured exhaustive
baseline or a speedup ratio. CUDA execution/capture remains unverified because
no CUDA-capable device was available on this host.
