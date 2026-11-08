# Solid-simplex adjacency and simulation-stage cache

`DeviceSearch.workspace()` and `SolidEvaluator.simulation()` provide the first
moving-particle path for the filled-triangle/tet flux kernels. Particle inputs,
CSR construction, evaluation and assembly stay on the selected Warp device.
Static geometry and all workspace arrays are reused. This is preparation for a
warpSPH adapter; no solver dispatch or boundary condition has been changed.

For general 2D polygons and rectangular exterior domain walls, the separate
[polygon simulation path](polygon-simulation.md) uses compact particle–edge CSR
plus a solid indicator, with the same moment layout and pressure contractions.

## Use from a simulation loop

```python
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import SolidEvaluator

vertices = np.array([[[-2., -1.], [2., -1.], [2., 0.]],
                     [[-2., -1.], [2., 0.], [-2., 0.]]])
evaluator = SolidEvaluator(vertices, device='cpu', kernel='w2',
                           precision='float64', bundle='lean')
step = evaluator.simulation(query_count=2, pair_capacity=16)
x = wp.array([[0., .1], [.25, .2]], dtype=wp.vec2d, device='cpu')
h = wp.array([.5, .5], dtype=wp.float64, device='cpu')

# Once per new particle position/support snapshot:
step.update(x, h)
step.check()                    # explicit synchronization: diagnosis/setup only
moments = step.aggregate         # [channel, particle], owned device buffer
print(step.labels)              # lambda, Gx, Gy, Covxx, Covxy, Covyy

# Repeated solver iterations at these positions: no search or flux evaluation.
coefficient = wp.ones(2, dtype=wp.float64, device='cpu')
gradient = wp.zeros(2, dtype=wp.vec2d, device='cpu')
raw_wall_term = step.contract(coefficient, gradient)  # coefficient*G + Cov@gradient
# The returned device buffer is overwritten by the next contract() call.
```

Tets use `[E,4,3]` geometry and vec3 particle inputs; filled 2D triangles use
`[E,3,2]` and vec2 inputs. Use `wp.vec2f`/`vec3f` and float32 supports for
`precision='float32'`. Input arrays are contiguous, one-dimensional Warp arrays
of vectors/scalars, with a fixed query count. A Torch consumer can pass
`wp.from_torch(positions, dtype=wp.vec2d)` (or the matching vector type) and
`wp.from_torch(supports)` without copying; the tensor dtype/device must match.
Inputs are snapshotted on device before traversal. Update the original arrays
in place before graph replay. Separate workspaces are required for concurrent
streams/snapshots; the BVH and prepared geometry can be shared read-only.

`periods=(Lx,Ly,...)` is fixed when allocating the workspace; zero denotes a
nonperiodic axis. Multiple periodic images are included when supports span
more than a cell. Support is the compact kernel radius and can vary per
particle and per update. Geometry is static: mesh movement/deformation requires
a new evaluator/BVH, not just a workspace update.

## Adjacency algorithm and validity

1. Snapshot device positions/supports, validating finite positions and positive
   support radii without a host read. Pad the search coordinates to vec3d.
2. Enumerate periodic image ranges, using the existing checked image bounds.
3. Traverse the static, outward-rounded fp32 BVH once per query/image; filter
   with fp64 ball/AABB distance. Count whole elements, including elements that
   contain the support even when every face lies outside it.
4. Exclusive scan int64 counts into CSR offsets. Compare the total with the
   preallocated **global pair capacity** on device.
5. Traverse again, fill pairs, and heapsort each row by `(element,image)`.
   Ordering agrees with the host reference, independent of BVH traversal order.
   Sorting costs O(sum k_i log k_i), with no global sort of padded storage.
6. Evaluate each live pair directly from the query snapshot and periodic shift,
   then sum channels in CSR row order without floating-point atomics.

The search is conservative: it admits AABB false positives. It never removes
individual simplex faces; the regular-flux cancellation requires the complete
selected element. Search also works for `Geometry(..., measure='surface')`
triangles in 3D and whole closed-skin elements, but `SolidStep` evaluates only
filled 2D triangles and filled 3D tets. Volume aggregation sums solids rather
than computing their union; mesh interiors must be disjoint.

There are O(N+P_capacity) persistent arrays and no query-sized host CSR,
fingerprints, host input conversion, or pair-coordinate expansion per update.
After warmup, the Python update path creates no Warp arrays and performs no
readback. Warp supplies the prefix-scan implementation/scratch management.
Flux evaluation launches over capacity with an early live-prefix guard; choose
headroom with care rather than allocating N times the entire mesh size.
`array_bytes` reports workspace arrays; shared geometry/BVH storage is extra.
The workspace enforces a 1 GiB array budget and int32 query/element/pair-index
limits; offsets and ordering keys use int64. Each query admits at most 4096
periodic images, matching `DeviceSearch.prepare()`.

Only the prefix `adjacency.offsets[N]` of `query`, `element`, `shift` and `pairs`
is meaningful, and only when `status[0] == 0`. Trailing capacity is unspecified.
Offsets contain the **required** pair count even on capacity overflow. Every
update resets status; invalid input or overflow skips all pair evaluation and
zeros the aggregate. A subsequent successful update recovers normally.

| status | meaning |
|---:|---|
| 0 | valid complete snapshot |
| 1 | periodic image integer range exceeded |
| 2 | too many periodic images |
| 3 | insufficient pair capacity |
| 4 | nonfinite position/support or nonpositive support |

`check()` is an explicit synchronizing diagnostic. It raises on failure and
reports required capacity on overflow. Outside a capture, recreate the workspace
with more capacity and repeat the update. A solver integrating this path must
propagate device status into its own failure/step-acceptance mechanism, or check
at a suitable synchronization point. A zero aggregate on failure is **not**
a valid wall solve. No automatic resizing or silent truncation occurs. Direct
CSR consumers must gate reads on status, just as the supplied evaluator does.

## Precomputation and incompressible solve lifetime

The implementation follows the separation used in warpSPH's
`modules/analyticBoundary/wallTerms.py`: `evaluateWall` caches provider integrals;
`wallDensity`, `wallDivergence`, `wallAlphaCorrection` and
`wallPressureAccelerationOmni` consume them. In particular the MLS pressure
term contracts the changing pressure gradient against cached Cov. Existing
solver closures retain responsibility for density factors, clamping, wall mass,
kinematics, BC policies, reaction and viscosity conventions.

| lifetime | compute/cache | invalidation |
|---|---|---|
| static mesh | vertices, normals, edge tangents/conormals, protected fp32 residuals, element boxes, BVH | geometry or precision changes |
| position/support stage | adjacency, lambda/G/Cov; lap/m1/cover if requested by the bundle | particle motion, support change, reordering, geometry change |
| pressure-solve setup (consumer) | wall density contribution; wall contribution to diagonal/preconditioner; gravity/body acceleration contractions | dependent density, fluid gradient sum, gravity/kinematics or stage changes |
| pressure iteration | pressure coefficients and optionally pressure gradient, contracted with G/Cov | recompute for each iterate |

`bundle='lean'` stores only lambda/G/Cov (6 scalars in 2D, 10 in 3D), sufficient
for this pressure path. Use `pressure` for lambda/G only, or the WCSPH bundles
when viscosity/other moments are needed. A coefficient-only contraction also
works with the pressure bundle. The full physical signs and density factors
are intentionally supplied by the consuming solver. There is no implicit
position-version detection: `update()` is the explicit cache invalidation
boundary. Changing pressure/velocity alone does not invalidate geometry moments.
Changing density can invalidate a solver diagonal while leaving those moments
valid. Outputs are mutable device views, not retained historical snapshots.

The current implementation rebuilds adjacency on every explicit update. A later
Verlet/skin list could amortize search until displacement plus support growth
uses the skin, but **flux integrals must still be recomputed at moved positions**.
Body-local transforms/refits, body IDs/reaction scatter, complement regions and
a 3D BoundaryProvider contract remain adapter work. Physical `lap` units and
other first-trial limits are in [the WCSPH handoff](solid-simplex-wcsph.md).

## Verification and timing

```bash
python -m pytest tests/fluxbridge/test_device_adjacency.py tests/fluxbridge/test_solid_step.py -q
python scripts/bench/solid_step_bench.py --device cpu --dimension 2 --cells 24
python scripts/bench/solid_step_bench.py --device cpu --dimension 3 --cells 12
# GPU machine: repeat with --device cuda:0, and --precision float32/float64.
```

Tests compare complete CSR and cached moments against the existing host path,
including periodic images, per-particle supports, motion/reordering, containment,
touching, slivers, large translations, empty inputs, invalid inputs and overflow
recovery. They verify all solid bundles, C2/C4, both precisions, repeated
contractions, persistent addresses and no hot-path array allocation/readback.
A conditional CUDA test covers capture/replay, moved particles and overflow.

Initial CPU samples on 2026-10-27, Warp 1.17.0, C2 fp64 lean, 4096 particles in
front of a disjoint simplex slab (five synchronized wall-clock samples, medians):

| mesh | elements | live pairs | adjacency | full update | cached contraction | previous full stage |
|---|---:|---:|---:|---:|---:|---:|
| triangles | 192 | 37016 | 1.81 ms | 5.11 ms | 0.019 ms | 7.35 ms |
| tets | 1728 | 123420 | 7.40 ms | 90.40 ms | 0.021 ms | 96.99 ms |

The previous stage includes device BVH search, host CSR readback, input expansion,
upload and evaluation/assembly, with host particle inputs already available.
Capacity is 1.25 times the diagnostic pair count plus N (50366/158371 slots).
Workspace arrays occupy 5.15/19.92 MB respectively, excluding shared static
geometry and BVH internals. Upload, compilation, initial capacity sizing and
validation are excluded from steady-state times. The script emits raw samples
and optional JSON (`--output`). These are workload-specific CPU observations,
not a GPU speed claim or a fluid-solver result. CUDA execution/capture could not
be verified on this host because no CUDA-capable device was available. Tet flux
integration dominates this case; eliminating search overhead alone has a
limited effect on its full update time.
