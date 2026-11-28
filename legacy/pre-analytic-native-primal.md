> Historical snapshot: superseded by the current Warp analytic plan. Native
> boundary operations and their VJP/JVP are semi-legacy reference code, not
> installed support or a current work queue. Present-tense claims below describe
> the historical implementation only.

# Native boundary primal APIs

> Historical implementation reference. Its boundary execution backend is retired
> under `legacy/retired-runtime/` and is not installed. Use the
> [current FluxBridge contract](../docs/fluxbridge-frontend.md) for supported execution.
> Geometry/data abstractions and mathematical identities remain useful; old
> selectors, fallback rules and qualification claims are not current support.

Consumers use [the FluxBridge frontend](../docs/fluxbridge-frontend.md), with native
execution by default or explicit Warp execution. Direct `native.*` imports in
this document identify maintained implementations and legacy compatibility APIs;
they are not the recommended new consumer path. See
[parked/NATIVE_PORT_PLAN.md](../parked/NATIVE_PORT_PLAN.md) for qualification gates.
Independent fixtures and existing standalone reference tests are reused; raw
measurements and failure diagnostics live outside the checkout.

## Polygon Scene first-order products

The native edge API and fixed-topology polygon Scene now expose first-order
query/support/vertex and rigid-pose VJP/JVP. Wall contraction and polygon contact
retain native primals with Torch algebraic products. Use stable plans in FP32;
raw FP32 monomial automatic derivatives reject explicitly. Geometry changes
rebuild eager surface indices and require graph recapture; changed queries,
supports and rigid poses use the existing replay contract. Conditioned triangle,
disk/box-table and general-solid AD are separate capabilities. Higher derivatives
and changes of discrete branches are outside this contract.

See [the paired delta-SPH report](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_analytic_boundary_ad_2026_11_11.md)
for consumed channels, independent checks, complete restart and exact limits.

Fixed-topology polygon groups use a lazy term-parallel `fused_edge` family on
CUDA, preserving the single-group channel reduction order and live geometry
products. CPU retains the existing per-group schedule after matched one-thread
controls found a small candidate slowdown. [Measured scope and frozen controls](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_edge_group_performance_2026_11_11.md)
cover this small eager square case; pair-term scratch growth, larger scenes and
derivative throughput remain separate performance gates.

High-degree stable CUDA profiles (at least 16 coefficients and 16 nodes) now
evaluate independent quadrature nodes cooperatively, then add valid values in
the original side/panel/node order. Shared workspace is bounded to 512 values
(and their seven local derivative lanes); larger valid plans retain the serial
route. [Primal/Jacobian byte checks, numerical products and measured scope](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_edge_quadrature_performance_2026_11_11.md)
cover w2p5/w4p5 and the actual delta-SPH path. CPU scheduling is unchanged;
FP32 eager whole-step throughput did not improve in the matched square study.

## FP32 nonperiodic polygon-box distance

The native polygon provider routes FP32 BoxRep-only nonperiodic scenes through a
lazy `box_distance` family. Query, center, rotation/captured cos-sin and lo/hi are
live in selected first-order VJP/JVP. The old formula, winning-body/face ties and
normal threshold are retained. Live box lowering uses fresh tensor vertices;
static lowering/cache invalidates on changed bounds. Local distance CUDA graph
replay supports changed query/pose/bounds; full changing-bound aggregate capture
is not qualified. FP64, periodic, table and explicit-surface routes retain their
existing evaluator and raw-FP32 disk/box-table restrictions.

[Independent contracts, retained precision failures and complete-path census](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_box_distance_2026_11_11.md)
record 68 CUDA / 64 installed CPU checks per precision and the measured tank/moving
cost gain. The complete scheme still contains FP64; this local operator needs no
double-precision exception. Higher derivatives/torch.func are outside this scope.

The [typed rigid-frame qualification](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_rigid_frame_2026_11_11.md)
extends this bounded provider route through FP32 binding and shared query/local/
velocity/acceleration fields. `Scene.kinematics(x, dtype=...)` is explicit; its
default remains FP64. Topology/contact and aggregate-output interfaces retain
separate precision contracts; an attached rotation conversion serves contact.

The [aggregate/hydrostatic checkpoint](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_aggregate_2026_11_11.md)
keeps this provider's native contraction outputs in FP32 and removes hydrostatic
round trips. Normal-pressure projection retains its FP64 guard. Identity caches
own keyed inputs; changed forcing/body inputs cannot alias freed tensor IDs.
The report corrects scalar-metadata overcounting and distinguishes tensor dtypes
from hardware instruction metrics. Whole-path FP32 remains open.

[Live body bounds](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_live_bounds_cache_2026_11_11.md)
now track box versions, own keyed inputs and refresh live box/surface reductions
for AD and local capture. Changed bounds rebuild actual provider candidates;
full aggregate replay with changing geometry still requires separate qualification.

## Fused planar rigid frames

`warpSPHBoundaries.native.frame.rigid_frame` returns relative positions, local
positions, rigid velocities and rigid accelerations as four owned `[B,N,2]`
tensors. Inputs are query positions `[N,2]`, centers and live `(cos,sin)` `[B,2]`,
linear velocities `[B,2]`, angular velocities `[B]`, linear accelerations `[B,2]`
and angular accelerations `[B]`, all on the same CPU/CUDA device and in the same
FP32/FP64 dtype. Vector components are contiguous; outer/scalar strides may vary.
The pose owner supplies rotation, so angle/captured-rotation derivatives remain
attached and trigonometric precision policy stays with that owner.

Select `backend='torch'` for the readable parity equations or `backend='native'`
for explicit first-order VJP/JVP. Native errors propagate without AD fallback.
For `r=x-C` and `J(r)=(-r_y,r_x)`, the fields are
`r`, `(c*r_x+s*r_y, c*r_y-s*r_x)`, `V+omega*J(r)` and
`A+alpha*J(r)-(omega*omega)*r`. No periodic image selection occurs in this
operator. It is a planar frame contract, not a 3D pose/geometry implementation.

`Scene.kinematics(x, dtype=...)` uses the bundle only for explicit FP32/FP64
native CUDA frames with no periodic box. It materializes the fields from that
exact query/body evaluation; the existing Scene cache owns input identities and
versions and is disabled during AD/capture. Default FP64, CPU, periodic and other
storage-precision owner paths retain the existing Torch calculations. Body state
changes require the usual fresh `Scene.kinematics` call.

Primal uses one GPU kernel. JVP evaluates primal then tangent in two. VJP evaluates
primal, particle gradients, and deterministic body reductions: three kernels when
a single reduction tile suffices, otherwise four. Requested body gradients use
input-dtype row contributions and tile trees; no floating atomics, paired floats
or wider FP32 accumulator are used. The Warp primal proof is retained externally
and is not a maintained execution path. [Qualification and controls](../../warpSPHDevelopment/core/experiments/native-rigid-frame-fusion/2026-11-13-r1/REPORT.md).

## Solid triangle / tetrahedron bundles

```python
import torch
from warpSPHBoundaries.native import SolidEvaluator

e = SolidEvaluator([[[0., 0.], [1., 0.], [0., 1.]]],
                   kernel='w2', precision='float64', bundle='lean')
# Positions/supports are one entry per explicit simplex pair.
pairs = e.pair_channels([[.2, .2]], [1.], [0])
# Or rebuild whole-simplex CSR and cache geometry moments for new particles.
s = e.simulation(query_count=1, pair_capacity=4)
x = torch.tensor([[.2, .2]], dtype=torch.float64)
h = torch.ones(1, dtype=torch.float64)
s.update(x, h)
s.check()  # explicit synchronization; raises on overflow/invalid geometry
force_integral = s.contract(torch.ones(1, dtype=torch.float64))
```

Use `device='cuda:0'` and tensors on that device for CUDA. Precision is explicit,
independent of process-wide legacy precision. Kernels C2/C4 (`w2`/`w4`), dimension
2 triangles / dimension 3 tetrahedra, and bundles `density`, `pressure`, `lean`,
`wcsph`, `wcsph_extended` use the existing source generator. The qualified FP32
formulation is protected two-float arithmetic; explicit `conditioning='raw'`
remains an unqualified diagnostic, as in the Warp backend. FP64 uses ordinary
double arithmetic. No protected computation silently promotes to device FP64;
search/snapshot/periodic shifts intentionally use FP64, like the reference.

Outputs are `[channel, pair/query]`, with labels exposed by `.labels`:
occupancy, physical `G` (length^-1), symmetric `Cov`, optional physical
Laplacian (length^-2), first moment (length), and cover (length^dimension).
No solver-specific density, BC or Laplacian normalization factor is applied.
Cached contraction computes `coefficient * G + Cov @ gradient` in physical units.

Static geometry is prepared once and rounded consistently with the selected
precision. Geometry changes require a new evaluator. The native BVH selects
complete simplices conservatively; every selected face contributes. Overlapping
solids sum rather than form a union. Native CSR is ordered by element then
periodic image. Bounded nonperiodic CUDA meshes use an outward-FP32 tiled
broadphase followed by the unchanged exact FP64 acceptance test; larger or
periodic meshes and CPU retain the BVH. Positive finite supports are mandatory; zero period means a
nonperiodic axis, and at most 4096 images are accepted per query.

A workspace owns one mutable snapshot. Rebuild after query/support changes or
particle reordering. Arrays retain their addresses; only the live CSR prefix is
meaningful. Capacity overflow or invalid input zeros the aggregate and cached
contraction. These zeros are invalid outputs: call `check()` outside capture /
timing and inspect the status before use. Separate workspaces are required for
concurrent snapshots/streams. Memory budgets match the 1 GiB standalone limit.
AD inputs are rejected until native backwards are implemented.

Direct eager batches reject capture because validation synchronizes. Persistent
workspace orchestration has no readback or per-step capacity allocation. Actual
CUDA graph replay is qualified for moved inputs, overflow and recovery in
2D/3D FP32/64. Keep the evaluator/workspace alive while replaying its graph.
This standalone gate does not qualify complete legacy Scene graphs.

## Legacy provider subset

`WARPSPHBOUNDARIES_BACKEND=native` selects native edge first/second channels,
grouped edge evaluation, FP64 box-table construction/lookup, and fused row
contractions. The test covers rotated surface and box bodies, complete primal
outputs and repeatability under a launch-rejecting Warp guard. Native edge
parameters, live registry routes and second-moment defaults match the selected
legacy process precision. `m2` retains its SurfaceRep-only restriction.

```python
from warpSPHBoundaries.native import box_tables
b = box_tables('w2', precision='float64')
# Same nine dimensionless channels as the established BoxTables.block.
channels = b.block(x, h, (-1., -1.), (1., 1.))
```

Table grid degree/panels and interpolation formulas are unchanged. FP32 table
construction is explicitly unavailable because interpolation amplifies small
construction-rounding differences beyond the strict gate; FP64 is qualified.
Complete Scene/frontend execution remains a separate gate; standalone operator
families below have their own qualified scopes. Runtime imports for the legacy
provider still load Warp; native standalone arithmetic/planning imports do not.
Installed standalone execution without Warp is independently qualified below.

## Validation and matched measurement

Run `python -m pytest tests/native` in an explicit CPU or CUDA build process,
with a fresh `TORCH_EXTENSIONS_DIR`; see [edge reproduction](../docs/native-edge.md).
CPU/CUDA and FP32/64 are distinct evidence contexts. Numerical budgets remain
those of the existing fixture and standalone suites, including `1e-10` FP64 /
`1e-5` protected FP32 scaled solid error. Source extraction is also checked by
the original solid fixtures and physical-scaling tests.

`native_solid_bench.py` uses `solid_step_bench.py`'s slab, seed 810, support
range, default 4096 particles and 12 cells. Compare adjacency, whole-stage and
cached-contraction scopes separately. It verifies identical live pair counts,
element order, aggregate and contraction before timing. Compilation, upload,
capacity sizing and setup are excluded equally; samples alternate backend order.
FP32 compares the accepted protected implementations on both sides.

```bash
python scripts/bench/native_solid_bench.py --device cpu --dimension 2 \
  --precision float64 --output /tmp/native-solid-2d.json
# Repeat dimension 3 / precision float32 in separate processes.
```

CUDA measurements acquire the shared ACSPH GPU lock and reject live peers.
The documented paused FP64 context may remain resident; its memory footprint
and unchanged CPU activity are recorded. Compilation and CUDA correctness are
not throughput evidence. No fluid-solver speedup is implied by these stage
microbenchmarks. Native local backward passes follow retained fast primals.

The benchmark uses common iteration counts, calibrated in actual batches to
amortize synchronization overhead, and records actual sample durations. Paused
contexts are described in `paused-contexts.json` in the coordination directory
(default `/tmp/warpsph-gpu-coordination`, overridable with
`WARPSPH_GPU_COORDINATION_DIR`). A context is accepted only with matching live
daemon IDs, a fresh paused heartbeat and unchanged simulation progress. CPU
heartbeat ticks alone do not establish GPU simulation activity.

The explicit native Scene route includes fixed-capacity SurfaceRep topology and
indicators. Slot order and winding rules match the Warp reference; box/surface
provider outputs are guarded from initialization through contraction. Warmed fixed
topology supports actual CUDA graph replay on moved queries. DiskArrayRep has
separate FP64 gates below. Warmed polygon Scene aggregate/cone/extreme replay
with changed query/support/rigid pose is qualified by the first-order slice above;
general mixed-geometry Scene capture remains separate.

`native.triangle_channels` implements the established conditioned-triangle rule in
FP64 for cubic and Wendland C2/C4/C6, with the same status/estimate contract and
exhaustion behavior. The selected native legacy SurfaceRep route uses it for
small/sliver triangles, including all twelve moments and variable-support/pose
transforms. Warmed fixed-surface construction, evaluation, moved-state graph
replay and `copy_from` are qualified. Public eager edge calls still reject capture;
the internal Scene route consumes bounded device-produced FixedTopology slots.
Fresh native triangle imports/execution without Warp/Core imports pass separately
from provider launch rejection; installed execution without Warp is independently qualified below.

Selected native `FusedWall.cone_area` and `dir_extreme` execute polygon kernels
in C++/CUDA, always FP64 as in the reference, with existing background handling
and independent geometric budgets. Surface and box paths include dynamic/fixed
adjacency and graph/copy updates. Disk-array contact has separate FP64 gates below.

Native FP64 disk-array slots, packaged table lookup/assembly and closed-form
contact pass CPU parity and existing independent polygon/angular accuracy gates.
Their CUDA paths, actual graph/copy updates and existing independent geometry
gates also pass. `native.disk.disk_channels` imports and executes without Warp/Core; this
is separate from installation. The literal coordinate quotient preserves Warp's
FP32 rounding even in FP64. Native FP32 disk tables explicitly reject execution
because raw high-degree profiles miss existing independent accuracy budgets.

## General analytic DAG batches

```python
from warpSPHBoundaries.native import Evaluator
from warpSPHBoundaries.fluxbridge import Geometry, baseline

e = Evaluator(Geometry([[[0., 0.], [1., 0.], [0., 1.]]], 2),
              baseline(2), precision='float64')
b = e.prepare([[.2, .1]], 1.)
values = b.launch()  # Torch tensor; buffers remain owned by b
```

General polygons, tetrahedra/closed skins and embedded triangle surfaces use
exact analytic plans and native CPU/CUDA execution. Cubic and Wendland C2/C4/C6,
compact/regular routes, degree-nine moments, kernel gradients/Hessians and physical
support scaling reuse existing contracts and independent fixtures. Precision is
`float64` (default) or explicit `float32_compensated`; raw FP32 is deferred.
The original storage, sliver/tiny-element and adjacency guards are unchanged.
Host preparation freezes geometry/query/CSR snapshots; `launch()` reuses buffers
and supports warmed CUDA graphs in 2D/3D. `numpy()` explicitly reads back results.
Existing bounded `evaluate_streamed` is supported. Geometry AD remains pending; explicit 2D
conditioned boundary and host-prepared tetrahedral quadrature are qualified below.
No-Warp/Core import/execution and installed execution are independently qualified;
matched general DAG performance remains pending.

`native.DeviceSearch` and `Evaluator(search='device')` perform native count/fill
with FP64 geometry, preserve deterministic periodic ordering and return immutable
frozen host CSR. Preparation explicitly reads back CSR and supports reversed
NumPy snapshots; it preserves the original box-range/resource/error policies.
Both integration precisions, streaming and no-Warp/Core imports/execution pass.
This interface is distinct from the persistent no-readback solid stage.

## Polynomial field primals

```python
from warpSPHBoundaries.native import FieldEvaluator, PolynomialField
field = PolynomialField.basis(e.geometry, degree=2)
f = FieldEvaluator(field, precision='float64', search='device')
values = f.evaluate([[.2, .1]], 1.)
```

P0–P3 simplex fields, exact polynomial products through degree nine and kernel
gradient/Hessian requests retain the original coefficient definitions, scaling
and precision budgets. Fields may be scalar, vector or tensor; surface elements,
discontinuous traces and bounded streaming are qualified. Frozen batches reuse
Torch buffers and support actual 2D/3D CUDA replay in FP64 and paired FP32.
The field model imports independently of Warp; both reference and native backends
use that same pure model. Native field transpose/AD explicitly remains deferred
until matched primal performance qualification. Installed execution without Warp is qualified separately for this covered subset.

## Material forward actions

`native.ResistanceMaterial` and `AffineResistanceMaterial` retain the original
PSD resistance, skeleton/test basis and physical work models. `compile()` freezes
material data; `prepare()` freezes a query/CSR batch. `apply()` reads back a
`DragResult`, while `apply_device()` consumes contiguous selected-dtype Torch
particle arrays and reuses output buffers. Supplied-affine actions return gradient
loads and forcing; they do not reconstruct velocity gradients. Actual mutable-input
2D/3D CUDA replay passes in both precisions. Native local mobility uses compiled
Torch linear algebra in the selected dtype, with the unchanged PSD/input policy.
Bounded material streaming, work/momentum/torque and degree-nine tests pass.
Runtime imports and streamed actions without Warp/Core imports pass separately
from the separately qualified installed no-Warp gate. Solver/meshless adjoints and native
backward APIs remain later; no general/field/material speedup is claimed yet.

## Installation without Warp

Install the standalone native runtime with `pip install '.[native]'`; the
`warp` extra retains the reference Scene/Core dependencies. Backend and numerical
defaults are unchanged. Native JIT needs a C++ compiler and Ninja; CUDA also needs
a matching toolkit. For offline validation with existing dependency files:

```bash
python scripts/validation/native_install_no_warp.py --device cpu --output /tmp/native-installed-cpu
python scripts/validation/native_install_no_warp.py --device cuda:0 --gpu-lock /tmp/warpsph-gpu-coordination/gpu.lock --output /tmp/native-installed-cuda
```

Both gates pass the normal offline resolver, `pip check` and 31 installed
execution groups in Python isolated mode, with no Warp/Core packages or metadata
and no import hooks. The venv shares allowlisted dependency files through explicit
symlinks and has no source/system/user site-package path. Fresh caches compile the
wheel's packaged sources. This qualifies the standalone API subset; legacy
Scene/Core imports and remaining primal routes are separate pending work.

## Reduced plane/sphere/circle/cylinder primals

```python
from warpSPHBoundaries.native import CircleEvaluator, RadialEvaluator
circle = CircleEvaluator(kernel='w4', precision='float64', device='cpu')
values = circle.evaluate([-.2, 0., .2], [.6, .8], 1., radii=.5)
sphere = RadialEvaluator('sphere', kernel='w2', precision='float32_compensated')
values3 = sphere.evaluate(.2, [0., 0., 1.], 1., radii=.7)
```

`CylinderEvaluator` additionally requires `axes=` perpendicular to the radial
normals. `DiskQuadratureEvaluator` exposes the original geometric circle-panel
rule. All accept the original baseline Cartesian moments/kernel derivatives
through combined degree two and subsets. They preserve their per-family defaults,
precision choices, profile coefficients, conditioning and quadrature orders;
circle/cylinder default FP32, radial/disk FP64. Frozen Torch batches own scratch,
support mutable device input replay and launch on the current stream. The native
API is forward-only; it does not expose the Warp device-composable ABI.

CPU/CUDA independent fixture and identity checks pass at the original budgets,
as do all three precisions and actual CUDA graphs. Installed execution without
Warp/Core is independently qualified. These routes do not qualify the separate
FP32 packaged disk/box tables or yet establish reduced-family performance.

## Weighted solid disks

`native.WeightedDiskEvaluator` supports Cartesian moments through degree nine
and kernel derivatives through order two in ordinary FP32/FP64. It preserves the
original host radial geometry, selected-dtype sampling, two-order normalized
comparison and promotion/rejection policy. Preparation computes and checks both
rules; `prepare(...).launch()` reuses the accepted frozen rule. Its reported
quadrature difference is the existing finite convergence check. Frozen CUDA
scratch/replay and streams are qualified. Gradients through the operator remain
deferred; kernel-derivative Requests are primal outputs.

Existing independent FP64 1e-14 and FP32 1e-5 budgets pass on CPU/CUDA. Separate
fresh-process import rejection and real installed-without-Warp gates also pass.
For the focused installation checks use `native_install_no_warp.py --suite weighted`;
`--suite baseline` selects the earlier 31 groups and default `all` runs both.
Weighted periodic disk arrays are qualified below; family-specific performance remains pending.

## Weighted 3D sphere and planar shells

`native.SphereShellEvaluator` retains the original controlled sphere volume rule.
`native.PlanarShellEvaluator('plane' | 'strip', ...)` exposes the explicit 3D shell
route, with `half_widths=` for bands. They support degree-nine moments and second
kernel derivatives in ordinary FP32/FP64, with the original 1e-14 / 1e-5 fixture
budgets, scaling, rules and defaults. Sphere preparation compares two orders and
promotes/rejects as before; planar shells keep their fixed-order API. Their
normalized convergence/fixture evidence is finite, and is not a global error bound.

Frozen batches preserve sample and moment storage and pass actual mutable-geometry
CUDA replay/streams. Fresh import rejection and real installed execution without
Warp/Core pass separately (`native_install_no_warp.py --suite shell`, six groups
on each device). Analytic plane/band support clipping is qualified below; conditioned boundary
routes are qualified below; local backward APIs and performance also
remain pending for these families.

## Additive periodic disk arrays

`native.DiskArrayEvaluator(centres, radii, ..., search='host' | 'device')` supports
`method='circle_quadrature'` (FP64/raw FP32/paired FP32) and
`method='volume_quadrature'` (ordinary FP32/FP64). Geometry, support radius,
periodic image ordering and additive overlap semantics match the reference.
`prepare(..., periods=...)` freezes the native primitive and Kahan CSR reduction;
actual complete CUDA replay/streams pass. Device search still explicitly reads
back frozen CSR during preparation. `evaluate_streamed(..., chunk_size=...)`
preserves the original bounded host driver, accepted rule and metrics.

Independent existing periodic/exhaustive/translation/weighted contracts and same-
input reference parity pass. Full native construction/output rejects Warp launches;
fresh import rejection and real installed-without-Warp execution pass separately.
The focused installation gate is `--suite disks` (five groups on each device).
This provider has no geometric union, effective porous law or native backward API;
family-specific performance remains pending.

## Analytic support-clipped planes and bands

`native.PlanarEvaluator(kind, dimension, ..., method='analytic')` supports
`kind='plane' | 'strip'` in 2D/3D, FP64 and paired FP32, through degree-nine
moments/second kernel derivatives. `half_widths=` supplies band half-thickness.
It preserves the original clipped geometry, face order, cap fan and selected-
precision scaling; native facet coordinates match the reference bit for bit.
Frozen native launch generates per-query facets and clears inactive rows. Actual
mutable-bound CUDA graphs recover inactive rows in both dimensions/precisions.

The original independent 1e-10 / 1e-5 budgets, extreme finite clipping and complete
derivative identities pass, as do shared general/field regressions. Numerical
qualification, launch rejection, fresh import rejection and installed no-Warp
execution are separate gates (`--suite planar`, eight groups per device).
Explicit `method='shell_quadrature'` selects the qualified 3D shell implementation.
Native raw FP32 analytic recurrence remains explicitly unsupported. Conditioned
2D planar routes are qualified below. Family-specific performance and local backwards remain pending.

## Conditioned polygon boundary quadrature and exact rectangles

Use `native.Evaluator(..., method='conditioned_boundary', precision='float32' | 'float64')`
for the existing numerical straight-polygon route. Degree-nine moments, second
kernel derivatives, explicit exterior flux and whole-element rejection retain the
original fixed quadrature rules, selected arithmetic and 1e-10 / 1e-5 budgets.
`FieldEvaluator`, resistance/affine material forward actions, host/device search,
periodicity and streaming support this explicit method. Ordinary FP32 fields keep
ordinary coefficients; no paired storage or FP64 promotion is substituted.
Native transposes/backwards remain deferred. Fresh import rejection and real
installed execution without Warp/Core pass separately from numerical/launch gates.

`native.PlanarEvaluator(..., dimension=2, method='conditioned_boundary')` covers
planes/bands. `native.BoxEvaluator(centres, half_extents, ..., angles=...)` provides
the original exact rotated rectangles and accepts analytic FP64/paired FP32 or
explicit conditioned FP32/FP64. Additive/periodic/field semantics are preserved.
Actual conditioned primitive/field/planar and mutable material graphs pass.
The independent rectangle fixtures, rotation and polynomial fields also pass.
Focused installation scopes are `--suite conditioned` (14 groups per device) and
`--suite boxes` (two). This qualification does not repair the separate FP32
packaged lookup tables or experimental raw-FP32 analytic recurrence. Performance
and local backwards remain separate subsequent gates.

## Host-prepared tetrahedral quadrature

`native.Evaluator(..., method='tet_quadrature', preparation='host')` supports
ordinary FP32/FP64 tetrahedra, degree-nine moments and second kernel derivatives.
It retains the exact profiles, host angular/direct near-plane rules, stored-radius
caches, 256-sample tiles, summation order, bound-query NaNs and physical scaling.
Preparation preserves the original normalized two-rule check/promotion/rejection.
Native polynomial fields also retain the separate compensated product/translation
and physical field convergence check. P0–P3 fields, real cubic affine work/torque,
streaming and actual frozen/material CUDA replay pass at the original budgets.

Numerical qualification, launch rejection, fresh import rejection and real
installed execution without Warp/Core pass separately (`--suite tet`, six groups
per device, including actual native search and replay). Host and native device angular-panel preparation are both qualified. Native
field transpose/backward and family performance remain later gates.

## Qualified native device angular-panel preparation — 8 November 2026

`native.Evaluator(method='tet_quadrature', preparation='device')` now constructs
its angular rules with owned native CPU/CUDA count/scan/fill kernels. The original
24-sector clipping, direct near-plane panels, double-precision geometry, Gauss
rules and selected-output rounding are retained. Node/radius generation stays on
the selected device; only bounded scalar sizes/status are read back. Per-row
2-million-node and 1-GiB storage policies, normalized versus physical field
convergence checks, promotion/rejection and frozen-query rules are unchanged.
Pure panel source constants are shared with the existing Warp reference.

Focused CPU **16 passed / 6 CUDA-only skips**; original reference device-panel
suite **13 passed**; host native regression **21 passed / 8 skips**. Combined
CUDA **51 passed** (22 device-panel plus 29 host-prepared regression cases),
including actual primitive/field graphs, mutable affine replay, material work,
periodicity, cache-index/rule parity, independent moments and resource failures.
Complete construction through output rejects Warp launches; fresh-process native
execution separately rejects Warp/Core imports. CPU and CUDA installed wheels
each pass six focused `--suite panels` groups without Warp/Core packages or
metadata, using the normal offline resolver and pip check and fresh extension
caches. The first installed CUDA invocation omitted external Ninja from PATH;
its failure is retained, and the corrected environment passed. Other installed
suites retain their own receipts. No numerical defaults or tolerances changed.
GPU correctness used the shared ACSPH lock; no new performance measurements.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-panels-20261108-r1`.
Next: compact polygon persistent primal path and remaining accepted feature
qualification, matched 2D/3D primal performance, then local backward/transpose.
Full Scene/Core/frontend import freedom, known FP32 packaged-table/raw-analytic
accuracy gaps, solve/meshless AD and deferred ACSPH/dynGPUSPH wrappers stay separate.

## Qualified native compact polygon stages — 8 November 2026

> Historical implementation/receipts below. Current native compact polygons use
> one selected FP32/FP64 dtype for geometry, topology, analytic edge integrals,
> reductions, activity and products. FP32 uses ordinary scalar factored analytic
> expressions, with no high/low words or quadrature. See the
> [current contract](../docs/fluxbridge-operators.md#compact-polygon-precision-contract)
> and [handoff](../parked/HANDOFF.md) for fresh CPU/compiled/installed evidence and the
> outstanding CUDA/downstream qualification. Consumers import from FluxBridge.

`native.PolygonEvaluator`, `PolygonAdjacency` and `PolygonStep` now execute the
existing compact-edge C2/C4 flux in FP64/protected FP32, for all five channel
bundles. Exact segment-distance filtering, outward-rounded FP32 BVH bounds,
ascending edge order, separately rounded orientation, cached/bin-indexed winding,
corner/hole fractions, tiny-polygon unsplit flux and full-support/background
corrections are preserved. Frozen loop/classification preparation is now pure
shared host code. Persistent Tensor storage, supplied indicators, explicit
capacity/invalid-input failure, zeroed failed stages and cached pressure/gradient
contractions keep their existing contracts. Periodic polygons remain unsupported.

Final fresh-cache CPU **49 passed / 2 CUDA-only skips**, plus one separately
qualified preallocation-budget check including internal channel scratch; initial
CUDA **51 passed**.
After retaining individual leaf-box rejection and the explicit hot-path guard,
a second fresh CUDA run passed **31 focused cases / 20 bundle cases deselected**;
the full CPU matrix and original CUDA bundle results provide the separate bundle
numerical checks. Existing unchanged polygon acceptance **52 passed / 1 CUDA-only
skip**, including independent Scene edges and unpruned simplex volumes. Real
native graph movement, overflow zeroing/recovery and current streams pass in
both precisions. Hot updates reject allocation/readback; complete construction
through contraction rejects Warp launches. Fresh-process import rejection is a
separate gate. Installed CPU/CUDA wheels each pass all **ten** bundle/precision
groups without Warp/Core packages/metadata, with normal offline resolver/pip check,
fresh packaged extension caches, real stage motion/replay and complements. The
first installed CUDA execution exhausted its bounded lock wait; the retained
retry uses a longer bounded wait. No numerical settings/defaults/tolerances change.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-polygon-20261108-r1`.

Next: expose/qualify the public persistent search workspace, complete independent
pruned 3D solid bundle qualification, repair known FP32 table gaps, then matched
relevant-family 2D/3D primal performance and local backwards. Full Scene/Core/
frontend import freedom remains separate; ACSPH/dynGPUSPH wrappers and meshless/
solve adjoints remain deferred. GPU correctness is serialized with the ACSPH
session; no performance timings accompany active simulations.

## Qualified public persistent CSR and pruned solid contracts — 8 November 2026

`native.DeviceSearch.workspace(N,K,precision=...)` and `native.DeviceAdjacency`
now expose the native moving-query bounded CSR used by solid stages. The public
adapter keeps frozen geometry, selected-precision Tensor snapshots, stable
(element,image) order, fixed addresses, explicit failure/status-gated writes and
synchronizing `check()`. Bare `device='cuda'` resolves to the current indexed
CUDA device. Invalid precisions now reject consistently before storage allocation.
Independent 3D C2/C4 density/pressure/wcsph bundles join the previously qualified
lean/extended bundles; the kernels, numerical settings and tolerances are unchanged.

CPU **24 passed / 4 CUDA-only skips** plus one separate cold import/execution gate.
CUDA **28 passed**, including actual 2D/3D FP32/FP64 moving CSR graph replay and
hot updates rejecting allocation/readback. Original host-CSR acceptance cases
are reused with only Tensor accessor/input adaptation: periodic motion/reordering,
large translations, touching slivers, dense rows, surface triangles, many images,
invalid inputs, capacity failures/recovery, empty meshes/queries and stale geometry.
The 12 pruned 3D fixture groups each retain 26 independent/adversarial/near-plane
cases at existing 1e-10 FP64 / 1e-5 protected-FP32 scaled-error budgets. Launch
rejection covers native construction/update/evaluation. A fresh process separately
rejects Warp/Core imports. The initial CPU adapter passed decimal strings directly
to Torch; numeric decoding was corrected in the test only, and the failed attempt
is retained. Isolated installed CPU/CUDA wheels each pass ten `--suite persistent`
groups with normal offline resolver/pip check, absent Warp/Core packages/metadata,
fresh packaged builds, actual CSR motion/replay and pruned solid stages/contracts.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-persistent-20261108-r1`.

Current accepted standalone primal families are covered by the separate receipts
above. Raw analytic FP32 and packaged FP32 box/disk accuracy remain explicit gaps.
A separate temporary CPU disk diagnosis found that unqualified C++ sqrt/asin
choose double host overloads. Selected-dtype calls yield bitwise Warp parity on
all seven existing branch probes, but raw Warp FP32 itself then misses the existing
independent table budget for lw2/w2p5/w4p5. This cannot be accepted from parity
alone. No production table source/default/tolerance was changed by the diagnostic;
further conditioning/input-rounding audit is required before enabling that route.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-fp32-table-diagnosis-20261108-r1`.

Next: matched relevant-family native/Warp primal performance on the qualified
2D/3D routes, then local backward/transpose on retained fast formulations. Preserve
existing solid performance receipts; coordinate GPU timing windows with ACSPH and
reject active simulations. Full Scene/Core import freedom/frontend integration,
meshless/solve AD and deferred ACSPH/dynGPUSPH wrappers remain separate later work.

## Matched general primal benchmark

`python scripts/bench/native_flux_bench.py --device cuda:0 --dimension 3
--family analytic --precision float64 --kernel w2 --output /tmp/result.json`
uses the existing4096-particle/12-cell slab and immutable common CSR. `--family
field` uses a cubic vector field; `--prepare-only` checks parity without timing.
All timings reserve the shared GPU coordination lock and reject active workers.
Actual samples, calibration, scopes and paused-context progress receipts are saved.
The qualified baseline matrix and its limitations are in parked/NATIVE_PORT_PLAN.md.
FP64 CPU and2D CUDA favor native; broader3D/paired CUDA optimization is still
pending. These frozen-batch measurements are distinct from solid full stages,
installation without Warp and local derivative qualification.

## Scalar FP64 general caches

Analytic FP64 work has physical shape `[pairs, DAG width]`; paired FP32 remains
`[pairs, DAG width, 2]`. Scalar term coefficients follow the same precision policy.
Primitive, polynomial-field and planar consumers share this ABI. The qualified
CPU/CUDA and installed consumer gates and matched performance matrix are recorded
in parked/NATIVE_PORT_PLAN.md. General 3D CUDA still trails Warp slightly; the retained
solid full-stage gains are a separate scope. Public execution defaults and
numerical budgets are unchanged.

## Local solid backward methods

After a lean stage update, `stage.density_vjp(lambda_bar)` returns reusable
`positions[N,d]` and `supports[N]` cotangents. Fixed geometry is assumed; the
support identity is `(trace(Cov)-d*lambda)/h`. `stage.contract_vjp(force_bar,c,g)`
returns `coefficients[N]`, `gradients[N,d]` and packed `moments[channels,N]` for
`c*G+Cov*g`. Omit `g` for the constant-coefficient action; its gradient result is
then `None`. The moment cotangent is a cache derivative; pulling it through
geometry is later work. Polygon stages use the same methods.

These explicit first-order methods reuse and overwrite their buffers. Warm them
before CUDA capture, use `stage.check()` for adjacency failures and retain normal
stream ordering. Failed stages produce zero cotangents. Inputs requiring further
Torch derivatives and inputs aliasing these output buffers reject explicitly.
Primal methods/defaults and their retained performance scopes are unchanged.
Source, installed and independent mathematical evidence is in parked/NATIVE_PORT_PLAN.md.

## Retained general CUDA formulation

Successive radius powers reuse their original multiplication prefixes. A private
dimension dispatch retains the original paired3D CUDA recurrence, where prefix
reuse regressed performance, and outlines its protected log/atan2 routines instead.
The Taylor terms, FMA/precision policies and numerical budgets remain unchanged.
The24-case matched matrix,64-case per-device bitwise audits, independent fixtures
and separate installed no-Warp gates are recorded in parked/NATIVE_PORT_PLAN.md. Paired3D
CUDA now favors native; remaining near-parity/slower scopes stay explicit.

## Analytic field coefficient transpose

`batch.transpose(loads,volumes)` returns `[element,monomial,*field.shape]` and
validates finite loads/nonnegative finite volumes. It launches the primal once
when needed, then reads the cached analytic integrals. The identity is
`sum_i V_i dot(load_i,field_i) = sum_{e,a,c} coefficient[e,a,c]*transpose[e,a,c]`.
The result differentiates polynomial coefficients; nodal-control and geometry
pullbacks and automatic/higher-order Torch integration are separate work.

`batch.transpose_device(loads_tensor,volumes_tensor)` takes contiguous native-
dtype Tensors `[queries,components]` and `[queries]` on the owned cache device.
Callers guarantee finite loads and nonnegative finite volumes. It returns reused
`[elements,monomials,components]` storage; clone if retaining it across calls.
Warm once before CUDA capture. Stable reverse CSR and buffers are lazy; warm
calls allocate/read back nothing. Normal stream ordering and a valid primal cache
are required. Input/output aliases reject. Ordinary conditioned2D and host/device-prepared tetrahedral3D transposes now
use the same host/device API. Tetrahedral transposes consume their existing
selected-dtype weight/error buffers and preserve stale-query/support NaNs,
even for zero loads/volumes. Separate qualification is in parked/NATIVE_PORT_PLAN.md.

## Ordinary quadrature benchmark scopes

The matched harness accepts `--method conditioned_boundary` (2D) or
`--method tet_quadrature` (3D), ordinary FP32/FP64 and explicit tetrahedral
`--preparation host|device`. Defaults and requested nodes16 are unchanged.
The qualified2D4096-particle and3D16-particle matrices are distinct workloads;
parked/NATIVE_PORT_PLAN.md records memory/setup limits, timing scopes and remaining gaps.
All timings reserve the shared ACSPH lock, even on CPU, and reject active workers.

Tetrahedral CPU preparation retains its profile/tile/row sequence in three separate
functions, with unchanged math, grains and256-node tiles. The matched eight-case
CPU matrix improves normalized ratios about4–7%; remaining gaps to Warp remain
explicit. CUDA generated code is unchanged. Qualification and separate installed
CPU evidence are in parked/NATIVE_PORT_PLAN.md.

## Supplied-input material VJP

`batch.apply_vjp_device(u,mass,force_bar,reaction_bar,power_bar,L=None,
gradient_bar=None,forcing_bar=None)` takes native-dtype contiguous device tensors.
Use the method's actual positional name `velocity_gradient` for L when passing
it by keyword. Optional affine cotangents are keyword-only. It returns named
`velocity`, `masses`, `velocity_gradient` cotangents; the last is None for the
base resistance action. `power_bar` is per query; a constant load differentiates
the summed dissipation. `forcing_bar` differentiates the separately exposed
`rhs` buffer; its contribution is independent of mass. It can remain nonzero
at zero mass. Field moments are refreshed as in `apply_device`.

The derivative holds geometry, supports, field coefficients and topology fixed.
It does not pull a supplied velocity-gradient load through a meshless operator.
No automatic/higher-order AD or porous-flow solve is implied. Returned buffers
are reused; warm once before CUDA capture. Hot calls allocate/read back nothing.
Shapes/device/dtype/stride, aliases, resource limits and first-order inputs are
checked; finite values and nonnegative masses are device caller preconditions.
All supported analytic/conditioned/prepared field-cache routes pass focused
CPU/CUDA, graphs/streams and separate installed-no-Warp gates. The new kernels
use per-query deterministic traversal with no floating atomics. Existing primal
kernels/settings and their performance receipts are preserved.

## Opt-in material autograd

`batch.apply_autograd(u,mass,L=None)` returns the same ordered outputs as
`apply_device`, with first-order Torch reverse derivatives in supplied inputs.
The positional L argument is called `velocity_gradient` when passed by keyword.
This API owns its returned output/gradient storage, allowing repeated forwards
before backward on one batch. It allocates clones for these lifetimes; the
workspace APIs and their performance claims remain separate and unchanged.
Saved semantic versions reject ordinary in-place field/query/geometry edits
between forward and backward. Use a fixed compiled material and prepared batch.
Forward AD, higher derivatives, geometry/support/material-control derivatives
and a supplied gradient's meshless source are outside this API. Both forward and
backward must be warmed before CUDA graph capture. CPU/CUDA gradcheck/differences,
real automatic backward graph replay and installed no-Warp execution are qualified.

## Opt-in solid/polygon density autograd

`step.density_autograd(positions,supports)` updates the native solid/polygon
workspace and returns owned density values. First-order Torch reverse derivatives
use the existing native density VJP with an owned lambda/G/Cov snapshot:6channels
per2Dquery,10per3Dquery, plus physical supports/status. Backward never reruns
search/integration and does not depend on the mutable current workspace, so
interleaved forwards and later failed updates remain safe. Snapshot/output/gradient
storage is included in the per-call1-GiB workspace budget. Fixed geometry/periods
and first-order reverse AD only; density/pressure bundles lacking Cov reject.
Semantic in-place input/geometry mutation between forward/backward rejects.

Both forward and backward must be warmed before CUDA graph capture. Native
status/check rules remain; failed updates retain zero output/gradient semantics.
Owned graph outputs/gradients allocate storage; allocation-free workspace and
explicit VJP APIs remain available and unchanged. CPU/CUDA gradcheck/identities,
real automatic backward graph replay and installed no-Warp execution pass for
solid simplices and inside/outside compact polygon routes in C2/C4 FP32/FP64.

## Matched material consumer benchmark

`native_material_bench.py` uses the existing4096-query/12-cell slab target,
C2/C4, fixed identical CSR and P0-resistance/P1-skeleton defaults. It measures
field work plus the complete resistance/affine action; setup/search/compilation/
transfers/readback are excluded and separately reported.24matched cases cover
FP64CPU and FP64/protected-FP32CUDA in2D/3D. Exclusive per-case quiet windows and
live-peer/fresh-paused-journal checks apply to both CPU and CUDA timings.
`--prepare-only --device cpu` checks preparation/parity without accepting timings.
These are supplied-input material operators, separate from a porous fluid solve.

## Protected wide analytic fields on CUDA

Protected-FP32 analytic batches with64or more components now integrate once per
pair, then contract components in parallel with the same arithmetic and term
order. No data buffers are added; smaller fields keep fused execution. CPU and
raw-FP64 generated sources/binary identities remain unchanged. On matched modern
affine consumers this scheduling improves previous native time by8–17% across
C2/C4 and2D/3D. A universal variant regressed raw3D and was rejected. Numerical,
mutable-field/automatic-backward graph, stream/descriptor and installed no-Warp
gates pass independently. The owned-output autograd and workspace APIs retain
their distinct lifetime/allocation contracts.

`FieldBatch.pair_transpose_device(loads)` accepts [pair,component] loads in adjacency row order, without implicit volumes, and returns [element,alpha,component] coefficient cotangents. `pair_transpose` is the synchronizing finite-checked host wrapper and restores the field shape. Both share and overwrite the query-transpose result. Geometry/support/CSR are fixed; finite selected-dtype contiguous device loads and first-order inputs are required. Warm the buffers and separate extension before capture. All existing analytic/conditioned/prepared-tetrahedral field routes are qualified, including stale prepared-input NaNs.

`MaterialBatch.coefficient_vjp_device` returns physical packed-field coefficient cotangents [element,alpha,component] for force, reaction, power and optional affine gradient/forcing loads. Its arguments follow `apply_vjp_device`. Warm calls reuse fixed primal moments without rerunning integration. Results share field-transpose storage; inputs must not alias batch storage. The existing first-order/device/resource/stream preconditions apply; warm before capture. Original resistance/skeleton/test controls, geometry and supports remain fixed. Static plans may reduce polynomial degree, so they are not implicit trainable-control templates.

Use `material.prepare_control_vjp(queries,supports,**options)` for original-control derivatives. The returned batch provides `control_vjp_device` with the coefficient VJP's arguments and named `resistance` / `skeleton` FP64 outputs. They are reusable buffers; resistance gradients are symmetric. The explicit R+2U space retains moments needed by variations of zero controls. Static `prepare` defaults are unchanged. Nominal material, geometry/support/CSR and test basis are fixed; warm before capture. Changing nominal controls requires a new prepared batch and graph. In-place packed-coefficient changes reject in eager/capture setup; graph replay requires fixed nominal storage. No mutable device control update or automatic/higher-order control AD is provided here. `FieldEvaluator(polynomial_degree=...)` declares an optional trial space between the actual degree and nine; it does not change the field values or default degree.

CPU solid pair loops fetch checked Tensor pointers once before traversal, in both CPU-only and CUDA-enabled builds. Element arithmetic/headers and CUDA sources are unchanged. Matched2D FP64 full-update native time improves1.43–1.49x and is1.39x faster than Warp. Remaining3D/protected-FP32 CPU gaps are explicit; no generic large speedup or new GPU timing is claimed. Numerical/import/installed gates pass separately.
