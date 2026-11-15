# FluxBridge consumer frontend

FluxBridge is the canonical frontend for SPH boundary integrals, polynomial
fields and material actions. **The active backend is Warp. Native porting is
later work.** This is a breaking cleanup: the Scene provider bridge, numerical
quadrature routes and competing shape-specific evaluator exports are removed
from the frontend, without compatibility aliases or fallback dispatch.

The root [foundation repair plan](../FLUXBRIDGE_FOUNDATION_PLAN.md) is the current
priority: repair supporting code before further geometry operations.
Read [HANDOFF.md](../HANDOFF.md) for implementation gaps. Historical qualification
of another implementation does not qualify the current consumer contract.
Follow the [ordered implementation plan](plan-fluxbridge-analytic.md): Warp
primals for triangles -> polygons -> discs -> tetrahedra -> triangle meshes ->
cylinders, then native primals, then VJP, then JVP. Only the first sweep is
current work. Build all analytic primal terms first, compare required schemes,
then target individual gaps. Measure performance throughout and distinguish
implementation coverage from numerical/lifetime/performance qualification.

**The complete canonical execution path currently fails acceptance.** Host
geometry/material assembly, wider search, readbacks and CPU reductions remain;
the `device`/`precision` arguments do not qualify the whole call path. Prepared
kernel throughput is a narrower measurement. The explicit failing
`scripts/bench/fluxbridge_execution_audit.py` records these violations; the
[handoff](../HANDOFF.md) links its source-located report and operator tables.

## Target geometries

| Dimension | Geometry | Intended measure / role |
|---|---|---|
| 2D | Triangle area meshes | Area integrals and element-local fields/materials |
| 2D | Polygon boundary meshes | Integrals over the enclosed solid, with holes/complements where supported |
| 2D | Discs | Implicit solid geometry; verify implicit integration against mesh controls |
| 3D | Tetrahedral volume meshes | Volume integrals and element-local fields/materials |
| 3D | Triangle boundary meshes | Enclosed-solid integrals for closed skins; explicit surface integrals have distinct units |
| 3D | Cylinders | Implicit solid geometry; verify implicit integration against mesh controls |

The target is one geometry/request contract for every downstream consumer.
Geometry specialization belongs inside the evaluation implementation. There is
no separate supported plane/sphere/shell or weighted-disc-quadrature family.
Capped versus infinite cylinders and any open-surface constitutive law must be
specified as geometry/physical contracts, not inferred by an evaluator.

## Numerical contract

- Evaluation must be analytic. No boundary, area, volume or profile quadrature,
  sampled integration, fitted quadrature profiles, or numerical fallback is
  permitted in production implementations. Independent validation oracles may
  use numerical integration; they are not runtime dependencies.
- Target ordinary `precision="float32"` or `"float64"` throughout geometry,
  search/classification, profiles, reductions, contractions and products.
  Exact static coefficient construction is separate. Wider per-query preparation
  is an implementation gap, not permission to advertise uniform FP32.
- Paired floats are not a selectable frontend mode. An exceptional future use
  requires demonstrated downstream error and measured cost, explicit agreement,
  and a narrowly documented scope. Cancellation fixtures alone are insufficient.
- Unsupported combinations raise errors. Backend/geometry choice must not
  change the numerical policy, silently promote, drop outputs or choose an old
  evaluator. Existing physical units and conditioning/domain guards remain.
- Canonical execution includes preparation, updates and physical assembly. It
  must not convert precision, transfer material data from GPU to CPU, use NumPy
  or assemble numerical terms on the CPU. Avoid device synchronizations;
  diagnostics/readback must be explicit and outside resident actions. SciPy,
  CPU Torch, shims and indirect CPU numerical helpers are also prohibited.
  Small shape/index metadata operations are acceptable; use `.shape` and Python
  integers where possible. This does not exempt physical data arithmetic.
  Independent validation oracles are separate from production execution.
- Minimize intermediate lifetimes and allocate only requested, consumed data.
  Hundreds of global scratch scalars per interaction "just in case" are
  prohibited. Compare register-local state, bounded tile workspace and bounded
  recomputation using matched accuracy, full action throughput, memory and
  register/occupancy/spill measurements; local arrays may spill. Global retention
  needs an explicit consumer/lifetime and measured benefit. Do not default to
  gigabytes of dedicated scratch when lower storage gives comparable or better
  performance; a small slowdown does not establish necessity. See foundation rule 11.

## Current implementation

Triangle area meshes now specialize the shared frontend with exact collected
Green profiles, reusable moments and translated weights. The generic Warp
recurrence remains for polygon areas, tetrahedra, closed triangle skins and embedded surface triangles.
It is not yet the completed fast, uniformly precise implementation for all six
families. In particular:

- FP64 analytic moments and existing polynomial field/material actions remain.
- W^5 has no runtime implementation. The rejected iterative/expanded evaluators
  have been removed; requests fail before compilation or device allocation.
- The independent frozen triangle jets pass the unchanged FP32/FP64 budgets for
  C2/C4/C6/cubic, including degree nine. This does **not** qualify the full
  triangle milestone: thin and rotated FP32 P3 material actions still fail the
  application budget. See the [consumer matrix](fluxbridge-primal-matrix.md)
  and [collected derivation](derivations/fluxbridge-triangle-collection.md).
- The four remaining expected failures in the older fixture suite concern 3D
  cells. They are deferred failures, not accepted support.
- Host-input geometry/query preparation and the older BVH search retain wider
  arithmetic. The typed triangle branch below avoids them; complete frontend
  and particle-hash-producer acceptance remains open.
- Analytic implicit disc/cylinder implementations are missing. The old numerical
  circle/cylinder evaluators are removed from discovery, not substituted.
- Full wall-profile, contact/load, motion/periodicity and first-order-product
  parity for downstream solvers still needs the shared consumer matrix.
- Previously qualified native compact polygon work is retained implementation
  evidence for a later port. It is not a canonical backend or an alternate route.

## Construct and prepare

```python
from warpSPHBoundaries.fluxbridge import Geometry, Evaluator, baseline

geometry = Geometry([[[0., 0.], [2., 0.], [0., 2.]]], dimension=2)
evaluator = Evaluator(
    geometry, baseline(2), backend="warp", precision="float64", device="cpu",
)
batch = evaluator.prepare([[0.2, 0.2]], supports=1.)
batch.launch()                 # reuses batch-owned Warp buffers
values = batch.numpy()         # explicit NumPy readback
```

`backend="warp"` is optional and is the only accepted backend. There are no
`method`, `nodes`, `preparation` or `conditioning` constructor selectors.
`float32_compensated`, `backend="native"` and removed selectors fail explicitly.
The factory returns its implementation directly; launches add no frontend proxy,
process-environment switching or per-query dispatch. Search may be selected as
`search="host"` or `"device"`; this is a preparation policy, not another integral.
Frozen geometry, queries/supports and adjacency define a reusable batch. Reprepare
when they change, except for the explicitly bounded triangle device path below.

### Typed triangles using the existing particle hash

For triangle meshes already on a Warp device, `Geometry(vertices, 2)` accepts
contiguous scalar `(elements, 3, 2)` FP32/FP64 arrays. It owns a same-type snapshot;
orientation, facets, bounds, basis origins and conditioning are prepared on the
selected device. Queries use the same coordinate frame; no implicit recentering
or precision conversion occurs.

Pass the caller's existing **nonperiodic, current** Core compact particle hash:

```python
from warpSPHBoundaries.fluxbridge import DeviceSearch, Request

# vertices, queries, supports, cell_width and support_bound are device arrays.
# queries: (N,) vec3/vec3d, z=0; scalar supports: (N,).
# cell_width and support_bound: (1,), same scalar dtype/device as vertices.
geometry = Geometry(vertices, 2)
search = DeviceSearch(
    geometry, particle_grid=particle_grid,
    cell_width=cell_width, support_bound=support_bound,
    cell_capacity=element_cell_capacity, device=vertices.device,
)
evaluator = Evaluator(
    geometry, [Request((0, 0))], search=search,
    precision="float32", device=vertices.device,
)
batch = evaluator.prepare_device(queries, supports, pair_capacity=pair_capacity)
batch.launch()                     # output stays in batch.values on device
# After rebuilding the caller's particle grid in the same buffers:
batch.update_device(changed_queries, changed_supports)
batch.launch()
batch.check()                      # explicit synchronizing diagnostic
```

`DeviceSearch` borrows `sortedPositions`, `sortedSupports`, `sortIndex`,
`hashTable`, `sortedCellTable`, `qMin` and `numCells` in the existing
`warpSPHCore.radiusSearch.compactHash` layout. Warp arrays and exact-type
zero-copy Torch views are accepted. No Core import, global precision change,
Core builder or native dispatch is hidden inside FluxBridge. The producer must
preserve buffer addresses, grid frame, cell width, support bound and particle
count; otherwise construct a new search. Keep its owner alive and order producer
writes before Warp consumption using the caller's stream/event dependencies.
The adapter introduces no device-wide synchronization.

Static tasks cover each **whole triangle's** support-expanded AABB. Device
count/scan/fill builds query-major element-sorted CSR and stable reverse CSR.
Capacities bound element-cell tasks and query-element pairs, not the all-pairs
product. Live counts and overflow status stay on device. Invalid/stale grids,
invalid inputs or overflow invalidate the entire action with NaNs; `check()`
explains the failure. Geometry/grid changes require rebuilding search. Nonzero
periodic images and moving geometry are unsupported. Cell indices are int32;
per-axis counts above 2^24 in FP32 or int32 maximum in FP64 reject explicitly.

Packed `PolynomialField` device coefficients have shape
`(elements, monomial_count, components...)`, explicit `degree`, and the same
scalar dtype/device. The monomial order is `monomials(2, degree)`; powers are
relative to the original first vertex for either winding. Shared field actions
and coefficient transposes consume the same resident CSR. `basis` and
`from_controls` prepare P0–P3 Lagrange/Bernstein fields on device. Controls have
shape `(elements, simplex_basis_count, components...)`. Device `product` accepts
the default componentwise product or explicit `"outer"`, matrix-vector
`"matmul"` and vector `"dot"`; arbitrary host callbacks are rejected. Products
retain full monomial layouts through degree nine.

`ResistanceMaterial` and `AffineResistanceMaterial` accept same-type device
controls. Geometry inverses, transforms, PSD checks, products and packing run in
Warp; only exact symbolic coefficients/index schedules are compiled on host.
`compiled.update_device(resistance_controls, skeleton_controls)` rebuilds its
independent snapshot and contraction coefficients without allocation/readback.
`material.update_device(...)` changes the source model only. Controls must keep
their degree/shape/device/type; changes require rebuilding the model. The field
operation `update_controls_device` changes that control field alone; separately
constructed products/evaluators are snapshots and must be rebuilt. Invalid
controls gate every material output, including empty query rows; a valid update
recovers without rebuilding search. Status inspection remains explicit.

F3 qualification is open: a direct P3 FP32 pointwise product check fails at
1.31e-5 (budget 1e-5), and older thin/rotated/concentrated material failures
remain. End-to-end integral fixtures passing does not qualify those cells.
Point/affine device actions now validate finite velocity/gradient and finite
nonnegative masses; coefficient transposes validate finite loads and finite
nonnegative volumes. Invalid inputs gate all action outputs, including disjoint
rows, through separate device status; valid subsequent calls recover without
rebuilding search or coefficients. Metadata mismatches reject before mutation.
`material_batch.check()` explicitly inspects both integration and last-action
status; it is not part of resident execution. Field batches similarly inspect
the last physical transpose status through `check()`.

After `apply_device`, `material_batch.dissipation` is a same-precision device
array of shape `(1,)`, the deterministic sum of per-query `power`. Its units
are `M L^2 T^-3` (dissipation rate), not time-integrated energy. The retained
reduction hierarchy needs 4113 scalars at 1,048,576 queries (16,452 bytes FP32,
32,904 bytes FP64, including the scalar result). Existing return tuples are
unchanged. Material actions recompute this scalar on every call, including
empty/invalid actions; warmed actions and graph replay allocate nothing.
Resident streaming still requires F4 repair. Typed body-load reduction,
differential and local response are described below. Host wrappers remain
unaccepted; their total dissipation now uses the device-reduced scalar.

For a typed affine material batch, finish the physical velocity-reconstruction
loads with the existing `pullback_gradient` frontend:

```python
batch.apply_device(velocity, masses, velocity_gradient)
pullback_gradient(batch, transpose_action, out=particle_force, status=status)
```

The caller supplies the same linear reconstruction `G` used to produce
`velocity_gradient = G(velocity)`. Its resident callable
`transpose_action(gradient_load, out, status)` must overwrite all of `out` with
`G^T gradient_load`, preserve upstream nonzero status, and launch only same-type
device work without allocation/readback/synchronization. The helper adds the
base force in place: `particle_force = batch.force + G^T batch.gradient_load`.
The gradient load already includes mass. Do not multiply by mass again or choose
a different reconstruction for the transpose. This is physical load assembly,
not AD, and FluxBridge does not install a velocity reconstruction or solver.

`out` is a caller-owned contiguous selected-real `(queries, 2)` Warp array;
`status` is a separate int32 `(1,)` device array. Neither may overlap retained
batch arrays or each other. Metadata rejects before mutation and the material
action must have run first. The helper preserves upstream action status, records
5 for nonfinite physical inputs and 6 for nonfinite/nonrepresentable assembled
forces, and gates all output forces to NaN on failure. Inspect this caller-owned
status explicitly; `batch.check()` still checks the material action alone.
Each call refreshes status, so valid subsequent inputs recover. Empty batches
copy status without invoking the callback. Four launches for the measured
single-kernel transpose (three guards/assembly plus the callback) and one device
status copy need no extra global scratch. The output itself temporarily holds
the transferred load. The old host-result overload remains an unaccepted host
branch; typed batches do not enter it. Only current fixed, nonperiodic 2D typed
triangle lifetimes are qualified by these tests.

For material reactions, `batch.prepare_body_loads(element_body, body_count,
torque=True)` prepares a batch-bound device reduction. `element_body` is a
contiguous int32 `(elements,)` Warp array of indices into the caller's body
ordering. Each element belongs to exactly one row, including elements with no
current query interactions. The output convention matches `SceneReaction`:
force `(bodies,2)` in world components and torque `(bodies,)` about the body's
world-space centre. Rows can follow `Scene.bodies`; `Body.bodyId` is a label,
not an implicitly dense index. No Scene/provider adapter, host state packing or
separate geometry evaluator is introduced.

```python
loads = batch.prepare_body_loads(element_body, body_count)
batch.apply_device(velocity, masses, velocity_gradient)  # affine example
body_force, body_torque = loads.apply_device(body_centers)
# If ownership changes, rebuild it in the same retained arrays:
loads.update_device(changed_element_body)
loads.apply_device(changed_body_centers)
loads.check()  # explicit synchronizing diagnostic
```

Centres are same-type/device `(bodies,2)` Warp arrays; strided read-only views
are allowed. Changing a centre changes the torque reference point; it does not
move geometry or update search. The current geometry and all reactions must
already share the same fixed, nonperiodic world frame. Moving/periodic/3D
state remains unsupported. The reduction sums element nodal reactions; it does
not weight them by mass a second time. Force units are `M L T^-2`, torque units
`M L^2 T^-2`. P1–P3 Lagrange tests reproduce position and supply torque. P0
reactions contain no first moment: request `torque=False` for force only and
call `loads.apply_device()` without centres; P0 torque raises before allocation.
No centroid-force approximation or corrective couple is substituted.

Preparation snapshots ownership and groups element rows stably using device
integer sorting/scans. Updates rebuild these arrays without allocation or
readback. Ordinary actions reuse ownership, read current reactions/centres and
reduce at most 128 elements per worker chunk, then bounded partial-load chunks.
Two reused floating buffers hold only requested force/torque components; no
query-pair data or nodal-position array is retained. Empty body rows overwrite
outputs with zero. The material action must have run first. Wrong metadata
rejects before mutation; invalid ownership/centres/reactions record status 5,
nonrepresentable reductions 6, and upstream action errors are preserved.
Nonzero status gates all body outputs to NaN; valid updates/actions recover.
`loads.status` is separate from material status and checked by `loads.check()`.

Qualification is finite: exact-rational/independent-sum reduction checks and
geometric-centre complete-action fixtures pass in both types. Long-lever FP32
torque fixtures remain unqualified: nodal material errors are amplified by
large lever arms/cancellation, reaching about 2e-5 against the unchanged 1e-5
budget. Body reduction does not repair those material inputs or qualify moving
body state. Keep these failures visible separately from reduction coverage.

### Device producer through the existing Core factory

Core's `makeHashMapSlots` selects its typed Warp specialization when given a
Warp radius array and typed device domain parameters:

```python
from warpSPHCore.dataTypes import DomainDescription
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots

domain = DomainDescription(low, high, periodic_flags, 2)
slots = makeHashMapSlots(query_count, domain, radius_bound, device=vertices.device)
particle_grid = slots.update_device(particle_positions, supports)
# Pass particle_grid, slots.hCell and slots.radius to DeviceSearch above.
# Rebuild these same slots after moving particles, before batch.update_device.
```

`low/high` are scalar `(2,)` arrays; `radius_bound` is `(1,)`; positions are
`(N,2)` and supports `(N,)`, all in the selected dtype/device. Periodic flags
are device bool `(2,)`, currently required to be false. Parameters are owned
snapshots. Cell width/counts and particle/cell/hash preparation run on device;
all sort/scan scratch is retained. Core's existing `buildFixed` and `GraphedBuild`
entry points also specialize these slots. No Torch numerical operation or host
scalar extraction is introduced. FluxBridge joins the producer's device status
before traversing its output. Producer failures invalidate the complete action.

This device-parameter Core grid is qualified here for the listed nonperiodic 2D
producer/FluxBridge path. Older particle consumers expecting a host `hCell`,
3D typed producer support, periodic images and changing frames are unsupported.
No native implementation was added. The old host/Torch-input builder still uses
host readbacks/NumPy/wider calculations and eager temporaries; it is not a fallback
for the typed producer. The
[typed-producer comparison](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-typed-producer-20261114/typed-producer.md)
includes its cost as an explicitly unaccepted matched control. Independent host
fixtures in `validation/particle_hash.py` remain oracles, never runtime producers.

### Bounded triangle device actions

`Evaluator`, `FieldEvaluator` and compiled materials accept
`prepare_device(local_queries, supports, pair_capacity=...)`. Inputs are Warp
arrays in the selected dtype/device; query vectors have three components with
z=0, relative to `evaluator.coordinate_origin`. Capacity must cover
`query_count*element_count`; insufficient capacity raises before allocation.
The complete candidate envelope avoids the existing wider BVH. Whole-triangle
support classification, integration and assembly then use selected-dtype
arithmetic. Storage is bounded by that envelope, rather than the number of
geometrically active interactions. Large sparse scenes still need a qualified
selected-dtype moving search.

`prepare_device` now generates that dense envelope and stable reverse indices
on the device and owns same-type query/support snapshots. Its `.queries` and
`.supports` refer to owned local-frame device buffers. Wrong dtype/device/shape
or noncontiguous inputs reject before allocation or mutation. Device geometry
guards use compiled selected-type facets; invalid contents produce status and
NaN rows, inspected through explicit `check()`. This paragraph describes the older host-geometry dense branch; typed device
geometry uses the sparse particle-hash branch above. Material construction and unsupported producer lifetimes still require repair.
This bounded dense lifetime does not qualify the complete frontend.

`batch.update_device(local_queries, supports)` snapshots changed inputs into
the same buffers. Every launch recomputes moments and weights. `batch.check()`
is the explicit synchronizing input/domain diagnostic. Invalid updated rows
produce NaNs, and disjoint rows overwrite poisoned scratch with zeros. For
host-prepared batches, `batch.queries`/`supports` describe initial preparation.
Geometry changes require recompilation. Moving culled/periodic
candidate sets require host repreparation and remain outside this update scope.

Fields share the same weights with `transpose_device(loads, volumes, out)`;
the caller owns its output. Same-layout field coefficient snapshots can be
copied with `update_coefficients_device`. Typed material controls use the
compiled material's `update_device`; degree/layout/model changes require
recompilation. These are physical primal actions, not AD.

### Device differential and local response

`FieldEvaluator(field, differential=True, hessian=True, ...)` compiles one union
of interpolation, gradient and symmetric Hessian requests for typed 2D triangles.
`prepare_device(...)` returns a reusable batch; `batch.launch()` returns device
arrays under `interpolation`, `gradient`, `hessian`, `laplacian`, plus `divergence`
and scalar 2D `curl` for vector fields. Omitting `hessian=True` requests only the
first derivatives. These are physical kernel derivatives, not AD.

Moments are computed once per interaction. Translation and field contraction
consume them immediately, using at most 8 MiB on CPU or 128 MiB on CUDA for
reusable primitive/moment workspace. CUDA uses a coalesced column layout and
at most two blocks per SM; low degrees allocate less than the ceiling. Only
requested field jets survive per interaction for deterministic
query reduction. No global translated-weight or relative-coordinate array is
retained. Differential batches omit reverse CSR and its sort; this action only
reduces through forward query rows. Ordinary field/material batches retain the
reverse indices used by their physical transposes/reactions. Output arrays
preserve field shape. `hessian` uses selected-type Warp
`mat22` elements with shape `(N,) + field.shape`, avoiding Warp's four-dimensional
array limit; each element carries its final two derivative axes. Other outputs
use scalar elements, with gradient's final axis of length two.

The existing `differential(field, queries, supports, pair_capacity=..., ...)`
function also dispatches typed inputs to this device action. This one-shot call
allocates preparation; retain a `FieldEvaluator` batch for warmed reuse. Returned
arrays keep that preparation alive. Differential-bundle coefficient transpose,
3D geometry and moving/periodic lifetimes are explicitly unsupported.

`local_response(D, velocity, forcing, dt, out=(y, B), status=status, ...)` accepts
same-type device `D: (N,2,2)`, velocity/forcing `(N,2)` and `dt: (1,)`. Caller-owned
outputs are `y: (N,2)` and mobility `B: (N,2,2)`; status is device `int32 (1,)`.
It computes `B=(I+dt D)^-1`, `y=B(velocity+dt forcing)` with selected-type scaled
algebra, preserving representable forcing responses for stiff PSD matrices.
Resistance has units `T^-1`, forcing `L T^-2`, timestep `T`, mobility is
dimensionless and output velocity `L T^-1`. No timestep-integrated energy is
implied. Strided read-only views over packed material integrals are accepted;
inputs and outputs must not overlap. Shapes/dtypes reject before mutation;
device status 5 reports invalid physical inputs, 6 nonrepresentable results.
Either gates all outputs to NaN; valid subsequent inputs recover. Device 3D
response remains unsupported. Explicit status readback is the caller's diagnostic.
Older host-input differential/response branches remain unaccepted, never a
fallback for typed device inputs. Small-batch launch tuning is deferred.

### Extra triangle profiles

`Request(..., profile="cone")` uses the normalized 2D cover cone;
`profile="support"` without derivatives gives unweighted support-clipped area.
`profile="kernel_power5"` expresses a required quantity but **has no runtime
implementation**. Its attempted evaluators were rejected and removed: nested
beta-series work was computationally unacceptable, and the expanded endpoint
route produced catastrophic numerical errors. `Evaluator` rejects every W^5
request with `NotImplementedError` before compilation or device allocation.
There is no precision/geometry escape or alternate evaluator. Required units
remain `L^(degree-order-4d)` for a bulk integral; a zero-moment gradient is
`int grad_x(W^5)`, one fifth of which is the tensile vector. Exact static powers
and independent validation oracles do not constitute runtime coverage.
Support-indicator derivatives
and extra profiles on other geometries fail explicitly. Angular wedge areas,
Morris/alpha no-slip moment profiles, canonical contact/moving-body state and
general moving searches are still missing cells.

## Fields and permeable material actions

Use `PolynomialField` / `FieldEvaluator` for polynomial contraction and transpose.
`ResistanceMaterial` / `AffineResistanceMaterial` describe resistance and supplied
skeleton motion, then compile to the same analytic field mechanism:

```python
import numpy as np
from warpSPHBoundaries.fluxbridge import ResistanceMaterial

material = ResistanceMaterial(
    geometry, [[np.diag([2., 5.])]], np.zeros((1, 3, 2)),
)
compiled = material.compile(precision="float64", device="cpu")
batch = compiled.prepare([[0.2, 0.2]], 1.)
loads = batch.apply([[1., 0.]], [1.])
```

Maintain Cartesian moments, kernel gradients/Hessians, field interpolation and
transpose, work-consistent force/reaction/dissipation and supplied-affine
loads. The downstream matrix must additionally account for density/pressure,
viscosity/Laplacian, cover/W^5 tensile profiles, units, first-order products,
body loads/contact and buffer ownership/replay. Matching just baseline channels
is insufficient. Bulk resistance and surface laws have different measures and
units; do not silently apply one to the other. A pressure/porosity solver and
scheme closures belong to the consuming solver.

## Removed consumer routes

`SceneBoundary` and its module are removed. Scene/Body, representations, poses
and periodic geometry remain reusable geometry abstractions, but evaluation
has no dependency on their old provider machinery. Downstream provider imports
must break and be ported explicitly; no forwarding provider is supplied.

Shape-specific `SolidEvaluator`, `PolygonEvaluator`, `BoxEvaluator`,
`RadialEvaluator`, `PlanarEvaluator`, `CircleEvaluator`, `CylinderEvaluator`,
all disk/shell quadrature evaluators, their specialized workspaces and old
Warp-function aliases are no longer exported by FluxBridge or its explicit
Warp implementation namespace. New work must extend the shared analytic path,
not restore these as aliases or add another facade.

Numerical implementation modules and retired evaluator tests are archived under
`legacy/`, outside the installed package and active suite. Deferred native tests
also live there. Root integral aliases no longer forward to reference evaluation.
Historical sources may refer to removed selectors; they are not the active contract. See
[legacy inventory](../legacy/README.md) for retained implementation/reference
material and the [Warp continuation](handoffs/fluxbridge-warpsph-port.md).
