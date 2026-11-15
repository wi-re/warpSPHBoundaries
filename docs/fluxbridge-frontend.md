# FluxBridge consumer frontend

FluxBridge is the canonical frontend for SPH boundary integrals, polynomial
fields and material actions. **The active backend is Warp. Native porting is
later work.** This is a breaking cleanup: the Scene provider bridge, numerical
quadrature routes and competing shape-specific evaluator exports are removed
from the frontend, without compatibility aliases or fallback dispatch.

The root [foundation repair plan](../FLUXBRIDGE_FOUNDATION_PLAN.md) is the current
priority: repair supporting code before further geometry operations.
The [control-only material action](fluxbridge-direct-material.md), selected with
`precompute=False` on the existing material constructors, now evaluates directly
from device controls with finite local recurrences and bounded analytic workspace.
The shared triangle evaluator shares radial endpoint evaluations and stores compact
analytic rows (w2 degree nine: 10,218 coefficients per evaluator, not per interaction).
Shared-memory table staging remains experimental; direct material translation
no longer retains device schedules.
Its measured comparison, limits and remaining thin FP32 failures are explicit;
it has not replaced the expanded default or completed the foundation gates.
Read [HANDOFF.md](../HANDOFF.md) for implementation gaps. Historical qualification
of another implementation does not qualify the current consumer contract.
Follow the [ordered implementation plan](plan-fluxbridge-analytic.md): Warp
primals for triangles -> polygons -> discs -> tetrahedra -> triangle meshes ->
cylinders, then native primals, then VJP, then JVP. Only the first sweep is
current work. Build all analytic primal terms first, compare required schemes,
then target individual gaps. Measure performance throughout and distinguish
implementation coverage from numerical/lifetime/performance qualification.

**The complete canonical execution path currently fails acceptance.** F1
construction/ownership is accepted under the [typed ownership contract](fluxbridge-ownership.md).
Five older consumer wrappers still convert/assemble/read back on the host;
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
  triangle milestone: thin FP32 P3 material actions still fail the application budget. The current
  typed small/rotated fixtures pass; see the control-only comparison. See the [consumer matrix](fluxbridge-primal-matrix.md)
  and [collected derivation](derivations/fluxbridge-triangle-collection.md).
- The four remaining expected failures in the older fixture suite concern 3D
  cells. They are deferred failures, not accepted support.
- Host-input geometry/query/field/material construction, the wider host-prepared
  BVH and promoting adjacency are removed. Only matching typed Warp construction
  is accepted; unsupported geometry rejects without a numerical fallback.
- Analytic implicit disc/cylinder implementations are missing. The old numerical
  circle/cylinder evaluators are removed from discovery, not substituted.
- Full wall-profile, contact/load, motion/periodicity and first-order-product
  parity for downstream solvers still needs the shared consumer matrix.
- Previously qualified native compact polygon work is retained implementation
  evidence for a later port. It is not a canonical backend or an alternate route.

## Construct and prepare

Geometry, fields, materials and queries require contiguous Warp buffers in the
selected scalar type/device. Lists, NumPy vertices, dictionary fields and host
query preparation are rejected. See the [ownership table](fluxbridge-ownership.md)
for exact layouts, snapshots, updates, invalidation and stream lifetimes.

`backend="warp"` is optional and is the only accepted backend. There are no
`method`, `nodes`, `preparation` or `conditioning` selectors. Native and paired
precision reject explicitly. Evaluators require a matching prepared `DeviceSearch`;
`search="host"`/`"device"` strings cannot select another preparation path.

### Typed triangles using the existing particle hash

For triangle meshes already on a Warp device, `Geometry(vertices, 2)` accepts
contiguous scalar `(elements, 3, 2)` FP32/FP64 arrays. It owns a same-type snapshot;
orientation, facets, bounds, basis origins and conditioning are prepared on the
selected device. Queries use the same coordinate frame; no implicit recentering
or precision conversion occurs.

Pass the caller's existing **nonperiodic, current** Core compact particle hash:

```python
from warpSPHBoundaries.fluxbridge import Geometry, DeviceSearch, Evaluator, Request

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
    precision=geometry.precision, device=vertices.device,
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
zero-copy Torch views are accepted. Core's existing position projection is reused;
no global precision change, Core builder or native dispatch is hidden inside
FluxBridge. Preserve buffer addresses/layout and particle count. Numerical domain,
width and support-bound changes require explicit producer/search rebuilds, as
specified in [the search contract](fluxbridge-search.md). Keep the producer owner alive and order producer
writes before Warp consumption using the caller's stream/event dependencies.
The adapter introduces no device-wide synchronization.
Preparation/update reject a changed borrowed address, shape, stride, dtype,
device or status binding before device work; exact aliases are allowed. A graph
retains the bindings recorded at capture: Python rebinding cannot retarget an
already captured graph. Recreate the search, batches and graphs together.

Static tasks cover each **whole triangle's** support-expanded AABB. Device
count/scan/fill builds query-major element-sorted CSR and stable reverse CSR.
Capacities bound element-cell tasks and query-element pairs, not the all-pairs
product. Live counts and overflow status stay on device. Invalid/stale grids,
invalid inputs or overflow invalidate the entire action with NaNs; `check()`
explains the failure. Geometry/grid changes require rebuilding search. Ordinary
periodic candidates, same-layout coordinate updates and body-local rigid frames
are tested on CPU/CUDA in both types. A framed search takes typed
`frame=(center, rotation)` arrays and explicit `local_queries_device` output;
geometry, coefficients and physical components remain body-local. Scene's existing
`Pose.copy_frame_device` packs prepared device centre/cosine/sine inputs without
host trigonometry or numerical Torch work. See the [frame contract](fluxbridge-search.md#explicit-geometry-and-frame-updates)
for input/output conversions, independent shared-hash bodies, periodic spanning-wall
tiles, world tensor/body-load conversions and measured costs. There is no per-element vertex pose updater. Cell indices are int32;
per-axis counts above 2^24 in FP32 or int32 maximum in FP64 reject explicitly.

Packed `PolynomialField` device coefficients have shape
`(elements, monomial_count, components...)`, explicit `degree`, and the same
scalar dtype/device. The monomial order is `monomials(2, degree)`; powers are
relative to geometry.origins, the same-type triangle centroid for either
winding. This replaces the first-vertex convention; supplied raw monomial
coefficients must use that origin. There is no automatic rebasing. Shared field actions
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

Explicit query/adjacency and compiled coefficient updates advance device integer
generations in stream order, also on graph replay. Saved moments/weights,
field results and material actions retain only their dependency generations.
Saved stage error status remains invalid until that stage reruns successfully;
a valid owner update alone cannot resurrect a failed saved buffer.
Physical transposes, body loads and reconstruction loads reject stale results
with status 7 and NaN outputs; rerun the producing action to recover. Two batches
sharing adjacency invalidate independently. Coefficient-only updates preserve
valid coefficient-transpose weights, but invalidate field/material values.
`check()` diagnoses stale completed results explicitly; updates do not rewrite
every previously returned array. Use the producer's update methods: writing its
owned buffers directly bypasses this lifetime contract. Cross-stream users must
order updates and consumers with their own stream/event dependencies.

F3 preparation passes for current typed 2D triangles: the strict P3 FP32
products now meet unchanged budgets using the centred basis; all degree
combinations through nine and changed-input guards pass CPU/CUDA. Affine
preparation packs live products once. See [field/material preparation](fluxbridge-fields.md)
for the coefficient convention, original before/after errors, directly readable
cost/storage tables and remaining F4–F6 limits. Older integral-conditioning
receipts are not requalified by these pointwise checks.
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
move geometry or update search. Unframed batches use world geometry/reactions.
Framed batches retain local
geometry/reactions and return world forces and moments about the supplied world
centres. Ordinary periodic and spanning source-tile conventions are supported in
2D; see [frames and periodic walls](fluxbridge-frames.md). 3D body loads remain
unsupported. The reduction sums element nodal reactions; it does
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
geometric-centre complete-action fixtures pass in both types. A synthetic fixture
with interleaved ownership and every torque centre at the world origin fails
around 2e-5 against 1e-5 in FP32, dominated by inherited nodal material errors.
That failed diagnostic has no established representative body workload and does
not define a general support gate. That historical fixture does not qualify
moving state; current framed and periodic source-tile reductions have separate
checks in the frame contract. Keep measured failures visible with their actual
workload scope.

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
are device bool `(2,)`. Periodic search requires explicit opt-in/capacity and
support below half each periodic extent; see [the search contract](fluxbridge-search.md).
Parameters are owned
snapshots. Cell width/counts and particle/cell/hash preparation run on device;
all sort/scan scratch is retained. Core's existing `buildFixed` and `GraphedBuild`
entry points also specialize these slots. No Torch numerical operation or host
scalar extraction is introduced. FluxBridge joins the producer's device status
before traversing its output. Producer failures invalidate the complete action.

The current device-parameter Core producer/search checks include 2D/3D and
ordinary periodic images. Older particle consumers expecting a host `hCell`
remain outside this contract. Body-local frames use this same world producer,
with explicit same-type query conversion; no second particle hash is built.
No native implementation was added. The old host/Torch-input builder still uses
host readbacks/NumPy/wider calculations and eager temporaries; it is not a fallback
for the typed producer. The
[typed-producer comparison](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-typed-producer-20261114/typed-producer.md)
includes its cost as an explicitly unaccepted matched control. Independent host
fixtures in `validation/particle_hash.py` remain oracles, never runtime producers.

### Bounded triangle device actions

`prepare_device(queries, supports, pair_capacity=...)` owns query/support snapshots
and sparse forward/reverse adjacency from the supplied current particle hash.
Capacity bounds query-element pairs; it need not reserve the all-pairs product.
Insufficient capacity gates device status/live counts/outputs; `check()` reports
it explicitly. The old dense host-geometry preparation branch is removed.

`batch.update_device` reuses those buffers and invalidates saved results through
device generations. Every complete launch recomputes moments and weights. Fields
provide `transpose_device(loads, volumes, out)` into caller-owned storage.
Same-layout coefficient/material updates reuse retained storage; type/device/
shape/layout changes require reconstruction. These are physical primal actions,
not AD. See the [ownership contract](fluxbridge-ownership.md) for failures,
shared adjacency, graph replay, explicit stream ordering and source lifetimes.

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
algebra. Its extra branches target synthetic D/dt ranges reaching dt*D=1e60;
those ranges have no linked application requirement and do not justify this
complexity or a general stiffness qualification. See the design audit in HANDOFF.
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
