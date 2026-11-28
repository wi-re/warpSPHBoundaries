# FluxBridge analytic implementation plan

**Foundation gate:** F1–F6 are closed within their published current domains.
Whole-path enforcement and allocator peaks are in [execution acceptance](../docs/fluxbridge-execution.md).
See the [root gates](FLUXBRIDGE_FOUNDATION_PLAN.md),
[current operator baseline](../docs/fluxbridge-cost-stability.md) and HANDOFF. Current
work remains Warp primals only; native and AD are deferred. F5 includes bounded
raw/value storage, optional material Du only, grouped/two-channel differential
loads, finite-edge/collected profiles, wall/body accuracy repairs and the
consolidated FP64 CPU/CUDA pass. This foundation acceptance does not complete
the missing triangle analytic terms below. CPU/native multicore and small-batch
launch tuning remain deferred by user direction.

This is the implementation order for the [current consumer contract](../docs/fluxbridge-frontend.md).
It supersedes native-first, Scene-bridge and numerical-quadrature continuations.
**The immediate scope is Warp primal evaluation only.** This document is a plan,
not evidence that a geometry, precision or consumer is already qualified.

## Order and phase gates

**Mandatory 2D gate:** no native or VJP/JVP implementation until required Warp
primals work and are qualified across triangle area meshes, polygon domains and
discs, including their required consumers, FP32/FP64 correctness and measured
storage/performance. Foundation closure and fixed-rectangle runs do not close
this gate. The existing all-Warp prerequisite below remains in force; this is
not authorization to begin native work immediately after the 2D milestone.
Retained native primal/AD code is [semi-legacy reference material](NATIVE_PORT_PLAN.md),
not a port-ready implementation or an accepted temporary-storage design.

Complete one sweep in the following geometry order before starting the next
phase. Do not implement triangle adjoints while later geometries still lack
Warp primals.

| Order | Geometry | A: Warp primal — current work | B: native primal — later | C: VJP — later | D: JVP — later |
|---|---|---|---|---|---|
| 1 | 2D triangle area meshes | First implementation milestone | After all A milestones | After all B milestones | After all C milestones |
| 2 | 2D polygon boundary meshes | Directed-edge domain and first C2 delta+ comparison; user-authorized exception | Same geometry order | Same geometry order | Same geometry order |
| 3 | 2D discs | Public C2 occupancy and unweighted support area alongside A1/A2; full milestone after polygons | Same geometry order | Same geometry order | Same geometry order |
| 4 | 3D tetrahedral volume meshes | After discs | Same geometry order | Same geometry order | Same geometry order |
| 5 | 3D triangle boundary meshes | After tetrahedra | Same geometry order | Same geometry order | Same geometry order |
| 6 | 3D cylinders | After triangle meshes | Same geometry order | Same geometry order | Same geometry order |

The current priority is **analytic term coverage -> scheme comparisons ->
targeted numerical/performance work**. Implement every required primal term,
including profiles, polynomial fields and physical material/transpose actions,
before concentrating on one term's conditioning. Keep the geometry order above
for this coverage sweep. Missing formulas remain named implementation gaps;
they cannot be replaced by tessellation, numerical integration or removed paths.

Track **implemented** and **qualified** separately. Run independent checks and
measure costs as implementation progresses; failed cells retain their original
budgets and remain unqualified. They do not prevent work on the remaining
analytic terms. After coverage, compare the downstream schemes using their
actual term bundles, units and physical models, with identical geometry, inputs,
accuracy targets and hardware where their semantics match. Do not compare
different physical laws as though their outputs should coincide. Use the joint
accuracy/work/cost evidence to choose targeted fixes, rather than polishing an
isolated term first. Native and AD remain deferred until the Warp primal sweep
and its qualification are complete.

This distinction does not grant coverage to a broken evaluator. Catastrophic
errors and brute-force special-function iteration are rejected implementations,
not tuning work deferred until scheme comparisons. The former W^5 experiment was
rejected on this basis and its runtime paths remain removed. The current
positive Bernstein/remaining-mass implementation is a separate analytic
construction, extended through requested weights and jets; its numerical and
resource failures remain explicit. Preserve the rejected receipts as evidence
of rejection, not a baseline or a primitive to restore. No nested beta-series
replacement is allowed.

"Primal" includes requested integrals of kernel gradients, Hessians, viscosity
profiles and kernel powers: these are physical output quantities. It excludes
VJPs/JVPs of the evaluation program. Existing field transposes used to assemble
physical reaction/work are primal consumer actions, not permission to start
general reverse AD. No derivative tapes or unused derivative buffers in Phase A.

Typed triangle geometry/packed fields and resident CSR consume the existing
Core particle compact hash. Typed Core production, moving/periodic frames and
current 2D field/material preparation pass their foundation gates. F3 uses
centred polynomial coordinates and direct affine packing; its original FP32
product failures are repaired at unchanged budgets. See [F3 tables](../docs/fluxbridge-fields.md).
F6 is closed for that published domain; extend its enforcement to each new term.
F4 includes bounded shared triangle differential jets, caller-owned 2D device
local response, supplied reconstruction transpose, bounded body loads and device
streaming; the five host wrappers now reject or require typed resident inputs. Small-batch launch tuning is deferred by user direction.

## Architectural starting point: the permeable fast path

Use the **shared prepared polynomial-contraction design** from the most recent
permeable/material operator work, rather than a new facade per geometry. Its
recorded lineage is checkpoint `b2f4cf4`, the historical
[shared-contraction description](../docs/fluxbridge-operators.md#shared-prepared-polynomial-contractions),
and the archived prepared-field tests (`legacy/removed-evaluator-tests/test_prepared_fields.py` at tag `pre-cleanup-20261128`).
Later forward-action work (`7c798f3`) and matched material baselines (`639cf92`)
are additional provenance: inspect the retained
prepared-field assembly (`legacy/retired-runtime/native/tet_preparation.py` at tag `pre-cleanup-20261128`)
and historical material benchmark (`legacy/retired-drivers/scripts/bench/native_material_bench.py` at tag `pre-cleanup-20261128`) for workload,
ownership and cost breakdowns. They are not dependencies to restore or a reason
to start native/AD work during Phase A.
The current [field plan](../src/warpSPHBoundaries/fluxbridge/field_plan.py),
[material model](../src/warpSPHBoundaries/fluxbridge/material_plan.py) and
[device material actions](../src/warpSPHBoundaries/fluxbridge/material.py)
retain relevant contracts.

That historical fast implementation used tetrahedral quadrature. Reuse its
**separation of preparation, reusable moments and output contractions**, not its
integration algorithm, FP64 geometry preparation, correction buffers or removed
method selectors. It is architectural evidence, not a supported comparator or
permission to import archived production code. The current generic analytic
implementation still repeats work across field outputs; it is the starting
control, not proof that this fast design has already been restored analytically.

The common device pipeline should be:

```text
static geometry/profile/request/field compilation
  -> selected-dtype geometry, query/support updates and adjacency
  -> analytic primitive moments once per interaction
  -> required translated polynomial weights once per interaction
  -> shared, output-parallel field/material contractions
  -> deterministic query/body/reaction/work reductions
```

Concrete requirements:

- Compile the union of required requests and deduplicate analytic dependencies.
  Evaluate a primitive once per interaction, not once per field component.
- Share translated weights across scalar/vector/tensor fields and material
  outputs. Recover the historical high-order workload (220 moments / 910 packed
  outputs) as a regression workload, not a mandatory allocation for every query.
- Keep immutable plans/coefficients separate from bounded mutable batch storage.
  Existing `Evaluator`, `FieldEvaluator` and material compile/prepare/action
  contracts remain the frontend. Extend their internals for reusable device
  updates; do not add a second family of public geometry evaluators.
- Recompute query-dependent moments/weights after query/support/geometry changes.
  Reuse completed integrals only under an explicit unchanged-input lifetime;
  never infer cache validity from a reused pointer. Define coefficient-only
  update/recompile behavior separately from geometry updates.
- Warmed update/evaluate/contract actions allocate nothing, copy nothing to the
  host and do not synchronize for Python dispatch. Readback/status checks are
  explicit. Capacity overflow reports an error; it never chooses another method.
- Preserve deterministic reductions, physical units and per-body/element
  identities. Interior faces may cancel only when the mathematical fields and
  traces permit it; discontinuous material elements must remain distinct.
- Use ordinary FP32/FP64 through geometry, search/classification, integration,
  contraction and output. Audit both source types and generated instructions.
  Exact static algebra is separate; wider per-query preparation is not accepted
  as uniform FP32. Resolve search/BVH representation restrictions explicitly.
- Use stable analytic factorizations, local coordinates and ordinary scalar
  arithmetic. No quadrature, numerically integrated/fitted profiles, mixed
  evaluation or paired-float mode. An exceptional precision change requires
  application evidence, measured cost and explicit agreement.

## Parallel investigation after the full consumer comparison

Resume the active streams from the [2D closeout queue](plan-fluxbridge-2d-closeout.md).
It specifies the next public operation, dependencies, evidence for closure and
what to do when a cell fails. This document owns the milestone and sweep order.
The [A0 operator matrix](../docs/fluxbridge-primal-matrix.md) owns units and consumer contracts.
The [matched consumer baseline](../docs/fluxbridge-consumer-baseline.md) records the field
repairs and the compact-body versus distributed torque qualification.

## A0. Freeze the primal consumer matrix and baseline

Do this before optimizing the first triangle kernel.

1. Inventory actual library/downstream consumers and pin their source revisions.
   Read downstream code without adding a solver or Scene-provider dependency.
   Record each consumed channel/profile, sign, ordering, unit, measure, kernel,
   field degree and state/storage lifetime. Keep solver closures downstream.
2. Map each consumer to the common integral/field/material primitives below.
   State unsupported cells explicitly; do not mark support from matching a
   subset of output names. Distinguish closed-solid volume/area integrals from
   explicit surface measures and their constitutive laws.
3. Freeze reference fixtures and application error budgets before rewriting
   arithmetic. Include the current four raw-FP32 fixture failures as unresolved
   regressions to solve, not accepted coverage. Do not weaken tolerances.
4. Record a clean or precisely hashed dirty-source baseline for current analytic
   execution, including compilation/preparation, warmed action time and storage.
   Audit existing benchmark scripts before reuse: several import removed routes.
   Port timing/instrumentation helpers without restoring those dependencies.
5. Specify request pruning, capacity/lifetime rules and selected-dtype search.
   Establish the allocation/transfer counters and generated-code precision checks
   that every geometry milestone will inherit.

| Primal consumer group | Required contract |
|---|---|
| Occupancy/density/pressure | Kernel mass, required first/second moments and gradients, contractions and body IDs |
| Polynomial fields | Scalar/vector/tensor interpolation and kernel-derivative integrals; P0/P1 then P2/P3; products through required degree, up to the existing degree-nine contract |
| Viscosity and shifting | Actual consumed radial/Laplacian profiles, cover/cone and W^5 tensile outputs, with physical normalizations; a generic Hessian is not automatic viscosity parity |
| Permeable material work | PSD resistance action, skeleton coupling, fluid force, element/body reactions, dissipation, supplied-affine gradient loads and required physical transposes |
| Boundary state consumers | Required contact/distance/orientation, body transforms, motion/periodic context, changed-state updates, status, ownership and replay |

Simplex element fields use their existing polynomial bases; polygon/implicit
solids need explicit body-local Cartesian polynomial fields. Do not manufacture
an interior mesh or invent barycentric nodes for discs/cylinders. Surface laws
are not bulk resistance with renamed units. Derived pressure/porosity equations
and velocity reconstruction remain the consuming solver's responsibility.

Baseline outputs can bring up a geometry, but complete its analytic term set
before chasing individual errors. Inventory the frozen
kernel/profile/field matrix and existing C2/C4/C6/cubic kernel set before
declaring coverage complete; any omitted consumer/kernel cell remains
an explicit gap. Broadening kernels is not a reason to switch integration method.

## A1–A6. Warp primal geometry milestones

### A1. 2D triangle area meshes

- Make triangle integration the first implementation of the common analytic
  pipeline: finite, oriented, nondegenerate area elements; independent material
  traces and shared forward/reverse adjacency for physical assembly.
- Replace the repeated per-output translation in the current analytic field
  path with shared per-interaction moments/weights. Carry it through field and
  point/affine material actions; do not optimize only the density scalar.
- Resolve ordinary-FP32 cancellation with analytic reformulation and exact static
  coefficient collection. Use the retained ordinary native polygon formulations
  as mathematical evidence where useful, not as a runtime/native detour or a
  reason to restore protected triangle arithmetic.
- Test element interiors/exteriors, face/vertex/support-knot limits, small/thin
  elements within the stated domain, discontinuous adjacent fields, translation,
  rotation, support scaling, containment, periodic images and changed inputs.
  Include real P3 material contractions as well as individual moments.
- **Qualification:** CPU and available CUDA primal matrix in both precisions, independent
  error/work checks, persistent storage checks and the first benchmark receipt.

### A2. 2D polygon boundary meshes

Fixed directed polygons support ordinary P0–P3 values, gradients, Hessians
and physical coefficient loads. The fixed C2 delta+ comparison reached one
second on CUDA in both precisions, with the aggregate physical gates met.
Periodic fields, viscosity, contact and material actions each have their own
domain and release status. [Current 2D checkpoint](plan-fluxbridge-2d-closeout.md)
· [Fixed-wall simulation](../docs/fluxbridge-delta-simulation.md)

- Specialize the same analytic engine for oriented closed boundary loops,
  concavity, holes, disconnected components and explicitly defined complements.
  Define field origins/body ownership without converting the runtime to triangles.
- Reuse compiled profiles and shared contraction machinery from A1. Preserve
  winding/containment and the complete regular/exterior flux contributions.
  A boundary edge being outside support does not justify dropping needed flux.
- Validate against A1 triangulations with matching fields, independent analytic
  references, holes/complements and edge/vertex limits. Control triangulation
  error/field equivalence; a different interior field is not a valid comparison.
- **Qualification:** the same consumer contract without a `PolygonEvaluator` facade,
  plus scaling evidence over edge counts and candidate densities.

### A3. 2D discs

The public evaluator integrates the implicit circle. Resolved ordinary
P0–P3 fields and physical coefficient loads cover all four kernels, including
compact periodic discs. Nonperiodic constant-resistance materials support
polynomial skeleton velocities through degree three. The same frontend supplies
rigid contact, sectors and the fixed C2 delta-SPH mirror wall. The applicable
radius/support range varies by operation, particularly for small noncentric
discs. [Public domains and remaining work](plan-fluxbridge-2d-closeout.md)
· [Derivation and measurements](../docs/derivations/fluxbridge-disc-scalar.md)

- Derive analytic implicit-circle integrals for the frozen profile/request set,
  including weighted moments. Derive origin, tangent, full-support and exterior
  limits and inside/outside semantics explicitly.
- Establish a feasibility gate for every required primitive before coding a
  baseline-only replacement. If analytic special functions are needed, specify
  their identities, domains and selected-dtype evaluation/error/cost. No Gaussian
  arc rules, fitted profiles or polygon approximation in production.
- Feed the resulting moments into the same translated-weight/field/material
  pipeline; no separate weighted-disc method or evaluator.
- Validate against independent implicit references and converged A2/A1 mesh
  controls with their geometry error reported separately. Cover radius/support
  ratios, query at centre, near tangency and parameter changes.
- **Qualification:** implicit geometry verifies the shared consumer outputs in FP32/FP64,
  with analytic coverage and measured cost stated per profile/degree.

### A4. 3D tetrahedral volume meshes

- Extend analytic face/edge/volume recurrences and the shared preparation/
  contraction layout to tetrahedra. Preserve complete regular flux, orientation
  and containment; do not revive angular panels or sample storage.
- Resolve ordinary-FP32 analytic terminal primitives and high-degree conditioning.
  Establish dimensional scaling and component ordering against independent
  three-dimensional references before porting all material actions.
- Reuse A1's element-field semantics for P0–P3, discontinuous element fields and
  point/affine resistance work. Exercise the high-order permeable workload where
  translating once per interaction should matter most.
- **Qualification:** complete 3D volume consumer matrix, face/edge/vertex/near-coplanar
  limits in the supported domain, both precisions and memory/throughput receipts.

### A5. 3D triangle boundary meshes

- Implement closed, oriented triangle skins defining solids through the common
  analytic volume contract. Handle cavities, multiple components, winding and
  pose updates; invalid/open skins must not silently define a solid.
- Keep any requested open/embedded surface integral a distinct explicit measure,
  with its own units and consumer applicability. Do not silently cap an open
  mesh, thicken it into a volume or apply a bulk constitutive law to it.
- Validate closed skins against A4 tetrahedralizations and independent surface/
  volume references. Check shared-face cancellation only for equivalent traces.
  Include surface-kernel scale factors and normal/orientation reversals.
- **Qualification:** closed-solid parity plus each explicitly advertised surface-measure
  cell, with triangle-count/candidate-density performance and bounded storage.

### A6. 3D cylinders

- Specify the cylinder geometry before derivation: axis, radius, extent and cap
  semantics. Record infinite and capped/finite applicability separately; an
  infinite-cylinder result must not masquerade as a finite solid result.
- Derive analytic axial/projected profiles and remaining implicit integrals for
  all required quantities. No numerically integrated Chebyshev fits, angular/
  axial quadrature, cross-section-only substitute for a 3D kernel, or runtime mesh.
- Reuse disc primitives only where an analytic identity establishes their role
  with correct 3D normalization, axial moments and units. Use the shared material
  and output contractions; preserve axial/transverse distinctions.
- Validate axis/centre/tangent cases, rotations and radius/support ratios against
  independent implicit references and A5/A4 controls. Finite cylinders need cap/
  rim tests; infinite controls require a justified finite comparison domain.
- **Qualification:** the declared implicit-cylinder consumer matrix and both precision/
  performance gates. This completes Phase A only when A1–A5 remain passing.

## Common numerical and lifecycle gates

- Independent analytic/high-precision controls; quadrature is allowed only in
  separate validation oracles. Report oracle uncertainty and mesh-approximation
  error separately from runtime arithmetic error. Backend self-comparison is not
  an independent reference.
- Ordinary application cases and matched difficult cases for both FP32 and
  FP64. Neither precision is immune to adversarial cancellation. Conditioning
  limits must be explicit; existing guards cannot be removed to claim coverage.
- Measure-aware scaling, dimensions/signs, polynomial reproduction, partition,
  force balance, dissipative work and affine force/torque identities as applicable.
  Isolate periodic torque conventions rather than applying a nonperiodic identity.
- Fresh/changed query, support, geometry and coefficient cases; empty/disjoint/
  tangent rows overwrite poisoned scratch; shared outputs agree across request
  bundles. Capacity, aliasing and stale-state errors remain explicit.
- Audit allocations, host transfers and synchronizations in warmed actions;
  verify output reuse/ownership, streams and changed-input graph replay. Inspect
  FP32 generated code for FP64 operations/conversions and high/low emulation.
- Source and installed-consumer checks with Scene/Core, removed numerical paths
  and native dispatch blocked in Phase A. CPU checks, CUDA compilation, actual
  CUDA execution and graph replay are separate evidence; unavailable hardware
  leaves a named qualification gap.

## Performance gates at every geometry milestone

Correctness and performance are measured together. Do not defer performance
until all six geometries are implemented or trade integration/precision policy
for a faster timing.

1. **Baselines:** freeze the current generic analytic implementation and each
   accepted milestone with source/fixture hashes. Compare identical dtype,
   outputs, error requirements, geometry, query/support state, adjacency and
   hardware. The retired quadrature path may explain the design but cannot be
   presented as an equivalent supported analytic baseline.
2. **Workloads:** occupancy-only; normal wall output bundles; scalar/vector/tensor
   polynomial fields; point/affine resistance; degree-nine weighted workloads
   (55 monomials in 2D, 220 in 3D). Start ordinary query-count sweeps at
   1/32/128/2,048/32,768, then bound high-degree batches from actual storage.
   Vary interaction density, element/edge counts, support ratios and empty rows.
   Small query counts establish latency, not GPU throughput. Extend GPU sweeps
   through 131,072 and 1,048,576 interactions where storage permits; report the
   scaling curve and whether throughput has plateaued. Separate one-element
   reaction-reduction stress from distributed-element material workloads.
3. **Separate costs:** cold compilation, immutable preparation, adjacency/update,
   analytic moments, translated weights, contractions/reductions, warmed complete
   action, end-to-end preparation/update plus action, and explicit readback.
   Report launch counts, interactions/s, action latency and memory, not only
   per-term or per-output throughput. No solver-throughput claims from components.
4. **Measurement:** warmed repetitions, interleaved A/B runs and device events
   with submission/wall time reported separately. Serialize GPU measurements,
   record hardware/software/clock/load context and dispersion. Keep profiling
   runs separate from ordinary timings; do not compare unlike source receipts.
5. **Storage/operation checks:** warm allocation count zero; no host readback in
   the hot action; linear bounded per-interaction storage for the required moments/
   weights and outputs, rather than translation-terms times output-components.
   Account separately for static plans, batch capacity, allocator peak and any
   bounded streaming. Phase A allocates no VJP/JVP companions.
6. **Decision:** flag a median regression above 10% and measured noise as it
   appears; this is an alert threshold, not permission to ignore smaller
   regressions. Record every credible regression and its accuracy/storage/cost
   tradeoff. Compare the full scheme bundles before choosing a term to optimize;
   do not let isolated tuning displace the analytic coverage pass. No unsupported
   speedup claims or hidden scope reduction to pass.
   Express operator rates in millions of actual query-element interactions/s,
   not scalar output counts or quadrature samples. Flag every rate below one
   million/s as suspicious, including CPU results; retain its scope and measured
   bottleneck. Seconds per interaction are rejected work, not routine tuning.

Keep raw measurements and machine-generated receipts outside the checkout, per
[the evidence policy](../docs/validation.md). Each milestone records the exact source
revision plus dirty-source hash if relevant, command/environment, fixtures,
supported matrix, maximum errors, instruction audit, time distributions, memory,
unresolved cells and next action. Do not reuse historical native/quadrature
receipts to qualify this analytic path.

## B. Native primal sweep — after all Warp primals

This phase is blocked now, including by the mandatory full-2D gate above.
Audit retained native source only as historical mathematics; port current
bounded storage and analytic preparation rather than its old work/weight,
profile, error and AD buffers. Reusing old native code does not waive any gate.

Repeat A1–A6 in the same order. Port the settled analytic expressions and
prepared-weight/contraction pipeline to native C++/CUDA under the same frontend,
layouts, units, dtype, guards and ownership contract. Share the mathematical
specification/code generation where practical; do not fork numerical policy.
No alternate facade or fallback through old native/Scene implementations.

Qualify native outputs against pinned Warp primals and independent references,
including changed inputs, installed consumers and CUDA/replay. Re-run the same
performance workloads; native acceleration is measured, not assumed. Add an
explicit native backend only for qualified cells; do not silently change the
Warp default. No VJP/JVP implementation during this sweep.

## C. VJP sweep — after all native primals

Repeat the geometry order, establishing each pullback on Warp then porting the
same contract to native. Inventory actual differentiable inputs first: query/
support, geometry/implicit parameters, polynomial/material controls and supplied
consumer inputs. State fixed topology/adjacency and boundary differentiability
domains; do not claim derivatives through discrete search/classification.

Use load-weighted adjoint identities, finite-difference/directional references,
physical work identities and matched backend checks. Preserve total weighted-
integral derivatives versus kernel-only derivative outputs. Bound saved primal
state/recompute costs and owned snapshots; benchmark primal alone versus
primal+VJP and reject hidden full-Jacobian materialization.

## D. JVP sweep — after all VJPs

Repeat the geometry order, Warp then native. Use the same input/output and
fixed-topology scopes, not a differently normalized forward-mode interface.
Check finite differences and `<bar_y, J v> = <J^T bar_y, v>`, including physical
scaling, zero directions and changed inputs. Keep tangents in selected dtype;
bound tangent storage and measure primal versus primal+JVP. Higher-order AD is
outside this plan unless separately requested.

## Triangle term completion: no additional intermediate storage

**Current user-directed sequencing exception:** implement canonical polygon
domains now and compare delta+ wall quantities/then complete simulations with
the previous analytic-wall results. The [directed-edge specialization](../docs/derivations/fluxbridge-polygon-domain.md)
reuses the triangle Green primitives, typed Core search and bounded buffers.
This explicitly supersedes the earlier requirement to wait for all A1 cells
before any polygon work; unfinished triangle terms remain open. The previous
Scene bridge is not restored, and no native/AD continuation is authorized.

**Triangle W⁵ term closeout.** Each precision admits all 220 scalar weights
and all 1,320 scalar, gradient and symmetric Hessian components across the four
kernels through degree nine. The separate field and physical load limits are
listed below. Degrees above those limits are outside the published bound action.
[Release checks and source](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)
P0 scalars, gradients and Hessians are available for C2/C4/C6/cubic in FP32/FP64.
The C6 gradient reuses the analytic tensile boundary integral with the
raw request's normalization. The four linear scalar pairs use support-anchored
radial tails, with an explicit cubic knot split. Both components pass the relative
exterior gate in both precisions.
[First-moment derivation and measured cost](../docs/derivations/fluxbridge-power5-first-moments.md)
Raw derivatives through degree nine use bounded query reduction for all four kernels in both precisions. Raw scalars reach degree nine for all four triangle kernels in both precisions. Higher raw weights reject before device setup. The bound physical field and load actions
also cover mixed scalar and derivative bundles through degree nine for
C2/cubic, eight for C4 FP32, seven for C4 FP64 and six for C6.

The internal weighted/angular candidate compiled all degree-nine weights/jets,
but its original 6,600-cell CUDA FP32 inventory failed 117 cells. Exterior relative errors
reach 149.33%, and all four dense candidate bundles spill in their cached
production PTX. These failed cells do not count as acceptable implementation;
they are withdrawn from canonical calls. The old C6 FP32 P0 y-gradient failed
at h=0.7 with scaled error 1.297e-5. See the revised public result in the
[numerical/resource inventory](../docs/fluxbridge-cost-stability.md#fifth-power-term-extension)
and [derivation and exact scope](../docs/derivations/fluxbridge-power5-terms.md).

Explicit analytic workspace and profile tables remain zero bytes. Requested
results, compiler local storage, complete throughput and allocator peaks are
separate gates; no full cost/storage acceptance is claimed for the new family.
A0/F1–F6 remain closed for their published domains. The
[2D closeout](plan-fluxbridge-2d-closeout.md) tracks downstream consumer replays separately.
Point torque covers constant skeleton velocity with P0–P3 resistance for all
four kernels. Compact and single-axis spanning triangles and polygons support
periodic contact. The [2D closeout queue](plan-fluxbridge-2d-closeout.md)
records the separate rotating-body work question and the public disc occupancy and support-area rows.
Triangle support-sector assembly is implemented
through the existing caller-owned API; see [direct terms](../docs/fluxbridge-direct-triangles.md).
The constant-triangle direct continuation now connects live field actions and
physical coefficient loads, P0 material force/work/A/b/local response/body-force
and stream consumers. Solver-specific pressure, mirror/Morris viscosity,
detection, shifting and supplied-fluid delta RHS assembly live in warpSPH;
their analytic functions remain here. The full consumer comparison is kept
separate from primitive timings in the [direct-chain contract](../docs/fluxbridge-direct-triangles.md#constant-triangle-consumer-chain)
and [full consumer baseline](../docs/fluxbridge-consumer-baseline.md). All 552 concentrated
direct cells pass independent checks. The 12 distributed pressure torque
exceedances remain conditioning diagnostics. Use the [connected square](../docs/fluxbridge-consumer-baseline.md#compact-square-rigid-coupling)
to qualify compact-body pressure, viscosity and rigid response at the published
budgets.
The torque and contact qualifications apply to the individual material and geometry domains above.
Alpha's degree-2..4 raw moments and
fixed free-slip C2 action now use direct local contractions with zero analytic
workspace. [IISPH and all three DFSPH variants, including matched impact results and
explicit qualification limits](../docs/fluxbridge-incompressible.md) remain distinct from completing every term package. The named Sun-2017 preset
is connected and checked; [ACSPH](../docs/fluxbridge-acsph.md) now connects default AC-2L wall smoothing and the
complete unshifted pseudo-time simulation, alongside pressure evolution and
signed momentum. The [2D ACSPH continuation](plan-fluxbridge-acsph.md) assigns
the rejected configurations to finite implementation and qualification gates;
3D is excluded from that continuation.
The published triangle operations define the consumer outputs to check on
polygons and discs. Qualify each integral on its own domain and compare
different boundary shapes under geometric refinement.

### Binding storage and execution rules

- Add **zero intermediate allocations, retained or transient**: no new global
  or shared scratch arrays, per-pair/per-element arrays, profile tables, endpoint
  packs, moment/translation caches, wider workspace rows, extra channels or larger
  worker pools. Existing explicit caches and optional material preparation must
  not become prerequisites or defaults for these terms.
- Reuse existing bounded workspace and reduction buffers. Produce only requested
  outputs; consume local endpoint/moment values immediately, sharing them among
  live contractions. Where lifetimes conflict, use bounded finite recomputation
  or another pass through the same workspace. No long series or nested
  special-function iteration to replace storage.
- New physical result channels require explicit caller-owned output buffers.
  Account for their exact bytes separately; never relabel intermediates as
  outputs. No larger adjacency, stored clipped polygons or hidden contact cache.
  If an action cannot satisfy this contract, leave it unsupported and report why.
- Compare retained bytes and native/pool peak against the current path at matched
  dtype, workload, capacity, worker count and outputs. Intermediate storage must
  not increase; existing 8 MiB CPU / 128 MiB CUDA analytic ceilings are ceilings,
  not permission to grow a smaller action. Inspect registers and compiler spills:
  a private array or extra local-memory traffic is not a storage-free solution.
- Keep ordinary FP32/FP64, analytic preparation/integration, existing guards,
  units, deterministic reduction contracts and canonical device execution.
  No numerical host libraries, precision conversions, implicit readback/sync,
  native dispatch or AD implementation.

### Ordered work packages

Before each package, map its actual consumers to the
[pinned consumer matrix](../docs/fluxbridge-primal-matrix.md): output components, kernel,
polynomial degree, sign, units, regularization and lifetime. Record existing
buffer reuse and local recurrence state before coding. This is a small contract
check, not another foundation redesign or dense all-combinations coefficient pack.

| Order | First correctness target | Complete deliverable | Storage approach |
|---|---|---|---|
| 1. W^5 tensile | One P0 `int W^5` scalar on a clipped triangle for one consumed kernel, then one tensile component. Start with W2; do not start with P3 or all jets. | `T=(1/5) int grad_x(W^5)` with required signs/scaling; then consumer-required polynomial/derivative requests and four-kernel coverage. Derive finite analytic primitives before expanding coverage. | Reuse finite-edge/arc machinery and shared endpoint quantities locally. Contract requested terms immediately; no expanded W^5 profile pack or retained high-degree moments. |
| 2. Morris no-slip | Zeroth scalar moment of `W'(r) r/(r^2+eta^2 h^2)` at the consumer's eta. | Supplied wall-distance moments through order two, Morris first spatial moment, identity-tensor actions and moving-frame contractions. Preserve the actual regularized law. | Derive the regularized endpoint primitive; stream its finite recurrence through existing workspace. No fitted integral profiles or precomputed eta tables. |
| 3. Alpha no-slip | One component of `int (W'/r) yhat tensor yhat`. | Required symmetric tensor components and wall-distance moments through order two, with frame contractions and analytic origin limits. A generic Hessian/Laplacian is not this law. | Reuse Morris/ordinary radial quantities only where identities apply. Consume tensor components in turn; no separate tensor-moment pack. |
| 4. Angular-wedge area | One triangle intersected with a support disk and one supplied sector. | Exact sector convention, angular axis/wrap, full/empty/tangent cases and deterministic query sums; units L^2. Full-disk area is the control, not the answer. | Reuse current candidates and analytic line/circle endpoints; clip/consume locally without retaining vertices, interval lists or a new candidate graph. |
| 5. P0 body torque | One point-material interaction's scalar 2D couple about a supplied body centre. | Exact integrated first force moment for point and supplied-affine materials, body reduction and moving/periodic conventions. Centroid crossed with total force is insufficient. | Contract needed first moments directly into the torque output. Reuse current workspace/reduction buffers; use a separate torque pass if needed instead of widening reaction records. |
| 6. Contact/hit/state | One triangle boundary feature's signed distance, fluid-facing normal and hit/body identity. | Canonical resident contact outputs with pose/motion/periodic updates, invalid/stale-state guards and deterministic feature ownership. Reuse Scene/Body and existing exact search/geometry; rigid-body integration remains downstream. | Establish caller-owned result buffers first. Reuse current search/reduction capacity; no contact cache, CPU assembly or new body-state mirror. |

Packages 2 and 3 now provide the six regularized Morris and twelve alpha
moments, fixed C2 free/no-slip reflection and the geometric quadratic no-slip
balance, with zero analytic workspace. The published thin alpha case passes
relative budgets after homogeneous interior flux removes support-tail
cancellation. [Morris reduction](../docs/derivations/fluxbridge-morris-viscosity.md)
and [incompressible integration](../docs/fluxbridge-incompressible.md) document the
exact law, inherited close-wall guard and physical assembly. Morris's optional
discrete-complement model now recomputes fluid moments from the existing CSR,
with coverage/passivity guards and no retained moment pack. Circular turning
frames require the later disc geometry; moving-body assembly is not claimed
by this fixed-tank implementation.
Triangle angular-wedge area now has local analytic assembly through
`sector_area_device`, sharing the canonical search/update/result contracts;
the [direct adoption](../docs/fluxbridge-direct-triangles.md) records independent sector
checks and current execution scope. Moving contact and integrated torque have
separate [frame](../docs/fluxbridge-frames.md) and [material](../docs/fluxbridge-direct-material.md) contracts.
These remaining consumer scopes do not become accepted through raw-moment
coverage or the executed trajectories. W^5, torque and contact packages
retain their existing separate acceptance gates.

P0 affine material reconstruction remains **explicitly unsupported**: a constant
test basis cannot reproduce position. Extra moments do not repair that basis.
P1–P3 affine reconstruction and existing body/frame actions remain covered.
The last two packages are consumer assembly/API work, not new radial profiles.
For contact, specify distance/query scope and prove candidate completeness;
integral-support adjacency alone does not establish nearest-boundary coverage.
Internal triangulation edges must not become solid contact surfaces. Resolve
these semantics using existing representations before selecting a search path.

### Correctness first, then complete coverage and measured cost

1. **Prove the small target.** Derive and document its finite endpoint formula,
   normalization, limits and operation/storage requirements. Use an independent
   refined oracle outside runtime. Begin with ordinary FP32 clipped geometry,
   then exterior and containment cases in the published practical domain.
   Include rotation/translation and support scaling. Reject catastrophic error,
   unstable expanded endpoint subtraction and brute-force evaluation; the removed
   W^5 beta-series implementation is not a starting primitive.
2. **Extend only a credible primitive.** Check the small target at unchanged
   `1e-5` FP32 budget before adding dependent components/degrees. Add only the
   moment union required by actual consumers, then all required kernels and
   point/affine contractions. Check units, reproduction, force/torque balance,
   dissipative work and physical transpose identities where applicable. Keep
   implementation and qualification separate; a failed cell is never accepted
   support. An unresolved family stays visible while independent packages proceed.
3. **Qualify the complete action.** After FP32 outliers are resolved, make one
   consolidated FP64 pass at `1e-10`; repeat CPU and CUDA independently. Extend
   F6 guards to construction, profile preparation, updates and assembly. Check
   changed inputs, poisoned/empty outputs, reuse, allocation-free warmed calls,
   streams/replay, retained bytes and allocator peaks. No fresh storage exception.
4. **Measure at stable milestones.** Make one early cost/resource sanity check
   on each working scalar to reject pathological algorithms. Do not benchmark
   every correctness edit. Once its complete family is correct, measure
   preparation/search, moments, translations, contractions/reductions, complete
   warmed action, launches and storage. Report CPU/CUDA FP32/FP64 separately in
   millions of actual interactions/s; use large-batch GPU scaling and identify
   shared-GPU contention. Flag rates below 1 M/s and explain the bottleneck.
   Report static registers/spills; distinguish unavailable executed traffic and
   occupancy counters. CPU tuning stays deferred; compute-bound FP64 comparisons
   account for this GPU's 1/64 scalar FP64/FP32 peak.
5. **Close A1 and the authorized polygon comparison separately.** Finish required analytic terms and consumer
   actions, then compare complete downstream scheme bundles on matched workloads
   and semantics. Use those results for targeted cost/conditioning work. Publish
   readable per-operator accuracy/throughput/storage tables with unsupported cells
   explicit. A1 closes only when its required gates pass, not on recorded failures.
   The polygon comparison and the public disc C2 occupancy and unweighted support area proceed alongside
   the remaining A1 cells. Later complete the disc matrix, then continue with
   tetrahedra, triangle skins and cylinders in their stated order;
   native, VJP and JVP remain deferred.

Each package leaves a derivation/API contract, independent regression tests and
an extension of existing benchmark drivers, not another facade. Keep exact
source manifests, commands and detailed receipts in the external archive under
[the validation policy](../docs/validation.md). Replace current status in HANDOFF and
the operator baseline; do not append a work-log tree or benchmark history here.
