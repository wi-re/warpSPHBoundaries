# FluxBridge analytic implementation plan

**Foundation gate:** follow the root
[foundation repair plan](../FLUXBRIDGE_FOUNDATION_PLAN.md) before adding or
porting further geometry operations. The canonical supporting path is currently
unusable under the execution rules. Its F1–F6 gates precede the geometry sweep
below; this document does not authorize bypassing them or switching to native.
The complete pre-repair state is checkpointed at 7e34e3c. F1 ownership, F2
preparation/search and F3 field/material preparation now pass within their
published domains. F4 consumer/streaming, F5 storage/integration stability and F6
whole-path acceptance remain open; see HANDOFF and the root plan. CPU tuning is
recorded for later native multicore work and does not authorize native work now.

This is the implementation order for the [current consumer contract](fluxbridge-frontend.md).
It supersedes native-first, Scene-bridge and numerical-quadrature continuations.
**The immediate scope is Warp primal evaluation only.** This document is a plan,
not evidence that a geometry, precision or consumer is already qualified.

## Order and phase gates

Complete one sweep in the following geometry order before starting the next
phase. Do not implement triangle adjoints while later geometries still lack
Warp primals.

| Order | Geometry | A: Warp primal — current work | B: native primal — later | C: VJP — later | D: JVP — later |
|---|---|---|---|---|---|
| 1 | 2D triangle area meshes | First implementation milestone | After all A milestones | After all B milestones | After all C milestones |
| 2 | 2D polygon boundary meshes | After triangles | Same geometry order | Same geometry order | Same geometry order |
| 3 | 2D discs | After polygons | Same geometry order | Same geometry order | Same geometry order |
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
not tuning work deferred until scheme comparisons. The W^5 experiment was
rejected on this basis and its runtime paths have been removed. W^5 is missing
implementation. Preserve the failed receipts as evidence of rejection, not a
baseline or a primitive to restore. No nested beta-series replacement is allowed.

"Primal" includes requested integrals of kernel gradients, Hessians, viscosity
profiles and kernel powers: these are physical output quantities. It excludes
VJPs/JVPs of the evaluation program. Existing field transposes used to assemble
physical reaction/work are primal consumer actions, not permission to start
general reverse AD. No derivative tapes or unused derivative buffers in Phase A.

Typed triangle geometry/packed fields and resident CSR consume the existing
Core particle compact hash. Typed Core production, moving/periodic frames and
current 2D field/material preparation pass their foundation gates. F3 uses
centred polynomial coordinates and direct affine packing; its original FP32
product failures are repaired at unchanged budgets. See [F3 tables](fluxbridge-fields.md).
The remaining F4–F6 gates still precede the analytic geometry continuation.
F4 now includes bounded shared triangle differential jets and caller-owned 2D
device local response, supplied reconstruction transpose and bounded body loads; streaming and host wrappers
remain open. Small-batch launch tuning is deferred by user direction.

## Architectural starting point: the permeable fast path

Use the **shared prepared polynomial-contraction design** from the most recent
permeable/material operator work, rather than a new facade per geometry. Its
recorded lineage is checkpoint `b2f4cf4`, the historical
[shared-contraction description](fluxbridge-operators.md#shared-prepared-polynomial-contractions),
and the archived [prepared-field tests](../legacy/removed-evaluator-tests/test_prepared_fields.py).
Later forward-action work (`7c798f3`) and matched material baselines (`639cf92`)
are additional provenance: inspect the retained
[prepared-field assembly](../src/warpSPHBoundaries/native/tet_preparation.py)
and [material benchmark](../scripts/bench/native_material_bench.py) for workload,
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
[the evidence policy](validation.md). Each milestone records the exact source
revision plus dirty-source hash if relevant, command/environment, fixtures,
supported matrix, maximum errors, instruction audit, time distributions, memory,
unresolved cells and next action. Do not reuse historical native/quadrature
receipts to qualify this analytic path.

## B. Native primal sweep — after all Warp primals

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

## First work package

- [ ] Prerequisite: repair and accept the shared foundations under
  `FLUXBRIDGE_FOUNDATION_PLAN.md` before further geometry work.
- [x] A0: freeze consumer/output/units matrix, current errors and matched timings.
- [ ] A1: ordinary-FP32/FP64 analytic triangle moments and typed preparation/search.
- [ ] A1: shared translated weights and complete primal field/material actions.
- [ ] A1: independent numerical/work, lifecycle, CPU/CUDA and performance gates.
- [ ] A1: complete canonical execution without host numerical assembly, NumPy
  or substitute CPU libraries, precision conversion, material readback or
  implicit synchronization. Prepared-action checks do not close this gate.
- [ ] Finish missing triangle analytic terms, then continue A2–A6 term coverage
  in geometry order. Record qualification independently; leave B/C/D untouched.
- [ ] Compare complete required scheme bundles, then prioritize unresolved
  accuracy, lifetime and performance cells from that evidence.

The [A0 matrix](fluxbridge-primal-matrix.md) pins consumer revisions, units,
request semantics, error budgets, lifetime and measurement policy. Reproduction
tools are `scripts/bench/fluxbridge_primal.py`,
`fluxbridge_triangle_accuracy.py`, `fluxbridge_triangle_conditioning.py` and
`fluxbridge_precision_audit.py`, `fluxbridge_operator_accuracy.py`,
`fluxbridge_baseline_table.py` and the failing `fluxbridge_execution_audit.py`
in that directory. The [handoff](../HANDOFF.md) links the actual operator table
and execution audit directly. Receipts live outside the
checkout and include dirty-source manifests; see [HANDOFF.md](../HANDOFF.md).

A1 includes collected triangle moments, shared translated weights, physical
field transposes and point/affine material kernels. Typed triangle geometry,
the existing Core particle-hash producer, sparse forward/reverse CSR, P0–P3
bases/controls and degree-nine material products now prepare/update on device
in the selected type. The current frame/wall contract also checks moving and semi-periodic 2D state;
these slices do not close F4–F6.
F4 physical-input value guards and device total dissipation are implemented;
differential/local response and supplied reconstruction-transpose assembly now exist;
body reduction exists with a P0-torque gap and failed synthetic origin-centred
FP32 diagnostics (not a general body-load gate; see the HANDOFF design audit);
streaming remains incomplete. Older
host-input/BVH/wrapper branches still violate the execution rules; they are not
fallbacks for the typed path. F3’s former strict P3 FP32 pointwise failures
are repaired using centred coordinates and direct affine packing;
the [foundation plan](../FLUXBRIDGE_FOUNDATION_PLAN.md) records the current gates.
Actual CPU/CUDA execution and changed-input replay are separate from PTX checks.
The original triangle fixture failures are
resolved without changing their budgets. An interior Euler-flux identity also
removes severe small-element cancellation in real P3 actions, including FP64.
The attempted W^5 continuation was rejected: nested beta evaluation cost seconds
per interaction and expanded endpoint evaluation produced catastrophic errors.
Both runtime routes were withdrawn. `scripts/bench/fluxbridge_triangle_terms.py`
now reports missing implementation and exits nonzero. Independent oracles and
the rejected receipts remain available for a proper replacement.

**A1 qualification remains open; foundation completion is the immediate work.**
The current typed thin FP32 P3 application still misses the frozen budget;
small/rotated fixtures now pass in the [control-only comparison](fluxbridge-direct-material.md). The conditioning reproducer exits nonzero and does not
turn these failures into expected-failure acceptance. General selected-dtype
moving BVH/periodic state, angular wedge areas and canonical contact/body state
are also incomplete, as are the distinct Morris/alpha no-slip moment profiles
and frame contractions. Existing wider host/BVH preparation is not uniform FP32
qualification. No triangle acceptance, polygon implementation, native
implementation, VJP or JVP is claimed. Carry the failures into scheme comparisons;
do not make their isolated resolution a prerequisite for remaining term coverage.
