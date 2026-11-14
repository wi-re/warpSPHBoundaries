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
  Independent validation oracles are separate from production execution.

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
- Host geometry/query preparation and current device search retain wider
  arithmetic. End-to-end uniform FP32 still needs implementation/qualification.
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

Despite its name, current `prepare_device` constructs that envelope on the
host with NumPy/host adjacency; field batches also build reverse adjacency on
the CPU. It is not accepted device preparation. Only subsequent array updates
and analytic kernels have the stated selected-dtype execution boundary.

`batch.update_device(local_queries, supports)` snapshots changed inputs into
the same buffers. Every launch recomputes moments and weights. `batch.check()`
is the explicit synchronizing input/domain diagnostic. Invalid updated rows
produce NaNs, and disjoint rows overwrite poisoned scratch with zeros. Host
`batch.queries`/`supports` describe the initial preparation, not subsequent
device state. Geometry changes require recompilation. Moving culled/periodic
candidate sets require host repreparation and remain outside this update scope.

Fields share the same weights with `transpose_device(loads, volumes, out)`;
the caller owns its output. Same-layout field coefficient snapshots can be
copied with `update_coefficients_device`; degree/layout changes and material
model changes require recompilation. These are physical primal actions, not AD.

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
Morris/alpha no-slip moment profiles, canonical contact/body-load state and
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
