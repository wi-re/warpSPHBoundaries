# Historical snapshot — superseded

The active contract is [FluxBridge](../docs/fluxbridge-frontend.md).
This snapshot describes removed entry points and must not guide new consumers.

# FluxBridge consumer frontend

FluxBridge is the canonical evaluation frontend for geometry, requests, polynomial fields
and resistance materials. **Constructors default to `backend="native"`.** Use
`backend="warp"` explicitly for Warp execution. Both reuse the same data models.
Direct native evaluators and old Scene/edge evaluation entry points are
[legacy compatibility paths](../legacy/README.md).

Numerical integration is family-specific: the FluxBridge name does not imply
analytic integration or uniform precision across all retained implementations.
See [integration methods and porting](#integration-methods-and-porting) before
replacing a downstream evaluator.

```text
application / warpSPH wall consumer
             ↓
Scene bodies / representations → FluxBridge evaluation frontend
             ↓
native C++/CUDA or explicit Warp backend
```

Scene is the maintained body/geometry layer: it owns bodies, local geometry
representations, poses, rigid kinematics and periodic context. It is independent
of a particular SPH scheme and is not deprecated. FluxBridge owns the evaluation
contract and backend selection. Scheme-specific closures, pressure laws and
time integration belong to warpSPH. Older Scene evaluation orchestration is
being consolidated behind FluxBridge; the Scene geometry model remains.

## Evaluate geometry

```python
from warpSPHBoundaries.fluxbridge import Geometry, Evaluator, baseline

geometry = Geometry([[[0., 0.], [2., 0.], [0., 2.]]], dimension=2)
evaluator = Evaluator(
    geometry, baseline(2), backend="native", device="cpu",
    method="conditioned_boundary", precision="float32", compact=True,
)
batch = evaluator.prepare([[0.2, 0.2]], supports=1.)
device_values = batch.launch()  # reusable backend-owned output
values = batch.numpy()          # explicit readback, [query, request]
assert evaluator.backend == "native"
```

This example explicitly selects numerical boundary quadrature through
`method="conditioned_boundary"`; it is not the analytic polygon route.

Changing `backend="warp"` selects the Warp implementation of that request.
Factories return the selected implementation directly: launch/capture paths gain
no proxy, environment switching, copies or extra dispatch. Native device arrays
are Torch tensors; Warp device arrays are Warp arrays. Host `evaluate()`/`numpy()`
results use NumPy. Backend-specific derivative/device methods remain explicit.

The frontend also exposes `FieldEvaluator`, `differential`, `DeviceSearch`,
`SolidEvaluator`, `PolygonEvaluator`, `BoxEvaluator`, `PlanarEvaluator`,
`RadialEvaluator`, `CircleEvaluator`, `CylinderEvaluator`, disk/weighted-disk/
disk-array and sphere/planar-shell evaluators. Their supported parameters and
methods remain family-specific. For simulation loops prefer `.simulation(...)`
on solid/polygon evaluators, followed by device `update()`, `check()` and cached
`contract()`. Workspace factories infer their owner's backend and reject a
conflicting explicit backend.

Native polygon evaluators expose `simulation_bytes(query_count, pair_capacity)`
to preflight the base workspace allocation across multiple owners. It reports
the same bytes as a fresh simulation workspace, excluding immutable evaluator
arrays, lazy derivative companions and consumer-owned snapshots. It allocates
no arrays and performs no device readback.

Native polygon workspaces and adjacency also expose eager `check_status()` when
the successful pair count is not needed. It preserves the same status errors and
overflow diagnostic as `check()`, with one successful status readback rather than
a second pair-count readback. Neither host check belongs inside graph capture;
device status collection retains its separate acceptance/lifetime contract.

Native polygon workspaces additionally expose first-order W moment
`moment_jacobian()`, `moments_vjp(load)` and `moments_jvp(dx, dh)` for fixed
geometry. These cover lambda/G/Cov query/support products, with lazy bounded
companion storage and explicit warmup before capture; see the
[operator contract](fluxbridge-operators.md#compact-polygon-w-moment-products).

Native wcsph/extended polygon workspaces also provide physical-Laplacian
`laplacian_jacobian()`, `laplacian_vjp(load)` and `laplacian_jvp(dx, dh)`.
Explicit `laplacian_activity=True` enables raw pre-scaling flux metadata for
coverage guards, in the evaluator precision; see [the units, lifetime and guard contract](fluxbridge-operators.md#compact-polygon-laplacian-products-and-activity).

Native extended polygon workspaces provide `extra_jacobian()`, `extra_vjp()`
and `extra_jvp()` for physical first moments and the selected cover units.
Explicit `cover_mode="gradient"` requests the normalized cone gradient directly;
default area units are preserved. See
[products/units](fluxbridge-operators.md#compact-first-moment-and-cover-products).
The Scene transition bridge also supports an explicit
[`profiles=("tens",)` partial request](fluxbridge-operators.md#selective-scene-bridge-profiles),
without preparing scheme-W/viscosity groups. An explicit empty profile tuple
prepares contact geometry only, with no coefficient plan. Its requested W^5
evaluation remains the existing stable implementation.

Native is the **execution default**, not a promise that every family is fastest.
Backend selection adds no automatic backend fallback, numerical-method
substitution or precision promotion. Existing family-internal defaults,
conditioning branches and resource/domain guards still apply; the Scene
exceptions are listed below. In particular:

| Method/family | Precision contract |
|---|---|
| General native `analytic` | FP64 or explicit `float32_compensated`; ordinary FP32 rejects |
| 2D `conditioned_boundary` | Ordinary FP32/FP64; explicit numerical boundary quadrature |
| 3D volume-tet `tet_quadrature` | Ordinary FP32/FP64 with existing preparation/convergence checks |
| Native compact polygons | Uniform ordinary FP32/FP64, including topology, profiles, assembly and products; C2/C4 |
| Other specialized solid bundles | Their existing FP64/protected FP32 contracts remain family-specific |
| Reduced primitives and weighted quadratures | Family-specific contracts; baseline-only and degree-nine families are distinct |
| Legacy full-channel box/disk tables | Native FP32 remains unqualified |

Precision, method, search and device defaults have not been widened or silently
changed. Only canonical frontend **backend selection** now defaults to native.
See [native implementation contracts](native-primal.md) and
[qualification scope](../parked/NATIVE_PORT_PLAN.md).

## Integration methods and porting

The methods below sit behind the existing canonical FluxBridge constructors,
requests and preparation/output contracts. Documenting them does not require a
new consumer facade or a change to call signatures. Preserve the selected
family, method, kernel, normalization, physical units, precision and qualified
derivative/device scope during a construction-only port. Families are not
interchangeable merely because they share requests or output channels.

| Entry point / scope | Integration actually performed | How it is selected |
|---|---|---|
| Native compact `PolygonEvaluator` | Analytic power/log edge antiderivatives | Existing compact polygon route; no quadrature fallback |
| Warp `PolygonEvaluator`, simplex `SolidEvaluator` | Analytic edge/simplex integrals | Separate implementations; their FP32 protection/topology policies differ from native compact polygons |
| General `Evaluator`, fields/materials using it, `BoxEvaluator`, analytic `PlanarEvaluator` | Analytic boundary integrals | `method="analytic"` (default) |
| `RadialEvaluator` plane/sphere baseline | Analytic radial primitives | This family; distinct from sphere-shell quadrature |
| `CircleEvaluator`, `CylinderEvaluator` | Fixed-order Gaussian curved-boundary flux quadrature | Inherent, including default construction; normally 24 nodes, 32 for FP64 cubic cylinders |
| `DiskQuadratureEvaluator`, `DiskArrayEvaluator` | Circle-boundary quadrature | Explicit class name for the former; `DiskArrayEvaluator` defaults to `method="circle_quadrature"` |
| `WeightedDiskEvaluator`, disk arrays with `method="volume_quadrature"` | Interior disk quadrature with two-order acceptance/refinement | Inherent in the weighted family or explicit array method |
| `SphereShellEvaluator` | Sphere-shell quadrature with two-order acceptance/refinement | Inherent in this family |
| General `method="conditioned_boundary"` / `"tet_quadrature"`; planar `method="shell_quadrature"` | Boundary / tetrahedral / spherical-shell quadrature | Explicit method selection; `conditioned_boundary` means numerical integration |
| `SceneBoundary`: ordinary FP32 surface edges | Chebyshev-profile Gaussian edge quadrature, normally 8 nodes / 6 panels | Automatic precision-dependent Scene default, including fused groups |
| `SceneBoundary`: W⁵ tensile profiles | Chebyshev-profile Gaussian quadrature, 16 nodes / 8 panels, in FP32 and FP64 | Automatic when the tensile group is requested; the normal non-lean aggregate layout includes it |
| Scene small/thin three-vertex `SurfaceRep` | Adaptive triangle area quadrature replaces edge results | `conditioned=True` by default; geometry/support-dependent branch, with status/estimates |

Cylinders also construct approximate projected-kernel Chebyshev profiles using
host quadrature. This preparation is separate from runtime flux quadrature.
Legacy Scene disk tables are interpolants built from a numerical circle
reference; a runtime table lookup is not a fresh quadrature evaluation.
Legacy Warp FEM triangle pair evaluation also has an automatic 8-by-8 Gaussian
branch for eligible far/small elements. These retained mechanisms do not become
analytic by being reached through `SceneBoundary` or an `AnalyticBoundary` type.

Quadrature can preserve exact geometry and the same physical integral while
changing integration error, convergence requirements and cost. A rule that is
polynomial-exact in real arithmetic is still quadrature. Weighted disk/sphere
preparation can increase rule order and reports it in `batch.quadrature`; this
is order refinement, not a change from FP32 to FP64. Existing finite accuracy
checks are not universal error bounds. Do not introduce or substitute an
integration method silently during porting; obtain explicit agreement first.

### Precision is separate from integration method

There is **no repository-wide guarantee of end-to-end uniform precision** yet:

- Native compact polygons use the selected ordinary FP32 or FP64 throughout
  geometry/search/classification, evaluation, assembly and qualified products.
  Exact/static host construction remains separate from evaluation.
- Standalone circle/cylinder/disk, weighted-disk and sphere-shell kernels use
  selected ordinary FP32/FP64 arithmetic and device buffers. Host input
  normalization, profile/rule construction and acceptance checks can use FP64
  or wider arithmetic, including per-`prepare()` query-dependent work. Thus
  selected kernel precision does not promise an entirely FP32 host pipeline.
- Where supported, `precision="float32_compensated"` explicitly selects paired
  FP32 arithmetic; it is not ordinary FP32 and is not selected automatically.
  Ordinary circle/disk flux sums also retain scalar compensated summation;
  that is distinct from a high/low number representation.
- Simplex `SolidEvaluator(precision="float32")` defaults to protected two-float
  arithmetic through `conditioning="protected"`; its native simulation search/
  indexed inputs retain FP64. Warp `PolygonEvaluator` also retains protected
  FP32 integration and FP64 search/orientation predicates. Neither has adopted
  the native compact polygon uniform-precision contract. This protected default
  is distinct from the explicit `float32_compensated` precision option above.
- Scene precision is process-configured. FP32 edge arithmetic can coexist with
  FP64 geometry, kinematics/topology and output storage. The conditioned triangle
  area evaluator uses FP64. `SceneBoundary.execution_dtype` reports configured
  edge arithmetic, not the dtype of every retained internal branch.
- General native analytic evaluation still rejects ordinary FP32; its supported
  contracts are FP64 and explicit paired FP32. Legacy table routes retain their
  existing qualification limits.

Port the interface without changing these mechanisms first. Adoption of uniform
precision for another family is separate numerical implementation work requiring
fresh accuracy, cost, CUDA and downstream qualification. The compact polygon
precision contract must not be generalized to Scene-backed paths.

## Circles and cylinders

These use the same frontend, request contract and backend selector. Reduced
geometry is supplied as signed distance from the boundary, outward radial
normal, radius and support; a cylinder also takes its axis:

Both evaluators use numerical Gaussian flux quadrature by default, despite
their geometry-only names. `nodes=` controls its order. Ordinary FP32/FP64 selects
kernel arithmetic; host preparation retains the wider arithmetic described above.

```python
from warpSPHBoundaries.fluxbridge import CircleEvaluator, CylinderEvaluator

circle = CircleEvaluator(backend="native", precision="float32")
circle_batch = circle.prepare([0.1], [1., 0.], 1., radii=0.5)
circle_batch.launch()
circle_values = circle_batch.numpy()  # 15 baseline channels

cylinder = CylinderEvaluator(backend="native", precision="float32")
cylinder_batch = cylinder.prepare(
    [0.1], [1., 0., 0.], 1., radii=0.5, axes=[0., 0., 1.],
)
cylinder_batch.launch()
cylinder_values = cylinder_batch.numpy()  # 28 baseline channels
```

Use `backend="warp"` for the matching Warp implementation. Optional `requests`
select baseline subsets. `solid="outside"` represents an exterior/tube domain.
The cylinder is infinite, with no end caps. These reduced evaluators support
combined moment/derivative degree at most two, not arbitrary degree-nine fields.
Weighted disk/shell integration is a separate explicit family under the same
frontend. No separate public backend API is needed for round primitives.

## Fields and permeable resistance

```python
import numpy as np
from warpSPHBoundaries.fluxbridge import Geometry, ResistanceMaterial

geometry = Geometry([[[0., 0.], [2., 0.], [0., 2.]]], dimension=2)
material = ResistanceMaterial(
    geometry, [[np.diag([2., 5.])]], np.zeros((1, 3, 2)),
)
compiled = material.compile(
    backend="native", device="cpu", method="conditioned_boundary",
    precision="float32", compact=True,
)
batch = compiled.prepare([[0.2, 0.2]], 1.)
loads = batch.apply([[1., 0.]], [1.])
```

The same model can `compile(backend="warp", ...)` for comparison. Constructor
`backend=...` sets the model's preferred backend. `prepare()` is a convenience
compile-and-prepare operation; `compile()` snapshots static material data.
`apply_device()` consumes selected-backend arrays and reuses output buffers;
`apply()` uploads/reads back. Reprepare after query/support/adjacency changes;
recompile after material/geometry changes.

`AffineResistanceMaterial` supplies the gradient-work contract. Resistance is
not porosity/permeability, and these actions do not define a pressure solve.
Point-only drag has a known torque defect; affine coupling requires a matching
supplied gradient and transpose. Native VJPs/control VJPs and opt-in reverse AD
retain their existing first-order/fixed-input limits. See the
[material work contract](fluxbridge-operators.md#work-reaction-and-mobility).

## Hook into warpSPH

`fluxbridge.SceneBoundary(scene, backend="native")` is the transition provider.
It defaults to polygon boxes and preserves the existing `bodies`, `aggregate`,
`signed_distance`, wall outputs, contractions, cone/direction methods and body
kinematics through the qualified Scene evaluation machinery. It remains an instance of legacy
`AnalyticBoundary`, preserving `isinstance` checks and shallow-copy behavior. Exact type
guards require an explicit allowlist update: the bridge's concrete class is
`SceneBoundary.provider_type()`, not the factory class `SceneBoundary`. Keep
those guards narrow; accepting arbitrary subclasses is a separate decision.

Configure the existing native process stack **before importing Scene/Core**:

```bash
WARPSPHCORE_BACKEND=native WARPSPHCORE_OPERATORS=native \
WARPSPHBOUNDARIES_BACKEND=native python your_simulation.py
```

Then the downstream factory can replace provider construction with:

```python
from warpSPHBoundaries.fluxbridge import SceneBoundary

provider = SceneBoundary(scene, backend="native")
```

`provider.execution_dtype` reports the configured process edge arithmetic.
Keep it separate from `provider.compute_dtype(state)`, which describes existing
frame/output storage: SurfaceRep can use FP64 frames/topology/output with FP32
edge arithmetic. The native compact polygon route now uses one precision
throughout evaluation:

```python
from warpSPHBoundaries.fluxbridge import PolygonEvaluator

evaluator = PolygonEvaluator(points, precision="float32")  # or "float64"
```

Geometry/device search, classification, boundary profiles, row sums, activity,
contractions and first-order products all use that dtype. FP32 has no high/low
arithmetic or hidden FP64 evaluation buffers. The temporary mixed
`topology_precision` option was removed. Static host geometry validation and
exact rational coefficient preparation remain construction work.

Both precisions use analytic power/log edge integrals. FP32 collects their
coefficients exactly at construction and evaluates factored endpoint polynomials
and logarithm remainders using ordinary scalar arithmetic. It performs no
quadrature or sampled boundary integration. See the
[precision and numerical contract](fluxbridge-operators.md#compact-polygon-precision-contract).
CPU component and independent reference checks cover the change. CUDA and the
frontend five-entry solver matrix require fresh qualification. FP32 surfaces
remain Scene-backed until those pass; the frontend port must explicitly adopt
the uniform precision policy rather than infer execution from legacy storage.

The adapter checks the selected Scene backend at construction and evaluation;
it never changes environment variables or silently falls back. Existing Warp
consumers can select `backend="warp"` under their Warp process stack. Standalone
FluxBridge evaluator selection is independent of these legacy process settings.

When migrating an existing consumer, preserve its previous box policy explicitly.
The current warpSPH factory uses polygon boxes only when both frontend and
boundary backends are native, otherwise table boxes. The bridge's polygon default
does not authorize changing that matrix as part of a construction-only port.

This bridge is an actual provider entry point, **not completion of the warpSPH
migration**. It still delegates evaluation to existing Scene provider machinery.
Replacing that evaluation machinery while preserving the Scene body model
requires preserving special wall-viscosity/cone/W⁵ profiles, contact, moving
frames, physical normalization, body loads, capacity and graph/AD lifetimes.
General W-Hessian requests do not supply all those channels. Solver pressure/
porosity coupling remains separate. No warpSPH source was changed here.

## References and backend authors

Use `warpSPHBoundaries.reference` for independent integral checks and its
`curvbound`, `mesh3d`, `np2d`, `torch2d` attributes for reference implementations.
These references remain maintained. Backend/device-function authors and tests
can explicitly import `fluxbridge.backends.warp`; old direct implementation
modules remain compatibility paths. `backends.warp.solid_functions` and related
factories are Warp-specific and are not automatically native-dispatched.

The historical [interface census](../legacy/consumer-interface-audit.md) records
the old discovery problem. Current inventory can be regenerated with
`scripts/validation/audit_interfaces.py`.
