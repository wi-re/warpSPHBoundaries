# Pre-unification consumer audit

> Historical reference. New consumers and new work start at [FluxBridge](../docs/fluxbridge-frontend.md) and [the current handoff](../parked/HANDOFF.md). The defaults and recommendations below describe the pre-unification source.

# Consumer interfaces and usage

Audited 13 November 2026 against boundary source `11a53e5` and the local
warpSPH checkout `0213cc14`. This page describes current dispatch and recommends
entry points; it does not change runtime defaults.

The library exposes three different consumer contracts: reference integrals,
standalone geometry/field/material operators, and the Scene wall provider.
They overlap mathematically but are not interchangeable APIs. The modern
material operators are available, but the existing solver provider does not
route to them.

## Choose an entry point

| Consumer need | Current entry point | Execution and scope |
|---|---|---|
| Standalone moments and kernel derivatives | `fluxbridge.Geometry`, `Request`, `baseline` with `native.Evaluator` | Shared data contract with explicit C++/CUDA execution; method and precision must match the geometry |
| Polynomial fields and bulk resistance/permeable-material actions | `native.PolynomialField`, `FieldEvaluator`, `ResistanceMaterial`, `AffineResistanceMaterial` | Native prepared batches, work/reaction and local response; pressure/porosity solver integration remains separate |
| Repeated solid/polygon wall evaluation | `native.SolidEvaluator` or `native.PolygonEvaluator`, then `.simulation(...)` | Persistent search, moments and cached contractions; not a complete Scene provider |
| Existing warpSPH analytic walls, body motion and contact | `scene.AnalyticBoundary`, `Scene`, `Body` and representations | Provider contract consumed by warpSPH; native dispatch and polygon boxes require explicit selection |
| Composable Warp device functions or a comparison backend | `fluxbridge` evaluators and function factories; `edge.warp*` for the older edge contracts | Warp execution, including functions whose names contain `native` |
| Arbitrary-precision checks and derivations | Root `value`/`gradient`/`moment`, `curvbound`, `mesh3d` | Reference computations; not the batched simulation API |

Native is an explicit implementation choice, not a universal performance claim.
Use the family-specific contracts in [native-primal.md](../docs/native-primal.md) and
the current scope in [parked/NATIVE_PORT_PLAN.md](../parked/NATIVE_PORT_PLAN.md). The measured
Scene polygon improvements do not establish a speedup for every material,
dimension, precision or method.

## What is exposed

| Namespace | Package exports | Role and additional module-level interfaces |
|---|---:|---|
| `warpSPHBoundaries` | 14 | mpmath edge integrals, preparation, kernels and polar oracles; no modern evaluator exports |
| `.edge` | No package export list | Direct modules expose mpmath, NumPy, Torch and Warp iterations, FEM, edge/fused plans, disk/triangle plans and tier selection |
| `.curvbound` | 13 | Symbolic planar/sphere closed forms and quadrature oracles |
| `.mesh3d` | 5 | Arbitrary-precision tetrahedron, triangle and closed-surface reference |
| `.scene` | 19 | Bodies, representations, operations and providers; direct modules additionally expose `DiskArrayRep`, `Periodic`, fixed adjacency, viscosity/tensile helpers |
| `.fluxbridge` | 31 | Shared request/geometry/field model plus Warp evaluators, material actions and function factories; several special forms also require direct module imports |
| `.native` | 31 | Torch-facing C++/CUDA implementations, persistent solid/polygon workspaces, material actions and selected derivative methods |

The three lists with 31/31/19 entries are not equivalent facades. For example,
`Geometry`, `Request` and `baseline` are exported by `fluxbridge` but not
`native`; `native.BoxEvaluator` and `RadialEvaluator` are package exports while
the corresponding FluxBridge classes require module imports. `SolidStep` is
exported by FluxBridge, whereas native callers obtain it from `.simulation()`
or a direct module import. `scene.DiskArrayRep` is consumed downstream but is
missing from the Scene package exports.

## What the inspected consumers use

Counts below are **unique Python files containing static imports**, including
conditional and function-local imports. A file can count in several columns.
These are dependency evidence, not runtime frequency or a dead-code test.

| Importing tree | Root | `edge` | `curvbound` | `mesh3d` | `scene` | `fluxbridge` | `native` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Boundary library source, including package re-exports | 4 | 77 | 22 | 9 | 29 | 70 | 54 |
| Boundary tests | 19 | 57 | 14 | 12 | 51 | 51 | 40 |
| Boundary scripts | 3 | 10 | 0 | 5 | 11 | 39 | 4 |
| warpSPH runtime source | 0 | 0 | 0 | 0 | 13 | 0 | 4 |
| warpSPH tests | 0 | 0 | 0 | 0 | 10 | 0 | 1 |
| warpSPH scripts | 0 | 0 | 0 | 0 | 1 | 0 | 0 |

No static boundary imports were found in the scanned `src`/`python`, `tests`,
`scripts` and `examples` trees of warpSPHCore, warpSPHCases, warpSPHIntegrators,
warpSPHPlotting or warpSPHRemote. Dynamic string imports, notebooks, other
directories and uninspected external projects are outside this census.

All four native imports in warpSPH runtime source import only
`native.backend.is_native`. They select behavior in the existing adapter;
they do not instantiate native standalone evaluators.

Of the 19 Scene package exports, downstream runtime source directly imports
`AnalyticBoundary`, `Body`, `BoxRep`, `DiskBody`, `ImplicitRep`, `Scene`, `SdfRep`,
`SurfaceRep` and `WallOutput`. Its module-only imports are `DiskArrayRep`,
`Periodic`, `lap_factor` and `tensile_factor`. None of the 31 native package
exports is directly imported there. This does not count indirect calls made
inside Scene after backend selection.

The active solver route is:

```text
warpSPH.boundary.provider.buildBoundaryProvider
  -> scene.AnalyticBoundary
     -> aggregate -> fixed_adjacency -> FusedWall
        -> native edge/group/contraction kernels when explicitly selected
     -> signed_distance -> selected Scene/native contact path
```

[wallTerms.py](../../warpSPH/src/warpSPH/modules/analyticBoundary/wallTerms.py)
calls `provider.aggregate(...)`, reads the stored wall channels and requests
`a1g1` contractions. The viscosity consumer requests the wall Laplacian and
signed distance; shifting uses directional wall extrema; XSPH requests `m1`.
The adapter also binds live rigid-body kinematics. Standalone evaluators lack
this complete provider contract. In particular, the general W-Hessian request
does not replace the registered wall-viscosity, cone and W⁵ tensile profiles.

FluxBridge and native material operators are exercised by the library tests,
studies and benchmarks. No direct use of either material API was found in the
inspected downstream runtime trees. This is an integration gap, not evidence
that the implementations can be removed. Likewise, the old edge implementations
remain reference and Scene dependencies.

## Why the modern route is missed

1. The root package exports the oldest reference API. `value` resolves to
   `edge.core.value`; `prepare` resolves to `edge.geometry.prepare`.
   Neither selects a batched backend. The root import also selects Core FP64
   when Core is available and no precision was configured, so import order can
   affect legacy execution. Explicit standalone evaluator precision is separate.
2. Identically named classes select different backends by **import path**.
   `fluxbridge.Evaluator`, `FieldEvaluator` and resistance classes instantiate
   Warp implementations. `native.*` instantiates C++/CUDA implementations.
   `WARPSPHBOUNDARIES_BACKEND=native` does not redirect FluxBridge classes.
3. Scene selection is separate again. `native.backend.is_native()` defaults to
   `warp`. Direct `AnalyticBoundary(scene)` defaults to `box_mode="table"`, even
   in a native process. The warpSPH factory selects `box_mode="polygon"` only
   when both the frontend and boundary backends are native.
4. General evaluator defaults are CPU, FP64, analytic integration, host search
   and `compact=False`. Fields default to `compact=True`. Choosing a modern
   namespace alone does not select a GPU, compact evaluation, ordinary FP32,
   persistent search or a suitable integration method.
5. Permeable-material support is a separate additive-volume resistance model.
   `Scene.VolumeRep` is not a bridge to `ResistanceMaterial`; `AnalyticBoundary`
   exposes impermeable-wall geometry and kinematics. No dispatch connects them.
6. Documentation has accumulated checkpoints. Early native-primal sections still
   say field/material backwards are pending, while later sections and source
   provide coefficient transposes, supplied-input/control VJPs and opt-in AD.
   The former README quick start also used the retired top-level `curvbound`
   import. Read the current source/owning tests and the later scoped contracts.

`WARPSPHBOUNDARIES_NATIVE_BUILD=cpu|cuda|auto` selects the extension build target;
it does not select a consumer API or redirect the provider. Kernel method,
precision, search and backend are distinct choices.

## Explicit modern material example

Install `pip install -e '.[native]'`. Shared geometry/request imports below are
pure preparation; importing them does not select Warp execution.

```python
import numpy as np
import torch
from warpSPHBoundaries.fluxbridge import Geometry
from warpSPHBoundaries.native import ResistanceMaterial

geometry = Geometry([[[0., 0.], [2., 0.], [0., 2.]]], dimension=2)
material = ResistanceMaterial(
    geometry,
    resistance_controls=[[np.diag([2., 5.])]],
    skeleton_controls=np.zeros((1, 3, 2)),
)
compiled = material.compile(
    device="cpu", precision="float32", method="conditioned_boundary",
    compact=True,
)
batch = compiled.prepare([[0.2, 0.2]], supports=1.)
velocity = torch.tensor([[1., 0.]], dtype=torch.float32)
masses = torch.ones(1, dtype=torch.float32)
force, reaction, power = batch.apply_device(velocity, masses)
```

This explicitly selects the ordinary-FP32 **2D numerical** integration route.
Use `method="tet_quadrature"` for supported 3D volume tetrahedra. Native general
`method="analytic"` accepts FP64 or explicit paired FP32, and rejects ordinary
FP32. These method choices have their own convergence/domain checks. They are
not a promise that one method is fastest for every workload.

`compile()` snapshots static material preparation. `prepare()` builds a frozen
query/support/adjacency batch. Repeated `apply_device()` calls reuse storage for
changed supplied velocities/masses; rebuild the batch after query/support changes
and recompile after material/geometry changes. `apply()` is a convenience path
with upload/readback. For standalone moving-query solid/polygon loops, use the
persistent `.simulation()` workspace and its explicit `update()`/`check()`.

`D` is resistance, not permeability or porosity. The model does not supply an
incompressible pressure solve. Point-only resistance has a known noncentral
torque defect; affine material requires the supplied velocity gradient and its
matching transpose to transfer gradient work. See
[the material contract](../docs/fluxbridge-operators.md#work-reaction-and-mobility).

## Recommended consolidation

Maintain one documented operator data contract (`Geometry`, `Request`, fields,
materials), one explicit implementation selector for standalone operators, and
the existing Scene provider contract. A future common facade should expose its
selected backend/method/precision and own the routing, rather than relying on
same-named classes or process environment to imply it. Native is the candidate
default for that facade within qualified families; unsupported combinations
should report their limits explicitly.

Migrate warpSPH through a provider adapter that supplies the channels, contact,
kinematics, buffer lifetime and derivatives its consumers actually request.
Adding permeable resistance requires explicit solver coupling; replacing a wall
evaluator class cannot supply it. Qualify each changed consumer before changing
its defaults. Preserve the reference implementations under explicit reference
paths and retain compatibility imports until downstream callers can migrate.

The first discoverability fix is this guide and its README entry. A facade,
provider migration and deprecations are subsequent implementation work, not
changes made by this audit.

## Reproduce the inventory

```bash
python scripts/validation/audit_interfaces.py \
  --consumer ../warpSPH --consumer ../warpSPHCore \
  --consumer ../warpSPHCases --consumer ../warpSPHIntegrators \
  --consumer ../warpSPHPlotting --consumer ../warpSPHRemote \
  --output /tmp/boundary-interfaces.json
```

The stdlib-only script loads no library kernels. Its JSON includes every declared
package export and each import's file, line, module and names. Parse errors fail
the scan. Source inspection and fresh-process signature probes additionally
confirmed root owners, evaluator owners, backend selection and provider defaults.
The material example above was executed on CPU in ordinary FP32, checking finite
outputs, force/reaction balance, nonnegative dissipation and absence of Warp/Core
runtime imports. No new performance measurements or CUDA qualification were
performed for this audit.
