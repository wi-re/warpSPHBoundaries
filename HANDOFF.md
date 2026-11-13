# FluxBridge — start here

FluxBridge is the canonical frontend. Read
[the consumer guide](docs/fluxbridge-frontend.md) before changing APIs.
Old consumer entry points are [deprecated compatibility](legacy/README.md).
The [native plan](NATIVE_PORT_PLAN.md) describes implementation qualification,
not an alternative consumer API.

## Current implementation

- Package-level FluxBridge evaluators select `backend="native"` by default or
  explicit `backend="warp"`. Factories return backend objects directly.
- Geometry, requests, polynomial fields and resistance models are shared.
  A material can compile either backend; no numerical policy is auto-selected.
- Scene/Body, poses, representations and rigid/periodic geometry remain maintained
  reusable abstractions. They are not a particular SPH scheme or deprecated.
- `fluxbridge.SceneBoundary` is the warpSPH transition provider, with polygon
  boxes by default. It validates existing process backend configuration and
  preserves legacy `isinstance`/shallow-copy behavior. Exact-type allowlists
  need `SceneBoundary.provider_type()`. It still delegates to the
  existing Scene evaluation/provider machinery.
- Compact native polygon workspaces provide first-order query/support Jacobian,
  VJP and JVP products for all six W moments. They reuse adjacency and existing
  edge integrals, without legacy coefficient plans. CPU/CUDA FP32/FP64 and
  no-Warp/no-Core source checks pass; primal generated sources remain unchanged.
  Geometry and extra-profile derivatives remain separate. See
  [the contract](docs/fluxbridge-operators.md#compact-polygon-w-moment-products).
- Native compact polygon wcsph/extended workspaces now also expose first-order
  physical-Laplacian query/support products. Explicit activity opt-in exports
  raw pre-narrowing guard flux without legacy coefficient plans. The isolated
  wider guard leaves ordinary compute precision unchanged. CPU/CUDA products,
  units, underflow-guard handling and component replay pass. Solver closures and
  common-support normalization remain frontend responsibilities. See
  [the contract](docs/fluxbridge-operators.md#compact-polygon-laplacian-products-and-activity).
- Extended compact polygons now supply first-order first-moment/cover products.
  Explicit normalized-cone units avoid unnecessary area rescaling. Selective
  `SceneBoundary.profiles` requests isolate retained cover/tensile groups without
  preparing W/viscosity; empty requests prepare contact geometry only. CPU/CUDA products and bridge consumers pass; the stable
  W^5 plan and Scene contact geometry remain required. See
  [the product/request contracts](docs/fluxbridge-operators.md#compact-first-moment-and-cover-products).
- Reference/backend tests and benchmark controls select Warp explicitly.
- Independent numerical references and old implementation dependencies remain.
  Historical guidance is under `legacy/`; do not resume it as the primary task.

Native polygon evaluators also provide allocation-free `simulation_bytes(N,K)`
metadata for consumer stack budgets. It matches fresh base workspace arrays;
static evaluator data, lazy products and owned snapshots remain separate.

Native polygon eager consumers can use `check_status()` to validate without an
unused successful pair-count readback. `check()` retains its count return and
identical error diagnostics; collected/capture status ownership is unchanged.

SceneBoundary now exposes `execution_dtype` separately from frame/output
`compute_dtype(state)`. FP32 SurfaceRep uses FP64 topology/storage and FP32 edge
arithmetic; current compact FP32 polygons quantize topology too. A downstream
surface migration must retain that route until the distinct contract is
represented, rather than auto-promoting execution.

## Next migration work

The [frontend kickoff](docs/handoffs/fluxbridge-warpsph-port.md) contains the
construction/type-guard migration and acceptance checklist for warpSPH.

1. Change warpSPH provider construction to `fluxbridge.SceneBoundary`, preserving
   its explicit process backend selection. Existing Scene geometry remains
   compatible. Audit exact-type guards, especially
   `warpSPH/evaluation/nativeLayout.py::_validate_provider`: explicitly allow
   `SceneBoundary.provider_type()` alongside the qualified old provider without
   accepting arbitrary subclasses. Run full physical/lifecycle/AD qualification.
2. Replace remaining provider internals with FluxBridge operators only when all
   consumed channels, scaling, body/contact/periodic semantics and buffer
   lifetimes are represented. The W baseline does not include every wall profile.
3. Connect resistance materials to explicit solver pressure/porosity and supplied
   gradient/transpose contracts. A provider import change is not that coupling.
4. Complete missing consumer/geometry/derivative coverage independently.
5. Remove legacy entry points only after downstream source/installed checks
   confirm migration. Extract shared compilers/references before deleting modules.

The native backend remains under `src/warpSPHBoundaries/native`. Old Scene/edge
evaluation paths are implementation/compatibility; new evaluation interfaces
belong in FluxBridge. The maintained Scene body/representation model can continue
to evolve independently of solver schemes.
No automatic fallback, precision promotion, smoothing or physical-model change is
part of frontend consolidation. Preserve first-order/fixed-topology limits.

## Verification

Use `/home/lu26029/miniconda3/envs/warp/bin/python` locally. Select native CPU
builds and temporary Torch/Warp caches for CPU checks; Ninja must be on PATH.
Frontend tests are in `tests/test_fluxbridge_frontend.py`; numerical backend
controls remain in `tests/native` and `tests/fluxbridge` (explicit Warp).
GPU measurements require their existing serialized/quiet-window workflow.

Current CPU checks: 23 frontend/layering passes, including native/Warp round
primitives in FP32/FP64 and periodic native-Core bridge parity with Warp imports
blocked. The selected existing backend/reference suites have 734 passing cases,
73 skips and 16 expected failures. Their old blanket Scene-import layering rule
was narrowed only for the explicit transition adapter; the final layering gate
passes. A built wheel passed four canonical 2D/3D FP32/FP64 geometry/field/material
cases in an isolated environment without Warp/Core installed or import hooks
(`native_install_no_warp.py --suite frontend`). No new GPU/performance claim.

Earlier physical/performance work is retained in the
[previous handoff](legacy/native-integration-handoff.md) and native plan. Its
operator-specific evidence remains valid within its stated scope.
