> Historical snapshot: superseded by the current Warp analytic plan. Native
> boundary operations and their VJP/JVP are semi-legacy reference code, not
> installed support or a current work queue. Present-tense claims below describe
> the historical implementation only.

# Boundary library — current roadmap

Updated 13 November 2026. Start with [parked/HANDOFF.md](../parked/HANDOFF.md).
Native implementation scope: [parked/NATIVE_PORT_PLAN.md](../parked/NATIVE_PORT_PLAN.md).

## Current priority

The canonical FluxBridge frontend now selects native or explicit Warp execution.
See [the frontend guide](../docs/fluxbridge-frontend.md) and
[legacy migration policy](README.md). No new consumer should start at
old native/Scene/edge evaluation entry points. Scene bodies, poses and geometry
representations remain maintained and scheme-independent.

First transition warpSPH provider construction through `fluxbridge.SceneBoundary`,
then replace its remaining Scene evaluation machinery consumer by consumer with
qualified FluxBridge operators, retaining the Scene body model. Preserve physical wall channels, scaling, contact/body
semantics, AD, graph replay and restart. Explicit pressure/porosity coupling for
material actions remains separate. Backend implementation work below supports
that frontend; it is not a competing API. Physical removal of legacy paths waits
for complete downstream migration.

## Workstreams and references

| Track | Existing basis | Remaining boundary |
|---|---|---|
| Native operators and simulation consumers | Compact W/Laplacian/first-moment/cover products, selective profiles and native frame fusion qualified | Typed nonperiodic CUDA frames retain Torch parity and default/CPU/periodic rules. FP32 step 797→719 launches; local products and short replay/rebuild/restart pass. Contact/channel/preparation costs remain; see native plan. |
| 2D accuracy | Conditioned explicit surfaces and selected circular/SDF/plane contracts | Tier-wide moment coverage, curved-model/lookup accuracy and universal few-epsilon claims remain open. The [external acceptance matrix](../../warpSPHDevelopment/curvatureBoundaries/progress/plan-2d-accuracy.md) is the detailed tracker. |
| Curvature and exact/series references | Validated planar/spherical Wendland forms and 2D planar kernels | General quadratic/deforming geometry, higher-order bias and broader 3D device conditioning require their own evidence. See [derivation](../docs/derivation.md), [curvature moments](../docs/derivations/curvature-moments-2d.md) and [exactness limits](../docs/exactness-and-approximations.md). |
| Solid/fibre and porous applications | Ordinary impermeable solids, resolved fibres and material-field operators are distinct consumers | Effective porous coupling is separate from ordinary wall integration; follow [porous plan](../parked/plan-porous-coupling.md). |

## Reference material

- [Documentation index](../docs/README.md), [notation](../docs/notation.md) and
  [backend verification](../docs/backends-and-verification.md).
- [Edge/moment/tier reference](../docs/derivations/edge-reduction-reference.md),
  extracted from the former long handoff. Its [V]/[D]/[P] tags are preserved.
- [Solid triangle/tetrahedron consumer contract](../parked/handoffs/solid-simplex-wcsph.md)
  and [native API](../docs/native-primal.md).
- Historical standalone solvers were retired at tag `oracle-solvers-2026-10-11`;
  do not restore them as the simulation integration target.

Preserve independent high-precision references and per-channel/domain error
budgets. Two refinement levels agreeing is not a certified independent oracle.
Keep raw FP32, protected FP32 and FP64 claims distinct. Current native runtime
qualification does not certify every geometric tier or physical solver.

[Archived worklogs](../../warpSPHDevelopment/core/archives/plan-consolidation-20261111/README.md); original roadmap at boundary Git `b87cd8e`. Detailed derivations
stay in maintained docs; completed experiment logs stay outside active plans.
