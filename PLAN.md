# Boundary library — current roadmap

Updated 11 November 2026. Start with [HANDOFF.md](HANDOFF.md).
Native implementation scope: [NATIVE_PORT_PLAN.md](NATIVE_PORT_PLAN.md).

## Current priority

Integrate the current fast geometry into warpSPH simulations, extend missing
scheme support and complete AD through that execution path. Work starts from
canonical local mains, coordinated by the
[frontend plan](../warpSPH/NATIVE_FRONTEND_PORT_PLAN.md#next-phase). ACSPH and
compressible wall coupling are now explicit work, superseding old blanket
deferrals. No numerical default or stabilizing closure is selected by this plan.

## Workstreams and references

| Track | Existing basis | Remaining boundary |
|---|---|---|
| Native operators and simulation consumers | Modern solid/polygon/round primitives, selected local VJPs and bounded native Scene/frontend gates | Polygon products and short delta-SPH integration implemented; bounded CUDA group fusion halves FP64 square-step cost, and cooperative quadrature gives a further 22% FP64 gain, with FP32/CPU scheduling costs retained. FP32 frontend continuity/pressure/viscosity are qualified locally; hardware counters show 8.33M→6.31M double arithmetic instructions/two steps, with mixed normals/kinematics/output, fluid reductions, topology and search still open. Broader geometry/consumers, scaling and missing coupling remain. See native plan. |
| 2D accuracy | Conditioned explicit surfaces and selected circular/SDF/plane contracts | Tier-wide moment coverage, curved-model/lookup accuracy and universal few-epsilon claims remain open. The [external acceptance matrix](../warpSPHDevelopment/curvatureBoundaries/progress/plan-2d-accuracy.md) is the detailed tracker. |
| Curvature and exact/series references | Validated planar/spherical Wendland forms and 2D planar kernels | General quadratic/deforming geometry, higher-order bias and broader 3D device conditioning require their own evidence. See [derivation](docs/derivation.md), [curvature moments](docs/derivations/curvature-moments-2d.md) and [exactness limits](docs/exactness-and-approximations.md). |
| Solid/fibre and porous applications | Ordinary impermeable solids, resolved fibres and material-field operators are distinct consumers | Effective porous coupling is separate from ordinary wall integration; follow [porous plan](docs/plan-porous-coupling.md). |

## Reference material

- [Documentation index](docs/README.md), [notation](docs/notation.md) and
  [backend verification](docs/backends-and-verification.md).
- [Edge/moment/tier reference](docs/derivations/edge-reduction-reference.md),
  extracted from the former long handoff. Its [V]/[D]/[P] tags are preserved.
- [Solid triangle/tetrahedron consumer contract](docs/handoffs/solid-simplex-wcsph.md)
  and [native API](docs/native-primal.md).
- Historical standalone solvers were retired at tag `oracle-solvers-2026-10-11`;
  do not restore them as the simulation integration target.

Preserve independent high-precision references and per-channel/domain error
budgets. Two refinement levels agreeing is not a certified independent oracle.
Keep raw FP32, protected FP32 and FP64 claims distinct. Current native runtime
qualification does not certify every geometric tier or physical solver.

[Archived worklogs](../warpSPHDevelopment/core/archives/plan-consolidation-20261111/README.md); original roadmap at boundary Git `b87cd8e`. Detailed derivations
stay in maintained docs; completed experiment logs stay outside active plans.
