# Native boundaries — integration and derivative plan

Updated 11 November 2026. Index: [PLAN.md](PLAN.md).
[Starting guide](HANDOFF.md). Implementation baseline on local main: `b87cd8e`.

The [FP32 preparation iteration](../warpSPH/docs/native_fp32_preparation_performance_2026_11_11.md)
reduces fully native FP32 17.53→15.44 ms with exact trajectories and retained
products/lifecycle gates. User target: no FP64 operations in FP32 execution except
isolated justified special operations using FP64 or dual-FP32 arithmetic. The
current mixed-precision Scene/frontend is not that target. Qualify inherited
channel/closure promotions, then transforms/topology/contact, operator by operator;
retain all error budgets and raw-FP32 disk/box restrictions. User clarification:
use hydrostatic balance/residual motion and moving-body physical metrics as
primary precision controls. The [matched controlled-wall study](../warpSPH/docs/native_controlled_wall_metrics_2026_11_11.md)
retains close prior/current FP32 and FP64 agreement with half-dt controls;
sensitive dam-break particlewise separation stays a stress-test diagnostic.
The [paired FP32 pressure closure](../warpSPH/docs/native_fp32_pressure_2026_11_11.md)
now retains the hydrostatic clamp, first-order products/replay/restart and controlled
physical metrics. Its remaining A/G entry casts expose the mixed aggregate output
interface; qualify further dtype changes operator by operator rather than removing
all promotions at once. Geometry/contact and legacy table restrictions remain.

The [paired production-viscosity conversion and FP64 census](../warpSPH/docs/native_fp32_viscosity_census_2026_11_11.md)
now cover 54 CUDA checks per precision and installed no-Warp gates, preserving
signed-distance/mirror policy and tiny-channel coverage rejection. Pressure and
viscosity reduce two-step measured FP64 add/multiply/FMA instructions 8.33M→6.31M
(24.3%); tensor promotions fall 256→208, while total FP64 tensor casts fall only
420→412. Native fluid double sums, topology and search contribute 54.7% of the
remaining measured double arithmetic. Cached fixed coefficients remove 40
candidate launches while live controls retain AD. Qualify normals/kinematics/
output dtype propagation and precision-preserving sums; complete FP32 remains open.

## Current capability

| Area | Qualified scope / explicit gap |
|---|---|
| Modern primals | CPU/CUDA solid triangle/tetrahedron batches/stages, general analytic DAG, polygon/conditioned geometry, planes/bands/round/weighted/shell and selected field/material operators. Precision, kernel and bundle contracts vary; use [native API](docs/native-primal.md) and owning fixtures. |
| Search and persistence | Native device search, bounded persistent CSR/stages and selected changed-input graphs. Geometry/support snapshots and capacity contracts remain explicit. |
| Legacy Scene | Native moment/contraction/contact subsets, fixed surface topology and FP64 disk/box tables. **Raw-FP32 full-channel disk/box table accuracy remains unsupported.** |
| Modern Scene/frontend | Declared polygon-box and conditioned-triangle components, five analytic consumers, lifecycle/restart and CPU/CUDA FP32/FP64 native-runtime/installed gates. [Scope](docs/native_scene_runtime_2026_11_09.md). This is not every representation or scheme. |
| Local derivatives | Solid density/contraction VJPs, field coefficient transposes, material/control VJPs and selected opt-in first-order Torch reverse AD, including density query/support. Fixed-topology polygon query/support/vertex/pose first-order products and short delta-SPH checks are implemented; broader geometry, consumers and horizons remain unfinished. |
| Performance | CUDA polygon Scene term-parallel groups halve the measured FP64 square-step cost (61.23→30.22 ms), retaining bitwise trajectories and first-order products. A bounded cooperative tensile-quadrature follow-up further reduces FP64 30.19→23.47 ms; FP32 is unchanged. CPU retains its existing schedule after a small candidate regression. Solid performance limits and larger pair-term capacity/scaling remain separate; do not assume every native path is faster. |

`func_native` in the historical FluxBridge is a Warp reference name, not proof
of C++/CUDA dispatch. Inspect the actual selected implementation. Keep launch
freedom, import freedom and real installation without Warp as separate gates.
A generic reference backend remains available; native API selection stays explicit.

## Next work

Follow the [frontend integration order](../warpSPH/NATIVE_FRONTEND_PORT_PLAN.md#next-phase):

1. Pick one existing analytic consumer, audit consumed outputs and wire the fast
   modern path with identical inputs. Preserve wall closures and stage timing.
2. Extend the [qualified polygon delta-SPH slice](../warpSPH/docs/native_analytic_boundary_ad_2026_11_11.md), completing each changed operator's primal, reverse/VJP and forward/JVP contracts:
   query/support and live body pose/geometry, then contractions, normals/distance,
   contact and shifting. Do not detach controls or reuse a stale prepared cache.
3. The [bounded CUDA polygon group follow-up](../warpSPH/docs/native_edge_group_performance_2026_11_11.md) retains channel summation order and exact square trajectories; CPU scheduling is unchanged. The [cooperative quadrature iteration](../warpSPH/docs/native_edge_quadrature_performance_2026_11_11.md) retains ordered sums, exact local products and full trajectories. Remaining FP32 preparation/launch cost and pair-term scratch capacity need separate controls.
4. Validate independent directional differences, transpose products and short real
   trajectories, followed by changed-query/body replay, rebuild and full restart.
   Preserve native installed/no-Warp gates. Distinguish topology/rank changes
   from derivatives within a selected branch.
5. Support frontend ACSPH and other missing consumers. Compressible support must
   establish scheme-specific density/support, momentum and energy/flux wall
   conditions; planar reflection/piston precede curved bow shocks.

No new filter, force or operator is justified solely by a poor trajectory image.
Legacy table performance/accuracy work is off the critical path unless a selected
consumer actually needs it. Couette's native disk dispatch now reaches the
existing explicit FP32 accuracy rejection; full FP64 Couette was not rerun by
that setup repair. Do not silently cast or fall back to claim support.

## Consumer contracts to retain

The solid bundle's h is compact support radius. Its Laplacian is already a
physical integral; the legacy Scene channel has an auxiliary normalization.
The adapter must not apply the viscosity scaling twice. Cover may need a separate
support snapshot. Mesh volumes must be disjoint; the integral sum is not a union
operation. Body IDs/reactions, complement/exterior domains and periodic images
need explicit adapter semantics. Read the
[solid consumer handoff](docs/handoffs/solid-simplex-wcsph.md) before coupling.
Existing selected scalar/material caches assume fixed nominal parameters;
changing controls may require a new structural plan/cache, not detached reuse.

## Acceptance and evidence

Use existing independent golden/high-precision and numerical references, with
source-derived formulas and unchanged per-domain tolerances. Report missing
channels, model bias, representability and reference uncertainty. Correctness
precedes tuning; measure actual consumed outputs and whole stage costs.
Keep raw FP32 diagnostics distinct from protected all-FP32 and FP64 contracts.

Matched CPU pointer scheduling improved 2D FP64 about 1.43–1.49× over prior native
and 1.39× over Warp; protected FP32 CPU remained 12–14% slower than Warp and
3D FP64 5–7% slower in that study. These are scoped operator measurements,
not guarantees for complete simulations. Use exclusive GPU timing windows;
correctness and performance claims remain separate.

Disposable probes start in `/tmp`. Research/evidence stay under
`/home/lu26029/dev/warpSPHDevelopment/`; retained source and libraries must be
pinned. Evidence roots `boundaries-native-*`, `boundaries-native-scene-runtime-20261109-r1`
and `frontend-native-installed-stack-20261109-r1` retain the original gates.
Never overwrite sealed receipts or rerun their finalizers.

[Archived worklogs](../warpSPHDevelopment/core/archives/plan-consolidation-20261111/README.md); full prior plan at boundary Git `b87cd8e`. Update current state
in place and link detailed qualification reports instead of adding worklog blocks.
