> Historical snapshot: superseded by the current Warp analytic plan. Native
> boundary operations and their VJP/JVP are semi-legacy reference code, not
> installed support or a current work queue. Present-tense claims below describe
> the historical implementation only.

> Deferred historical native qualification plan. Current work is the
> [shared Warp analytic target](../docs/fluxbridge-frontend.md); native porting
> resumes only after that implementation and its consumer contract settle.

# Native boundaries — integration and derivative plan

> Backend implementation reference. The consumer API is now
> [FluxBridge](../docs/fluxbridge-frontend.md), defaulting to native execution.
> Direct native evaluators/old Scene evaluation paths are [legacy compatibility](README.md).
> The Scene body/geometry model remains maintained and scheme-independent.
> The qualification and numerical scopes below remain in force.

Updated 13 November 2026. Index: [PLAN.md](../PLAN.md).

Native compact polygons now use one selected precision throughout device
geometry, topology, integration, assembly, activity and first-order products.
FP32 uses ordinary scalar operations, without FP64 reductions/buffers or paired
high/low arithmetic. The mixed topology option introduced in `3cf32b9` is removed.
Both precisions retain analytic power/log edge integration. FP32 collects exact
coefficients and factors endpoint/logarithm-remainder expressions; FP64 retains
its ordinary analytic recurrence. No quadrature or sampled integration is used.
Kernels, normalization and physical identities are preserved. See the
[current precision contract](../docs/fluxbridge-operators.md#compact-polygon-precision-contract).
CPU checks include independent analytic/volume references and compiled arithmetic
inspection. Earlier CUDA/primal-source receipts below apply to their historical
implementations; refresh CUDA and the frontend solver matrix before adopting
this implementation there. Scene-backed surface retention remains in place.

Selective Scene requests and stable W^5 evaluation remain separate maintained
capabilities. Shared geometry, motion/periodicity and solver closures retain
their existing qualified scopes.

[Starting guide](../parked/HANDOFF.md). Implementation baseline on local main: `b87cd8e`.

The [shared rigid-frame bundle](../../warpSPHDevelopment/core/experiments/native-rigid-frame-fusion/2026-11-13-r1/REPORT.md)
now follows the measured Warp primal → native → first-order VJP/JVP workflow.
Explicit typed nonperiodic CUDA Scene frames use one native kernel after packing;
Torch parity and default/CPU/periodic owner paths remain. Operator/owner and short
actual trajectory/replay/rebuild/restart checks pass. FP32 numerical step launches
797→719; current whole-step small-case gain ~5%, larger-case ~1.5%. Five FP32
kernel variants contain no FP64 instructions/conversions. Fresh installed component
CPU/CUDA checks pass with Warp imports blocked; no broader installation claim.
Next measure remaining contact/channel and stage preparation costs individually.

User target: FP32 execution has no FP64 operations except isolated justified
special operations using FP64 or dual-FP32 arithmetic. Ordinary stable FP32 is
the default for fluid interactions and bookkeeping. Paired/high/low arithmetic
is an absolute exception requiring a demonstrated application-level need.
Adversarial cancellation/overflow documents limits or guard routing; it does not
decide precision feasibility or justify wider defaults. FP64 is a finite-precision
accuracy control, not a bitwise target. Judge equations, representative physical
errors/conservation, AD consistency and measured cost.

Current [density](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_ordinary_density_2026_11_12.md),
[velocity](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_ordinary_velocity_2026_11_12.md) and
[pressure](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_ordinary_pressure_2026_11_12.md) **2D FP32** row reductions
use ordinary balanced additions over disjoint blocks of eight. No high/low
arithmetic remains in those normal fluid reductions. Primal, VJP/JVP, independent
differences/transposes, selected graph replay, rebuild and complete restart pass:
693/716 production CUDA and 672/695 installed CPU checks in FP32/FP64, with
26/3 and 47/24 declared skips out of 719. Native execution, import freedom and
installation without Warp are separately checked. Normal physical/AD budgets and
runtime guards are unchanged. Existing exceptional nonfinite/overflow replay
remains a robustness contract; other dimensions remain an implementation gap
pending their own qualification, not evidence that FP32 is unsuitable.

The [load-bookkeeping follow-up](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_ordinary_loads_2026_11_12.md)
uses ordinary FP32 multiply/subtract/reduce operations for all-FP32 inputs on
the qualified native polygon route. Wider live inputs promote the calculation;
other geometry routes retain their protected load precision. Force/torque signs,
pressure/viscous separation, stage timing and impulse exclusion are unchanged.
Independent load products, live dynamic-body trajectories and complete restart
pass. No paired or wider load accumulator was needed. The 1000-step prescribed
moving-square load difference from previous FP32 is 4.21e-9 RMS, versus a 2.99e-3
FP64 timestep effect. Whole-step ABBA changes remain within about ±0.5%.

The [aggregate path](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_aggregate_2026_11_11.md),
[live-bounds cache](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_live_bounds_cache_2026_11_11.md) and
[contact consumer](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_impulse_2026_11_11.md) qualify native
nonperiodic polygon-box FP32 binding, shared rigid frames, normals/distance and
consumed moments. Query/support, body pose/bounds and fields stay live; keyed
inputs retain ownership and versions. Preserve wall closures/stage timing and
body-load/contact policy. Raw-FP32 disk/box-table limits remain explicit;
periodic/explicit-surface/table routes retain their separate precision policies.
First-order/fixed-topology scope does not imply higher-order/torch.func support,
full changing-bound aggregate capture or long inverse validity.

Use hydrostatic residual motion, pressure/support and conservation, plus moving
square density, loads and near-wall velocity, against matched FP64/half-dt
controls. Current 1000-step controls retain guards and zero mass drift; the tank
still has a measured FP32 floor above its smaller timestep effect. Free-surface
particlewise separation remains diagnostic. CPU density/velocity/pressure costs
improve about 5–7%/6–7%/11–13% versus paired; no consistent whole-GPU-step gain.

The [typed fixed-topology follow-up](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_topology_2026_11_12.md)
selects ordinary FP32 topology only for native nonperiodic all-box polygon scenes
with FP32 frames. Direct adjacency callers share that scope guard. Other routes
retain their default FP64 topology; raw table restrictions are unchanged. Slots
and winding are discrete selected-branch values; continuous query/support,
pose/geometry and fields remain attached in downstream evaluation. Independent
box geometry, cache/rebuild, changed-input capture and complete trajectory AD/
restart checks pass. Both 1000-step controls reproduce the preceding particle
fields and loads; this is reproduction evidence, not an FP64 accuracy target.

The [typed row-parameter follow-up](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_row_parameters_2026_11_12.md)
removes double parameter fields from FP32 density/velocity device rows. Torch's
host scalar-list ingress narrows once per launch; no converted-value cache was
added. The same two-step fixture's **938,568 fluid-row conversion thread
instructions become zero**, removing 10 static parameter-narrowing sites. Tensor
precision casts, FP64-output ATen arithmetic and measured double arithmetic /
FP64 instruction-class counts remain zero over 2070 launches. All other kernel
families' conversion totals are unchanged. The generic conversion class includes
integer/float widths; its remaining 81,664,112 instructions are not an FP64 count.
The full 28-family native audit retains 10 wider data-conversion / 15 addition
sites only in existing guarded nonfinite/overflow replay; these are unexecuted
in the normal control. The declared normal device/tensor path is qualified;
other schemes/geometry, AD precision exceptions and host operations retain their
separate contracts. No paired bookkeeping or widened default was introduced.
CUDA 698/721 and installed no-Warp CPU 676/699 pass, with unchanged 26/3 and
48/25 skips out of 724. Independent products/differences, replay, rebuild and
complete restart pass. Four 1000-step physical controls reproduce previous
fields and loads, with retained guards and FP64/half-dt controls. Whole-step
changes remain small/mixed. Prior [source geometry](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_geometry_source_2026_11_12.md)
and [search](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_search_source_2026_11_12.md) receipts stay frozen.

The [grid-header split](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_grid_header_scope_2026_11_12.md)
separates integer keys and typed finite checks from the real grid descriptor.
Compiler dependencies across 107 frontend objects show **52→0** real-grid-header
users; those 52 now depend only on the lightweight helpers. Future real-grid
precision edits avoid that frontend invalidation. The one-time adoption still
cost 767.16 s for 52 owners; no full cold-build speedup is claimed. Core rebuilt
in 1.47/6.78 s CPU/CUDA. The long diffusion CUDA owner and cold/warm startup cost
remain separate build targets. No formula, closure, precision guard or derivative
restriction changed. CUDA 698/721 and installed no-Warp CPU 676/699 pass, with
unchanged declared skips; standalone and retained/chunk matrices also pass.
Four 1000-step controls reproduce previous fields/loads; full-step counters and
normal FP32 conversion results are unchanged. Wider replay/AD exceptions remain
explicit. Next qualify existing IISPH/DFSPH consumers individually, with general
build partition/startup work kept separate; missing ACSPH/compressible integration
still follows its paper/reference and closure controls.

The [pressure CUDA partition](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_pressure_build_partition_2026_11_12.md)
retains all 54 kernels and its matched 116→71 s owner cold-build gain (four jobs),
with increased CPU work and similar size. Current observed precision units take
70/71 s; broad diffusion-owner rebuilds still take 343–352 s. General cold builds,
cache/startup and capacity/scaling remain open. Next qualify existing consumers and isolate long-owner build work,
preserving Core fixes; reassess CPU pressure inlining separately. The small fixed
owner was rebuilt (observed CPU 4.51 s / CUDA 11.69 s with concurrent host builds);
other native sources/binaries remain unchanged. This is not a full cold-build
measurement or a solution to the broader build-time gap.
Earlier [preparation](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_preparation_performance_2026_11_11.md),
[continuity](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_continuity_2026_11_11.md),
[pressure](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_pressure_2026_11_11.md),
[viscosity](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_viscosity_census_2026_11_11.md),
[distance](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_box_distance_2026_11_11.md) and
[rigid-frame](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_fp32_rigid_frame_2026_11_11.md) reports retain frozen controls.

## Current capability

| Area | Qualified scope / explicit gap |
|---|---|
| Modern primals | CPU/CUDA solid triangle/tetrahedron batches/stages, general analytic DAG, polygon/conditioned geometry, planes/bands/round/weighted/shell and selected field/material operators. Precision, kernel and bundle contracts vary; use [native API](../docs/native-primal.md) and owning fixtures. |
| Search and persistence | Native device search, bounded persistent CSR/stages and selected changed-input graphs. Geometry/support snapshots and capacity contracts remain explicit. |
| Legacy Scene | Native moment/contraction/contact subsets, fixed surface topology and FP64 disk/box tables. **Raw-FP32 full-channel disk/box table accuracy remains unsupported.** |
| Modern Scene/frontend | Declared polygon-box and conditioned-triangle components, five analytic consumers, lifecycle/restart and CPU/CUDA FP32/FP64 native-runtime/installed gates. [Scope](../docs/native_scene_runtime_2026_11_09.md). This is not every representation or scheme. |
| Local derivatives | Solid density/contraction VJPs, field coefficient transposes, material/control VJPs and selected opt-in first-order Torch reverse AD, including density query/support. Fixed-topology polygon query/support/vertex/pose first-order products and short delta-SPH checks are implemented; broader geometry, consumers and horizons remain unfinished. |
| Performance | CUDA polygon Scene term-parallel groups halve the measured FP64 square-step cost (61.23→30.22 ms), retaining bitwise trajectories and first-order products. A bounded cooperative tensile-quadrature follow-up further reduces FP64 30.19→23.47 ms; FP32 is unchanged. CPU retains its existing schedule after a small candidate regression. Solid performance limits and larger pair-term capacity/scaling remain separate; do not assume every native path is faster. |

`func_native` in the historical FluxBridge is a Warp reference name, not proof
of C++/CUDA dispatch. Inspect the actual selected implementation. Keep launch
freedom, import freedom and real installation without Warp as separate gates.
A generic reference backend remains available; native API selection stays explicit.

## Next work

Follow the [frontend integration order](../../warpSPH/NATIVE_FRONTEND_PORT_PLAN.md#next-phase):

1. Pick one existing analytic consumer, audit consumed outputs and wire the fast
   modern path with identical inputs. Preserve wall closures and stage timing.
2. Extend the [qualified polygon delta-SPH slice](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_analytic_boundary_ad_2026_11_11.md), completing each changed operator's primal, reverse/VJP and forward/JVP contracts:
   query/support and live body pose/geometry, then contractions, normals/distance,
   contact and shifting. Do not detach controls or reuse a stale prepared cache.
3. The [bounded CUDA polygon group follow-up](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_edge_group_performance_2026_11_11.md) retains channel summation order and exact square trajectories; CPU scheduling is unchanged. The [cooperative quadrature iteration](../../warpSPHDevelopment/core/archives/documentation-cleanup-20261112/frontend/docs/native_edge_quadrature_performance_2026_11_11.md) retains ordered sums, exact local products and full trajectories. Remaining FP32 preparation/launch cost and pair-term scratch capacity need separate controls.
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
[solid consumer handoff](../parked/handoffs/solid-simplex-wcsph.md) before coupling.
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

[Archived worklogs](../../warpSPHDevelopment/core/archives/plan-consolidation-20261111/README.md); full prior plan at boundary Git `b87cd8e`. Update current state
in place and link detailed qualification reports instead of adding worklog blocks.
