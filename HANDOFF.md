# Native analytic boundaries — start here

Updated 12 November 2026. Roadmap: [PLAN.md](PLAN.md).
Scope and acceptance: [NATIVE_PORT_PLAN.md](NATIVE_PORT_PLAN.md).

## Start and first action

Use local main in `/home/lu26029/dev/curvatureBoundaries` (implementation `b87cd8e`)
and the [paired common mains](../warpSPH/NATIVE_FRONTEND_PORT_HANDOFF.md#baseline).
Core precision work is already integrated. Inspect status before branching;
older dirty worktrees and frozen evidence remain intact.

User priority is fast analytic geometry in complete simulations and AD through
the same path, including missing ACSPH/other schemes and compressible wall cases.
First trace one existing analytic delta-SPH consumer's backend and consumed
channels, connect the qualified modern geometry, and compare identical inputs.
Complete that changed operator's VJP/JVP before tuning or extending another.

The first fixed-topology polygon delta-SPH slice now carries live query/support,
vertices and pose through native edge evaluation, fused contractions and polygon
contact, with first-order reverse/JVP and short complete-restart checks. See the
[paired report](../warpSPH/docs/native_analytic_boundary_ad_2026_11_11.md) for exact
precision/geometry/horizon limits and remaining consumers. Do not detach geometry. Raw-FP32 full-channel disk/box tables remain
unsupported; a native dispatch name is not proof of accuracy or end-to-end AD.

The [CUDA group performance follow-up](../warpSPH/docs/native_edge_group_performance_2026_11_11.md)
now halves FP64 square-step cost with byte-identical FP32/FP64 trajectories.
First-order products/replay/restart remain covered. CPU keeps its original
schedule. The [cooperative quadrature iteration](../warpSPH/docs/native_edge_quadrature_performance_2026_11_11.md)
adds a further 22% FP64 gain with FP32 unchanged; remaining preparation/launch
cost and larger-workload capacity/scaling are open.

User target: FP32 execution has no FP64 operations except isolated justified
special operations using FP64 or dual-FP32 arithmetic. Ordinary stable FP32 is
the default for fluid interactions and bookkeeping. Paired/high/low arithmetic
is an absolute exception requiring a demonstrated application-level need.
Adversarial cancellation/overflow documents limits or guard routing; it does not
decide precision feasibility or justify wider defaults. FP64 is a finite-precision
accuracy control, not a bitwise target. Judge equations, representative physical
errors/conservation, AD consistency and measured cost.

Current [density](../warpSPH/docs/native_ordinary_density_2026_11_12.md),
[velocity](../warpSPH/docs/native_ordinary_velocity_2026_11_12.md) and
[pressure](../warpSPH/docs/native_ordinary_pressure_2026_11_12.md) **2D FP32** row reductions
use ordinary balanced additions over disjoint blocks of eight. No high/low
arithmetic remains in those normal fluid reductions. Primal, VJP/JVP, independent
differences/transposes, selected graph replay, rebuild and complete restart pass:
693/716 production CUDA and 672/695 installed CPU checks in FP32/FP64, with
26/3 and 47/24 declared skips out of 719. Native execution, import freedom and
installation without Warp are separately checked. Normal physical/AD budgets and
runtime guards are unchanged. Existing exceptional nonfinite/overflow replay
remains a robustness contract; other dimensions remain an implementation gap
pending their own qualification, not evidence that FP32 is unsuitable.

The [load-bookkeeping follow-up](../warpSPH/docs/native_ordinary_loads_2026_11_12.md)
uses ordinary FP32 multiply/subtract/reduce operations for all-FP32 inputs on
the qualified native polygon route. Wider live inputs promote the calculation;
other geometry routes retain their protected load precision. Force/torque signs,
pressure/viscous separation, stage timing and impulse exclusion are unchanged.
Independent load products, live dynamic-body trajectories and complete restart
pass. No paired or wider load accumulator was needed. The 1000-step prescribed
moving-square load difference from previous FP32 is 4.21e-9 RMS, versus a 2.99e-3
FP64 timestep effect. Whole-step ABBA changes remain within about ±0.5%.

The [aggregate path](../warpSPH/docs/native_fp32_aggregate_2026_11_11.md),
[live-bounds cache](../warpSPH/docs/native_live_bounds_cache_2026_11_11.md) and
[contact consumer](../warpSPH/docs/native_fp32_impulse_2026_11_11.md) qualify native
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

The [typed fixed-topology follow-up](../warpSPH/docs/native_fp32_topology_2026_11_12.md)
selects ordinary FP32 topology only for native nonperiodic all-box polygon scenes
with FP32 frames. Direct adjacency callers share that scope guard. Other routes
retain their default FP64 topology; raw table restrictions are unchanged. Slots
and winding are discrete selected-branch values; continuous query/support,
pose/geometry and fields remain attached in downstream evaluation. Independent
box geometry, cache/rebuild, changed-input capture and complete trajectory AD/
restart checks pass. Both 1000-step controls reproduce the preceding particle
fields and loads; this is reproduction evidence, not an FP64 accuracy target.

The [source-typed search follow-up](../warpSPH/docs/native_fp32_search_source_2026_11_12.md)
constructs compact grid values, support maxima and private retained real metadata
in the input precision. No converted grid cache was added. Existing padding,
strict membership, underflow guards, live downstream fields and Core precision
fixes remain. CPU/CUDA each pass the 1260-case standalone neighbour matrix; real
retained/chunk consumers, producer-stream replay and complete restarts pass.
The common fixture now counts **zero** double add/multiply/FMA thread instructions
(previously 314,880), zero profiler FP64-class instructions and zero FP32↔FP64
tensor casts / FP64-output ATen arithmetic, over 2070 launches. All 19 FP32 search
kernels have no FP64 SASS operations. A complete audit of 28 launched native
families still finds possible conversion/replay sites in density/velocity/pressure:
normal row parameters retain double source fields. Convert that payload next;
zero arithmetic does not certify zero native conversions. The generic conversion
counter includes integer/float widths and must not be labelled FP64. The FP32
target remains incomplete. CUDA 698/721 and installed no-Warp CPU 676/699 pass,
with unchanged 26/3 and 48/25 skips out of 724. Four 1000-step physical controls
reproduce preceding fields/loads; whole-step cost changes are small and mixed.
Core incremental rebuilds took 1.72/7.73 s CPU/CUDA; shared-header invalidation
also rebuilt 52 frontend objects in 756.95 s. Reduce that dependency separately
from runtime tuning. Default geometry/table and derivative restrictions remain.

The [pressure CUDA partition](../warpSPH/docs/native_pressure_build_partition_2026_11_12.md)
retains all 54 kernels and its matched 116→71 s owner cold-build gain (four jobs),
with increased CPU work and similar size. Current observed precision units take
70/71 s; broad diffusion-owner rebuilds still take 343–352 s. General cold builds,
cache/startup and capacity/scaling remain open. Next remove double row-parameter payload fields,
preserving Core fixes; reassess CPU pressure inlining separately. The small fixed
owner was rebuilt (observed CPU 4.51 s / CUDA 11.69 s with concurrent host builds);
other native sources/binaries remain unchanged. This is not a full cold-build
measurement or a solution to the broader build-time gap.
Earlier [preparation](../warpSPH/docs/native_fp32_preparation_performance_2026_11_11.md),
[continuity](../warpSPH/docs/native_fp32_continuity_2026_11_11.md),
[pressure](../warpSPH/docs/native_fp32_pressure_2026_11_11.md),
[viscosity](../warpSPH/docs/native_fp32_viscosity_census_2026_11_11.md),
[distance](../warpSPH/docs/native_fp32_box_distance_2026_11_11.md) and
[rigid-frame](../warpSPH/docs/native_fp32_rigid_frame_2026_11_11.md) reports retain frozen controls.

## Read for implementation

- [Native API](docs/native-primal.md) and owning `tests/native/` fixtures.
- [Solid consumer contract](docs/handoffs/solid-simplex-wcsph.md): compact support,
  physical-versus-auxiliary Laplacian scaling, cover support and disjoint volumes.
- [Scene runtime qualification](docs/native_scene_runtime_2026_11_09.md).
- [Edge/moment theory](docs/derivations/edge-reduction-reference.md) only when
  needed; current work order is in the plan, not its historical task list.

Use `/home/lu26029/miniconda3/envs/warp/bin/python`. Keep probes under `/tmp` and
research/evidence in the external development workspace, with pinned sources.
GPU jobs serial; isolate performance windows. Preserve reference implementations,
precision guards, exact histories and sealed receipts. No numerical default or
new stabilization is approved by this integration task.

[Archived worklogs](../warpSPHDevelopment/core/archives/plan-consolidation-20261111/README.md); full earlier handoff is available at boundary Git `b87cd8e`.
