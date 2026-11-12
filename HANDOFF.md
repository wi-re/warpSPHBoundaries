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
679/702 production CUDA and 660/683 installed CPU checks in FP32/FP64, with
26/3 and 45/22 declared skips out of 705. Native execution, import freedom and
installation without Warp are separately checked. Normal physical/AD budgets and
runtime guards are unchanged. Existing exceptional nonfinite/overflow replay
remains a robustness contract; other dimensions remain an implementation gap
pending their own qualification, not evidence that FP32 is unsuitable.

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

The common two-step census stays **1,751,952** counted double add/multiply/FMA
thread instructions / 2,250 kernels: fixed topology 1,240,496, search 314,880,
loads 196,576; the scoped fluid CSR products count zero. Actual tensor casts are
56 FP32→FP64 / 120 reverse, 88,336 / 30,992 components (176 / 119,328 total).
Actual bool→FP64 casts are zero; FP64-output ATen arithmetic remains 64 load calls.
Hardware instructions and tensor invocations are different units; conversion,
comparison and transcendental instructions are excluded from the arithmetic count.

The [pressure CUDA partition](../warpSPH/docs/native_pressure_build_partition_2026_11_12.md)
retains all 54 kernels and its matched 116→71 s owner cold-build gain (four jobs),
with increased CPU work and similar size. Current observed precision units take
70/71 s; broad diffusion-owner rebuilds still take 343–352 s. General cold builds,
cache/startup and capacity/scaling remain open. Next ordinary FP32 loads, then
qualified topology/search precision while preserving Core fixes; reassess CPU
pressure inlining separately. No paired load bookkeeping was implemented.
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
