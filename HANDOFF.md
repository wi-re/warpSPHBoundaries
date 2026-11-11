# Native analytic boundaries — start here

Updated 11 November 2026. Roadmap: [PLAN.md](PLAN.md).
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
