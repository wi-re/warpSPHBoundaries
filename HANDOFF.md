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

User target: FP32 execution has no FP64 operations except isolated justified
special operations using FP64 or dual-FP32 arithmetic. Ordinary stable FP32
is the default; high/low arithmetic is an absolute exception requiring a specific
numerical need, including in fluid interactions and load bookkeeping. FP64 is an
accuracy reference, not a bitwise target. Adversarial cancellation/overflow only
documents limits/guard routing; it does not decide precision feasibility or
justify wider defaults. Use representative physical accuracy, conservation,
AD consistency and measured cost. The frontend's
[ordinary density correction](../warpSPH/docs/native_ordinary_density_2026_11_12.md)
removes paired arithmetic from normal 2D FP32 scalar rows, retaining overflow
replay and unchanged physical/AD budgets; old exact-residual criteria are retired.
Production CUDA passes 681/702 FP32/FP64 checks and installed CPU 662/683 with
declared skips out of 707. Physical tank/moving controls and complete restart
pass. CPU density cost improves 5–7%; no consistent GPU-step gain. [Velocity diffusion](../warpSPH/docs/native_ordinary_velocity_2026_11_12.md) now
also uses ordinary FP32: 475/493 CUDA and 460/478 installed CPU passes, declared
skips out of 495; physical/replay/restart checks pass. CPU operator cost improves
6–7%, with no consistent GPU-step gain. Pressure remains pending reassessment. Boundary geometry is unchanged.
The
[current aggregate/hydrostatic and cache-ownership checkpoint](../warpSPH/docs/native_fp32_aggregate_2026_11_11.md)
qualifies native nonperiodic polygon-box FP32 binding, shared rigid frames,
distance/normals and aggregate outputs. Query/support, body pose/bounds and field
controls stay live. Selected first-order primal/VJP/JVP, replay, rebuild and
complete restart gates pass: 81 CUDA / 76 installed CPU checks per precision,
five CPU skips. Higher-order/torch.func, full changing-bound aggregate capture,
broader geometry and consumers remain open. Raw-FP32 disk/box-table restrictions
are unchanged; explicit-surface/periodic/table and FP64 routes retain their policy.

Use hydrostatic balance/residual motion and moving-square density/load metrics
with matched all-FP64 and half-dt controls. Sensitive free-surface particlewise
separation stays diagnostic. Current aggregate conversion preserves those metrics;
small paired tank/moving gains are about 1–2%, not universal scaling. Casts now
fall 296→178 (converted components 495,648→134,672); actual FP64-output arithmetic
calls 268→218, counted double add/multiply/FMA thread instructions 4.28M→4.08M.
The old profiler double-input predicate includes scalar metadata; the corrected
census and its distinct hardware units are explained in the report. Native fluid
sums/topology/search account for 84.5% of remaining counted double arithmetic.
Complete FP32 remains open: normal-pressure projection, topology/contact, loads
and remaining frontend work retain explicit precision contracts. Preserve Core
precision fixes; do not cast accumulators blindly or relax guards/budgets.

Identity caches now retain keyed inputs, preventing reused tensor IDs from
causing false hits; failed ownership/profile and direct FP32 normal-pressure
difference controls are retained. Normal-pressure FP32 products pass independent
all-FP64 differences at identical rounded inputs; direct FP32 differences remain
unqualified. The [live body-bounds cache repair](../warpSPH/docs/native_live_bounds_cache_2026_11_11.md)
now tracks box bound versions/ownership, refreshes AD tapes and local replay,
and rebuilds actual candidates correctly. It passes 90 CUDA / 83 installed CPU
checks per precision (seven CPU skips), with identical static controls and GPU
counts; no speed gain is claimed. The [FP32 no-penetration consumer](../warpSPH/docs/native_fp32_impulse_2026_11_11.md)
now retains the impulse/pinned/load policy with 100 CUDA / 92 installed CPU
checks per precision, eight CPU skips, active prescribed/dynamic box products
and complete input/Morton restarts. Casts fall 178→176, actual FP64-output ATen
arithmetic 218→64 (remaining load bookkeeping), and counted double arithmetic
4.08M→3.65M. Controlled metrics remain close; paired final tank/moving medians
improve about 3%/5%, with explicit sample ranges. Native sums/topology/search now
account for 94.6% of counted double arithmetic at that checkpoint. The frontend
previously qualified [paired density/velocity/pressure reductions](../warpSPH/docs/native_paired_pressure_2026_11_12.md):
674/694 CUDA and 655/675 installed CPU passes in FP32/FP64, with declared skips,
live products/replay/restart and frozen tank/moving controls. The common total
falls 3.65M→1.75M counted double instructions; actual casts remain 176 and
119,328 components, with zero bool→FP64 casts. Pressure primal/VJP/JVP count
zero ordinary double math. CPU pressure costs +17–20%; no general GPU-step gain.
Remaining double math is fixed topology 1,240,496, search 314,880 and load
bookkeeping 196,576. The [two-precision pressure CUDA partition](../warpSPH/docs/native_pressure_build_partition_2026_11_12.md)
retains all 54 kernels, bitwise products and physical controls: matched owner
cold build 116.2→71.3 s with four jobs (1.63×), about 20% more CPU work and
similar library size. Installed CPU stays cached; all 700-check scopes remain.
This is not a whole-frontend cold-build or simulation speedup claim. First
reassess ordinary FP32 pressure; then continue
geometry/search/load precision and wider build/capacity measurements; preserve
all precision fixes, exceptional policies and table limits.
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
