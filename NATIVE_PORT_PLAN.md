# Native boundaries — integration and derivative plan

Updated 11 November 2026. Index: [PLAN.md](PLAN.md).
[Starting guide](HANDOFF.md). Implementation baseline on local main: `b87cd8e`.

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
