# Native C++/CUDA boundary port

## Next: simulation consumers and complete analytic-wall AD — 11 November 2026

User requests a committed multi-repository checkpoint, then integration of the
current fast analytic boundaries into simulations across schemes, including
ACSPH and missing consumers, with AD through the same path. This supersedes
older blanket deferrals of frontend/geometry AD and ACSPH wrappers below;
existing bounded qualification claims and precision restrictions are unchanged.

Coordinate with the frontend's
[NATIVE_FRONTEND_PORT_PLAN.md](../warpSPH/NATIVE_FRONTEND_PORT_PLAN.md#next-phase-fast-analytic-boundaries-across-schemes-and-ad--11-november-2026).
Use the modern solid/polygon/round implementations for actual consumed outputs;
audit dispatch and full stage cost before optimizing. Complete primal, VJP and
JVP contracts per changed operator, including live query/support and body
pose/geometry rather than detached caches. Existing local query/material VJPs
are useful foundations; they do not qualify live analytic-wall simulation AD.
Preserve graph/rebuild/restart and no-Warp installed execution gates. Legacy
raw-FP32 disk/box table restrictions remain explicit, without silent fallback.

Compressible integration needs scheme-specific density/support, momentum and
energy/flux wall closures in the frontend. Planar reflection and piston controls
precede curved bow shocks. Geometry integration alone is not that qualification.
No kernel, numerical default or simulation was changed in this plan checkpoint.


## Native matrix disk consumer — 11 November 2026

The full frontend matrix selected the legacy fused disk-table route for Couette.
`FusedWall._add_disks` called the unimported Warp alias under native runtime,
raising NameError. Route it explicitly to the existing native disk implementation;
preserve its declared FP32 accuracy guard. The corrected FP32 call must report
that limitation rather than claim a qualified disk-table consumer. FP64 uses the
existing qualified table arithmetic. Do not promote new disk integration, casts
or precision defaults as part of this setup repair. Frontend matrix investigation
is tracked in its NATIVE_FRONTEND_PORT_PLAN.md; original frozen attempts remain.
The fresh native FP32 consumer regression passes and reaches the documented
NotImplementedError, with no unqualified fallback. Full FP64 Couette integration
was not rerun in this repair. No native numerical kernel was changed.


Started 8 November 2026. Index: [PLAN.md](PLAN.md). Branch:
`codex/native-cpp-cuda`, isolated from snapshot `25f4207` on main.

Port numerical kernels to native C++/CUDA with Torch orchestration. Preserve the
Warp reference backend, algorithms, precision policies and existing tolerances.
The current FluxBridge `func_native` code is still Warp execution; it is a useful
reference, not a completed C++/CUDA backend. The user sequence is now primal
feature coverage, matched 2D/3D primal performance, then local adjoint/backward
ports on the retained native formulation. Solver/ACSPH wrappers remain deferred.

| Phase | State | Gate |
| --- | --- | --- |
| B0 exact plan / edge-channel foundation | Qualified subset, 2026-11-08 | Native monomial and stable Chebyshev edge channels; CPU/CUDA FP32/64, existing golden fixtures and independent numerical references; negative topology, origin/cutoff/degeneracy and selective channels. |
| B1 legacy scene provider | Partial: CPU/CUDA box/surface moments, fixed topology, conditioned triangles and polygon contact qualified; FP64 disks CPU/CUDA-qualified; legacy full-channel raw-FP32 table compatibility deferred, non-blocking | Native table generation, fused wall evaluation, moments, cover/cones/contact and supported representation/search routes. Complete independent provider checks before frontend integration. |
| B2 broader standalone operators | Partial: solid batches/stages and general analytic DAG batches/device search qualified CPU/CUDA; field/material forward actions and reduced radial/round/disk-quadrature and weighted-disk and sphere/planar-shell and periodic disk-array and analytic plane/band, conditioned polygon/field/material and rectangle and host/device-prepared tetrahedral quadrature/field primals qualified; compact polygon stages, public persistent search and all pruned solid bundles qualified; raw-FP32 accuracy gaps remain | Port accepted FluxBridge/solid/polygon/radial/material/search contracts in dependency order, reusing their own fixtures and transposes where applicable. |
| B3 runtime and installation | Standalone native API installs qualified CPU/CUDA; modern polygon Scene/paired-Core imports qualified CPU/CUDA32/64; installed modern Scene/Core qualified CPU/CUDA32/64 source/native-JIT | Native imports and execution without Warp imports; independently install a native build without Warp. Preserve an explicitly selected Warp reference. |
| P1 primal performance | Solid CUDA formulation and CPU pointer scheduling retained; Scalar caches, dimension-specific power reuse and paired3D CUDA outlining retained with matched CPU/CUDA matrix; conditioned/tetrahedral baseline matrix qualified; CPU tetrahedral split-phase repair and complete modern material/affine consumer baseline and protected wide-field CUDA scheduling qualified; remaining gaps explicit | Matched native versus Warp 2D/3D benchmark targets and stage scopes; preserve accepted accuracy and precision. Coordinate exclusive GPU windows with ACSPH. |
| P2 adjoints/backward | Local solid VJPs, query and per-pair polynomial-field coefficient transposes, packed material-field and original Bernstein/Lagrange control VJPs and supplied-input resistance/affine material VJPs and their opt-in first-order Torch reverse AD plus solid/polygon density query/support autograd qualified CPU/CUDA; other adjoints pending | Local operator VJP/JVP/transpose and geometry/support/field derivatives against existing reference/independent paths; solve-level and meshless AD remain later. |
| B4 frontend integration | Explicit polygon-box provider launch and source import gates qualified CPU/CUDA32/64 through five complete schemes; component replay and native-runtime pose/layout restart qualified; declared periodic whole-step graph gates qualified; installed CPU/CUDA32/64 source/native-JIT qualified | Remove analytic-provider kernel escapes only after standalone qualification; qualify accepted steps/rebuild/graphs/restart in the frontend. |

Current priority (user clarification, 8 November 2026): legacy full-channel
box/disk table compatibility is not on the critical path. Preserve its explicit
FP32 guards and diagnostic evidence; do not spend further port/performance work
there unless an actual selected consumer requires it. Continue the newer solid,
compact polygon, field/material and round-geometry paths, measuring their actual
consumed outputs in 2D/3D before local backwards. Faster execution remains a
measured requirement, not an assumption. Resolved fibres and effective porous
materials remain distinct applications. The latter uses polynomial resistance
field moments, not the legacy table channels. Supplied-input local material VJPs are now qualified on the native caches;
continue remaining relevant local backwards. Modern Scene/paired-Core source import freedom is qualified in the declared
frontend matrix. Installed CPU/CUDA are independently qualified in the declared source/native-JIT matrix.

Launch freedom, import freedom and installation without Warp are separate gates.
The native API remains opt-in. Explicit polygon-box mode now selects qualified
native provider calculation in the paired frontend. Modern Scene metadata now
imports without Warp; unselected legacy representations remain outside this gate.
Explicit local solid VJPs, density query/support autograd and supplied-input
material autograd are available; broader automatic/geometry/control adjoints
remain separate. Default/registered Warp paths remain unchanged. Native plan
compilation reuses exact Fraction algebra; independent oracles remain separate.

Validation sources: `tests/fixtures/edge2d_golden.json` (40-digit values),
`edge/core.py` plus independent polar quadrature, `edge/np2d.py`,
`tests/edge/test_warpbc_stable.py` and existing scene/FluxBridge suites.
Use fresh extension caches and sequential CUDA jobs. Record exact commands,
source/library pins, failures and timings outside the checkout under
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/`.

## Qualified increment B0 — 8 November 2026

Opt-in `warpSPHBoundaries.native.edge_channels` now executes monomial and
stable Chebyshev plans in shared C++/CUDA arithmetic. Independent golden,
Warp parity, inactive/degenerate/selective-channel, stream, live-registry and
no-Warp-import execution gates passed on CPU/CUDA FP32/64: **103 passed,
2 CPU-only stream skips** including the precision-policy and eight legacy
regressions. See [native API and validation](docs/native-edge.md).

Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-edge-20261108-r1`.
This qualifies this operator subset only. No production Scene dispatch,
installed execution without Warp, derivative or graph-capture claim.

## Primal continuation — 8 November 2026

The native provider subset now covers edge first/second moments, FP64 box-table
construction/lookup and fused lam/G/Cov/A/lap/m1/m2 contraction. Tests reject
Warp launches from construction through final outputs on the covered paths.
`WARPSPHBOUNDARIES_BACKEND=native` explicitly selects these legacy provider
entry points; Warp remains the default. The full provider is not yet qualified:
conditioned triangles, disk arrays and cone /
directional contact queries still need native ports.

Native `SolidEvaluator` shares the established fixed C2/C4 triangle/tetrahedron
source generator and static geometry preparation. FP64 and protected all-FP32
primal batches are qualified on CPU/CUDA. Persistent BVH/periodic CSR, complete
stage and cached contractions passed CPU/CUDA gates, including fresh-process
execution with Warp imports rejected. Source planning imports no longer initialize the Warp execution stack.
See [native primal APIs](docs/native-primal.md).

Qualification and retained baseline evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-primal-20261108-r1`.
GPU adjacency dominates the default matched slab stage; CPU protected FP32
regresses against Warp and contains external `fmaf` calls. Next optimize these
measured costs before local adjoints. Native provider execution reuses the same
backend-independent table coefficient cache when switching backends.

FP32 box-table construction is a concrete accuracy gap: approximately 8e-9
coefficient differences grow to several e-5 in lookup derivatives. Its native
entry point rejects FP32 explicitly. The reference is retained and no tolerance,
precision setting, grid degree or default was changed to hide this gap.

## Historical continuation entry — primal gates, then measure

1. Complete native provider and standalone primal coverage using their existing
   independent fixtures. Continue the pending provider dependencies above.
2. Qualify matched 2D/3D solid stage performance using
   `scripts/bench/native_solid_bench.py` (the existing slab, seed, support range,
   default batch and mesh sizes). Inspect primal cost before choosing changes;
   do not mix raw FP32 probes with accepted protected FP32 timings.
3. Port the remaining broader operator families and independently qualify native
   imports / installation without Warp. Full frontend integration stays later.
4. After retaining a fast qualified primal, port its local backward passes and
   transposes. Meshless/solve adjoints and ACSPH/dynGPUSPH wrappers remain deferred.

GPU coordination: the user authorized messaging the active ACSPH session. Both
sessions use exclusive `flock /tmp/warpsph-gpu-coordination/gpu.lock`; its current
owner notes are in `ACSPH.md` there. Preserve paused PID979363. Performance runs
must reject live peers and record activity before/after; correctness and timing
are separate windows. The ACSPH r3 queue has finished and released its window.

## Current retained-formulation candidate — 8 November 2026

A1/A2 receipts are outside the checkout. Conservative cube-node pruning was
rejected for performance; the original exact BVH node/leaf test was restored.
CPU JIT now uses available explicit FMA hardware and forced protected-arithmetic
inlining. Generic families keep contraction disabled. Solid compilation matches
the reference solid module's `fuse_fp=True` policy; independent budgets remain
unchanged.

A3 adds a bounded-mesh, nonperiodic CUDA tiled broadphase. Outward-rounded FP32
boxes only reject impossible candidates; final acceptance is the original FP64
normalized ball/AABB predicate. Ballot/prefix fill emits ascending element IDs
without a global sort. Periodic or larger meshes retain BVH traversal. CPU uses
the BVH. ULP/cancellation-shell tests check candidate preservation. The default
matched C2 GPU targets show substantial whole-stage gains, while CPU remains
4–16% slower than Warp; no universal CPU speedup is claimed. Final sustained
C2/C4 measurements passed the shared GPU protocol. The eight CUDA whole-stage
speedups are 3.33–3.72x in 2D and 2.65–6.81x in 3D. Inputs, pair order, numerical
budgets and cached/full-stage scopes match the existing benchmark targets.

Final qualification: CPU 72 passed / 9 CUDA-only skips, CUDA 81 passed; the
separate global-FP32 edge/second/table-policy runs passed 36 / 1 skip on CPU and
37 on CUDA. Evidence, including all 16 retained timings, sources and libraries:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-perf-a3-20261108`.

Actual native solid CUDA graphs now pass moved-position/coefficient replay,
overflow-zeroing and recovery in 2D/3D FP32/64. Static uploads use explicit
external readiness events; internal cross-stream events had invalidated capture.
This qualifies standalone solid-stage graphs, not full legacy Scene graphs.

Next primal feature work: conditioned triangle /
contact paths, followed by broader standalone FluxBridge primitive/field routes.
Local backward/transpose work follows the relevant retained fast primal. Complete
Scene import freedom and no-Warp installation remain separate pending gates.

## Qualified fixed surface topology — 8 November 2026

Fixed-capacity SurfaceRep slots and indicators now execute in native C++/CUDA,
preserving cell-list order, strict support tests, separately rounded orientation,
ray casting and boundary-angle convention. The reference cache and native cache
are distinct. Static CUDA arrays use explicit external readiness events.

CPU: 7 passed, 1 CUDA-only skip. CUDA: 8 passed. Includes complete cold native
provider construction/output under Warp-launch rejection, exact slot parity,
boundary/invalid/empty rows, backend switching and moved-query graph replay.
No full Scene graph/import or disk-array claim. Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-fixed-20261108-r1`.
Next: conditioned-triangle fallback, then contact/cone and broader primals.

## Qualified conditioned triangles and assembled graphs — 8 November 2026

The existing twelve-channel conditioned-triangle area rule now executes in native
C++/CUDA for cubic and Wendland C2/C4/C6. Exact static orientation/plans are shared
without importing Warp; adaptive nodes, thresholds, tolerance 2e-12, maximum 4096
panels, empirical estimates and explicit exhausted-budget NaNs/status are retained.
Independent tensor area references validate tiny triangles; existing precision-
refined references validate slivers crossing origin/knots, where a fixed 64-node
tensor rule underresolves both Warp and native results. Budgets are unchanged.

Complete native fixed-surface provider capture exposed and repaired two actual
blockers: per-call output-specification upload, and eager edge host validation.
Specifications are cached with external readiness events; an internal bounded
FixedTopology path consumes device-produced slots without host reads. The public
eager edge validation/capture-rejection contract remains intact. Actual assembled
provider capture, moved-state replay, copy_from and host-sync detection now pass.
This does not qualify every Scene representation or its import/install gates.

Final native regression: CPU 86 passed / 11 CUDA-only skips; CUDA 97 passed.
Existing complete surface acceptance under run-wide Warp-launch rejection:
CPU 20 passed / 1 CUDA-only skip; CPU/CUDA 38 passed. Unchanged Warp reference:
CPU 20 passed / 1 skip. Fresh-process native triangle import/execution rejects
both Warp and Core imports. Installation without Warp remains pending. Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-triangle-20261108-r1`.
Next: polygon cone/directional contact, disk-array routes, broader standalone
primal families; then relevant performance and local backwards.

## Qualified polygon contact — 8 November 2026

Native polygon cone-area and directional-extreme kernels preserve the reference
closed forms, pose transformations, slot order, support tests, background-solid
handling and FP64 contact policy. Surface/box, inside/outside and dynamic/fixed
adjacency comparisons pass under Warp-launch rejection. Native CUDA graph replay
and copy_from updates pass. CPU: 8 passed / 1 CUDA-only skip; CUDA: 9 passed.
The existing independent world-sector formulas and CPU cone/brute-force direction
gates passed (7 additional existing tests). The optional existing CUDA brute-force
repeat awaits the shared GPU window; an ACSPH ablation acquired the lock after
the focused CUDA parity/graph run. No timing measurements were taken alongside it.
Disk-array contact remains explicitly unsupported until its next primal increment.
Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-contact-20261108-r1`.
Next: disk-array slots, table channels and contact; then broader standalone
primal families. Native runtime/install and local backwards remain separate gates.

## Qualified CPU disk-array increment — 8 November 2026

Native C++/CUDA implementations now exist for fixed-capacity disk slots, all
seven packaged disk-table profiles, deterministic assembly, cone areas and
directional extremes. The FP64 CPU path passes 11 focused native tests (1 CUDA
graph skip) plus 6 existing independent polygon/angular/slot/geometry acceptance
tests under run-wide Warp-launch rejection. Fresh-process standalone disk import
and execution reject Warp and Core imports. CUDA qualification is pending the
shared ACSPH ablation window; do not infer it from the CPU evidence.

The actual Warp disk lookup rounds the literal 2/pi quotient in FP32 before
converting to real. Native preserves that convention even for FP64; strict Warp
parity and existing independent approximation budgets remain distinct checks.

FP32 disk tables are a concrete accuracy gap and explicitly reject native
execution. Raw probes match Warp but miss existing independent budgets for high-
degree profiles near table joins. For example the W4 fifth-power probe differs
by about 3e-3 relative to unrounded FP64 inputs; quantizing the input geometry
removes most of this, but about 4.8e-5 remains versus FP64 evaluation of the same
quantized inputs. Do not loosen tolerances or silently promote arithmetic. This
and FP32 box-table construction need a separately qualified precision repair.

CPU evidence and failed FP32 controls:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-disk-cpu-20261108-r1`.
Next: finish queued CUDA disk/contact checks when ACSPH releases its lock; continue
broader standalone primals on CPU meanwhile. Full installation and backwards
remain separate later gates.

## Qualified CUDA disk-array increment — 8 November 2026

FP64 disk slots, all seven packaged lookup profiles and complete provider/contact
paths now pass CPU/CUDA. CUDA: 12 focused tests, including moved-state graph and
copy updates; 6 existing independent disk acceptance tests pass with run-wide
Warp-launch rejection and host-sync detection. The queued existing polygon
cone/brute-force directional repeat also passed all 7 CUDA checks. CPU retains
11 passes / 1 CUDA-only skip plus the prior 6 independent disk checks.

Sensitive disk closed forms required the reference's separate arithmetic policies:
strict host arithmetic and fused CUDA expressions. An unfused CUDA trial and a
fused-host trial missed the new strict parity gate by about 4.1e-10; the retained
policies pass its 2e-12 budget. No formula, tolerance, default or model changed.
FP32 disk/box table accuracy gaps remain explicit and unsupported.
Evidence, including negative controls and final source/library pins:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-disk-cuda-20261108-r1`.
Next: broader standalone analytic/field primals; import/install and backwards
remain separate gates.

## Qualified general analytic primals — 8 November 2026

`native.Evaluator` now evaluates the exact analytic DAG for general 2D polygons,
3D tetrahedra/closed skins and embedded triangular surfaces. It supports cubic
and Wendland C2/C4/C6, requests through degree nine and kernel derivative order
two, compact/regular formulations, physical support scaling, periodic host CSR,
sparse/empty requests, frozen batches and bounded streaming. Geometry/support
AD, fields/materials, conditioned/tetrahedral quadrature and device preparation
are separate pending ports. Experimental raw FP32 is not silently substituted.

Native C++/CUDA owns its typed array ABI and headers. Exact plans and protected
FP32 arithmetic reuse the existing pure sources; FP64 keeps Neumaier profile
accumulation and the existing CSR Kahan reduction. Domain/storage guards were
extracted unchanged for both backends. Geometry is prepared in element-local
frames before selected-precision storage. Generated symbols are isolated by
source identity to prevent precision variants interposing.

Final focused suite: CPU 24 passed / 4 CUDA-only skips; CUDA 28 passed. All
independent fixtures pass the existing 1e-10 FP64 / 1e-5 paired-FP32 budgets.
Twenty-two existing native-acceptance tests additionally pass on C++ execution,
including independent whole-support degree-nine identities, cavities, ambient
surface Hessians, tangency, scaling and precision guards. Twenty-one unchanged
Warp reference checks pass after extracting shared policy. Actual 2D/3D frozen
CUDA graph replay passes in both precisions. Fresh native imports/execution reject
Warp/Core imports; installation without Warp remains a separate pending gate.
General-primal performance is not yet qualified; the retained solid CUDA
performance matrix does not imply a general-DAG speedup.

Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-general-20261108-r1`.
Next: native device-search preparation and general field primals, then remaining
standalone families and matched performance before their local backwards.

## Qualified frozen device-search preparation — 8 November 2026

`native.DeviceSearch` reuses native exact-filter search and returns the established
immutable host CSR snapshot. `native.Evaluator(search='device')` consumes it with
FP64 search geometry regardless of selected integration precision. Count/fill run
on the selected device; the explicit preparation readback remains distinct from
the already qualified persistent solid-stage path. Periodic order, conservative
FP64 support shells, fingerprints, reversed inputs, local box-range and 1 GiB
resource policies are retained. No hidden search/precision fallback is used.

Existing randomized/brute, tangency, translation, containment, cavity and surface
gates pass: 7 CPU cases and 14 combined CPU/CUDA cases. Six further native tests
pass on each device for both integration precisions, streaming, empty/error/
resource policies and fresh imports/execution rejecting Warp/Core. A reversed
NumPy-stride failure was repaired with a contiguous host snapshot; the streaming
test uses its existing explicit return_metrics protocol.
Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-device-search-20261108-r1`.
Next: general field primals and remaining standalone families, then matched
performance and local backwards on the relevant retained formulation.

## Qualified polynomial field primals — 8 November 2026

`native.FieldEvaluator`, pure `PolynomialField` and native differential wrappers
now cover P0–P3 simplex bases, polynomial products through degree nine, scalar/
vector/tensor coefficients, discontinuous traces, embedded surfaces, physical
scaling, kernel gradients/Hessians, both search preparations and bounded streaming.
Field kernels execute in standalone C++/CUDA on the general analytic DAG. Raw
FP64 retains the original per-term Kahan contraction; protected FP32 retains the
shared two-float expression. The reference field model is re-exported unchanged
from a pure module, and original Warp execution remains the default.

CPU: 21 passed / 4 CUDA-only graph skips. CUDA: 25 passed, including actual 2D/3D
frozen field replay for both precisions. All four kernels, P0–P3 outputs and kernel
derivatives match the qualified reference at its existing 1e-10 / 1e-5 budgets.
Independent partition, degree-nine, finite-difference and trace identities pass.
The original 14 reference field tests (including its transposes) remain green.
General-primal regressions after extending the compiler: CPU 24 passed / 4 skips;
CUDA 28 passed. Fresh native public imports/execution reject Warp/Core imports.
No-Warp installation remains pending. Native field transpose/backward explicitly
rejects until the relevant primal performance gate is qualified; solve/meshless
AD remains later. General/field speedups have not yet been claimed.
Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-fields-20261108-r1`.
Next: material forward actions and remaining primal families, matched 2D/3D
performance, then local transposes/backwards on the retained formulation.

## Qualified material forward actions — 8 November 2026

Native resistance and supplied-affine material actions now consume native field
moments for fluid forces, nodal reactions, dissipation, gradient loads and affine
forcing. Pure PSD/Bernstein/Lagrange model data, provenance and result/torque
contracts are shared unchanged with the Warp reference. Compiled snapshots,
explicit device actions, local mobility algebra and bounded streamed actions are
qualified. This introduces no timestep, pressure solve, velocity reconstruction
or meshless/solve adjoint. Physical reaction/gradient loads are forward outputs;
native field transpose/backward APIs remain explicitly deferred.

CPU: 11 focused passed / 8 CUDA-only graph skips; CUDA: 19 passed, including
mutable-particle-input graphs in 2D/3D for FP64 and paired FP32. Thirty existing
independent material/affine acceptance tests pass on native CPU execution: PSD,
common work, momentum/torque, rigid motion, covariance, degree-nine products,
finite-difference virtual work and local response. The unchanged reference also
passes all 30, plus 8 existing streamed material checks. A streaming dispatch
blocker was repaired by using the shared pure affine model rather than a Warp
backend class; fresh native material imports, streamed actions and execution
reject Warp/Core imports. Installed execution without Warp is still pending.

Base material CUDA actions preserve the reference fused arithmetic; affine CUDA
actions remain strict, as their reference module specifies. Host arithmetic stays
strict. No numerical settings, defaults or acceptance budgets changed. Fresh
caches and the exclusive ACSPH lock were used; no performance measurements were
taken alongside the ablation rows. General/field/material speedups remain an
independent pending gate; the retained solid speedups do not imply them.
Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-material-20261108-r1`.
Next: independently qualify installed native execution without Warp; continue
remaining primal families and matched performance before local backwards.

## Qualified installed standalone execution without Warp — 8 November 2026

The base wheel now depends on NumPy/SciPy/mpmath/Torch. Warp/Core reference
dependencies are explicit in the `warp` extra; `native` supplies optional Ninja.
Numerical precision and the legacy reference-backend default are unchanged.
Existing reference Scene users install `.[warp]`; the standalone native namespace
can install and execute without Warp/Core. This does not qualify legacy Scene
imports, frontend integration or every remaining operator family without Warp.

`native_install_no_warp.py` builds a wheel, creates a venv without system/user
site-packages, and allowlists only its dependency graph plus build tooling from
the invoking environment. Existing Torch/CUDA files are shared by explicit
symlinks; no Warp/Core package or metadata is present. The normal offline pip
resolver installs the wheel, `pip check` passes, then Python isolated mode runs
from the installed package with fresh JIT caches. No import blocker is used.
A first harness attempt omitted setuptools egg-info metadata; the resolver
correctly rejected it. Explicitly linking that actual metadata repaired the
environment instead of bypassing dependency checks.

CPU and CUDA each passed 16 installed execution groups: FP32/64 edge/second
channels, conditioned triangles, cold FP64 box tables, packaged disk tables,
2D/3D solid stages, both-precision general/field/device-search routes, material
streaming and local response. CUDA includes installed general graph replay.
These installation receipts are separate from source numerical qualification,
Warp-launch rejection and fresh-process import rejection. Compiler/Ninja and
matching CUDA tooling remain external system prerequisites. CUDA work acquired
the shared ACSPH lock; no performance measurements were made.
Evidence (wheel/source/library hashes, dependency and execution receipts):
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-install-20261108-r1`.
Next: remaining round/radial/quadrature and specialized primal routes, matched
general/field 2D/3D performance, then local backward qualification. FP32 disk/box
accuracy repairs, complete Scene/Core import freedom and frontend integration
remain explicit pending gates.

## Qualified reduced radial/round primals — 8 November 2026

Native `RadialEvaluator` covers analytic 3D planes and spheres; `CircleEvaluator`
and `CylinderEvaluator` cover fixed circle/projected-cylinder flux;
`DiskQuadratureEvaluator` retains the original geometric panel rule. All four
kernels and FP64, raw FP32 and paired FP32 use the unchanged exact profile plans,
quadrature orders, conditioning domains, expression order and baseline/subset
contracts. Circle/cylinder default to raw FP32, radial/disk to FP64, matching each
reference API. Pure host planners no longer import execution modules. Original
Warp functions remain available with their original composable contracts.

Focused native CPU: **28 passed / 15 CUDA-only skips**; CUDA: **43 passed**.
Independent fixtures retain their original 1e-10 FP64 / 1e-5 FP32 budgets.
Independent random raw-FP32 radial shells, complete Cartesian derivative
identities, support scaling, complements, centres, sparse/empty and stale-scratch
reuse pass. Fixed-rule refinement spans the original radius/support range.
Actual mutable-input CUDA replay and cross-stream readiness pass for all five
kinds and all three precisions. Full native construction-to-output tests reject
Warp launches. A fresh interpreter separately rejects Warp/Core imports; its
optional Core precision config is treated as absent with ModuleNotFoundError.
The initial harness raised the wrong exception for that optional config; the
numerical checks passed and the corrected complete gates are retained separately.
Unchanged original Warp suites: **118 passed / 4 skipped / 4 existing xfailed**.

Independent installed CPU and CUDA gates each pass **31 execution groups** with
normal resolver and `pip check`, Python isolated mode, actual installed sources,
fresh extension caches and no Warp/Core packages/metadata or import hooks.
Installed CUDA includes all new reduced kinds/precisions and graph replay. The
first installed CUDA attempt timed out waiting for the source suite's shared
lock and executed no CUDA; the second is the installed execution evidence.
Numerical qualification, launch freedom, import rejection and installation
without Warp remain distinct receipts. No timing measurements accompanied ACSPH.
Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-reduced-20261108-r1`.
Next: weighted/shell/conditioned and specialized primal routes, then matched
2D/3D general/field/material/reduced performance before their local backwards.
Known FP32 packaged disk/box table accuracy gaps remain explicit rejections;
round/quadrature acceptance does not remove them. Complete legacy Scene/Core
import freedom and frontend integration remain pending. Meshless/solve AD and
ACSPH/dynGPUSPH wrappers remain deferred.

## Qualified weighted-disk primal — 8 November 2026

Native `WeightedDiskEvaluator` ports the existing ordinary FP32/FP64 volume
quadrature through degree nine and kernel derivative order two. Host FP64 radial
geometry, polished Gauss rules, bounded FP32 trigonometry, exact profile terms,
Neumaier contraction, physical scaling, two-order promotion/rejection and one-GiB
resource policy are unchanged. Frozen batches reuse native sample/moment storage.
This is a weighted solid geometry provider, separate from material/porous laws.

CPU: **17 passed / 2 CUDA-only skips**. CUDA: **19 passed**, including actual
scratch-overwrite graph replay and current-stream readiness. Existing whole-circle
fixtures and exhaustive polynomial integration-by-parts identities retain their
1e-14 FP64 / 1e-5 FP32 budgets. Complete query derivative, scaling, freeze/subset/
empty, overflow/resource rejection and same-rule Warp parity pass. Full native
construction/preparation-to-output rejects Warp launches; a separate fresh
interpreter rejects Warp/Core imports. Original reference weighted, sphere-shell
and planar-shell suites: **48 passed / 3 skipped** after extracting unchanged
pure rules and weighted expressions.

Real installed-without-Warp CPU/CUDA each pass the two focused weighted precision
groups, with normal resolver, pip check, isolated installed imports, fresh caches
and installed CUDA replay. `--suite weighted` selects this focused increment;
`--suite baseline` retains the preceding 31-group gate; default `all` runs both.
The new focused receipts are separate from the previous baseline's receipts.
No import hooks, Warp/Core packages/metadata or hidden precision promotions.
GPU qualification used the shared ACSPH lock; no performance timings were taken.
Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-weighted-20261108-r1`.
Next: weighted sphere/planar shells, remaining array/conditioned/specialized primal
routes, then matched family-specific 2D/3D performance and local backwards.
Known FP32 packaged table accuracy gaps, complete Scene/Core import freedom and
frontend integration remain pending. Solve/meshless AD and ACSPH/dynGPUSPH wrappers
remain deferred.

## Qualified weighted sphere and planar shells — 8 November 2026

Native `SphereShellEvaluator` and explicit `PlanarShellEvaluator` cover ordinary
FP32/FP64 Cartesian moments through degree nine and kernel derivatives through
order two. Sphere radial cuts/caps, plane/band support clipping, polished radial/
polar Gauss and azimuthal rules, exact profiles, explicit FMA sites, selected-dtype
geometry, Neumaier contraction and physical scaling remain unchanged. Sphere
preparation retains its two-order promotion/rejection, physical-output checks
and one-GiB budget. Planar shells retain the existing fixed-order route/default
16 nodes; sphere default is 24. These do not replace analytic support-clipping
or conditioned-boundary routes; those remain separate pending primal work.

CPU: **17 passed / 6 CUDA-only skips**; CUDA: **23 passed**. Existing independent
cap and plane/band degree-nine jets retain the original FP64 1e-14 / FP32 1e-5
budgets across all four kernels. Query/moment derivative identities, scaling,
centres, sparse/empty/duplicate columns, stale sample storage, physical overflow,
resource rejection and same-rule Warp parity pass. Actual mutable-geometry CUDA
graphs and cross-stream readiness pass in both precisions for sphere/plane/band.
Native construction/preparation/output rejects Warp launches; a fresh process
separately rejects Warp/Core imports. Original sphere/planar shell regressions:
**28 passed / 2 CUDA-only skips**. Shared-rule native weighted regressions:
**17 passed / 2 CUDA-only skips**.

Installed CPU/CUDA each pass the six focused `--suite shell` groups, normal
resolver/pip check, isolated installed sources, fresh JIT caches, absent Warp/Core
packages and metadata, and installed CUDA replay. No import blocker is used.
The preceding 31-group baseline and two weighted installed groups remain separate
receipts; default installation suite runs every scope. Shared ACSPH lock used;
no performance measurements taken. Numerical settings/tolerances/defaults remain
unchanged. Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-shell-20261108-r1`.
Next: array/analytic-clipping/conditioned and remaining specialized primal routes,
then matched relevant-family 2D/3D performance and local backwards. FP32 packaged
table accuracy repair, full Scene/Core import freedom and frontend integration
remain pending; solve/meshless AD and ACSPH/dynGPUSPH wrappers remain deferred.

## Qualified additive periodic disk arrays — 8 November 2026

Native `DiskArrayEvaluator` composes the accepted circle/weighted primitives with
unchanged immutable disk geometry/outward bounds, host/device periodic search,
accurate host relative geometry and selected-dtype Kahan CSR reduction. Additive
overlaps, explicit frozen CSR readback, periodic image order, bounded streaming,
stale-neighbor checks and volume-route physical-sum validation are preserved.
Circle quadrature supports FP64/raw FP32/paired FP32; weighted volume quadrature
supports ordinary FP32/FP64, matching the reference. No union/material law or
implicit method/precision fallback. Pure `DiskGeometry` imports no Warp runtime.

CPU: **16 passed / 5 CUDA-only skips**. CUDA: **21 passed**, including complete
frozen primitive-plus-reduction graph replay and cross-stream readiness for all
five method/precision combinations. Existing localized/exhaustive, periodic,
additive/duplicate, large-translation, outward-bound and weighted degree-nine
streaming contracts pass at their original budgets. Native host/device CSR
arrays agree, same-input Warp parity passes, and full construction/preparation/
output rejects Warp launches. Fresh-process periodic device search/streaming
separately rejects Warp/Core imports. Unchanged disk/box/weighted reference
suites: **55 passed / 2 CUDA-only skips / 4 existing experimental box xfailed**.

Installed CPU/CUDA each pass five focused `--suite disks` groups: periodic native
device search, bounded streaming and installed CUDA replay, normal resolver and
pip check, isolated installed source, fresh extension caches, absent Warp/Core
packages/metadata and no import hooks. Previous baseline/weighted/shell groups
retain their separate receipts; default installation scope runs every suite.
GPU work used the shared ACSPH lock; no performance timings were taken.
The first installed CUDA attempt expired behind an active ACSPH video row and
executed no CUDA. A separate fresh retry acquired between rows and passed.
The installation driver now accepts a bounded `--gpu-lock-wait`; its default
remains 60 seconds (the retry used 300 without blocking agent communication).
Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-disks-20261108-r1`.
Next: analytic support-clipped planes/bands, conditioned/tet-quadrature and
remaining specialized primal routes, matched relevant-family 2D/3D performance,
then local backwards. FP32 packaged-table accuracy, complete Scene/Core import
freedom and frontend integration remain pending. Solve/meshless AD and ACSPH/
dynGPUSPH wrappers remain deferred.

## Qualified analytic plane/band support clipping — 8 November 2026

Native `PlanarEvaluator` now covers the original exact support-clipped 2D/3D
plane/band geometry, degree-nine moments and second kernel derivatives in FP64
and paired FP32. It uses the qualified analytic recurrence with the original
facet order, cap-centre/eccentric fan, normalization and physical scaling order.
Query rows generate facets on device; inactive rows clear recurrence/cached
outputs, and complete launch has no host query loop. Exact face metadata is
shared without Warp imports. Explicit `method='shell_quadrature'` retains the
separately qualified 3D shell route. Experimental raw FP32 analytic recurrence
and conditioned planar methods remain explicit unsupported native routes.

Planar CPU: **32 passed / 8 CUDA-only skips**. Shared general/field CPU regressions:
**45 passed / 8 CUDA-only skips**. Combined CUDA: **93 passed** (40 planar plus
53 general/field regressions). Original frozen degree-nine and independent
70-digit rotated mesh references pass at the unchanged 1e-10 / 1e-5 budgets.
Complete query derivatives, band identity, near-zero offsets, units/subsets/empty,
stale scratch, extreme finite clipping, output/reference parity and bitwise
reference facet coordinates pass on CPU/CUDA. Actual mutable-bound graphs test
inactive clearing and recovery in 2D/3D for both precisions. Full native
construction-to-output rejects Warp launches; fresh process separately rejects
Warp/Core imports. Unchanged reference planar suite: **35 passed / 1 CUDA-only
skip / 8 existing experimental raw-FP32 xfailed**.

Installed CPU/CUDA each pass eight focused `--suite planar` groups with normal
resolver/pip check, isolated installed wheel sources, fresh JIT caches, absent
Warp/Core packages/metadata and no import blockers; CUDA includes replay.
Earlier installation suites retain separate receipts. Shared ACSPH lock and
bounded waits were used, and no performance measurements accompanied simulations.
Numerical defaults/settings/tolerances are unchanged. Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-planar-20261108-r1`.
Next: conditioned polygon boundary/tetrahedral quadrature and specialized primal
routes, matched relevant-family 2D/3D performance, then local backwards. Known
FP32 packaged-table accuracy repair, complete Scene/Core import freedom and
frontend integration remain pending; solve/meshless AD and ACSPH/dynGPUSPH
wrappers remain deferred.

## Qualified conditioned 2D boundary/field primals — 8 November 2026

Native `Evaluator(method='conditioned_boundary')` covers ordinary FP32/FP64
polygon degree-nine moments and second kernel derivatives. Exact cumulative
profiles/metadata, selected-dtype FMA/Clenshaw/trigonometry, whole-element rejection,
exterior flux, fixed Gauss order, Neumaier profile sums, physical scaling and
Kahan CSR order are unchanged. Ordinary native field contractions retain plain
selected-dtype coefficients and the original translation/multiplication order.
Conditioned field/material forward actions, host/device search, periodic and
bounded streamed actions are qualified. Exact rectangle geometry is shared pure
host data; `native.BoxEvaluator` covers analytic FP64/paired FP32 and explicit
conditioned FP32/FP64. The 2D planar adapter also supports explicit conditioned
plane/band quadrature, with the same native facet generation and inactive clearing.
No lookup-table substitution or hidden promotion. Warp defaults remain unchanged.

Final conditioned+rectangle CPU: **52 passed / 12 CUDA-only skips** (43 conditioned,
9 analytic-box cases). Final CUDA: **64 passed** (55 conditioned including mutable
material graphs, 9 boxes). Shared analytic/general/field/planar/material regressions:
CPU **88 passed / 24 skips**; the earlier combined CUDA gate passed **163 tests**
(51 initial conditioned plus 112 shared regression cases). These are separate,
partly overlapping receipts. Existing independent 1e-10 FP64 / 1e-5 FP32 budgets
pass for all four kernels, all degree-nine jet fixtures and P0–P3 fields. Rule
refinement, complete query derivatives, units, nonconvex/contact/disjoint rows,
large translations, periodic/exhaustive/streamed values and cubic material common
work pass. Actual primitive/field/planar graphs, stream readiness and both-material
mutable-particle graphs pass. Analytic rectangle rotation/periodicity/polynomial
fields and independent fixtures also pass. Full native construction/preparation/
output rejects Warp launches; fresh processes separately reject Warp/Core imports.
The first CPU compile found a missing brace around a TORCH_CHECK if/else; this was
repaired without changing numerical code and qualified in a fresh r2 cache.
Unchanged reference conditioned suite: **36 passed / 1 CUDA-only skip**, including
its original transposes. Native field transpose/backward remains explicitly deferred.

Installed no-Warp CPU/CUDA each pass **14 conditioned** and **2 analytic-box**
focused groups, in separate fresh environments/caches. Normal resolver/pip check,
isolated installed sources, absent Warp/Core packages/metadata and no import hooks;
CUDA includes primitive/field/planar replay and material streamed actions. Earlier
suites retain separate receipts; `--suite conditioned` and `--suite boxes` select
these increments. Shared ACSPH lock/bounded waits used; no performance measurements.
Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-conditioned-20261108-r1`.
Next: tetrahedral quadrature/device preparation and remaining specialized primal
routes, then matched relevant-family 2D/3D performance and local backwards. Known
FP32 packaged disk/box-table and experimental raw analytic accuracy gaps remain
explicit; conditioned acceptance does not repair those tables. Full Scene/Core
import freedom/frontend integration and solve/meshless AD remain separate;
ACSPH/dynGPUSPH wrappers remain deferred.

## Qualified host-prepared tetrahedral quadrature — 8 November 2026

Native `Evaluator(method='tet_quadrature', preparation='host')` covers ordinary
FP32/FP64 tetrahedral degree-nine moments and second kernel derivatives. Pure
exact cumulative/inner profiles and host angular/direct near-plane rules are
shared with the reference, preserving its angular-rule validation hook. Stored
radius deduplication, per-row caches, 256-sample tiles, profile/tile/row Neumaier
ordering, bound-query NaNs and physical scaling are unchanged. Native fields
retain selected-dtype FMA product residuals, compensated translated weights and
coefficient sums. Normalized moment and physical field convergence checks remain
separate, with original promotion/rejection budgets/schedules and resource limits.
Native device angular-panel preparation is explicitly deferred to the next route.

Focused CPU: **21 passed / 8 CUDA-only skips**. Shared analytic/conditioned field/
material CPU regressions: **99 passed / 28 skips**. Combined CUDA: **156 passed**
(29 tetrahedral plus 127 shared regressions). Original independent/adversarial
FP64 1e-14 / FP32 1e-5 moment gates pass, including near-plane cases. Polynomial
fields retain the separate 1e-12 / 1e-5 contraction gate. P0–P3 field locality,
periodicity, complete query derivatives, units/subsets/empty/cache isolation,
stale-query NaNs, actual promotion/unresolved rejection and real degree-nine
affine common work/torque pass. Frozen primitive/field CUDA graphs and streams,
and mutable-material replay at requested orders 8/16 in both precisions pass.
Full native construction/preparation/output rejects Warp launches; a separate
fresh process rejects Warp/Core imports. Original reference tetrahedral suite:
**25 passed / 5 CUDA-only skips**, including original composed functions and
transposes. Native transpose/backward remains explicitly deferred.

Installed CPU/CUDA each pass six focused `--suite tet` groups with normal offline
resolver/pip check, isolated installed wheel sources, fresh caches, absent
Warp/Core packages/metadata and no import blockers. Actual native device search,
exhaustive disjoint rows, P3 fields/streaming, affine actions and installed CUDA
replay pass. Earlier installation scopes retain separate receipts. Shared ACSPH
lock and bounded waits used; no performance measurements accompanied simulations.
No numerical defaults, settings, tolerances or convergence limits changed.
Evidence:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-tet-20261108-r1`.
Next: native device angular-panel preparation, remaining specialized primal
routes, then matched relevant-family 2D/3D performance and local backwards.
Known packaged-table/raw-analytic FP32 accuracy gaps and complete Scene/Core
import freedom/frontend integration remain explicit. Meshless/solve AD and
ACSPH/dynGPUSPH wrappers remain deferred.

## Qualified native device angular-panel preparation — 8 November 2026

`native.Evaluator(method='tet_quadrature', preparation='device')` now constructs
its angular rules with owned native CPU/CUDA count/scan/fill kernels. The original
24-sector clipping, direct near-plane panels, double-precision geometry, Gauss
rules and selected-output rounding are retained. Node/radius generation stays on
the selected device; only bounded scalar sizes/status are read back. Per-row
2-million-node and 1-GiB storage policies, normalized versus physical field
convergence checks, promotion/rejection and frozen-query rules are unchanged.
Pure panel source constants are shared with the existing Warp reference.

Focused CPU **16 passed / 6 CUDA-only skips**; original reference device-panel
suite **13 passed**; host native regression **21 passed / 8 skips**. Combined
CUDA **51 passed** (22 device-panel plus 29 host-prepared regression cases),
including actual primitive/field graphs, mutable affine replay, material work,
periodicity, cache-index/rule parity, independent moments and resource failures.
Complete construction through output rejects Warp launches; fresh-process native
execution separately rejects Warp/Core imports. CPU and CUDA installed wheels
each pass six focused `--suite panels` groups without Warp/Core packages or
metadata, using the normal offline resolver and pip check and fresh extension
caches. The first installed CUDA invocation omitted external Ninja from PATH;
its failure is retained, and the corrected environment passed. Other installed
suites retain their own receipts. No numerical defaults or tolerances changed.
GPU correctness used the shared ACSPH lock; no new performance measurements.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-panels-20261108-r1`.
Next: compact polygon persistent primal path and remaining accepted feature
qualification, matched 2D/3D primal performance, then local backward/transpose.
Full Scene/Core/frontend import freedom, known FP32 packaged-table/raw-analytic
accuracy gaps, solve/meshless AD and deferred ACSPH/dynGPUSPH wrappers stay separate.

## Qualified native compact polygon stages — 8 November 2026

`native.PolygonEvaluator`, `PolygonAdjacency` and `PolygonStep` now execute the
existing compact-edge C2/C4 flux in FP64/protected FP32, for all five channel
bundles. Exact segment-distance filtering, outward-rounded FP32 BVH bounds,
ascending edge order, separately rounded orientation, cached/bin-indexed winding,
corner/hole fractions, tiny-polygon unsplit flux and full-support/background
corrections are preserved. Frozen loop/classification preparation is now pure
shared host code. Persistent Tensor storage, supplied indicators, explicit
capacity/invalid-input failure, zeroed failed stages and cached pressure/gradient
contractions keep their existing contracts. Periodic polygons remain unsupported.

Final fresh-cache CPU **49 passed / 2 CUDA-only skips**, plus one separately
qualified preallocation-budget check including internal channel scratch; initial
CUDA **51 passed**.
After retaining individual leaf-box rejection and the explicit hot-path guard,
a second fresh CUDA run passed **31 focused cases / 20 bundle cases deselected**;
the full CPU matrix and original CUDA bundle results provide the separate bundle
numerical checks. Existing unchanged polygon acceptance **52 passed / 1 CUDA-only
skip**, including independent Scene edges and unpruned simplex volumes. Real
native graph movement, overflow zeroing/recovery and current streams pass in
both precisions. Hot updates reject allocation/readback; complete construction
through contraction rejects Warp launches. Fresh-process import rejection is a
separate gate. Installed CPU/CUDA wheels each pass all **ten** bundle/precision
groups without Warp/Core packages/metadata, with normal offline resolver/pip check,
fresh packaged extension caches, real stage motion/replay and complements. The
first installed CUDA execution exhausted its bounded lock wait; the retained
retry uses a longer bounded wait. No numerical settings/defaults/tolerances change.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-polygon-20261108-r1`.

Next: expose/qualify the public persistent search workspace, complete independent
pruned 3D solid bundle qualification, repair known FP32 table gaps, then matched
relevant-family 2D/3D primal performance and local backwards. Full Scene/Core/
frontend import freedom remains separate; ACSPH/dynGPUSPH wrappers and meshless/
solve adjoints remain deferred. GPU correctness is serialized with the ACSPH
session; no performance timings accompany active simulations.

## Qualified public persistent CSR and pruned solid contracts — 8 November 2026

`native.DeviceSearch.workspace(N,K,precision=...)` and `native.DeviceAdjacency`
now expose the native moving-query bounded CSR used by solid stages. The public
adapter keeps frozen geometry, selected-precision Tensor snapshots, stable
(element,image) order, fixed addresses, explicit failure/status-gated writes and
synchronizing `check()`. Bare `device='cuda'` resolves to the current indexed
CUDA device. Invalid precisions now reject consistently before storage allocation.
Independent 3D C2/C4 density/pressure/wcsph bundles join the previously qualified
lean/extended bundles; the kernels, numerical settings and tolerances are unchanged.

CPU **24 passed / 4 CUDA-only skips** plus one separate cold import/execution gate.
CUDA **28 passed**, including actual 2D/3D FP32/FP64 moving CSR graph replay and
hot updates rejecting allocation/readback. Original host-CSR acceptance cases
are reused with only Tensor accessor/input adaptation: periodic motion/reordering,
large translations, touching slivers, dense rows, surface triangles, many images,
invalid inputs, capacity failures/recovery, empty meshes/queries and stale geometry.
The 12 pruned 3D fixture groups each retain 26 independent/adversarial/near-plane
cases at existing 1e-10 FP64 / 1e-5 protected-FP32 scaled-error budgets. Launch
rejection covers native construction/update/evaluation. A fresh process separately
rejects Warp/Core imports. The initial CPU adapter passed decimal strings directly
to Torch; numeric decoding was corrected in the test only, and the failed attempt
is retained. Isolated installed CPU/CUDA wheels each pass ten `--suite persistent`
groups with normal offline resolver/pip check, absent Warp/Core packages/metadata,
fresh packaged builds, actual CSR motion/replay and pruned solid stages/contracts.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-persistent-20261108-r1`.

Current accepted standalone primal families are covered by the separate receipts
above. Raw analytic FP32 and packaged FP32 box/disk accuracy remain explicit gaps.
A separate temporary CPU disk diagnosis found that unqualified C++ sqrt/asin
choose double host overloads. Selected-dtype calls yield bitwise Warp parity on
all seven existing branch probes, but raw Warp FP32 itself then misses the existing
independent table budget for lw2/w2p5/w4p5. This cannot be accepted from parity
alone. No production table source/default/tolerance was changed by the diagnostic;
further conditioning/input-rounding audit is required before enabling that route.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-fp32-table-diagnosis-20261108-r1`.

Next: matched relevant-family native/Warp primal performance on the qualified
2D/3D routes, then local backward/transpose on retained fast formulations. Preserve
existing solid performance receipts; coordinate GPU timing windows with ACSPH and
reject active simulations. Full Scene/Core import freedom/frontend integration,
meshless/solve AD and deferred ACSPH/dynGPUSPH wrappers remain separate later work.

## General analytic/cubic-field performance baseline — 8 November 2026

`scripts/bench/native_flux_bench.py` matches the existing solid-suite slab:
4096particles,12cells,seed810,supports[.2,.3], C2/C4,2D/3D. It times frozen common
CSR integral/profile/field contraction plus query reduction, excluding setup,
compilation/search/uploads/readback. Seven alternating sustained samples use the
retained calibration protocol; actual durations/iterations are recorded. Cubic
vector fields use deterministic seed813 coefficients. Main matrix: **16FP64
CPU/CUDA cases plus8paired-FP32 CUDA cases**, all passing parity and shared quiet-
window/paused-context guards. CPU timings also reserve the shared GPU lock.

Observed Warp/native median ratios (greater than1 means native faster): FP64 CPU
analytic1.10–1.42x, cubic fields1.68–1.84x; FP64 CUDA2D1.82–2.14x, CUDA3D0.805–0.864x.
Paired-FP32 CUDA0.741–0.904x. Separate paired CPU analytic controls give2D0.967–0.968x
and3DC2=1.038x. No paired CPU field or3DC4 timing qualification is claimed. The
long3DC4 CPU paired case was deliberately interrupted to prioritize the relevant
FP64/GPU matrix; its log is retained, with no accepted samples from it. Initial
cubic-field harness construction used the wrong array form; corrected to the
existing polynomial mapping constructor before any field samples were accepted.

The source numerical formulation is unchanged. These are scoped performance
baselines, not a claim that every native route is faster. The separately retained
solid full-stage speedups remain valid. RawFP64 general scratch/term coefficients
still carry redundant zero low words. CUDA resource inspection also finds211raw
or236–237paired registers/thread in the general integrate/field kernels. Next
isolate CUDA inlining/register pressure, then FP64 scalar cache storage, preserving
all numerical contracts/defaults/tolerances and separately requalifying consumers.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-flux-baseline-20261108-r1`.
Standalone import and installed execution without Warp retain separate receipts;
this benchmark deliberately loads both backends. Known rawFP32 accuracy gaps,
full Scene/Core/frontend integration and meshless/solve AD remain separate. Local
solid VJPs are prepared on the retained fast solid foundation; relevant broader
backwards follow the retained general primal optimization.

## Retained scalar FP64 integral cache — 8 November 2026

FP64 analytic plans and cached integrals now store one double per value instead
of a double/zero pair. The generated profile/field/planar consumers read scalar
values directly. This halves integral-cache and plan-coefficient storage and
removes redundant additions of zero, preserving the arithmetic formulas, precision,
FMA policies, accumulation order, numerical settings, defaults and tolerances.
Paired-FP32 generated CPU/CUDA sources remain byte-identical to the baseline.

Fresh-cache correctness: CPU **96 passed / 24 CUDA-only skips**; CUDA **120 passed**,
including independent moments/degree-nine fields, planar/material consumers, streams,
actual graph replay and generated descriptor probes spanning more than 4 GiB.
The wide-offset regression is retained after a rejected experimental metadata
narrowing candidate exposed an offset truncation; production descriptor widths
were restored. Both the ordinary-inlining and checked-CUDA-index trials were
rejected on measured performance. Their evidence remains separate and immutable.

An opt-in `--lock-wait-seconds` bounds benchmark lock waiting; its default remains
immediate rejection. Busy/timeout, free acquisition, invalid-wait and live-worker
rejection/cleanup checks pass. The unchanged quiet-worker gate still runs after
acquisition.

All **16 matched FP64 CPU/CUDA cases** pass unchanged parity budgets and seven
alternating sustained samples under the shared ACSPH quiet-window/paused-context
protocol. Warp/native ratios: CPU analytic 1.106–1.418x, cubic fields
1.701–1.879x; CUDA 2D analytic 1.948–2.026x, cubic fields
2.250–2.349x; CUDA 3D analytic 0.918–0.933x, cubic fields
0.984–0.988x. The 3D CUDA gap is smaller but not eliminated. No paired
performance improvement is claimed by this FP64 change. First timing attempts
found the ACSPH lock busy and accepted no samples; the guarded retry passed.

Installed standalone CPU/CUDA each pass 4 general,
8 planar and 2 analytic-rectangle
focused groups from isolated wheels, with absent Warp/Core packages/metadata,
normal offline resolver/pip-check, fresh packaged extension caches and actual
CUDA replay. This is separate evidence from source launch/import rejection.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-general-scalar64-20261108-r1`. Profiles show the raw general 3D kernel is compute-bound;
paired 3D fields spend substantial time waiting for instruction fetch. Next
measure selective outlining or repeated-power elimination without changing
protected arithmetic, and implement local solid VJPs on the retained fast solid
foundation. Raw-FP32 accuracy, full legacy Scene/Core/frontend freedom, and later
meshless/solve AD remain explicit separate work; wrappers remain deferred.

## Qualified local solid density and contraction VJPs — 8 November 2026

`SolidStep.density_vjp(lambda_bar)` now executes first-order query/support
adjoints from the retained lean/G/Cov cache. With fixed geometry and positive h,
`x_bar=lambda_bar*G` and `h_bar=lambda_bar*(trace(Cov)-d*lambda)/h`.
`contract_vjp(force_bar,c,g)` returns coefficient, gradient and packed-moment
cotangents for the existing `c*G+Cov*g` action. Symmetric off-diagonal cotangents
include both terms; unrelated channels are zero. Polygon stages inherit these
cache identities, including the outside-solid complement. Density/pressure
bundles lacking required channels reject explicitly. No geometry pullback of the
force moment cotangent or automatic/higher-order Torch registration is claimed.

Native CPU/CUDA kernels overwrite reusable lazy buffers without floating atomics,
zero results on failed adjacency status, check input/output aliasing and count
storage in the existing 1-GiB budget. Warm once before capture. Primal update,
cached contraction and assembled moment kernels remain source-identical; no
primal buffers are added until a backward method is requested. The retained
solid C2/C4 performance foundation, settings/defaults and tolerances are unchanged.

Final fresh-cache CPU **33 passed / 12 CUDA-only skips**; CUDA **45 passed**.
Independent moment/trace fixtures retain 1e-10 FP64 / 1e-5 protected-FP32 budgets.
Query/support directional differences, periodic images, independent Torch linear
transposes and dot identities, complements, empty/invalid/alias/first-order
contracts, failed-status zeroing/recovery and hot-path no-allocation/readback pass.
Actual 2D/3D FP32/64 VJP graph movement/overflow/recovery and existing C2/C4 primal
stage graph regressions pass. Complete execution rejects Warp launches; a separate
fresh CPU process rejects Warp/Core imports. First CPU/CUDA runs exposed a test
oracle marking original FP64 inputs requires_grad via `.double()` aliasing; the
oracle now clones inputs. An installed CUDA assertion also incorrectly expected
a valid disjoint cache moment-cotangent to vanish; that local derivative depends
on coefficients/loads, even when primal moments vanish. The assertion now checks
zero state/input cotangents and the unchanged cache cotangent separately. Native
arithmetic was unchanged; failed runs are retained.

Installed CPU/CUDA each pass six focused `--suite solid_vjp` groups without
Warp/Core packages or metadata, using the normal offline resolver/pip check and
fresh extension caches. These cover solid 2D/3D FP32/64, polygon complements and
actual installed CUDA mutable-query replay. Source launch rejection, cold import
rejection and real installation remain separate evidence gates. GPU correctness
uses the shared ACSPH lock; this increment accepts no new performance timings.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-solid-vjp-20261108-r1`.

Next continue measured general primal optimization and analytic polynomial-field
coefficient transposes on retained formulations, then remaining local derivatives.
Known raw-FP32 accuracy gaps, legacy Scene/Core/frontend freedom and later
meshless/solve AD remain separate; ACSPH/dynGPUSPH wrappers remain deferred.

## Retained general power reuse and protected CUDA outlining — 8 November 2026

Native general primitives now reuse successive radius powers, retaining the exact
left-to-right multiplication path of each original power. CUDA paired 3D retains
the original recurrence: universal reuse improved paired 2D but regressed paired
3D fields by about6%. A dimension-aware private compiler dispatch keeps the wins.
Paired 3D CUDA now explicitly outlines only the long protected log/atan2 routines,
as motivated by the original instruction-fetch profile. All20log/9atan series
terms, explicit FP32 FMA, contraction flags, arithmetic formulas, accumulation
orders, precision policies, numerical settings/defaults and tolerances remain.
No hidden promotion, fast-math relaxation or quadrature substitution is used.

Refined dispatch fresh-cache CPU **96 passed / 24 CUDA-only skips**; CUDA **120
passed**. The subsequent CUDA-only outlining candidate separately passed **120
CUDA tests**. CPU generated sources remain byte-identical after that addition;
final timing-build CPU/CUDA sources match the qualified sources. Separate64-case
CPU and64-case CUDA native-before/native-after audits are bitwise equal, including
four kernels, analytic/cubic fields, 2D/3D and compact modes, while forbidding
Warp/Core imports. Independent degree-nine/planar/material and actual graph/
stream gates retain existing1e-10 FP64 /1e-5 paired budgets. An initial isolated
CPU trial omitted its referenced tests/fluxbridge files; the harness copy was
completed and the fresh-cache rerun passed. Failed/trial receipts are retained.

Final **24 matched cases** comprise16CUDA FP64/paired-FP32 and8CPU FP64 cases,
using4096particles/12cells, original seeds/supports, C2/C4, common immutable CSR,
unchanged integral/profile/field/reduction scopes and7alternating sustained
samples. Every timing reserves the shared ACSPH lock, rejects live simulations
and verifies the paused context's unchanged numerical journals before/after.
Warp/native median ratios (greater than1 favors native):

| Scope | Analytic | Cubic field |
| --- | --- | --- |
| CPU FP64,2D/3D | 1.123–1.422x | 1.715–1.861x |
| CUDA FP64,2D | 1.997–2.043x | 2.332–2.467x |
| CUDA FP64,3D | 0.941–0.951x | 1.000–1.038x |
| CUDA paired FP32,2D | 0.949–0.968x | 0.941–0.994x |
| CUDA paired FP32,3D | 1.290–1.318x | 1.195–1.209x |

This retains substantial paired3D CUDA gains and smaller measured wins elsewhere;
remaining near-parity/slower scopes are explicit, not a universal speedup claim.
New paired CPU timing qualification remains pending beyond historical baseline
controls; this matrix does not claim it. Solid full-stage timings remain a separate
retained foundation. Explicit solid VJPs remain qualified independently.

Installed CPU/CUDA each pass4general,8planar and2analytic-rectangle groups from
fresh isolated wheels/extensions, absent Warp/Core packages/metadata and normal
offline resolver/pip-check, including actual installed CUDA replay. Launch freedom,
source import freedom and installation without Warp remain separate gates.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-general-fast-20261108-r1`.
Next implement analytic field coefficient transposes on this retained formulation,
then remaining local backwards. Known raw-FP32/table accuracy gaps, full legacy
Scene/Core/frontend freedom and later meshless/solve AD remain separate; wrappers
remain deferred. No unrelated code or numerical/operator contracts changed.

## Qualified analytic field coefficient transposes — 8 November 2026

Native analytic `FieldBatch.transpose(loads,volumes)` now preserves the existing
host weighted-transpose contract and returns polynomial-coefficient cotangents
`[element,monomial,*field.shape]`. `transpose_device` provides the reusable Tensor
path `[element,monomial,component]`, with finite loads/nonnegative finite volumes
as caller preconditions; the host interface validates values. This is an explicit
first-order coefficient adjoint, not automatic/higher-order Torch or geometry AD.
Conditioned/tetrahedral field transposes remain explicitly deferred.

The original transpose arithmetic is retained: ordinary raw-FP64 weight/row sums
and protected all-FP32 DS sums, unchanged physical scales and translation order.
Stable reverse CSR and output buffers are prepared lazily and counted in the
existing1-GiB workspace policy. Each output owns its sum; no floating atomics.
Warm before capture; subsequent device calls allocate/read back nothing. Outputs
are overwritten/reused and input/output aliases reject. Actual indexed cache
devices are used, including callers specifying bare`cuda`. Static uploads use
external readiness events and actual-current-stream recording/waits.

Fresh-cache CPU **125 passed /29 CUDA-only skips**; CUDA **154 passed**, including
all120existing general/field/planar/material/search/metadata cases plus34adjoint
cases. Existing1e-10 FP64 /1e-5 protected-FP32 budgets remain. P0–P3 FEM weighted
dots and original reference transposes, independent coefficient finite differences,
degree-nine mixed derivatives, periodic/discontinuous/disconnected elements,
surface-measure scaling, scalar/tensor codomains, zero/empty/invalid/first-order
inputs and hot-path storage pass. Actual2D/3D both-precision mutable-load/volume
CUDA graphs, current streams and bare-CUDA use pass. Complete execution rejects
Warp launches; the fresh import-rejection gate now executes the transpose too.
The first CPU compile exposed the missing rank-three store overload; using the
existing int64-byte-offset address helper repaired it without altering shared
helpers or primal arithmetic. Failed source/build receipts are retained.

Forward generated headers are identical after removing only the added transpose
struct/normalizing namespace IDs, on CPU/CUDA. Python preparation/launch methods
also remain source-identical. No primal storage is added until the transpose is
requested; the retained general performance foundation, defaults and tolerances
remain. This increment accepts no additional performance timings.

Installed CPU/CUDA each pass six`--suite field_transpose`groups, including volume/
surface identities and actual installed CUDA mutable-input replay, with isolated
wheels, normal offline resolver/pip-check, fresh extension caches and absent
Warp/Core packages/metadata. Kernel freedom, import freedom and installation
without Warp remain separately evidenced. GPU checks use the shared ACSPH lock.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-field-transpose-20261108-r1`.
Next continue remaining accepted local transpose/backward routes on retained
native foundations. Known raw-FP32/table gaps and full legacy Scene/Core/frontend
freedom remain separate; meshless/solve AD and wrappers remain deferred.

## Matched conditioned/tetrahedral primal baseline — 8 November 2026

The existing native/Warp frozen-CSR harness now has opt-in `--method` and
`--preparation` arguments, plus ordinary FP32 for the two quadrature methods.
Defaults remain analytic/host/FP64, and raw analytic FP32 still rejects. Requested
nodes stay16 and original adaptive convergence/promotion/resource policies remain.
The source numerical operators are unchanged. Both CPU preparation audits pass
bitwise parity (2D cubic field4096particles; 3D cubic field16particles).

All32CPU/CUDA ordinary FP32/FP64 C2/C4 lean-primitive/cubic-field cases pass
unchanged parity budgets and7alternating sustained samples. They use the existing
12-cell slab, seeds810/813 and supports[.2,.3]. Conditioned2D uses4096particles.
Tetrahedral3D uses an explicit bounded16-particle sample; its492CSR pairs already
use about359MB/backend in the FP64 field audit. No full4096-particle tetrahedral
resource rejection is claimed. These are distinct workloads, recorded in each
receipt; query count/settings are not changed in the product. Frozen rule/profile/
field/reduction scopes exclude sizing, preparation/compilation/search/readback;
setup time and memory are reported separately. Do not compare these numbers to
a full-run or analytic-DAG speedup. Every timing reserves the shared ACSPH lock,
rejects live simulations and checks unchanged paused-context numerical journals.

Warp/native ratios (greater than1 favors native):

| Method | Device | Precision | Lean primitive | Cubic field |
| --- | --- | --- | --- | --- |
| conditioned_boundary | cpu | float64 | 0.960–0.979x | 0.981–1.015x |
| conditioned_boundary | cpu | float32 | 0.995–0.998x | 1.018–1.020x |
| conditioned_boundary | cuda:0 | float64 | 1.323–1.327x | 1.309–1.326x |
| conditioned_boundary | cuda:0 | float32 | 0.927–0.950x | 1.021–1.028x |
| tet_quadrature | cpu | float64 | 0.731–0.739x | 0.801–0.810x |
| tet_quadrature | cpu | float32 | 0.778–0.784x | 0.845–0.849x |
| tet_quadrature | cuda:0 | float64 | 0.977–1.007x | 1.026–1.065x |
| tet_quadrature | cuda:0 | float32 | 0.988–1.002x | 0.978–0.985x |

GPU fields are near parity or modestly faster, and conditioned FP64 favors native.
CPU tetrahedral execution remains slower (ratios0.731–0.849). Next inspect its
profile/tile/row CPU implementation and qualify a repair before extending that
route's local transpose. Ordinary conditioned/tetrahedral field transposes remain
pending; the independently retained analytic/solid VJPs are unchanged.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-quadrature-baseline-20261108-r1`. Earlier
launch/import/installed no-Warp gates remain separate; this comparison loads both
backends. No numerical tolerances/defaults, precision policies or unrelated code
changed. Known raw-FP32/table and full legacy Scene/Core/frontend gaps remain;
meshless/solve AD and wrappers stay deferred.

## Retained tetrahedral CPU preparation split — 8 November 2026

Native tetrahedral CPU preparation now executes its existing profile, tile and
row phases in three explicit non-inlined functions. All arithmetic, iteration
order,256-node tiles, original64/1/32 parallel grains, precision/FMA policies,
64-bit descriptors/byte offsets, resource/convergence settings and defaults are
unchanged. This isolates CPU compilation of the phases; it does not reuse stale
profiles or change the integration work. CUDA generated headers/kernels remain
byte-identical in both precisions; GPU dispatch is unchanged.

Fresh-cache CPU **37 passed /14 CUDA-only skips** across existing host/device-rule
primal suites, including independent1e-14/1e-5 moment and1e-12/1e-5 field budgets,
mutable fields/materials, bound-query NaNs, resource failures and source launch/
import rejection. All8matched C2/C4 ordinary FP32/FP64 lean/cubic-field CPU cases
pass unchanged parity and quiet-window/paused-context checks. Their Warp/native
ratios improve relative to the prior matched baseline by **1.040–1.073x**.
Remaining CPU tetrahedral gaps are explicit; this is not a CPU speedup over Warp
claim. The16-particle/12-cell bounded target and every timing scope are unchanged.
Two exploratory accepted cases are included with the six additional cases.

Installed CPU execution passes6tetrahedral and6device-panel groups from an
isolated wheel, normal offline resolver/pip-check and a fresh extension cache,
without Warp/Core packages/metadata or import blockers. CUDA is preserved by
source identity, with its earlier independent/runtime/installed receipts; no new
CUDA timing or new GPU qualification is claimed for this CPU-only change.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-tet-cpu-split-20261108-r1`.
Next port remaining ordinary conditioned/tetrahedral coefficient transposes using
their qualified caches, retaining selected-dtype corrections and bound-query NaNs.
Other existing native/VJP contracts and unrelated code remain unchanged. Known
raw-FP32/table and legacy Scene/Core/frontend gaps remain; meshless/solve AD and
wrappers stay deferred.

## Qualified ordinary conditioned/tetrahedral field transposes — 8 November 2026

The existing native host/Tensor coefficient-transpose APIs now cover ordinary
FP32/FP64 conditioned2D and host/device-prepared tetrahedral3D fields. Analytic
FP64/paired-FP32 and solid VJPs remain qualified independently. This completes the
existing explicit polynomial-field coefficient-transpose routes; geometry and
automatic/higher-order/solve/meshless derivatives are separate later work.

Conditioned weights retain the original selected-dtype normalized high+correction
read, translation/power ordering, plain weight/row sums and physical scales.
Prepared tetrahedral transposes reuse the existing field_weights/errors, preserve
the original selected-dtype Neumaier correction sequence and recheck every bound
query/support. Stale bound inputs produce NaNs even with zero loads/volumes.
No profile/weight recomputation or precision substitution is hidden in a cached
transpose. All methods share lazy stable reverse CSR/output storage and existing
1-GiB accounting, alias/first-order guards and validated-host/fast-device contracts.
Tetrahedral runtime uses its own35-tensor ABI and all plan/term/field readiness
events; warmed current-stream calls allocate/read back nothing.

Fresh-cache CPU **180 passed /41 CUDA-only skips**; CUDA **221 passed** across new
adjoint checks and affected conditioned/tetrahedral/device-panel plus analytic
field/primal regressions. Existing P0–P3 reference transposes/weighted dots,
coefficient directional differences, periodicity, tensor/empty/invalid/hot-storage
contracts and independent degree-nine70-digit jets pass at original budgets:
1e-12 tetrahedral FP64 /1e-10 conditioned FP64 /1e-5 ordinary FP32. Actual all-six-
route mutable-load/volume CUDA replay passes, as do source launch rejection and
separate cold transpose execution rejecting Warp/Core imports. Obsolete deferred-
transpose assertions were replaced by weighted identities only. Forward generated
headers are source-identical after removing the added transpose structs and
normalizing namespace IDs; Python primal methods are unchanged. No primal
settings, buffers/defaults, tolerances or retained arithmetic were changed.

Installed CPU/CUDA each pass six`--suite quad_transpose`groups: two conditioned
precision routes and four tetrahedral precision/preparation routes. Isolated
wheels, normal offline resolver/pip-check, fresh extension caches, absent
Warp/Core packages/metadata and actual installed CUDA replay pass. Tetrahedral
stale-query NaNs are checked in the installed package too. These remain separate
kernel/import/installation gates. Shared ACSPH lock used; no new timings accepted.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-quad-transpose-20261108-r1`.
Known raw-FP32/table accuracy and full legacy Scene/Core/frontend gaps remain
explicit. Continue remaining native-port blockers while preserving qualified
operator contracts. Meshless/solve AD and ACSPH/dynGPUSPH wrappers remain deferred.

## Concrete raw-FP32 disk acceptance blocker — 8 November 2026

Fresh current-source CPU audit reproduces the unresolved table conflict. In a
separate temporary library only, selected-dtype std::sqrt/std::asin repairs the
host overload mismatch and yields bitwise Warp parity for all seven existing
12-case branch/radius probes. Production sources/guards remain unchanged. The
candidate still fails the same independent tensor-Chebyshev oracle for lw2,
w2p5 and w4p5. This is an accuracy/reference conflict, not a Warp import or
kernel-launch failure, and no new FP32 API qualification is claimed.

The existing channel-normalized parity allowance is3e-6 of the Warp channel
scale; the independent allowance is5e-6 of its own channel scale (cone1e-4).
For each entry we explicitly compared |Warp-oracle| against the SUM of these
two absolute allowances. A ratio above1 makes simultaneous acceptance impossible
while those reference values/scales/budgets remain unchanged:

| Kernel | Independent scaled error | Separation / combined allowance |
| --- | --- | --- |
| lw2 | 5.5162233e-5 | 6.8954 |
| w2p5 | 8.9641858e-6 | 1.1205 |
| w4p5 | 3.0242097e-3 | 377.5980 |

For w4p5 at slot3/channel2, Warp is-0.040884122252464294 and the independent
oracle is-0.0407608528874545: absolute gap1.23269365e-4 versus combined allowance
3.26456631e-7. Simply matching Warp, changing the native implementation alone,
or claiming installation/kernel freedom cannot qualify this full raw-FP32 disk
route under both unchanged gates. Resolving reference/accuracy expectations is
required before accepting that remaining family. No tolerance/default/table
resolution/precision policy was altered, and no reference implementation was
silently rewritten. The public FP32 guard remains explicit. Limited passing
probes for the other kernels are not a full randomized/provider/CUDA acceptance.

This is the concrete stopping blocker for further full raw-FP32 disk/provider
qualification. Existing qualified FP64/protected/ordinary-quadrature primals,
retained performance formulations, solid VJPs and all existing explicit field
coefficient transposes remain committed and qualified. Full legacy Scene/Core
import freedom/frontend integration remains separately unqualified; no such
claim follows from standalone installed execution. Meshless/solve AD and
ACSPH/dynGPUSPH wrappers remain deferred.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-fp32-joint-gates-20261108-r1`.

## Legacy full-channel tables removed from the critical path — 8 November 2026

The user clarified that these table paths are unlikely to be used in the future
and are a low priority relative to newer formulations. The preceding FP32
full-channel audit remains valid for its diagnostic scope, but is not a reason
to stop the general native port. Its worst failing channels are not the channels
consumed by the provider wall Laplacian/tensile outputs, so that audit alone does
not establish failure of those contracted outputs. It compares FP32 and FP64
evaluation of the existing disk table; it is not a new arbitrary-precision
geometric-integral oracle. No guard, default, tolerance or numerical policy is
changed by this prioritization. Continue newer solid/field/material routes and
their local adjoints on retained measured primal formulations.

## Qualified supplied-input material VJPs — 8 November 2026

`MaterialBatch.apply_vjp_device(velocity,masses,force_bar,reaction_bar,power_bar,
velocity_gradient=None,gradient_bar=None,forcing_bar=None)` now differentiates
native resistance and affine actions in supplied velocity, masses and (affine)
velocity gradient. Result fields are `velocity`, `masses`, `velocity_gradient`;
the last is None for the base model. The cotangent to per-query power also
covers the summed dissipation objective. Optional affine loads cover the returned
gradient load and the separately exposed affine forcing. The latter has no mass
factor, so its velocity-gradient VJP may remain nonzero when mass is zero.

A separate C++/CUDA family consumes the qualified moments/CSR, with deterministic
per-query row traversal and no floating atomics. It refreshes the field moments
as apply_device does; no geometry preparation is hidden in the backward. Output
and default-zero load buffers are lazy/reused, included in the existing1-GiB
limit, and must be warmed before capture. Invalid shape/dtype/device/stride,
aliased reusable buffers and dual/requires-grad inputs reject. Device finite /
nonnegative-mass preconditions match apply_device. Ordinary stream ordering and
record_stream apply. Existing primal C++/CUDA files are byte-identical; the
Python constructor/apply/device apply ASTs are unchanged apart from a clearer
automatic-AD guard message. Defaults, tolerances, precision/FMA settings and
retained performance formulations are unchanged. No new timing claim is made.

The final focused49-case suite passes **39 CPU /10 CUDA-only skips** and **49
CUDA**, including P1/P3 and degree-nine material products with C2/C4, both
dimensions and analytic FP64/paired-FP32; ordinary conditioned2D and host/device
prepared tetrahedral3D FP32/64; independent dense tensor/autodiff contractions,
forward directional differences and exact uniform full-support cases. Periodic,
empty/disjoint, zero-mass, optional loads, resource/alias/first-order/hot-storage,
stale-query NaNs even with zero loads, actual mutable-input/load CUDA graphs,
cross-stream bare-cuda device execution and cold Warp/Core import rejection pass.
Initial test-only zero-mass expectation was corrected: forcing is mass-independent;
its nonzero pullback was correct. The failed test log is retained.

The affected pre-existing material/analytic/ordinary field-transpose regressions
with the earlier focused checks pass **125 CPU /27 CUDA-only skips** and **152
CUDA**. The final focused degree-nine/stale/stream cases are additional coverage,
not an additive disjoint total. Both isolated installed wheels pass20material-VJP
route/model groups each, normal resolver/pip-check, absent Warp/Core packages /
metadata, homogeneous work/mass identities and installed CUDA graph replay.
Kernel-launch, runtime-import and real no-Warp installation are distinct gates.
Shared ACSPH lock used for every CUDA job; no performance timings collected.

Geometry/support/material-coefficient derivatives and automatic/higher-order AD
remain separate. Meshless/solve adjoints and ACSPH/dynGPUSPH wrappers remain
later. The effective material foundation uses polynomial field moments; legacy
full-channel table compatibility remains deferred and non-blocking.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-material-vjp-20261108-r1`.

## Qualified opt-in material automatic reverse AD — 8 November 2026

`MaterialBatch.apply_autograd(velocity,masses,velocity_gradient=None)` now exposes
first-order Torch reverse AD for the supplied inputs of the native resistance /
affine action. Output ordering matches apply_device. Outputs and returned
backward cotangents own cloned storage so repeated/interleaved forwards and
backwards on one reusable batch cannot overwrite live graph values. It calls
the qualified native material VJP; it does not reimplement material derivatives
in Torch. Geometry, supports, field coefficients and prepared plans are fixed.
Saved semantic input versions detect ordinary in-place field/query/facet edits
between forward/backward. Higher-order and forward AD reject explicitly. A
supplied velocity gradient receives its own cotangent; no meshless source or
fluid solve is ported by this interface. The separate explicit VJP still accepts
an affine-forcing cotangent; the automatic interface follows the existing
three/four-output device action, which does not return that forcing buffer.

The existing allocation-free workspace APIs, primal/VJP methods and C++/CUDA
sources are unchanged. The opt-in adapter allocates owned outputs/gradients for
normal graph lifetimes; no performance equivalence to workspace calls is claimed.
Warm both forward and backward before CUDA graph capture. Ordinary device input
preconditions and stream ordering apply. No default/precision/tolerance changes.

Fresh-cache focused validation passes **28 CPU /2 CUDA-only skips** and **30 CUDA**:
actual FP64 gradcheck in2D/3D for base/affine, both analytic precisions, all ordinary
conditioned / host-device tetrahedral cache routes with forward directional
checks, interleaved ownership, partial-input gradients, grad-output tensors that
require gradients, unsupported forward/higher-order rejection and field/query/
facet version checks. Two actual CUDA graphs capture forward and backward,
mutate input values and match eager derivatives exactly. Previous independent
material VJP/primal qualification remains separately pinned at1007c16.

Installed CPU/CUDA each pass8dimension/precision/model groups from isolated
wheels with normal resolver/pip-check, absent Warp/Core packages/metadata and no
import blockers; installed CUDA captures/replays automatic forward/backward in
all8groups. Source launch rejection, runtime import freedom and installation
without Warp remain distinct evidence gates. Shared ACSPH lock serializes CUDA
with the paired simulations; no new performance timing was collected.
The first installed CUDA capture retained an already-consumed warmup graph,
triggering Torch's stale default-stream AccumulateGrad guard. Releasing those
old output references in the validation harness repaired capture setup; library
code and global Torch settings were unchanged. The failed log is retained.
Legacy full-channel table work remains deferred/non-blocking. Continue relevant
local backwards on the newer solid/field/material foundations; geometry/control,
meshless and solve-level adjoints remain separate.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-material-autograd-20261108-r1`.

## Qualified density query/support automatic reverse AD — 8 November 2026

`SolidStep.density_autograd(positions,supports)` and its inherited compact
`PolygonStep` method now return owned density outputs with first-order Torch
reverse derivatives in query position and support length. They use the qualified
native density VJP and ordinary native primal update. The forward retains only
the required lambda/G/Cov snapshot (six channels in2D,ten in3D), physical support
lengths and status. Backward reads those owned snapshots, without rerunning
search/integration or copying pair caches. Later/interleaved successful or failed
workspace updates cannot overwrite a live graph's density, gradients or status.
The1-GiB workspace/snapshot budget includes moments, status, physical supports,
returned density and derivative buffers. Other fixed geometry inputs are saved
by reference with ordinary semantic version checks.

This opt-in adapter owns outputs/gradients for graph lifetimes; the existing
workspace/primal/explicit VJP methods, native generators/C++/CUDA sources and
precision/FMA/default/tolerance settings are unchanged. Warm forward and backward
before capture. Normal status/check rules remain; failed native updates keep
zero outputs/gradients. Fixed solid geometry and periodicity, no geometry,
forward/higher-order or solve/meshless derivatives are implied. Bundles lacking
G/Cov reject this API. The adapter is not a replacement for explicit VJPs when a
caller already controls workspace lifetime and matching cached state.

Fresh focused plus existing explicit VJP suites pass **47 CPU /8 CUDA-only skips**
and **55 CUDA**. The new27-case subset includes query/support FP64 gradcheck for
C2/C4 2D/3D solids and inside/outside compact polygons; protected-FP32 and raw-FP64
explicit identities; periodicity, interleaved ownership, input/geometry version
checks, first-order/shape/bundle/resource guards, empty/failed status and failed
later-update isolation. A backward-only guard rejects any accidental primal
search/integration rerun. Four actual CUDA graphs capture forward and backward,
mutate query/support values and match eager derivatives exactly. Source tests
reject Warp launches for complete native forward/backward execution.

Installed CPU/CUDA each pass16solid/polygon/dimension/profile/precision groups in
isolated wheels, with normal resolver/pip-check and absent Warp/Core packages /
metadata. Every installed CUDA group captures/replays automatic forward/backward.
Runtime import checks and real no-Warp installation are separate from the source
launch-rejection gate. The shared ACSPH lock serialized every CUDA job; no new
performance timing or unchanged-workspace performance equivalence is claimed.

Legacy full-channel tables remain deferred/non-blocking. Continue performance
and remaining relevant local adjoints on the newer solid/field/material and round
paths. Broader field/control/geometry derivatives, frontend integration and
meshless/solve adjoints remain separate; wrappers remain deferred.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-density-autograd-20261108-r1`.

## Matched modern material consumer primal baseline — 9 November 2026

`scripts/bench/native_material_bench.py` measures the complete prepared resistance
or affine consumer: field integration/profile/contraction/reduction plus material
force/reaction/dissipation/gradient-load/forcing actions. The existing default
P0 resistance /P1 skeleton and test fields are used. Targets follow the existing
suite:4096queries,12-cell2D/3D slab, seed810, supports[.2,.3], C2/C4; material
inputs use seed813. Each pair uses identical geometry/CSR, fields, supplied
velocities/masses/gradients and precision. Seven alternating sustained samples
retain the existing50ms minimum; search/setup/compilation/transfers/readback are
separate and reported. Original material budgets1e-8 FP64/1e-5 protected FP32
are unchanged. Raw analytic FP32 remains rejected; this matrix does not change
any operator/default/precision policy. The benchmark adds no new simulation or
porous pressure model.

All24timings pass parity, deterministic native output checks, warmed consumer
Warp-launch rejection, exclusive per-case GPU lock, live-peer rejection and fresh
registered paused-context/journal invariance before/after. CPU timings also
reserve quiet GPU windows. No own CPU-heavy jobs overlapped accepted cases.
Historical paused PID979363 remains untouched. Full-size CPU preparations passed
all4dimension/consumer combinations without accepting timing claims:2D P14050;
3D P123420,61base/286affine columns,149-wide general work. Native3D workspaces
are214/444MB. No full-size resource rejection is claimed.

| Device | Dimension | Precision | Consumer | Warp/native range |
| --- | --- | --- | --- | --- |
| cpu | 2D | float64 | affine | 4.487–4.715x |
| cpu | 2D | float64 | material | 2.679–2.854x |
| cpu | 3D | float64 | affine | 3.884–4.120x |
| cpu | 3D | float64 | material | 2.284–2.331x |
| cuda:0 | 2D | float32_compensated | affine | 1.037–1.043x |
| cuda:0 | 2D | float32_compensated | material | 0.976–1.005x |
| cuda:0 | 2D | float64 | affine | 2.003–2.157x |
| cuda:0 | 2D | float64 | material | 1.988–2.168x |
| cuda:0 | 3D | float32_compensated | affine | 1.226–1.237x |
| cuda:0 | 3D | float32_compensated | material | 1.238–1.246x |
| cuda:0 | 3D | float64 | affine | 1.223–1.266x |
| cuda:0 | 3D | float64 | material | 1.035–1.067x |

These results establish that the newer composed consumers already run faster
in native FP64 on the matched targets. Protected2D material remains near parity,
including a small regression; remaining CUDA gaps stay explicit. Newly matched
protected CPU timings are not claimed; their earlier separate evidence remains.
Runtime import freedom and installed execution are independently qualified by
the earlier API receipts, not inferred from these Warp-reference timings.

Next qualify the isolated wide-field CUDA component-parallel candidate against
this frozen baseline. Its design preserves each component's arithmetic/order,
with no extra data buffers or precision change; do not retain it on source or
numerical evidence alone. Legacy full-channel tables remain deferred/non-blocking;
wrappers/meshless/solve adjoints remain later.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-material-baseline-20261109-r1`.

## Retained protected wide-field CUDA component scheduling — 9 November 2026

Analytic field batches with at least64components in protected FP32 now separate
one unchanged per-pair integration from per-(pair,component) field contraction.
The original component arithmetic, coefficient-zero skip, term/summation order,
DS elementary functions, FP32 FMA rules, query reduction and buffers are retained.
There are no added data buffers or precision substitutions. Small fields keep
the original fused path. Explicit CPU builds and all raw-FP64 builds generate
byte-identical headers/CPU/CUDA files to the frozen baseline. Their old binary
identities are preserved. The selected protected CUDA files are byte-identical
to the independently qualified isolated candidate; unsupported raw FP32 stays
rejected. This is internal execution scheduling, with no public default change.

The universal candidate was rejected: raw3D affine regressed about20% in speed
(C2native63.87→80.05ms), while raw2D gains were marginal. Protected FP32 retained
wins across both C2/C4 and dimensions: affine native time improves **1.081–1.171x**
relative to the previous native formulation; normalized Warp/native ratios
improve **1.081–1.161x**. The retained affine cases are about1.20–1.34x faster
than Warp. Four protected base-material controls (below64components) remain near
their earlier timings; no new improvement is claimed there. All16isolated CUDA
timings used the same4096-query/12-cell inputs, seven sustained alternating
samples, existing tolerances and strict quiet/paused-journal guards. The raw
regressions remain archived, not silently selected or hidden by a new tolerance.

Fresh affected regression suites: **166 CPU passed /39 CUDA-only skips** and
**205 CUDA passed**. Independent FEM/degree-nine/general/field/material cases,
explicit transposes/VJPs, automatic material backward,4-GiB descriptor offsets,
streams and actual graphs pass. New63/64/80component tests cover C2/C4 sparse
coefficients, weighted transpose identities and actual CUDA graph zero/nonzero
coefficient changes. Separate old/new finite exact-value comparisons passed
112CPU and136CUDA cases without Warp/Core imports; these used zero tolerances,
not a signed-zero byte audit. Codegen-only proof covers all8mode/precision/dim
combinations: CPU/raw files unchanged, selected paired-CUDA files identical to
qualified candidate. No CUDA execution claim comes from that source-only proof.

Installed CPU/CUDA each pass32groups (24wide-field threshold/profile/precision
routes plus8material-autograd consumer routes), isolated wheels, normal resolver/
pip-check, absent Warp/Core packages/metadata and actual installed mutable-field
and automatic backward CUDA graph replay. Kernel-launch rejection, runtime import
checks and real no-Warp installation remain distinct gates. Shared ACSPH lock
serializes every GPU job; historical paused PID979363 remains untouched.

Existing qualified primal/AD contracts and numerical settings/defaults remain.
Legacy full-channel tables remain deferred/non-blocking. Continue relevant local
adjoints and modern consumer work; field/material-control/geometry derivatives,
frontend integration, meshless/solve adjoints and wrappers remain separate.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-field-parallel-20261109-r1`.

## Qualified per-pair field coefficient transposes — 9 November 2026

`FieldBatch.pair_transpose_device(loads)` now differentiates unreduced per-pair
field values in physical packed coefficients, returning reusable
[element,alpha,component] storage. Loads are [pair,component] in adjacency row
order, with no implicit query volume. This represents different reaction loads
on elements sharing a query, which a per-query load cannot express. The host
`pair_transpose` wrapper checks finite loads and restores scalar/tensor codomain
shape. The deterministic per-element reverse CSR and result storage are shared
with the existing query transpose; either call overwrites that result. Device
calls require finite contiguous selected-dtype loads, fixed geometry/support/CSR,
and first-order inputs. Warm buffers and the separate extension before capture.
The existing1-GiB resource/alias/stream contracts are preserved. No atomics or
host readback/allocation occur in warmed device calls.

Analytic FP64/paired-FP32 in2D/3D, ordinary conditioned2D and host/device-prepared
tetrahedral3D FP32/64 are covered. The same translated moment weights, protected
DS arithmetic and selected-dtype corrections/order are retained; the opt-in
specialization changes only pair load indexing and unit volume. Tetrahedral
bound checks still emit NaNs for stale inputs, including zero loads. Separate
extension identities leave every default primal/query-transpose generated
header/CPU/CUDA file byte-identical across16family/mode/precision/dimension
combinations. Existing FieldEvaluator/FieldBatch method ASTs are unchanged.
This source-only proof is separate from numerical CUDA execution.

Fresh focused plus existing field-transpose suites pass **125 CPU /21 CUDA-only
skips** and **146 CUDA**. New56cases cover P0/P1/P3 FEM contractions, mixed kernel
derivatives, different loads on shared-query elements, coefficient directional
finite differences, locality, periodicity, query-transpose restriction, empty
batches, reusable hot storage, alias/dtype/shape/first-order guards, stale prepared
inputs, actual10route CUDA graphs and cross-stream execution. Existing degree-nine
independent jet, surface, reference and coefficient-transpose regressions pass at
their original tolerances. Source runs reject Warp launches; separate cold
execution rejects Warp/Core imports. An initial overly broad generated-wrapper
shape replacement also touched a planar helper, causing compilation failure;
it was narrowed to the transpose C-width check. The failed diagnostic log and
fresh final-cache results are both archived; no operator setting was changed.

Installed CPU/CUDA each pass10route groups from isolated wheels with normal
resolver/pip-check and actual absence of Warp/Core packages and metadata. Every
CUDA group captures/replays mutable-load native forward/transpose execution.
These are distinct kernel-launch, runtime-import and no-Warp-installation gates.
All CUDA work uses the shared ACSPH lock; no new timings are claimed. Prior
qualified primal/supplied-input AD contracts, defaults, numerical settings and
performance formulations remain unchanged. Legacy full-channel tables remain
deferred/non-blocking. Next compose material packed-field coefficient VJPs;
mapping to original resistance/skeleton controls and broader geometry derivatives
remain separate. Frontend integration, meshless/solve adjoints and wrappers stay
later.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-pair-transpose-20261109-r2`.

## Qualified packed material-field coefficient VJPs — 9 November 2026

`MaterialBatch.coefficient_vjp_device(velocity,masses,force_bar,reaction_bar,
power_bar,velocity_gradient=None,gradient_bar=None,forcing_bar=None)` now
returns first-order cotangents to the existing physical packed material field,
in [element,alpha,component] order. It covers resistance/affine force, distinct
per-element nodal reactions, per-query power, affine gradient load and the
separate affine forcing. Original resistance/skeleton/test control mappings and
geometry/support/CSR remain fixed. This is not yet an adjoint of the original
material control constructor. In protected FP32 the result is a physical
coefficient cotangent, not two separate high/low storage parameters.

A separate native C++/CUDA family builds per-pair field cotangents with one
independent deterministic row traversal and no floating atomics, then composes
with the qualified per-pair coefficient transpose. Warm calls reuse the prepared
primal moments without rerunning geometry integration/search; an unlaunched
batch prepares them once. Buffers and optional zero affine loads are lazy/reused
and counted with the field transpose in the1-GiB budget. Inputs must not alias
batch storage, and follow the existing finite/nonnegative-mass contiguous device
preconditions. Shape/dtype/device/stride, first-order and alias guards reject
invalid inputs. Returned coefficient storage is shared with field transposes;
either transpose or another coefficient VJP overwrites it. Warm before CUDA
capture. Ordinary caller stream ordering applies. Mass-independent forcing can
have a nonzero coefficient pullback at zero mass; zero forcing load then makes
all coefficient cotangents zero in that case.

Fresh new43-case suite passes **35 CPU /8 CUDA-only skips**. Together with the
existing material primal/supplied-input VJP/automatic-backward suites, the final
affected matrix passes **113 CPU /28 CUDA-only skips** and **141 CUDA**; these
are overlapping totals. Independent dense tensor/autodiff pair cotangents,
physical coefficient forward differences, P1/P3 including degree-nine products,
analytic2D/3D FP64/paired-FP32 and ordinary conditioned/host-device tetrahedral
FP32/64 routes pass at unchanged tolerances. Periodic/empty/zero-mass/optional
loads, resource/alias/first-order/hot-storage guards and a backward-only rejection
of any primal launch pass. Tetrahedral stale-input NaNs persist with zero loads.
Eight actual mutable-input/load analytic CUDA graphs match eager derivatives
exactly. Source Warp-launch rejection and separate cold Warp/Core import
rejection pass. All85other tracked native files are byte-identical to a9d0fa2;
existing material methods except buffer accounting and the extension builder
function have identical ASTs. No primal arithmetic, defaults, precision policy,
tolerances or retained performance formulations changed. No new timings claimed.

Installed CPU/CUDA each pass20route/model groups from isolated wheels, normal
resolver/pip-check, actual absence of Warp/Core packages/metadata and a packed-
coefficient homogeneous work identity. Every installed CUDA group captures and
replays native primal plus coefficient backward, mutates velocity/mass/loads
(and affine gradients), and matches eager derivatives exactly. Stale prepared
inputs are checked too. Kernel-launch, runtime-import and real installation
without Warp remain distinct gates. Every CUDA job uses the shared ACSPH lock;
historical paused PID979363 stays untouched.

Continue the original material-control chain on an explicit structural polynomial
space: current static material plans can reduce degree for zero/constant fields,
so they must not silently stand in for trainable-control plans when derivatives
activate omitted higher-degree moments. Existing defaults must be preserved.
Legacy full-channel tables remain deferred/non-blocking. Broader geometry,
frontend integration, meshless/solve adjoints and wrappers remain separate.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-material-coefficient-20261109-r1`.

## Qualified original material control VJPs — 9 November 2026

`ResistanceMaterial.prepare_control_vjp` (also inherited by affine materials)
prepares an explicit structural R+2U polynomial space. Its returned batch adds
`control_vjp_device` with the supplied velocity/mass and force/reaction/power /
optional affine gradient/forcing loads of the coefficient VJP. Results named
`resistance` and `skeleton` are reusable FP64 cotangents to original Bernstein
resistance matrices and Lagrange skeleton controls. Resistance cotangents are
symmetric, acting on symmetric physical resistance variations. The nominal
material/test basis and geometry/support/CSR remain fixed. This is an explicit
first-order local VJP; automatic/higher-order/meshless/solve AD is not implied.
Changing nominal controls requires a new prepared control batch and graph.
Ordinary in-place packed-coefficient changes reject through a semantic version
guard; graph replay still requires fixed nominal storage as documented.

The explicit space is necessary even at zero skeleton velocity: the static
primal may need only degree-one ND, while a skeleton variation activates
degree-two NDu. Native `FieldEvaluator(polynomial_degree=...)` optionally declares
that trial space, validating actual degree<=declared degree<=9. Default field and
material preparation is unchanged. Zero/constant controls never prune derivative
moments in the opt-in control cache. A separate native family reverses local
polynomial products (D,Du,ND,NDu,energy and affine position products), then maps
canonical coefficients through fixed Bernstein/Lagrange basis transforms. It
uses deterministic independent element loops, no floating atomics or dense
control-to-packed-field Jacobian. Canonical host controls/bases and their output
cotangents remain FP64; the qualified primal and moment transpose keep their
selected precision. No hidden primal precision or default change is introduced.

Warm control backward reuses the prepared moments without search/integration
reruns. Canonical metadata, temporary polynomial pullbacks and returned buffers
are included in the existing1-GiB budget; outputs and optional buffers are reused.
Shape/device/dtype/stride, first-order, alias and nominal-version guards apply.
Warm before capture; ordinary caller stream ordering and record_stream apply.
There is no device parameter-update/packing or automatic control AD API in this
increment; the nominal constructor snapshot is fixed.

Fresh initial56-case control suite passed48CPU/8CUDA-only skips. The expanded
field/material coefficient/primal/automatic-backward regression passes **146 CPU
/30 skips** and **176 CUDA**. After adding the nominal-version guard, the final
focused59cases pass **51 CPU /8 skips** and **59 CUDA**. These overlap. Independent
CPU tensor AD of polynomial products/basis maps, original constructor forward
finite differences, P1/P3 including degree-nine products, zero and nonzero
skeleton fields and all10existing field routes pass at unchanged budgets. An
independent full-support C2 FEM mass identity derives the degree-two term from
exact rational radial moments in2D/3D; it specifically checks the zero-control
case that static pruning cannot represent. Periodic/empty/resource/alias/hot
storage, no-backward-primal-launch, first-order and nominal-cache guards pass.
Eight actual mutable-input/load analytic CUDA graphs match eager derivatives.
Source Warp-launch rejection and separate cold Warp/Core import rejection pass.

All88other tracked native sources, including every existing C++/CUDA file and
generator, are byte-identical to d7a7640. Existing methods have identical ASTs
after removing only the additive explicit polynomial-degree branch/new keyword.
No old material/field body was refactored. Existing static numerical settings,
precision/FMA policies, tolerances and retained performance formulations remain.
No new control-performance claim is made.

Installed CPU/CUDA each pass20route/model groups from isolated wheels with normal
resolver/pip-check and actual absence of Warp/Core packages/metadata. All use
zero nominal skeleton controls, verify the full structural space, finite FP64
symmetric cotangents, resistance homogeneous work and nonzero skeleton pulls.
Every installed CUDA group captures/replays native primal plus control backward
with changed velocity/mass/loads/affine gradients and matches eager derivatives
exactly. Stale tetrahedral zero-load NaNs and nominal-field version rejection
pass. Kernel-launch freedom, runtime-import freedom and actual no-Warp
installation are distinct gates. Shared ACSPH lock serializes all CUDA jobs;
historical paused PID979363 remains untouched. Legacy full-channel tables stay
deferred/non-blocking; broader geometry/frontend/meshless/solve AD and wrappers
remain separate. Continue remaining measured modern primal gaps and relevant
local backwards on this retained foundation.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-material-controls-20261109-r1`.

## Retained CPU solid pointer scheduling — 9 November 2026

Solid primitive and persistent indexed CPU loops now fetch their checked Tensor
pointers/counts/strides once before traversing pairs. Element expressions,
arithmetic, summation/traversal, buffers and all validations remain unchanged.
The optimization applies to CPU runtime branches of CPU-only and CUDA-enabled
libraries, so it also benefits CPU execution under the existing automatic build
policy. Initial isolation applied only to explicit CPU builds; retention was
extended to both build modes and separately qualified. Module identities include
the host-wrapper change. No build/device/precision/default or compiler/FMA policy
was changed. CUDA element headers and complete CUDA source files remain
byte-identical to the frozen baseline across all60mode/profile/bundle choices;
the CUDA-library host wrapper changes only its CPU branch and registration ID.
All CPU generated files are byte-identical to the measured isolated candidate.

All16matched CPU baseline/candidate cases passed the original C2/C4 budgets,
4096queries/12-cell targets, seven sustained alternating Warp/native samples and
strict per-case quiet shared-lock/live-peer/paused-journal guards. No own heavy
compilation/tests overlapped accepted timings. FP64 in2D improves previous native
full-update time **1.428–1.489x** (C2:2.308→1.550ms; C4:2.352→1.647ms), and is
**1.392x faster than Warp** for both profiles. Other precision/dimension cases
show small positive or noisy gains, not a general large CPU speedup. Protected
FP32 CPU remains about12–14% slower than Warp;3D FP64 remains about5–7% slower.
Their measured Warp/native ratios are0.875–0.896 and0.934–0.952 respectively.
Adjacency and cached contractions are unchanged controls. No new GPU timing
claim is made. Remaining CPU gaps remain active work.

Source-only retention proof covers120build-mode/dimension/precision-conditioning/
profile/bundle combinations, including selectable rawFP32: every element header
and CUDA source file is identical to the original; every CPU generated file is
identical to the measured candidate. Separate complete native old/new byte
comparisons pass8default plus4rawFP32 profiles,660tensors across one/two CPU
threads, normal/disjoint/overflow states, primitive/persistent values and local
VJPs, without Warp/Core imports. RawFP32 controls preserve the existing selectable
solid mode; they do not qualify legacy table accuracy or relax any guard.

Fresh affected solid/persistent/pruned-bundle/local-VJP/density-autograd regressions
pass **102 CPU /12 CUDA-only skips** and **114 CUDA**. Source Warp-launch rejection,
independent/reference moments, periodicity, failed status, hot storage, streams,
actual GPU graphs and owned backward snapshots remain qualified at original
budgets. Installed CPU passes12precision-conditioning/profile groups. A separate
isolated CUDA wheel passes24groups: the same12onGPU and12onCPU through the
CUDA-enabled library. Both use normal resolver/pip-check, actual absence of
Warp/Core packages/metadata, primitive/persistent moment equality and explicit /
automatic local density backward checks. Kernel-launch, runtime-import and real
no-Warp-installation gates remain distinct. Every GPU job uses the shared ACSPH
lock; historical paused PID979363 remains untouched.

Existing numerical/operator contracts and unrelated changes are preserved.
Legacy full-channel tables remain deferred/non-blocking. Continue remaining
modern CPU primal gaps on this native foundation; broader geometry/frontend,
meshless/solve AD and wrappers remain separate.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-solid-pointer-20261109-r2`.

## CPU solid inlining experiment not retained — 9 November 2026

An isolated protected-FP32 CPU candidate forced the existing element/pair/indexed
functions into the pair loop, without changing arithmetic/compiler/FMA settings.
Four profiles passed220old/new tensor byte comparisons without Warp/Core imports,
including one/two CPU threads, normal/disjoint/overflow states and local VJPs.
Eight matched baseline/candidate timing cases used the same4096query/12-cell
C2/C4 targets, original tolerances, seven alternating sustained samples and
strict per-case quiet-lock/live-peer/paused-journal guards. No own heavy jobs
overlapped accepted timings. Native full-update ratios were only1.007–1.029x;
Warp-normalized changes were0.998–1.038x. This does not establish a material,
consistent improvement across both dimensions. The candidate is not retained;
production stays on the qualified pointer formulation5ffcfeb. No installation
or new CUDA execution claim is made for this rejected experiment. Existing CPU
protected/3D gaps remain explicit. No numerical/default change was made.

With modern standalone primals, retained CPU/CUDA formulations and the relevant
local/supplied-input/packed-field/original-control VJPs qualified, next reconnect
the actual analytic scene provider to the complete frontend native-run gates.
Audit its current native dispatch first; prioritize direct polygon/solid routes
for boxes and surfaces. Legacy full-channel tables remain deferred/non-blocking.
Broader geometry, meshless/solve AD and ACSPH/dynGPUSPH wrappers stay separate.
Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-solid-inline-20261109-r1`.

## B4 actual analytic provider and runtime audit — 9 November 2026 (in progress)

An actual complete FP32 IISPH native-provider run first stopped at the legacy
FP64-only box-table factory. Explicit AnalyticBoundary(box_mode='polygon') now
uses the existing exact rectangle surface in fixed adjacency, without changing
Body.reps, table defaults, settings or tolerances. Frontend selects it only when
both frontend and boundary native settings are explicit. Same-surface components
and all5analytic schemes pass in CPU32/64, through accepted steps and final H5,
with Warp launches and table construction rejected. CUDA32 components14pass;
fresh complete frontend/core CUDA compilation remains in progress under the shared
lock. Final GPU32/64 whole-run and graph/restart evidence/archive remain pending.

A distinct frontend N2 increment now qualifies bootstrap/configuration/runner
imports with every Warp import rejected, and native EOS resource ownership in
CPU32/64. The actual Gresho native-only run next stops at frontend wp_omega.py.
This does not qualify legacy boundary Scene import freedom or whole-stack
installation. Paired core descriptor repair9d5d051 leaves its preexisting pinv
patch untouched. ACSPH/dynGPUSPH wrappers, meshless/solve AD and legacy tables
remain outside the active work. Frontend phase/index/handoff records this scope.

## Qualified B4 polygon-box provider — 9 November 2026

Actual FP32 complete-run audit first stopped at the legacy FP64-only box-table
factory. AnalyticBoundary(box_mode='polygon') now converts only BoxRep entries
in fixed adjacency to their existing exact rectangle surfaces. Body.reps, pose
binding, default table selection/guards, numerical settings and tolerances remain
unchanged. Frontend chooses this mode only with explicit frontend and boundary
native selection. Non-fixed adjacency remains explicitly unsupported for this mode.

Both CPU precisions pass same-surface and default/empty/copy checks; CUDA32/64
components14pass each, including real query/body-pose graph replay for C2/C4.
All5analytic schemes (deltaSPH, IISPH and three DFSPH orderings) complete3steps
through final H5 in CPU/CUDA32/64 while all Warp launches and legacy box-table
construction are rejected. Warm-cache pose/layout checkpoint checks also cover
inside/outside boxes and both provider policies, with native launches guarded.

This is kernel-launch freedom for the used provider. Legacy Scene/Core import
freedom and installed frontend execution without Warp remain distinct unfinished
integration scopes. The paired frontend separately qualifies periodic Monaghan
native-only CPU/CUDA32/64 with import rejection and bitwise runtime parity; this
is not a no-Warp provider claim. Existing local AD, numerical/performance gates
and legacy-table priority are preserved. No timing speedup is inferred from the
tiny instrumented runs or the fresh CUDA compile.

Evidence: /home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-provider-polygon-20261109-r1.
The increment uses one fresh dtype-polymorphic frontend/core CUDA cache; precision-specific
boundary families keep their separate generated identities. Failures/controls and
source pins are retained. Continue N2 owner/Scene import separation, then installed
whole-stack N3 qualification. ACSPH/dynGPUSPH wrappers and meshless/solve AD remain deferred.


## Modern Scene runtime import increment — 9 November 2026

Modern2D polygon Scene plus paired-core import freedom is now qualified in
CPU/CUDA32/64: all five complete delta/IISPH/DFSPH analytic runs preserve state,
time and kinetic trajectory bitwise versus native computation on Warp host types.
Periodic boxes plus conditioned triangles also pass independent no-Warp moment,
contact/copy and actual mutable CUDA replay gates. Legacy full-channel tables
remain non-blocking/deferred; broader legacy representations and full installed
Scene/Core execution remain separate. No C++ kernel, tolerance or default changed.

Pure FusedGroup metadata is shared by the existing facade and native provider;
route, node/panel and precision policy remain selected from the established
runtime registry. Scene geometry imports pure triangle preparation. Reference
fixed/fused kernels live in optional private modules (13 AST-identical kernel
functions); native edge/wall contraction reads the same Core precision without
importing the Warp precision module. Tensile registration keeps16x8 in the
selected registry. BoxRep remains table-default; frontend explicitly selects its
qualified polygon mode. Body.reps and the explicit-SurfaceRep-only m2 restriction
are unchanged. Native conditioned triangles and plane second moments use their
already qualified native/pure owners. No new physical or derivative feature.

Qualification:56reference/component passes7skips FP64;21passes4skips FP32;
2 independent CPU source-import/runtime pairs;2 CUDA component pairs including
actual body/query replay;10 complete CPU and10 CUDA solver runtime pairs.
All declared runtime-pair fields are bitwise equal. Fresh CPU Scene extension
cache /tmp/native-boundary-scene-runtime-r1-cpu; unchanged qualified full-run
CPU/CUDA libraries reused and hashed. Failed exploratory controls retained.
See docs/native_scene_runtime_2026_11_09.md and immutable evidence
boundaries-native-scene-runtime-20261109-r1. Installed full-stack execution,
further3D/grid/rebuild/checkpoint/whole-graph routes and later AD remain separate.


## Paired runtime lifecycle and installed CPU — 9 November 2026

The paired frontend N2 source matrix is qualified on CPU/CUDA FP32/FP64:
periodic 2D/3D, all five sampled/modern polygon analytic wall schemes, native
grid/rebuild and actual whole-step graph replay/recapture, managed restart and
body-pose restoration. Kernel-launch and import rejection remain separate gates.
N3 installed CPU execution without Warp is now independently qualified in both
precisions: 49 passes and two expected skips each, real installed CLI and final
H5, normal resolver/pip check, fresh native C++ builds and installed import paths.
The independent CUDA installation is still compiling; no installed CUDA whole-
stack claim yet. An inherited Monaghan CUDA FP32 standard-checkpoint alpha0
history mismatch is retained as a strict expected failure, reproduced unchanged
on the committed reference host baseline. No default or tolerance changed.

Evidence: frontend-native-runtime-grid-lifecycle-20261109-r1 and
frontend-native-installed-cpu-20261109-r1. Frontend26a2966/1dba832, paired
core05f3228/f10be53; inherited core pinv patch/test preserved. Legacy full-channel
tables remain non-blocking. Continue installed CUDA, preserving ACSPH/dynGPUSPH
and meshless/solve AD deferrals. Earlier matched performance and local backward
qualifications remain unchanged; these tiny runs are correctness gates.


## Installed paired native stack qualified — 9 November 2026

The declared N0–N3 native frontend matrix is qualified on CPU/CUDA FP32/FP64.
Kernel-launch freedom, source import freedom and real installation without Warp
have distinct evidence. The installed complete-run matrix has 49 passes and two
expected skips on both CPU precisions; CUDA FP32 has 49 passes, one skip and one
strict inherited checkpoint xfail; CUDA FP64 has 50 passes and one skip.
Installed mixed box/conditioned-triangle Scene components match the qualified
source outputs bitwise in both precisions, including actual changed-query/body
CUDA graph replay. Legacy full-channel tables remain non-blocking/deferred.

See frontend docs/native_installed_stack_2026_11_09.md and immutable evidence
frontend-native-installed-stack-20261109-r1. Existing matched performance and
local adjoint contracts remain unchanged. Remaining wider geometry/control AD
and measured CPU gaps are separate; legacy tables remain deferred.
