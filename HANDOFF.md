# FluxBridge handoff

Read the [foundation repair plan](FLUXBRIDGE_FOUNDATION_PLAN.md), then the
[consumer contract](docs/fluxbridge-frontend.md),
[consumer/units matrix](docs/fluxbridge-primal-matrix.md) and
[analytic implementation plan](docs/plan-fluxbridge-analytic.md).

Repair the shared foundations before further geometry operations. Resume Warp
analytic primals in order: triangle areas -> polygon boundaries -> discs ->
tetrahedra -> triangle skins -> cylinders. Complete analytic term coverage before
scheme comparisons and targeted tuning. Native, VJP and JVP sweeps remain later.
Preserve the intentional frontend cleanup; no restored Scene bridge, old facade,
native dispatch, numerical integration or catastrophic iterative evaluator.
F3 field/material preparation now passes its original gate for the current
2D triangle path; see docs/fluxbridge-fields.md for the contract and direct tables.
The requested control-only material kernel is implemented under the same frontend
with `precompute=False`; see [actual operator/storage/profile tables](docs/fluxbridge-direct-material.md).
The shared triangle evaluator now omits unreachable coordinate forms and shares
nonzero coefficient rows. w2 moments through degree nine use 22,243 -> 10,218
coefficient values: **general per-evaluator data, not per interaction**. Payloads
are 39.9/79.8 KiB FP32/FP64; direct plans including metadata are 65.46/106.97 KiB.
Both payloads fit this GPU's 99 KiB opt-in shared limit; the complete FP64 plan
does not. Shared staging stays experimental: explicit FP32 shared copying reaches
57.02 versus compact global reads 52.44 M/s; Warp's tile gives 36.63/7.71 M/s
FP32/FP64 versus global 52.44/7.38. Its FP32 144 registers force one block/SM;
explicit copying uses 128 and permits two. Shared prototypes are not generally
qualified, including the explicit copy's unpadded partial-block path.
The adopted compact global layout passes all 360 CPU/CUDA regressions; both
254-module precision audits have zero opposite-type instructions. Exact blocks
also reconstruct for the full 330-channel jet unions in all four kernels.
Full seven-operator tables, stages/search/update/storage, CPU/CUDA scaling and
source provenance are in the linked document. P3 affine complete CUDA actions
on that matched matrix reach 52.826/7.365 M/s FP32/FP64. Compact moments use
96/194 registers and zero measured local traffic; material kernels are unchanged,
including the earlier FP64 P0 16 B/interaction exception. Direct translation
remains table-free and bounded. These tables save a constant 38,756/86,856 bytes
per degree-nine evaluator; physical pair outputs and bounded tiles remain.
Thin FP32 conditioning still fails at ~1.07e-3 on CUDA against 1e-5. All CPU rates
remain suspiciously sub-million; native multicore tuning is deferred. Expanded
default/A-b exports, original F4 consumers, remaining F5 costs and F6 whole-path/
peak-memory gaps remain open. No geometry/native/AD advance is claimed.
CPU search performance remains recorded (3D 0.767/0.738 M interactions/s,
FP32/FP64); the user defers optimization to later native multicore work. It is
not a blocker for F3 and does not authorize native implementation now.
F1 constructor/ownership acceptance is closed under docs/fluxbridge-ownership.md.
F2 preparation/search covers typed 2D triangles, 3D tetrahedra/surface triangles,
ordinary periodic images and body-local rigid frames. The user-authorized
continuation adds same-type rank-two tensor conversions and 2D world body loads.
Domain-spanning periodic wall tiles now use the existing element-image search;
the compact-body size rejection is removed. No new facade, hash or image mode
is introduced. Compact queries keep their nearest-centre coordinates; each
interaction carries the corresponding local image offset.

See the [frame/wall contract and direct performance tables](docs/fluxbridge-frames.md)
for the practical x-periodic top/bottom channel, finite strips and bands covering
the full kernel reach, tensor formats/packed views and source-tile torque
conventions. World body loads automatically follow the batch pose; material
component anchoring remains an explicit physical choice. P0 torque, 3D analytic
integration/body loads and higher-rank tensor bundle conversion remain unsupported.

F3 preparation milestone regression: 812 CPU/CUDA passes plus 12 distinct P3 physical/small-
element checks. The former P3 FP32 nodal-product/energy errors fall from
1.31347e-5/1.09277e-5 to 4.35698e-7/1.50827e-7, at unchanged 1e-5 budgets.
Centred polynomial origins reuse the existing geometry origin array; raw
monomial inputs must now use the triangle centroid. Control-based physical
oracles are unchanged. Affine packing no longer retains/copies a complete point
pack: 95 -> 91 update launches, 460.625 MiB removed at E=16384/P3/FP64 before
small basis metadata growth. All 84 preparation scaling cells pass; 204 emitted
modules per type contain no opposite-precision instructions. Source checks cover
65 constructors/updates, 38 preparation/frame consumers and 25 F3 definitions.
The five F4 host wrappers remain unaccepted. The old frontend isolation test
fails on its forbidden Core import in both frozen and current source; the
historical Scene/provider test still expects the removed bridge. Neither is
counted as a pass or xfailed.

Complete framed channel rates include preparation/search, conversions, material
actions and world loads; actual CPU/CUDA FP32/FP64 tables, scaling, stages and
exact source provenance are in the F3 tables; the frame contract preserves
its earlier source-pinned milestone. CPU material actions remain
suspiciously below one million/s, dominated by existing moments/contractions.
The largest current P1 FP64 affine channel case retains 747.97 MiB across
reachable Warp owners/inputs; its primitive workspace is 120 MiB. Separately,
the E=16384/P3/FP64 model alone retains 1985.54 MiB before compilation/batching.
These are retained-state measurements, not allocator peak qualification.
Tensor transforms add no retained scratch; body frame state adds eight bytes
and reuses the original bounded reduction buffers. Remaining F4 consumers,
F5 storage/cost and F6 whole-path/peak-memory gates remain open.

Checkpoints db8e1b6 (Boundaries) / dcb14a7 (Core) precede these working-tree
changes. Runtime hashes and source snapshots accompany the measured tables.
The per-element vertex pose prototype is removed; local geometry and compiled
coefficients are reused under rigid motion. No native or AD implementation.

The artificial period-1e6/support-.225 probe is withdrawn: it was not derived
from an intended workload and justifies no coordinate redesign or precision
change. Core's existing source-typed projection/minimum-image expressions are
shared; no alternate periodic helper or numerical fallback was introduced.

Recent design audit covers the five foundation commits after `7e34e3c`, current
F1/F2 edits and the typed Core producer changes. Source/test/report inspection
found the following unsupported requirements; these are not new acceptance gates.

| Case | Design/reporting consequence | Audit disposition |
|---|---|---|
| Local response: D eigenvalues 1e-30/1e30, dt through 1e30 | Scaled branches, FMA Schur correction and special dt*B ordering; a 160-digit test inverse | Production complexity directly targets invented ranges (dt*D up to 1e60). No linked application requirement or comparison justifies it. Review against the existing solver and actual dimensionless stiffness range; F4 is suspended. |
| Periodic support bound 2.4, periods 1.5/1.7/2.1 | General image-range enumeration, image capacity and multi-image acceptance | Exceeds Scene's existing support < half-period guard. This extension lacks workload provenance; ordinary seam images remain required. |
| PSD tensors with diagonal 1e30/1e-30 | Bounded-ratio PSD predicate | Extreme fixture lacks application provenance. The short guard also handles ordinary semidefinite controls; do not infer that its whole implementation should be discarded. |
| 65,537 elements with +/-1e6 and unit reaction components | Cancellation test beside compensated bounded reduction | Synthetic arithmetic diagnostic, not physical support evidence. No isolated cost/benefit comparison establishes compensation as necessary. The bounded deterministic reduction itself is required. |
| Synthetic interleaved body ownership, all torque centres at origin | ~2e-5 FP32 torque residual reported as a general blocker | Preserve failed rows, but withdraw the generalization: this is not a representative body/centre fixture. Geometric-centre rows pass; inherited reaction error dominates the diagnostic. |
| 65,536 repeated queries per element on overlapping triangles | ~8e-5 FP32 reaction error and serial-loop bottleneck | Concentration/scaling diagnostic, not a representative SPH particle distribution. Keep the failure and serial-cost finding; establish actual occupancy before using this to dictate a replacement. |

The million-period probe remains withdrawn. The thin fixture (height .03/width 1,
largest angle about 169 degrees) is a mesh-conditioning diagnostic, not an
unconditional foundation accuracy gate or a requirement to overcome arbitrary
mesh anisotropy. Aspect ratio alone does not establish admissibility; retain its
failed results without accepting support or inventing a replacement threshold.
Small shape-regular elements (.03/support 1), rotated shape-regular elements and
ordinary P3 products are separate cases. Degree-nine terms, large distributed CUDA batches, failure
guards and changed-input/graph/buffer checks follow explicit requirements.
This audit changes documentation only: no numerical implementation, test budget,
test assertion or recorded result was changed; no precision exception is justified.

Current implementation:

- Typed triangle geometry owns same-type vertices, orientation, facets, bounds,
  basis origins and conditioning guards prepared on device. Packed polynomial
  fields and P0–P3 physical bases/control transforms/products through degree nine,
  PSD validation and point/affine material packing use selected-type Warp.
  Compiled same-layout controls update retained snapshots/products.
- `DeviceSearch` borrows the existing Core compact particle hash. Typed Core
  fixed-slot production, whole-element cell tasks, reusable sparse forward CSR
  and stable reverse CSR execute in ordinary FP32/FP64. Stale grids, capacity
  overflow and invalid data gate outputs. Same-layout coordinate/domain updates,
  ordinary periodic candidates, body-local rigid frames and 3D preparation/search
  are tested on CPU/CUDA. Analytic evaluation is 2D only. The older
  host/Torch Core producer is an unaccepted control, never a fallback.
- Point/affine force, element reaction, per-query power, affine gradient loads
  and ordinary field coefficient transposes exist. Device physical-input guards
  isolate recoverable action status. Deterministic device total dissipation has
  power units; its hierarchy uses 4113 scalars at 1,048,576 queries.
- F4 now includes typed scalar/vector/tensor differential outputs through degree
  nine: shared union moments, immediate translations/contractions and deterministic
  device gradient/Hessian/Laplacian/divergence/curl assembly. Primitive/moment
  workspace is capped at 8 MiB CPU / 128 MiB CUDA, with coalesced CUDA storage
  and a bounded worker count; requested per-pair field jets feed query reduction.
  No global translated weights/relative coordinates or unused reverse CSR/sort.
  Hessians use selected-
  type Warp mat22 elements to preserve tensor field shapes within Warp's rank limit.
- Typed 2D `local_response` validates and solves into caller-owned velocity,
  mobility and status buffers. Scaled selected-type algebra handles stiff PSD
  inputs; strided views of packed material integrals require no extraction copy.
  Invalid inputs/nonrepresentable results gate all outputs; valid inputs recover.
- Typed affine batches now use `pullback_gradient(batch, transpose_action,
  out=..., status=...)` for the supplied physical reconstruction transpose and
  final particle force assembly. The same caller-supplied reconstruction must
  produce the velocity gradient and transfer its load. No extra global scratch;
  caller-owned output/status, finite guards and graph replay stay on device.
- `batch.prepare_body_loads(...)` groups element ownership on device and reduces
  current reactions to world force and centre-relative torque with bounded
  128-element chunks and two reused partial-load buffers. P0 force only; P1–P3
  force/torque. Scene body ordering/conventions are preserved without a bridge.
- Historical pre-F3 CPU/CUDA regression recorded 548 passes and two P3 FP32
  failures, now repaired as documented above. Changed coefficients,
  poisoned buffers, retained pointers, blocked host numerics/readback/allocator
  and independent update/consumer CUDA graph checks pass. FP32 instruction audit: 94 modules,
  zero FP64 instructions, including new consumers and typed Core production.

Open gates and next work:

- F1 is closed: 139 CPU/CUDA FP32/FP64 constructor/ownership tests pass,
  including wrong metadata before work, owned/borrowed buffers, updates,
  saved failures, independent graphs, Torch views and explicit cross-stream events.
  All 63 constructor/update source checks pass. Host geometry/dictionary fields/
  material preparation, wider host BVH and promoting adjacency are removed.
  Unsupported geometry and host query construction reject without a fallback.
- F4 is the next incomplete foundation gate: differential-bundle physical coefficient transpose,
  bounded resident streaming and rejection/
  replacement of unaccepted host wrappers. Device 3D local response is unsupported.
  F1–F3 now pass in their published input domains; no F4 extension was made
  during this F3 work. Small-batch tuning remains deferred.
- F3 preparation is closed for current typed 2D triangles. P0–P3 basis/controls,
  all degree combinations through nine, discontinuities, PSD/finite guards,
  snapshots and changed-input/geometry updates pass CPU/CUDA. No paired/wider
  arithmetic, host physical assembly or numerical fallback. 3D field/material
  preparation remains unsupported until its geometry work; no 3D evaluator was
  enabled. Earlier thin/concentrated/long-lever integral diagnostics retain their
  failed source receipts; these are not requalified by pointwise F3 checks.
- F5 must adopt measured lower-storage execution for existing ordinary field/
  material paths, remove unused affine reductions, and repair high-degree cost
  and integral stability. CPU tuning is deferred to native multicore work. The new differential action is bounded; existing material
  full-batch primitive storage has not been repaired by this slice. Even after
  the duplicate-pack removal, one E=16384/P3/FP64 model retains 1985.54 MiB
  before a compiled copy or interaction batch; padding/product lifetimes need F5.
  New P9 fused kernels still generate about 160/319 KiB local traffic per
  interaction in FP32/FP64 (stack/spills, not dedicated allocation); F5 stays open.
- F2 preparation/search is closed within the published geometry/frame domain.
  F6 whole-path/allocator-peak acceptance remains open. The re-audit names five
  remaining F4 host wrappers; unsupported streaming is reported separately.
  Neither is an unclosed F1 constructor issue. CUDA is available.
- W^5 remains rejected/missing, not implemented support. Angular wedge area,
  Morris/alpha no-slip closure profiles/frame contractions, canonical contact/body
  state and the other geometry milestones remain incomplete. Kernel gradients/
  Hessians and physical field/material transposes are primal quantities; no AD.

Evidence:

The [F3 contract and direct tables](docs/fluxbridge-fields.md) link exact before/
after source inventories, all preparation/complete-action rates, storage, stages
and profiles. Raw files and the manifest are under /tmp/fluxbridge-f3.

The temporary [F1 closeout table](/tmp/f1-closure/ownership.md)
records the exact constructor/input/ownership gate, unchanged numerical failures,
source-pinned before/after construction/search/action costs, scaling and storage.
Permanent archival is pending authorization: automatic approval review rejected
the source/test/log copy into the existing external development-results directory.

The [F4 body-load table](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-body-loads-20261115/body-loads.md)
separates exact body reductions from complete material actions, includes the
failing long-lever cells and pins source/accuracy/storage/scaling/counters.

The [F4 reconstruction-load table](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-reconstruction-20261115/reconstruction.md)
records independent area/work/force/torque checks, complete affine action and
search/index rebuild scaling, output/storage costs, audits and exact sources.

The [F4 differential/response tables](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-differential-response-20261114/differential-response.md)
contain independent per-output errors, matched six-action controls, CPU/CUDA
scaling, complete producer/search/action scopes, preparation, stages, launches,
storage and exact loaded-source hashes. Raw histories stay outside this checkout.

The [scratch comparison](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-scratch-20261114/scratch-comparison.md)
found no tested path requires full-batch primitive scratch. CUDA FP32 local
storage losses were 8.3% (degree-nine field), 5.8% (point P3), 5.3% (affine P3);
all other FP32 and all FP64 paths improved. Bounded affine P3 improved 14.70→18.88
M/s with 1888→47 MiB scratch. All 440 study cells pass; prototypes remain separate
from production material paths. Prefer lower storage at comparable/better speed;
a small slowdown does not establish a need for gigabytes of scratch.

Earlier pinned tables remain evidence for their own source/scope:
[operator baseline](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/operator-baseline-20261114/operator-baseline.md),
[typed producer](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-typed-producer-20261114/typed-producer.md),
[typed materials](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-material-20261114/typed-material.md),
[guards/dissipation](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-consumers-20261114/foundation-consumers.md).
The [current execution audit](/tmp/fluxbridge-f3/source-audit/execution-audit.md)
passes `--phase F3` (including F1/F2 source checks); the all-phase command remains deliberately nonzero for the
five named F4 wrappers. Run `scripts/bench/fluxbridge_execution_audit.py` to
reproduce. See [validation.md](docs/validation.md) for evidence policy.
Checkpoints: pre-repair `7e34e3c`; foundation `8f91ea0`; guards/dissipation
`90d7f7a`; Core dependency `c96e32e`. The new F4 slice follows those commits.
