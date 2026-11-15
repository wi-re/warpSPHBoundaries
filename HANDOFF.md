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
F1 constructor/ownership acceptance is closed under docs/fluxbridge-ownership.md.
Current task is F2 only; retain F4 consumers as regression coverage. F2 is open.
F2 checkpoint work adds same-layout geometry updates, generation checks, typed
3D preparation/search and periodic image candidates. It is not accepted moving
body or periodic support. The artificial period-1e6/support-.225 probe was not
derived from an intended workload; it is withdrawn as an F2 acceptance blocker
and provides no justification for a coordinate redesign or precision change.
The per-element pose updater does not yet follow Scene's existing body-local
geometry/query-frame design.
Core already owns precision-preserving periodic displacement functions in
`math/wp_distance.py` and `math/periodic.py`; examine and reuse those contracts
before introducing different coordinate representations. The unused proposed
periodic helper was removed from runtime. No F3–F6 continuation is authorized.
Core dependency checkpoint: `dcb14a7` (typed 3D/periodic producer extensions;
not whole-path periodic or moving-body qualification).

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
  overflow and invalid data gate outputs. Nonperiodic fixed 2D only; moving
  geometry/frames, periodic images and typed 3D remain unsupported. The older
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
- CPU/CUDA FP32/FP64 strict regression: 548 passed and two unchanged P3 FP32
  failures, including independent contained-small-triangle checks. Changed coefficients,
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
- F4 remains suspended and incomplete: differential-bundle physical coefficient transpose,
  bounded resident streaming and rejection/
  replacement of unaccepted host wrappers. Device 3D local response is unsupported.
  Do not extend these consumers until F1–F3 pass; small-batch tuning remains deferred.
- F3 fails strict P3 FP32 pointwise products at 1.31347e-5 against 1e-5 on CPU/CUDA.
  Thin/rotated P3 material conditioning remains open. Synthetic concentration
  (~8e-5 at 65,536 repeated queries/element) and origin-centred torque (~2e-5)
  remain failed diagnostics, with the workload limitations in the audit above;
  neither defines a new general support gate. Isolated body reduction and
  geometric-centre complete actions pass. No weakened budgets or xfails.
- F5 must adopt measured lower-storage execution for existing ordinary field/
  material paths, remove unused affine reductions, and repair CPU/high-degree cost
  and FP32 stability. The new differential action is bounded; existing material
  full-batch primitive storage has not been repaired by this slice.
  New P9 fused kernels still generate about 160/319 KiB local traffic per
  interaction in FP32/FP64 (stack/spills, not dedicated allocation); F5 stays open.
- F2 moving geometry/frames, periodic images and typed 3D search remain absent;
  F6 whole-path/allocator-peak acceptance remains open. The re-audit names five
  remaining F4 host wrappers; unsupported streaming is reported separately.
  Neither is an unclosed F1 constructor issue. CUDA is available.
- W^5 remains rejected/missing, not implemented support. Angular wedge area,
  Morris/alpha no-slip closure profiles/frame contractions, canonical contact/body
  state and the other geometry milestones remain incomplete. Kernel gradients/
  Hessians and physical field/material transposes are primal quantities; no AD.

Evidence:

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
The [current execution audit](/tmp/f1-closure/execution/execution-audit.md)
passes `--phase F1`; the all-phase command remains deliberately nonzero for the
five named F4 wrappers. Run `scripts/bench/fluxbridge_execution_audit.py` to
reproduce. See [validation.md](docs/validation.md) for evidence policy.
Checkpoints: pre-repair `7e34e3c`; foundation `8f91ea0`; guards/dissipation
`90d7f7a`; Core dependency `c96e32e`. The new F4 slice follows those commits.
