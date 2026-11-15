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
- CPU/CUDA FP32/FP64 strict regression: 557 passed and two unchanged P3 FP32
  failures, including independent contained-small-triangle checks. Changed coefficients,
  poisoned buffers, retained pointers, blocked host numerics/readback/allocator
  and changed-input CUDA graph checks pass. FP32 instruction audit: 94 modules,
  zero FP64 instructions, including new consumers and typed Core production.

Open gates and next work:

- F4 remains incomplete: differential-bundle physical coefficient transpose,
  bounded resident streaming and rejection/
  replacement of unaccepted host wrappers. Device 3D local response is unsupported.
  Continue these consumers; small-batch launch tuning is deferred by user direction.
- F3 fails strict P3 FP32 pointwise products at 1.31347e-5 against 1e-5 on CPU/CUDA.
  Thin/rotated P3 material conditioning and concentrated P1 reaction errors around
  8e-5 over 65,536 queries/element also remain. No weakened budgets or xfails.
  Long-lever FP32 body torque also fails around 2e-5; isolated body reduction
  and geometric-centre complete actions pass. The failure is not accepted support.
- F5 must adopt measured lower-storage execution for existing ordinary field/
  material paths, remove unused affine reductions, and repair CPU/high-degree cost
  and FP32 stability. The new differential action is bounded; existing material
  full-batch primitive storage has not been repaired by this slice.
  New P9 fused kernels still generate about 160/319 KiB local traffic per
  interaction in FP32/FP64 (stack/spills, not dedicated allocation); F5 stays open.
- F1/F2 broader lifetimes and F6 whole-path/allocator-peak acceptance remain open.
  The source audit retains 21 findings, including older host differential/response
  branches. There is no external blocker or missing CUDA hardware.
- W^5 remains rejected/missing, not implemented support. Angular wedge area,
  Morris/alpha no-slip closure profiles/frame contractions, canonical contact/body
  state and the other geometry milestones remain incomplete. Kernel gradients/
  Hessians and physical field/material transposes are primal quantities; no AD.

Evidence:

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
The [current execution audit](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-differential-response-20261114/execution/execution-audit.md)
is deliberately nonzero; run `scripts/bench/fluxbridge_execution_audit.py` to
reproduce. See [validation.md](docs/validation.md) for evidence policy.
Checkpoints: pre-repair `7e34e3c`; foundation `8f91ea0`; guards/dissipation
`90d7f7a`; Core dependency `c96e32e`. The new F4 slice follows those commits.
