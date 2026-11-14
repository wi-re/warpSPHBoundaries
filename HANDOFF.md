# FluxBridge handoff

Read the [foundation repair plan](FLUXBRIDGE_FOUNDATION_PLAN.md) first, then the
[consumer contract](docs/fluxbridge-frontend.md),
[consumer/units matrix](docs/fluxbridge-primal-matrix.md) and
[implementation plan](docs/plan-fluxbridge-analytic.md).

Repair the supporting execution path before further geometry work. After its
gates pass, work on Warp analytic primals in this order: triangle areas -> polygon
boundaries -> discs -> tetrahedra -> triangle skins -> cylinders. Complete
analytic term coverage before scheme comparisons and targeted tuning. Native,
VJP and JVP sweeps remain later work. Preserve the intentional frontend cleanup;
do not restore Scene bridging, removed evaluators or numerical integration.

Current state:

- Triangles share prepared endpoints, moments and translated weights across
  field/material contractions. Cone gradients and support area are implemented.
- The [scratch comparison](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-scratch-20261114/scratch-comparison.md) measures executable local, bounded-workspace
  and finite-recomputation prototypes against the unchanged canonical control.
  No tested path requires full-batch primitive scratch. CUDA FP32 local-storage
  throughput losses are 8.3% (degree-nine field), 5.8% (point P3), 5.3% (affine
  P3); all other CUDA FP32 paths and all CUDA FP64 paths improve. Bounded storage
  improves affine P3 14.70→18.88 M/s with 1888→47 MiB scratch. Prefer lower
  storage; do not default to gigabytes or confuse small losses with necessity.
  All 440 study cells pass; local/bounded strict checks retain 303 passes and
  two P3 FP32 failures. Prototypes are not integrated; unused affine query
  reductions and remaining full-batch intermediates are separate F5 work.
- W^5 has no runtime implementation. Rejected iterative and inaccurate expanded
  evaluators were removed; requests fail before compilation/device allocation.
- Independent frozen triangle kernel jets pass in FP32/FP64. Thin/rotated FP32
  P3 material conditioning remains unresolved; triangle qualification is open.
- Large concentrated P1 material fixtures also fail FP32 reaction sums at about
  8e-5 against 1e-5 over 65,536 queries/element, in checkpoint and repair alike.
  Their throughput is marked failed accuracy, not accepted material performance.
- Missing terms include angular wedge areas, Morris/alpha no-slip closure
  profiles/frame contractions and canonical contact/body state. Moving culled/
  periodic search and broader geometry-update lifetimes also remain incomplete.
- The existing bounded dense triangle `prepare_device` now owns typed snapshots,
  builds forward/stable reverse indices on device, and checks device geometry
  conditioning/minimum span in the selected type. Query updates no longer loop
  over all elements. Strict dtype/device/contiguity checks precede mutation.
  This is a partial F1 repair; its dense candidates are not a sparse search.
- Typed triangle `Geometry` now prepares owned same-type device vertices,
  orientation, facets, bounds, basis origins and guards without host numerical
  work. Packed polynomial coefficients use the same typed ownership.
- `DeviceSearch` now consumes the existing Core compact particle hash through
  borrowed device views. Whole-element cell tasks feed reusable sparse forward
  and stable reverse CSR, shared moments/weights/fields and coefficient transposes.
  Stale grids, capacity overflow and invalid data gate outputs.
- Core's existing fixed-slot factory now specializes typed device parameters:
  grid dimensions/cell width, stable particle/cell sorting and hash publication
  run in ordinary FP32/FP64 Warp with retained buffers. Producer failure status
  gates FluxBridge outputs. CPU/CUDA changed-input/graph/allocator checks pass.
- The older Core host/Torch builder still reads back/converts/uses NumPy and
  eager Torch temporaries. It is an explicit unaccepted control, never a fallback.
  Typed P0–P3 basis/control transforms, degree-nine products, PSD validation and
  point/affine material packing now run in selected-type Warp. Compiled controls
  update retained snapshots/products without allocation/readback. F3 is still
  unqualified: direct P3 FP32 pointwise products fail at 1.31e-5 (budget 1e-5).
  Full F4 consumers, periodic/moving geometry and older host branches remain open.
- F4 point/affine material and coefficient-transpose actions now validate finite
  physical inputs and nonnegative finite masses/volumes on device. Separate
  action status gates outputs and recovers without rebuilding search/materials.
  Point/affine `dissipation` is a selected-type device scalar summing per-query
  power deterministically; the hierarchy uses 4113 scalars at 1,048,576 queries.
  Empty/invalid rows overwrite outputs; changed-input graph and allocation/host
  blocking checks pass. See the frontend contract for units and explicit checks.


Next: continue F4 differential/local response, reconstruction transpose/body
loads and bounded device streaming, then replace unaccepted host wrappers.
Device physical-input guards and total dissipation are now implemented. Point/
affine force, element reactions, per-query power, gradient loads and coefficient
transposes already exist; this is completion of their surrounding consumers.
F1/F2 remain partial for broader lifetimes; F3 retains strict FP32 failures;
F5 must adopt lower-storage execution and address remaining cost/accuracy gaps;
F6 must qualify the complete path. No external blocker or missing CUDA hardware
prevents this work. The fresh source audit still has 21 unresolved findings.
Older host branches remain unaccepted. Resume geometry terms after foundation
acceptance; native and AD remain deferred.
Catastrophic errors and brute-force special-function iteration are rejected
implementations, not coverage to retain for later tuning. Preserve units,
physical models, domain guards and the unchanged accuracy budgets.

The [operator baseline table](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/operator-baseline-20261114/operator-baseline.md)
contains per-operator FP32/FP64 errors and CPU/CUDA interactions/s, large-batch
scaling, preparation/storage and pinned comparisons. The failing
[execution audit](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-consumers-20261114/execution/execution-audit.md)
lists host processing, transfers and promotions with source locations. Run
`scripts/bench/fluxbridge_execution_audit.py` to reproduce its nonzero gate.
See [validation.md](docs/validation.md) for evidence policy. This file is a short
current handoff; measurement history and worklogs stay outside the repository.

Checkpoint: `7e34e3c`. The subsequent partial foundation repair has a separate
[comparison table](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-buffers-20261114/foundation-comparison.md)
with source-pinned before/after preparation, update/action/stage rates and storage.
The [particle-hash table](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-particle-hash-20261114/particle-hash.md)
records the earlier adapter-only state. The newer
[typed-producer table](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-typed-producer-20261114/typed-producer.md)
compares repaired and old Core producers on identical workloads, with complete
pipeline rates, independent accuracy, preparation/storage and both source trees.
Reproduce with
`scripts/bench/fluxbridge_particle_hash.py`. Lifecycle/whole-path blocking tests
are in `tests/fluxbridge/test_resident_search.py` and
`test_particle_producer.py`. Core coverage is `test_typedSlots.py`. Stage profiling
now records kernels within complete calls; old isolated search-stage replay
breakdowns are unreliable (complete action rates are separate). F1/F2 remain
partial for unsupported lifetimes. F3 coverage now includes device materials;
next implement F4 full consumers, retaining the strict F3 failures. No new
geometry terms, native implementation or AD were added.

The [typed-material table](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-material-20261114/typed-material.md)
records per-output independent accuracy, CPU/CUDA scaling, complete material
rates, preparation/updates/stages/launches/storage and exact source snapshots.
The F3 receipt records 303 passes and two strict FP32 failures. Current F4
regression: 347 passed, the same two failures; no xfails. Current FP32 instruction
audit: 40 modules, zero FP64 instructions. F4/F5/F6 remain open. Foundation
checkpoint: Boundaries `8f91ea0`, Core dependency `c96e32e`; F4 changes follow it.
The [F4 consumer comparison](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-consumers-20261114/foundation-consumers.md)
records added guard/dissipation cost against that checkpoint: all 50 new
integral/aggregate cells pass. CUDA million-query FP32 actions lose 0.3–4.6%;
small-batch launch overhead reaches 29%. CPU/P3 cost and F3 failures remain open.
