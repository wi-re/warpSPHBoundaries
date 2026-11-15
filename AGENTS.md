# Consumer architecture — current user direction

- Read `FLUXBRIDGE_FOUNDATION_PLAN.md`. Repair the shared execution foundations
  before adding or porting geometry operations. Its F1–F6 acceptance gates take
  priority over the analytic geometry continuation; then resume the stated
  Warp geometry/term order. Native and AD implementation remain deferred.
- Finish each foundation step's original acceptance gate before advancing.
  Restricted consumer slices or scaffolding do not accept their dependencies.
  F1–F3 gates are closed in their published input domains. The latest authorized
  F3 work covers current 2D triangle field/material preparation; see
  docs/fluxbridge-fields.md. F4–F6 remain open before geometry-term continuation.
  Retain the CPU preparation/search cost finding for later native multicore
  work; do not make Warp CPU optimization a blocker or start native work now.
  Framed tensors, world body loads and spanning periodic walls remain regression
  coverage. Do not advance to F4 or geometry terms before closing F3.
- Start with `docs/fluxbridge-frontend.md` and `HANDOFF.md`.
- `warpSPHBoundaries.fluxbridge` is the canonical frontend. Work on Warp only;
  native porting is deferred. Do not restore native dispatch/defaults.
- Target geometries: 2D triangle area meshes, polygon boundary meshes and discs;
  3D tetrahedral volume meshes, triangle boundary meshes and cylinders.
- Use the shared fast geometry/request/field/material interface with internal
  geometry specialization. No competing shape-specific facades.
- Production implementations never use quadrature, sampled integration,
  numerical profile integration or another numerical fallback. Independent
  validation oracles are separate from runtime dependencies.
- Target ordinary FP32/FP64 for all runtime geometry/search/integration/assembly
  and products. Paired arithmetic is not a public mode. Exceptions require
  demonstrated downstream necessity, measured cost and explicit agreement;
  adversarial cancellation alone does not justify them.
- SceneBoundary and legacy backend/method dispatch are removed intentionally.
  Breaking the old Scene bridge is authorized. Do not add aliases, forwarding
  layers or parameters that reactivate removed paths.
- Scene/Body, representations, poses, kinematics and periodic geometry remain
  reusable abstractions; retain shared exact preparation and numerical references.
- Preserve physical units, conditioning/domain guards and qualified AD scopes.
  Unsupported geometry/consumer combinations must be reported, not promoted or
  substituted. Six-geometry/all-consumer support is a target, not completed work.
- Native implementation and old receipts are deferred evidence. Never treat
  them as qualification of the current Warp implementation. Port native later.
- Follow `docs/plan-fluxbridge-analytic.md`: Warp primal sweep first, geometry
  order 2D triangles -> polygons -> discs -> 3D tetrahedra -> triangle meshes ->
  cylinders. Then native primal sweep, then VJP, then JVP in the same order.
  Current work is primal only. Base the shared pipeline on the permeable fast
  path's once-per-interaction moments/weights and field/material contractions;
  do not restore its quadrature. Measure performance at every milestone.
- Build the complete analytic primal term set first, then compare the required
  schemes on matched workloads before targeting individual accuracy/performance
  gaps. Preserve the geometry order. Track implementation coverage separately
  from qualification: a recorded failure does not become accepted support and
  must not monopolize the term-coverage pass. No native or AD work now.
- Analytic identities do not justify brute-force runtime series. Reject nested
  special-function iteration and catastrophic numerical results as failed
  implementations, not implemented-but-unqualified coverage. Inspect recent
  prepared primitive sharing before writing evaluation loops; prefer sharing
  expensive endpoint quantities within each interaction/radius, then finite
  algebraic contractions. Bounded recomputation follows the storage rule below.
- Report achieved throughput in millions of query-element interactions/second
  for every implemented operator, FP32/FP64 and CPU/CUDA separately. Flag rates
  below one million/s as suspicious and explain the measured bottleneck. GPU
  throughput references require a large-batch scaling sweep; small batches are
  latency evidence. Keep missing/rejected operators visible in the baseline.
- Canonical execution, including preparation, updates and physical assembly,
  must not convert precision, transfer material data from GPU to CPU, assemble
  terms on the CPU, or use NumPy. Avoid device synchronization; diagnostics and
  readback must be explicit. SciPy, CPU Torch, compatibility shims and indirect
  host numerical helpers are not substitutes or exceptions. Independent
  validation oracles remain outside runtime execution. Audit complete call
  paths; a device-only warmed kernel does not qualify its surrounding frontend.
- Small shape/index metadata calculations are acceptable; use `.shape`, Python
  integers and exact integer schedules directly where possible. This exception
  does not permit host arithmetic on geometry, queries, fields or materials.
- Minimize intermediate lifetimes. Never store hundreds of scalars per
  interaction in global scratch just in case or to preserve a generic buffer
  interface. Keep only requested components and live consumers; remove unused
  buffers/reductions. Prefer interaction-local state/registers or bounded tile
  workspace. Global intermediates require an explicit consumer/lifetime and
  measured benefit; allocation-free reuse alone is not justification.
- Do not default to gigabytes of dedicated scratch. Prefer lower-storage
  execution when accuracy is preserved and performance is comparable or better.
  A small local-storage slowdown is a tradeoff, not evidence that global scratch
  is required. The measured scratch alternatives remain prototypes until adopted.
- Measure retained intermediates against register-local evaluation and bounded
  recomputation on matched-accuracy FP32/FP64 CPU/CUDA workloads. Report complete
  action throughput, storage/bytes per interaction, register use, occupancy,
  spills/local-memory traffic and launch cost where applicable. A local array
  is not proof of register residency. Choose from measurements; preserve guards
  and accuracy budgets, and never replace storage with long iterative evaluation.
