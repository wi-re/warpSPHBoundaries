# Consumer architecture — current user direction

- Read `FLUXBRIDGE_FOUNDATION_PLAN.md`. Repair the shared execution foundations
  before adding or porting geometry operations. Its F1–F6 acceptance gates take
  priority over the analytic geometry continuation; then resume the stated
  Warp geometry/term order. Native and AD implementation remain deferred.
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
  prepared primitive sharing before writing evaluation loops; reuse endpoint
  quantities once per interaction/radius, then finite algebraic contractions.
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
