# Repository hygiene

- Keep generated evidence, JSON receipts, profiler output, test logs, source
  snapshots and experiment reports outside this checkout. Use
  `../warpSPHDevelopment/curvatureBoundaries/` or `WARPSPH_DEVELOPMENT_ROOT`;
  see `docs/validation.md`. Do not create another `docs/evidence/` or work-log tree.
- Keep `HANDOFF.md` short and current: replace superseded status instead of
  appending work history, benchmark tables or test-count logs. Keep API contracts,
  mathematical derivations, tests and reproducible benchmark drivers in the repo;
  link to the external archive for detailed measurements and experiment history.
- Preserve regression fixtures and shipped package data. Do not blanket-ignore
  JSON, CSV or text files to hide generated artifacts.

# Consumer architecture — current user direction

- Read `FLUXBRIDGE_FOUNDATION_PLAN.md`. Repair the shared execution foundations
  before adding or porting geometry operations. Its F1–F6 acceptance gates take
  priority over the analytic geometry continuation; then resume the stated
  Warp geometry/term order. Native and AD implementation remain deferred.
- Finish each foundation step's original acceptance gate before advancing.
  Restricted consumer slices or scaffolding do not accept their dependencies.
  F1–F4 gates are closed in their published input domains. The latest authorized
  F3 work covers current 2D triangle field/material preparation; see
  docs/fluxbridge-fields.md. F4 consumer execution is documented in docs/fluxbridge-device-consumers.md.
  F5 and F6 are closed within the published current 2D triangle consumer domain.
  Whole-path enforcement and measured native/pool peaks are documented in
  docs/fluxbridge-execution.md; foundation closure does not complete triangle terms.
  Materials default to original controls; optional preparation retains only
  centred Du. Raw moments and ordinary physical polynomial values default to
  bounded workspace; complete-pair weights require explicit transpose=True.
  Staged field operations require that explicit cache. See
  docs/fluxbridge-fields.md and docs/fluxbridge-direct-material.md.
  Current F5 repairs cover finite-edge material profiles, the practical wall
  mixed-Hessian failure, W2 material mean/body couples and bounded raw/value
  storage. Its finite acceptance inventory and readable operator baseline are
  in docs/fluxbridge-cost-stability.md. Consolidated FP64 regression/cost checks pass on CPU/CUDA;
  F6 blocks NumPy-backed sequence loading too: exact compiler constants use
  typed staging, including Core's integer stencil. Counter denial limits hardware
  traffic/occupancy measurement, not allocator acceptance. Keep unchanged 1e-5/1e-10 budgets and interpret
  compute-bound FP64 rates against this GPU's 1/64 scalar FP64/FP32 peak.
  Retain the CPU preparation/search cost finding for later native multicore
  work; do not make Warp CPU optimization a blocker or start native work now.
  Framed tensors, world body loads and spanning periodic walls remain regression
  coverage. Do not advance geometry terms before closing F6.
- Start with `docs/fluxbridge-frontend.md` and `HANDOFF.md`.
- `warpSPHBoundaries.fluxbridge` is the canonical frontend. Work on Warp only;
  native porting is deferred. Do not restore native dispatch/defaults.
- Target geometries: 2D triangle area meshes, polygon boundary meshes and discs;
  3D tetrahedral volume meshes, triangle boundary meshes and cylinders.
- Latest user direction explicitly authorizes polygon-domain support and delta+
  comparisons now, alongside unfinished triangle terms. Use canonical typed
  directed edges; do not restore the old provider bridge. The public analytic C2 disc occupancy path is also authorized now. Defer
  polygon field derivatives for P4 and higher until an actual simulation uses P3.
  The full geometry milestones retain their existing order.
- Use the shared fast geometry/request/field/material interface with internal
  geometry specialization. No competing shape-specific facades.
- Repository ownership: analytic boundary term computation lives here, including
  specialized viscosity profiles, kernel powers, cone/support/sector integrals
  and geometric contact quantities. warpSPH owns scheme-specific term selection,
  coefficients, physical wall assembly, surface-classification criteria and
  time/pressure iteration. A specialized consumer is not a reason to implement
  its analytic integrals in warpSPH. Extend the canonical request/geometry path;
  retain shared polynomial/material contractions here, without solver policy.
- Production implementations never use quadrature, sampled integration,
  numerical profile integration or another numerical fallback. Independent
  validation oracles are separate from runtime dependencies.
- Target ordinary FP32/FP64 for all runtime geometry/search/integration/assembly
  and products. Paired arithmetic is not a public mode. Exceptions require
  demonstrated downstream necessity, measured cost and explicit agreement;
  adversarial cancellation alone does not justify them.
- Anchor primal acceptance fixtures in a consumer geometry, support size and
  output with known physical units. Compare against an independent reference
  evaluated on the same representable inputs. If symmetry or force balance
  makes a net output nearly zero, check the individual contributions and report
  the absolute residual against the physical load scale. Keep existing
  signal-relative checks on resolved nonzero outputs. Record deliberately
  cancelling examples as conditioning diagnostics.
- SceneBoundary and legacy backend/method dispatch are removed intentionally.
  Breaking the old Scene bridge is authorized. Do not add aliases, forwarding
  layers or parameters that reactivate removed paths.
- Retired native, paired, Scene/provider and shape-specific execution code is
  archived under `legacy/retired-runtime/`, outside installed discovery. Do not
  import it to fill missing cells. Keep downstream selection explicit and reject
  unsupported requests before work; Core's shared typed search is a current
  dependency, not a legacy backend. Preserve geometry data and independent oracles.
- Scene/Body, representations, poses, kinematics and periodic geometry remain
  reusable abstractions; retain shared exact preparation and numerical references.
- Preserve physical units, conditioning/domain guards and qualified AD scopes.
  Unsupported geometry/consumer combinations must be reported, not promoted or
  substituted. Six-geometry/all-consumer support is a target, not completed work.
- Never add a guard for a specific case, fixture or benchmark. Any new domain
  or conditioning guard must follow from the operator's documented mathematical
  or numerical requirements and apply uniformly across its supported inputs.
- Obtain explicit user approval before building an experimental fixture that
  introduces or changes a physical model to improve a measured result.
  Benchmark discrepancies are evidence to investigate with the existing
  model and matched inputs.
- Never pin fluid particles at the top or bottom of an obstacle wake case.
  Across a periodic transverse seam, integrate momentum and apply the
  configured shifting as for the interior. Do not add a case flag,
  compatibility option, or fallback that restores transverse pinning.
  The periodic cylinder wake prescribes streamwise velocity only in the
  streamwise seam buffer through the standard Dirichlet interface.
- Implement any new prescribed or pinned particle state through warpSPH's
  standard Dirichlet boundary-condition interface. Do not add dedicated
  integrator hooks, masks, or resets that bypass that interface.
- Check warpSPH, warpSPHPlotting and the relevant repository for an existing
  feature before implementing it. Reuse the standard renderer, exporter and
  replay facilities whenever they already provide the required functionality.
  Do not add parallel implementations of existing features.
- Native boundary primals and their VJP/JVP are semi-legacy reference code,
  outside installed discovery; see NATIVE_PORT_PLAN.md. Their retained work,
  weight/profile and AD buffers predate current storage rules and are not the
  target for a future port. Old receipts qualify neither current Warp nor a
  future native implementation. Finish and qualify required Warp primals across
  all 2D geometries (triangles, polygons, discs) before any native or AD work;
  the existing later all-Warp phase prerequisite remains in force.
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
