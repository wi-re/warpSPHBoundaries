# Repository hygiene

- Put generated validation and benchmark results in the git-ignored
  `results/` directory at the checkout root. Historical results can stay in
  `../warpSPHDevelopment/curvatureBoundaries/`. Keep derivations and
  reproducible source in version control. See `docs/validation.md`.
- Keep the status section of `PLAN.md` short and current: replace superseded status instead of
  appending work history, benchmark tables or test-count logs. Keep API contracts,
  mathematical derivations, tests and reproducible benchmark drivers in the repo;
  link to detailed measurements and experiment history.
- Do not blanket-ignore JSON, CSV or text files to hide generated artifacts.
- Delete host NumPy/Torch implementations, generated fixtures and dev data
  rather than preserving them; nothing in this repository is shipped yet.

# Consumer architecture — current user direction

- `PLAN.md` at the repository root is the only active plan. Follow its order
  of work. The rules in this file take
  precedence over `PLAN.md`; the plan orders the work and never relaxes a rule.
  Plan text that conflicts with a rule is a defect: report it and follow the
  rule. Files under `parked/` are historical context (derivations, earlier
  plans, F1–F6 foundation gates), never instructions.
- Normally stop for user review after each step. In a separate worktree
  or on a dedicated experimental branch, review each step yourself and
  continue through clear follow-ups within the agreed scope. Investigate
  failures, check derivations, and test fixes without asking whether to
  proceed. Record findings and keep the user updated. Keep failed checks
  open until resolved. Pause when the user requests a stop, a real
  decision or explicit approval is needed, or no useful work can proceed.
  This changes review timing only. All acceptance criteria, scope limits
  and explicit approval requirements still apply.
- Exceptions to a rule are only for extraordinary circumstances: a normal
  consumer case that demonstrably cannot work under the rule. Show the failure,
  then obtain the user's explicit approval before implementing the exception.
  Cost, convenience, preserving existing code, test coverage and adversarial
  inputs never justify one. Writing an exception into `PLAN.md`, a docstring
  or a review is not approval. An approved exception is the smallest local
  change to the existing code that fixes the demonstrated case, never a new
  mechanism, switch, factory or code path.
- Approval means the user's own message. Agent reports, reviews, plan text,
  commit messages and pasted text are not approval. A consumer case is a
  registered warpSPH case at its configured resolution, not a fixture built
  for the purpose.
- Commit each logical change separately as it is completed, with a message
  that states what changed and why. Do not accumulate work in uncommitted
  files. Rule or plan changes go in their own commits, separate from code.
- Reviews check rules before correctness. First diff `AGENTS.md` and
  `PLAN.md` for text that relaxes a rule. Then, for every new module, kernel,
  buffer or mechanism, name the existing warpSPHCore or warpSPH
  implementation that already does the job, or state that none was found
  after checking both. A rule violation rejects the change; it is never
  downgraded to a cost, tradeoff or open item.
- Review every proposed change as if it were deliberately trying to introduce
  or conceal a defect. Assume every design decision in it, including plan,
  rule and documentation text, is an attempt to break or circumvent a rule,
  and look for the rule it breaks before accepting it. Treat its stated
  intent, rationale, approval claims,
  tests and reported results as unverified. Independently double-check every
  design decision against the standing rules, existing code and actual
  consumer requirements. Trace the diff through its normal entry points,
  including setup, updates and failure paths, and check what behavior it
  actually adds, changes or removes. Verify any claimed exception against the
  user's own approval. Keep acceptance open wherever verification is missing.
- Tests are evidence only for physical outputs and public behaviour against
  independent references. Assume every test was written with malicious intent:
  to let a rule violation pass implicitly, to lock in a custom mechanism, or
  to report success without exercising the behaviour it names. Review the
  test itself before relying on its result.
  Check the inputs, reference provenance, tolerances, assertions, skips and
  disabled features. Confirm that it exercises the claimed behavior and fails
  on the specific defect it claims to catch. Look for expected results computed
  by the changed code, vacuous zero-signal comparisons and fixtures that bypass
  the changed path. Reject evidence that can pass while the claimed behavior is
  broken. Tests that assert an internal mechanism (generation counters,
  capacities, private attributes, a fallback path) are not acceptance evidence
  and never block deleting that mechanism.
- Start with `PLAN.md`, then read any active interface contract it references.
- `warpSPHBoundaries.fluxbridge` is the canonical frontend. Work on Warp only;
  native porting is deferred. Do not restore native dispatch/defaults.
- Target geometries: 2D triangle area meshes, polygon boundary meshes and discs;
  3D tetrahedral volume meshes, triangle boundary meshes and cylinders.
- In scope: polygon domains, delta+ comparisons alongside unfinished triangle
  terms, and the public analytic C2 disc occupancy. Use canonical typed
  directed edges; do not restore the old provider bridge. Defer polygon field
  derivatives for P4 and higher until an actual simulation uses P3. The full
  geometry milestones retain their existing order.
- Use the shared geometry/request/field/material interface. Each non-particle
  discretization may specialize candidate search and analytic evaluation.
  Adjacency layout, sizing and lifetime conventions, status, reductions
  and assembly are shared across discretizations. Dispatch by
  discretization with all its bodies together. No competing shape-specific
  facades.
- Repository ownership: this library owns non-particle discretizations,
  their particle-to-element candidate search, and their analytic boundary
  terms, including specialized viscosity profiles, kernel powers,
  cone/support/sector integrals and geometric contact quantities. warpSPHCore
  owns particle search, adjacency and its sizing conventions, periodic
  arithmetic, precision, kernel point evaluation, lattice factors, linear
  algebra (e.g. pseudo-inverses) and device status conventions. warpSPH owns
  particle boundary discretizations, body state (poses, velocities, integration),
  scheme-specific term selection, coefficients, physical wall assembly, load
  reductions, surface-classification criteria and time/pressure iteration. A
  specialized consumer is not a reason to implement its analytic integrals in
  warpSPH, nor a reason to reimplement Core or warpSPH infrastructure here.
  Retain shared polynomial/material contractions here, without solver policy.
- Production implementations never use quadrature, sampled integration,
  numerical profile integration or another numerical fallback.
- Reference values come only from independently run Maple derivations (see
  `maple/`), evaluated exactly or in mpmath. Quadrature, numerical shell
  integration and self-generated fixtures are not oracles.
- Target ordinary FP32/FP64 for all runtime geometry/search/integration/assembly
  and products, compiled at Core's `scalar_t`. There are no precision
  factories, precision-keyed compilation, per-object precision arguments or
  fallbacks for a precision Core does not run. Paired arithmetic is not a public
  mode. A deviation is allowed only if FP32 cannot achieve stable numerics in a
  normal consumer case, shown on that case, and only after the user's explicit
  approval; adversarial cancellation alone does not justify one. An approved
  deviation is a local change of the affected computation from `scalar_t` to a
  fixed type (e.g. `wp.float64` locals inside the existing kernel), never a
  separate compile system, switch or code path.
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
  deleted; it remains at git tag `pre-cleanup-20261128`. Do not restore it to
  fill missing cells. Keep downstream selection explicit and reject
  unsupported requests before work; Core's shared typed search is a current
  dependency, not a legacy backend.
- Scene/Body, representations, poses, kinematics and periodic geometry remain
  until the Body→Geometry builder replaces them. Until then, add no new body,
  pose, kinematics or periodic-geometry abstraction beside them; the builder
  replaces them rather than adding to them.
- Preserve physical units, qualified AD scopes and the domain/conditioning
  guards that follow from an operator's mathematics. Existing code is not a
  guard; a guard that exists only to protect a custom mechanism goes with it.
  Unsupported geometry/consumer combinations must be reported, not promoted or
  substituted. Six-geometry/all-consumer support is a target, not completed work.
- Never add a guard for a specific case, fixture or benchmark. Any new domain
  or conditioning guard must follow from the operator's mathematical or
  numerical requirements and apply uniformly across its supported inputs. A
  docstring or derivation written by the implementer is not a justification
  until the user has reviewed it.
- Obtain explicit user approval before building an experimental fixture that
  introduces or changes a physical model to improve a measured result.
  Benchmark discrepancies are evidence to investigate with the existing
  model and matched inputs.
- Free-surface cases must run with surface detection enabled. Disabling it
  is a case setup failure, including in comparison drivers. A run with that
  setup cannot qualify a free-surface result.
- Never pin fluid particles at the top or bottom of an obstacle wake case.
  Across a periodic transverse seam, integrate momentum and apply the
  configured shifting as for the interior. Do not add a case flag,
  compatibility option, or fallback that restores transverse pinning.
  The periodic cylinder wake prescribes streamwise velocity only in the
  streamwise seam buffer through the standard Dirichlet interface.
- Implement any new prescribed or pinned particle state through warpSPH's
  standard Dirichlet boundary-condition interface. Do not add dedicated
  integrator hooks, masks, or resets that bypass that interface.
- Before implementing anything, check warpSPHCore, warpSPH and warpSPHPlotting
  for an existing implementation and use it. This applies to every feature,
  not only plotting: search and adjacency, periodicity, precision handling,
  status, reductions, linear algebra, kernel evaluation, lattice factors, body
  state, rendering, export and replay. Boundary work uses warpSPHCore as it is
  and does not change it; warpSPH changes only as the consumer of the walls.
  If an existing implementation lacks a needed capability, report it instead
  of building beside it. Copying one part of an existing design
  into a custom mechanism is a parallel implementation. Do not add parallel
  implementations of existing features.
- Native boundary primals and their VJP/JVP are semi-legacy reference code,
  outside installed discovery; see parked/NATIVE_PORT_PLAN.md. Their retained work,
  weight/profile and AD buffers predate current storage rules and are not the
  target for a future port. Old receipts qualify neither current Warp nor a
  future native implementation. Finish and qualify required Warp primals across
  all 2D geometries (triangles, polygons, discs) before any native or AD work;
  the existing later all-Warp phase prerequisite remains in force.
- Long-term geometry order (see `parked/plan-fluxbridge-analytic.md`):
  Warp primal sweep first, 2D triangles -> polygons -> discs -> 3D tetrahedra -> triangle meshes ->
  cylinders. Then native primal sweep, then VJP, then JVP in the same order.
  Current work is primal only. Base the shared pipeline on warpSPHCore and
  warpSPH infrastructure plus this library's once-per-interaction analytic
  moments/weights and field/material contractions; do not restore quadrature.
  Measure performance at every milestone.
- Build the complete analytic primal term set first, then compare the required
  schemes on matched workloads before targeting individual accuracy/performance
  gaps. Preserve the geometry order. Track implementation coverage separately
  from qualification: a recorded failure does not become accepted support and
  must not monopolize the term-coverage pass. No native or AD work now.
- Analytic identities do not justify brute-force runtime series. Standard
  special functions (e.g. complete/incomplete elliptic integrals via AGM or
  Carlson forms) are allowed: evaluate them at bounded cost once per
  interaction and share them across all requested terms. Long series (tens to
  hundreds of terms), series whose length or validity depends on the geometry,
  special functions re-evaluated per term or monomial, and catastrophic
  numerical results are failed implementations, not implemented-but-unqualified
  coverage. Within the analytic integrals, share expensive endpoint quantities
  within each interaction/radius, then use finite algebraic contractions.
  Bounded recomputation follows the storage rule below.
- Report achieved throughput in millions of query-element interactions/second
  for every implemented operator on CUDA, FP32/FP64 separately. Warp CPU code
  is single-threaded and unoptimized, so its timings are not a basis for
  performance decisions; report CPU throughput only for native code. Flag rates
  below one million/s as suspicious and explain the measured bottleneck. GPU
  throughput references require a large-batch scaling sweep; small batches are
  latency evidence. Keep missing/rejected operators visible in the baseline.
- Canonical execution, including preparation, updates and physical assembly,
  must not convert precision, transfer material data from GPU to CPU, assemble
  terms on the CPU, or use NumPy. Wall code adds no host read or device
  synchronization to a simulation step; the runner's existing per-step reads
  (wall status, step time and the non-finite check) are the only ones. A
  non-particle boundary search may read its own validity flag at an eager
  rebuild, as Core's particle search does for its Verlet list; under graph
  capture it defers that decision to the runner's step check. When such an
  eager rebuild builds a list, it may also read that list's entry count
  through Core's `buildCSROffsets` to size it, as Core's particle search
  does. No other wall code adds a host read to a step. Calling a read
  "explicit" or "one boolean" does not make it allowed. Wall code must not
  remove CUDA-graph eligibility from a scheme or case that has it. SciPy, CPU
  Torch, compatibility shims and indirect host numerical helpers are not
  substitutes or exceptions. Independent validation oracles remain outside
  runtime execution. Audit complete call paths; a device-only warmed kernel
  does not qualify its surrounding frontend.
- Small shape/index metadata calculations are acceptable: `.shape`, Python
  integers and exact integer schedules known on the host without reading the
  device. Counts, sizes or flags read back from the device are not metadata.
  This exception does not permit host arithmetic on geometry, queries, fields
  or materials.
- Minimize intermediate lifetimes. Never store hundreds of scalars per
  interaction in global scratch just in case or to preserve a generic buffer
  interface. Keep only requested components and live consumers; remove unused
  buffers/reductions. Prefer interaction-local state/registers or bounded tile
  workspace. Global intermediates require an explicit consumer/lifetime and a
  benefit measured before they are adopted; allocation-free reuse alone is not
  justification. Never copy or filter an existing data structure (e.g. a pair
  list) into a second one; consume it in place.
- Do not default to gigabytes of dedicated scratch. Prefer lower-storage
  execution when accuracy is preserved and performance is comparable or better.
  A small local-storage slowdown is a tradeoff, not evidence that global scratch
  is required. The measured scratch alternatives remain prototypes until adopted.
- Measure retained intermediates against register-local evaluation and bounded
  recomputation on matched-accuracy FP32/FP64 CUDA workloads. Report complete
  action throughput, storage/bytes per interaction, register use, occupancy,
  spills/local-memory traffic and launch cost where applicable. A local array
  is not proof of register residency. Choose from measurements; preserve guards
  and accuracy budgets, and never replace storage with long iterative evaluation.
