# Plan — slim FluxBridge and run the warpSPH boundary cases

This is the only active plan. Everything under [parked/](parked/) is historical:
read it for derivations and context, never as instructions. Survey evidence
and historical case × solver results live in the external archive
[repo-survey-20261128](../warpSPHDevelopment/curvatureBoundaries/results/repo-survey-20261128/README.md).

## Goal

One small Warp library that evaluates analytic boundary terms for any body
set, used the same way by every warpSPH solver. Multiple bodies, moving bodies
and periodic domains are properties of the input, not solver-specific code
paths. Permeable materials (fields and resistance materials) are part of the
library and build on the same core. The geometry order is 2D triangles,
polygons and discs, then 3D tetrahedra, triangle boundary meshes and cylinders.
Current work covers Warp primals. Native and AD remain deferred.

## Where we are (29 Nov 2026)

- `fluxbridge/` holds 124 flat modules (33k lines) split by geometry, kernel,
  output, regime and precision, with 136 `wp.func_native` C++ snippets and
  runtime series of up to 160 iterations.
- No solver reads the evaluator status. Capacity overflow and domain errors
  poison the outputs with NaN and surface without a message.
- Fixed and moving walls still enter warpSPH through four routes. Cases select
  geometry, capacities and solver options themselves. The framed path prepares
  unrequested gradient/Morris actions, rebuilds search when switching bodies
  and fails when contact outputs are supplied by keyword. The residency audit
  permits the rigid wall to stage physical controls through the compiler-table
  uploader.
- In the registered three-step smoke, delta-SPH completes all wired C2 cases.
  The C4 and cubic cylinder wakes accept an unsupported W⁵ gradient at setup
  and diverge on step one. DFSPH reaches the step count for dam break and the
  shifting-off channel, ACSPH for the C2 rectangular dam break. IISPH also
  fails with particle walls. Moving analytic bodies and Taylor–Couette still
  lack a working registered case.
- Completion conceals physical failures. The matched projected-channel startup
  fails its initial density check for DFSPH, Predictor and IISPH. The Stokes
  array has a measured momentum residual. The survey records both against
  their physical scales and distinguishes operator checks from solver behaviour.
- The evaluator and consumers depend on request bundles, column offsets, tuned
  constants and geometry-specific paths. Fixed delta walls and fixed C2 ACSPH
  Michel shifting use W⁵. Moving bodies reject external shifting. A Warp write
  can move a particle beyond wall support while the next wall update returns
  its old occupancy with clear status. The shifting flag varies by case, and
  the direct CLI can replace an explicit precision.
- Step 1 is done. Retired runtime and validation code is at
  `pre-cleanup-20261128` in both repositories. Exact edge references and
  physical wall checks run in the test suites. The registered-case smoke runner
  checks particle tensors and requested diagnostics. ACSPH stability failures
  are documented in the survey and deferred.
- Step 2 merged the two boundary tables. The exact shapes, pieces and
  normalizations passed review on matching checkouts. The warpSPH extra accepts the boundary package from the same workspace. Retire the private kernel implementations
  with their owning paths. [Deletion inventory](../warpSPHDevelopment/curvatureBoundaries/results/repo-survey-20261128/local-kernel-deletions.md).
- Step 3 is done: the core evaluator is layered, `warpSPHBoundaries.terms`
  is the public term set, streaming and the core scratch workspace are gone,
  and the field/material chain is deprecated with its own workspace
  (`fluxbridge/_scratch.py`). Second moments and cubic triangle occupancy and
  gradient are rejected until step 6.
- Step 4 is not accepted. Its uncommitted repair fixes the reviewed force and
  status defects, but adds more parallel logic: a filtered per-body pair copy
  rebuilt for every wall-law call, a host support comparison on every update,
  and the exclusion of every analytic-wall case from CUDA graphs.
- The library and the warpSPH wall adapter rebuild infrastructure beside
  existing Core and warpSPH code: search and adjacency sizing, periodic images,
  a second precision system, status and freshness tracking, body poses and a
  second `Body` class, load reductions, 2×2 pseudo-inverses, lattice and
  viscosity constants, and every scheme's wall law. Step 5 removes them.
  [Survey and step 4b re-review](../warpSPHDevelopment/curvatureBoundaries/results/parallel-logic-survey-20261129/README.md).

## Decisions

- Establish physical correctness through the public case setup first.
  The shared-interface and device-residency rules apply from construction
  onward. Interpret performance results only for a physically verified workload.
- Keep fields and materials: permeable materials are the purpose of the
  analytic boundaries. Decouple them from the core evaluator.
- Keep ACSPH bounce-back and the no-penetration shift. Move both to warpSPH as
  solver models built on the shared contact output, for any geometry.
- Work stays on `codex/fluxbridge-frontend`.
- No new per-case, per-solver or per-fixture guard or code path. A missing
  combination is rejected in one table, for one documented reason.
- Host NumPy/Torch implementations of anything go, especially duplicates of
  code another repository owns (e.g. Core's particle hash).
- Quadrature is not an oracle. References are exact closed forms (Maple,
  evaluated in mpmath/rationals). Checks whose only reference is quadrature
  are removed, not migrated.
- No compliance harness: the library does not audit whether every component
  follows the execution rules (resident-execution blockers, source audits,
  allocation and register accounting). This applies to every step.
- warpSPH is edited directly on its working branch.
- Existing code first. Search, adjacency sizing, periodicity, precision,
  status, reductions, linear algebra, kernel evaluation, lattice factors and
  body state use the Core or warpSPH implementation that already serves
  particles. warpSPHCore is used as it is and is not changed by this work;
  warpSPH changes only as the consumer of the walls. If an existing
  implementation lacks a capability, report it instead of building beside it.
  A step that adds a parallel implementation is not accepted.
- The goal is untangling this repository. No step changes a physical model or
  fixes cases that fail for setup or solver reasons (ACSPH stability, IISPH,
  the projected-channel startup) unless the plan names that step for it.
- One precision. The library compiles at Core's `scalar_t`: no precision
  factories, precision-keyed compilation or per-object precision arguments,
  and no fallback for a precision Core does not run. An approved deviation (see
  AGENTS.md) is a local fixed-type computation inside the existing kernel.

## Target shape

```
warpSPHBoundaries/
  kernels.py      one piecewise-polynomial kernel table (exact rationals)
  geometry.py     Geometry kinds: directed edges, triangle areas, discs
  bodies.py       Body and BodySet: geometry per body; poses and velocities
                  read from the integrator's state; a fixed wall is a body
                  with zero velocity
  search.py       one pair list over all bodies built on Core's particle
                  search (grid, Verlet list, capacity policy, minimum-image
                  periodicity); each pair carries its owning body
  integrals/      one generated wp.func primitive per geometry kind (edge
                  line integral, circular arc), parameterised by kernel
                  polynomial and monomial degree; no C++ strings
  terms.py        the named moments solvers request (occupancy, gradient,
                  Hessian/Laplacian, cone, support area, Morris, W⁵, contact),
                  available for every geometry and kernel
  evaluator.py    Evaluator(BodySet, terms): per-query, per-body values and
                  reaction transposes
  materials/      fields and resistance materials on top of the evaluator
tests/oracles/    exact closed-form references only (mpmath/rational edge
                  formulas, Maple-derived forms); not installed
```

warpSPH side: one analytic-wall module that consumes the term set, one
physical wall law per term shared by every solver, entered through each
scheme's existing module as one more contribution (no separate wall-law
kernels), and cases that declare `Body` objects only.

## Verification tools

- Run `bash maple/run_edge.sh` with Maple 2026.1 (default
  `~/maple2026/bin/maple`, override with `MAPLE`). It runs scripts 10–14 and 24 and exits nonzero
  on a failed check or Maple error. `bash maple/run_all.sh`
  regenerates the planar and sphere exports using scripts 00, 01 and 03.
- Derive and check every new closed form in Maple before implementing it,
  including the elliptic-integral disc arcs of step 6. Put the script in
  `maple/` and an independent mpmath oracle in `tests/oracles/`.

## Order of work

Each step ends with tests green and a review stop.

1. **Cleanup that changes no physics.**
   - Delete `.tmp/`, both `legacy/` trees, empty `sim/` and `tests/warpsph/`
     directories. Tag the affected source in each repository. Inventory the ignored
     clone, linked worktrees and loose files under `.tmp/` before deletion,
     and preserve any unique work outside the checkout.
   - Move the exact mpmath/rational edge references into `tests/oracles/`.
     Delete `validation/` (quadrature references, SDF/tier audits, report and
     plot tools, the execution harness, the NumPy particle-hash copy),
     `visualizer/` with `boundary-lab`, and the NumPy/Torch integral copies in
     `edge/` (`np2d`, `torch2d`, `np_fem`, `fem`). Trace imports before deleting.
     Triangle material integration and torque use `_triangle_material_reference`,
     and both kernel tables stay live until step 2. `scene/` stays until the
     Body→Geometry builder of step 5 replaces it.
   - Remove retired entry points with their forwarding methods and exports,
     the backend factory layers and `DEFAULT_BACKEND`/`BACKENDS`. Account
     for the material and polygon subclasses whose rejection overrides block
     inherited raw actions. Preserve explicit rejection for unsupported inputs.
   - Point tests of retained exact identities at `tests/oracles/`. Remove checks
     whose sole subject was a retired API or whose only reference is quadrature.
     Delete `scripts/bench/fluxbridge_execution_audit.py` and the tests that run
     it; in warpSPH remove the execution-harness wrapping and quadrature
     comparisons and keep the physics checks; warpSPH tests build grids with
     Core's search. Exercise the installed
     wheel from outside the checkout with Core search and typed inputs, including
     field and material actions. Document test dependencies needed for collection.
   - Smoke runner: a cell passes only if it reaches the requested step count
     with `RunResult.diverged == False`, the requested state precision, and
     finite physical state and requested outputs.
2. **One kernel table.** Merge `edge.kernels` and `curvbound.kernels`.
   Use warpSPHCore for point evaluations, at Core's process-wide precision,
   and the merged boundary table for analytic integrals. Delete the local
   shapes, derivatives, normalizations and hard-coded selections listed in the
   inventory during steps 3 and 5.
   Retire the stale Git pin with the public wall integration. The inventory
   also flags fluid, native and diagnostic copies for their respective owners.
3. **Layering.** The core evaluator must not import fields or materials.
   Move the analytic parts that warpSPH rebuilds from private modules
   (`_fluxbridge_triangle`, `_fluxbridge_morris`, `_fluxbridge_tensile`,
   `_fluxbridge_loads`) into the library's public term set. Delete the
   per-interaction scratch workspace and streaming from the core; deprecate the
   field/material chain, which keeps its math for a later port.
4. **BodySet as the only entry point.** Generalise the framed-body group to
   fixed bodies and periodic domains; size search storage like Core's
   particle CSR, with no capacity arguments; remove the
   rectangle-tuple, periodic-wall and compact-periodic paths. Prepare only
   requested terms; share one search across all bodies. Outputs are returned
   by term name, never by column offset. Check each term's geometry/support
   domain at setup and reject before launch. Solvers read the evaluator status
   at one defined point per step and raise the decoded message; a status
   never turns into silent NaN. The consumer updates on an explicit call, not
   on tensor identity or Torch `_version`.
   Physical controls are ordinary launch arguments; the static uploader takes
   only symbolic tables. Drop the rigid wall's 4096-query moment tiles
   (`query_first` windows); without scratch there is no reason to chunk.
   `fluxbridgeDevice` still imports `_positive_affine` and `_static_array`.
5. **Remove the parallel implementations.** Nothing listed here survives this
   step. Each piece is replaced by existing Core code used as it is, or by
   warpSPH consumer code. The step restructures code only: physical models
   stay as they are, and passing cases keep their outputs. Measure throughput
   before and after on matched workloads. [Inventory](../warpSPHDevelopment/curvatureBoundaries/results/parallel-logic-survey-20261129/README.md).
   - Precision: delete the per-precision factories (`wp_func.functions(precision)`
     and the precision-keyed kernel caches), the `terms.point` fallback with
     its entry in `docs/fluxbridge-frontend.md` and its tests, and the
     adapter's `_radial_functions` switch. Compile at Core's `scalar_t`
     and take point values from Core's kernels.
   - Search: the element traversal of Core's particle grid stays. It is
     boundary-specific and Core has no equivalent; do not force elements into
     Core's particle–particle search. Its sizing and update cycle follow
     those of Core's particle adjacency: no host count read on every update,
     no support-maximum comparison, no rebuild of stationary geometry on
     every update. Delete what repeats Core: the row heap sort, the image
     expansion (`_periodic_images.py`), the snapshot and verification of
     Core's grid and `_device_lifetime.py`. Build on warpSPHCore `main` as it
     is: the step 4b Core commit `87b071c` (a second particle CSR route,
     `AdjacencyList.deviceStatus`/`residentOwner`, output gating) is dropped,
     not merged. Analytic-wall cases become graph-eligible again.
     In a periodic domain no boundary element is
     longer than L/2; periodic channel walls are chains of directed edges of
     at most L/3 that close through the period. There are no cut lines, seams,
     image selection or closure terms: delete `periodic_seams`, the cut chart,
     spanning winding and image modes, and `_device_periodic_contact.py`. The
     one setup check is Core's minimum-image condition, h + r_e < L/2 per
     periodic axis.
   - Bodies (user direction 29 Nov): a body is one physical object with one
     discretization and a rigid pose. The poses place every body's elements
     in one global world-space state, as every body's boundary particles
     exist together in the domain; each element carries its body index.
     Element types may use different searches (e.g. a BVH for triangle and
     mesh elements, a radius search for discs), but every search writes the
     same adjacency structure in world space. Wall terms and physics see
     only world-space interactions. The pose enters only when the world
     state is built and in the rigid-body integration at the end of the
     step, which reduces per-body loads by element body index. Delete the
     kind groups and their merged world geometries, per-body ranges and
     feature offsets, per-body launch loops and filtered pair copies
     (`_body_rows.py`). One `Body` class: the Body→Geometry builder replaces
     `scene/`, including its `Pose`, `BodyKinematics`, cell list and
     `min_image`. Poses and velocities are read from the integrator's state,
     not copied.
   - Status: one device status per wall, read once per step by the runner
     before the step is accepted. The eager runner currently calls
     `case.acceptedStep` before `checkFluxBridgeWall`, so a failed step is
     reported as accepted; read the status first. Delete the duplicate
     status-join kernels and the output NaN gating.
   - Reductions: body and plate loads use warpSPH's existing reductions.
     Delete `_reductions.py`, `_device_body_loads.py`, `_plate_load.py` and the
     duplicated compensated sums.
   - Wall laws: each term enters the scheme module that owns the particle law
     (delta-SPH, mDBC no-penetration, shifting, viscosity, ACSPH, surface
     detection). Delete `fluxbridgeDevice`'s per-scheme kernels and their
     option-flag factory, the rectangle `nearest_normal`, the duplicate
     Barecasco orchestration, and both 2×2 pseudo-inverses in favour of Core's
     `pinv`. Bounce-back, ACSPH remap and characteristic, and the no-penetration
     shift use the shared contact output.
   - Constants: lattice normalization takes Core's `latticeDensityFactor` once
     at setup, as the particle branch of `caseUtils/projection.py` already
     does; delete the wall's `lattice_value` kernel. ξ comes from
     `sphKernel_xi`. The Morris closure's pair loop uses Core's Morris
     operation.
6. **Generic integrals.** Replace per-regime modules and C++ strings with one
   generated `wp.func` per geometry kind. Before deleting each old module,
   measure FP32/FP64 accuracy against the oracles and the cost on CPU/CUDA.
   Every remaining threshold must follow from a documented error bound for
   all kernels and precisions; tuned per-precision or per-kernel constants go.
   Target all positive representable radii, supports and edge lengths within
   the operator’s mathematical domain. The current partial-disc guard enforces
   0.125 ≤ R/h ≤ 16. Several noncentric higher moments and W⁵ terms require
   R/h ≥ 1. Qualify their replacements in both ordinary precisions.
   Disc arcs use standard elliptic integrals evaluated once per interaction
   and shared by all terms. Replace the disc tail series and the separate
   96- and 160-iteration triangle W⁵ loops in their respective primitives.
   The half-period search rule (h + r_e < L/2, step 5) stays: it keeps a
   particle from interacting with two images of one element. The
   one-plate-per-support limit belongs to the contact law, not the integrals.
   Bring back the requests rejected in step 3 (second and higher moments,
   cubic triangle occupancy and gradient) as interaction-local terms, then port
   the deprecated field/material chain onto them and delete `_scratch.py`.
7. **One wall module in warpSPH.** Remove case whitelists and capacity
   formulas. Drop IISPH's provider branch.
   Declare every wall setting in the configuration classes. Remove `getattr`
   side channels and load hand-off through private scheme attributes. One CLI spelling per
   setting; reject an explicit precision that cannot be honoured.
   **Viscosity calibration goes:** `morrisCalibration`, `morrisLatticeFactor`
   with its hand-written Wendland derivative, the device
   `morris_lattice_calibration()` behind the `-1` sentinel, the
   `calibration` argument of the wall viscosity kernels and the cases'
   `nu / cal`; `alphaCalibration` too. Fluid and wall use the nominal
   viscosity; rerun the affected cases and report the shift. Lattice
   initial-condition calibrations, the no-slip blend, the Morris epsilon and
   kernel scales stay: they are fluid or model choices, not BC cleanup.
8. **Fix IISPH** independently of the walls.
9. **Smoke matrix as a gate.** Run case × solver × kernel × precision in CI.
   Port cases one at a time, starting with Taylor–Couette (moving disc, two
   bodies, curved walls). Gate physical acceptance separately using existing
   case checks for startup density and velocity, signed wall clearance, and
   applied load versus fluid momentum change on matched inputs. Turn each test
   that asserts a removed restriction into a test of the supported behaviour.
10. **Docs.** Cut AGENTS.md to standing rules; collapse `docs/` to the API
   contract and derivations; keep status in the "Where we are" section above.
