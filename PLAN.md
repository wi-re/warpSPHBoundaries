# Plan — boundary interactions from transforms, adjacency and the pipeline

This is the only active plan. The previous plan and the parked code were
removed in `0f15f2f` and remain at `5092c76`: read them for derivations and
reference, never as instructions. Survey evidence lives
in the external archive
[repo-survey-20261128](../warpSPHDevelopment/curvatureBoundaries/results/repo-survey-20261128/README.md)
and the [parallel-logic survey](../warpSPHDevelopment/curvatureBoundaries/results/parallel-logic-survey-20261129/README.md).

## Goal

Qualify Warp primal boundary terms through one pipeline. warpSPH supplies
the body poses, `fluxbridge` places the elements and evaluates analytic terms
over the element adjacency, and warpSPH assembles the physical outputs.
Keep element results read-only until every wall dependency of a solver
step is qualified for the element body.

## Status

Steps 1–12 are complete. Steps 13–14 remain in read-only qualification.
Rest balance, obstacle containment and several driven-flow outputs fail
their checks. The source of the bulk flow errors and the contribution of
wall terms are open. Step 15 remains blocked.
Benchmark references at `30e6f1e^:docs/benchmark-references.md` · [Case audit](results/solver-case-audit/case-audit.md)

Cleanup step 2 is ready for review. The [published studies](../warpSPHCases/docs/PAPER_REPRODUCTIONS.md#executable-studies)
own the case commands and comparisons. The former experiments directory
has been removed. [Verification and scope](results/cleanup-batch/README.md) ·
[Historical sources](docs/validation.md#historical-experiment-sources).
Step 3 starts with the parked implementations after review.
Cleanup stages 6.1 to 6.3 are ready for review. Disc `G` and `C − λI`
are exact for every radius. The straight-edge tensile trace has no
subdivision and evaluates at most two `₂F₁` pairs per interaction.
[Gauss and disc audit](results/gauss-audit-20261215/) ·
[Tensile trace](results/tensile-trace-20261216/)
Cleanup stage 6.4 is ready for review. The disc C2 and C4 tensile gradient
is exact for every radius and matches Maple on the registered
`obstaclePair` discs. FP64 on the sparse bench lattice stays below
1 M/s. [Qualification and throughput](results/disc-tensile-20261216/README.md)
Cleanup stage 6.5 is ready for review. The Carlson and Legendre functions
and `hyp2f1` are qualified against Maple by tests. `hyp2f1` is certified
for $|a|,|b|,|c|\le2$ and terminating polynomials of degree at most 16, each
with $\kappa\le64$. [Special functions](results/special-functions-20261216/README.md)
Cleanup stage 7 is ready for review. `scripts/` keeps the maintained
benchmark and special-function drivers; `experimental/` holds the 3D
prototypes. [Verification](results/cleanup-stage7/README.md)
The periodic polygon floor still lacks an active hydrostatic pressure
law in this setup. Floor labels and general containment remain open.
[Setup audit](results/free-surface-correction/README.md) ·
Weir and tank runs at `30e6f1e^:docs/warpsph-weir-rotating-comparison.md`
and `30e6f1e^:docs/warpsph-sloshing-rest-comparison.md`

## Decisions

- All three 2D discretizations use the same placement, search, adjacency and
  operation interface. Keep each disc term in one function in `discs/` behind
  the shared entry point. Disc terms are exact reductions of the circular
  geometry for every radius. Use typed directed edges for polygons and defer polygon
  field derivatives at P4 and higher until a simulation uses P3. Report
  unsupported requests at setup.
- Use the ambient dimension from Core's domain in the shared operation
  contract. Keep element search, analytic evaluation and geometry-specific
  capability checks with the discretization. Keep the established order for
  adding 3D geometries.
- A body is one physical object with one discretization and a rigid pose.
  Bodies belong to the integrated particle state: the roster, `(B, 3)` poses,
  velocities and stage accelerations. Interactions see only world space, in
  the element's chart from Core's minimum-image displacement; the lever to
  the centre and the rigid wall velocity v + ω × (x − c) use the same chart.
- Sampled walls and fluid stay in the existing particle operation. Each
  non-particle discretization has a particle-to-element CSR with Core's
  sizing and lifetime conventions, searched independently of the particle
  search, in a typed `boundaryAdjacency` beside Core's adjacency.
- Boundary terms belong to the operation module that owns the physical
  output, and results are step returns. Until a body's full solver step is
  covered, element results stay read-only beside the sampled output. Tests
  observe the real step's calls and returns; they do not patch the scheme's
  search or operations or move bodies outside the roster.
- Loads measure; they never move a body. Each evaluation stores the load on
  each body (force with $d$ components and torque about the centre, scalar in
  2D and three components in 3D, per channel; the current `(B, C, 3)` array is
  the planar packing) and on each primitive for the channels that produce it:
  a force per sampled wall row; a force and a torque about the body centre
  per element. Row ownership is fixed with the roster, not rebuilt per
  stage. warpSPH reduces them by body deterministically. An operation that
  cannot evaluate its reaction leaves the channel unmeasured; it does not
  reject the fluid solve. A reaction
  derives from the same interaction the fluid uses. Dynamic bodies move
  under their weight alone; two-way coupling and body–body interactions are
  out of scope.
- A prescribed body may carry an analytic acceleration of time, evaluated at
  every stage and integrated like any other rate; no per-step resets.
- Particle code gets no Maple reimplementation. Maple references are for the
  analytic boundary integrals. Check particle-side changes on their changed
  input or on a physical identity with the existing operators.
- Limit each element's extent to half the period along each periodic axis.
  Periodic channel elements close through the period. Qualify periodic
  searches on seam crossings in registered cases at their configured
  resolutions.
- One precision: everything compiles at Core's `scalar_t`, with no precision
  factories, precision-keyed compilation or per-object precision arguments.
- Check warpSPHCore, warpSPH and warpSPHPlotting for reuse before implementation.
  Keep Core unchanged and limit warpSPH changes to consuming walls. Report
  missing capabilities.
- No host NumPy/Torch implementations, no compliance harness, no per-case,
  per-solver or per-fixture guard or code path.
- Use the integrated main revisions as the cleanup baseline. Earlier
  worktrees with unique changes stay on their own branches pending review.

## Cleanup before further solver or boundary development

Survey baseline on 14 December 2026: curvatureBoundaries `60fbb59`,
warpSPH `5ec9f7c2`, warpSPHCore `74035f2`. The
[tracked-file inventory](results/cleanup-survey-20261214/) records paths
and Git blobs. The stages below each end in a separate review. They do not
change the geometry order or the outstanding physical acceptance criteria.

1. **Correct free-surface setup and the benchmark record.** Trace the
   effective surface detector from the registered case through overrides,
   initialization and force evaluation. Start with
   `scripts/experiments/dualsphysics/run_warp_matched.py` (weirs) and
   `run_warp_rest.py` (sloshing and open-surface rest cases). Both assigned
   `active = False` in shared callbacks before `9434a76`. Audit other case and driver paths
   for inherited defaults too. Record which prior runs disabled the detector
   and mark them as setup failures. Retain their evidence. Remove the disabling
   overrides and verify the detector actually classifies the exposed surface
   in the normal run. Re-score affected comparisons using the same release,
   timestep policy and observations. Keep enclosed and fully periodic controls
   tied to their physical setup. If a scheme cannot execute that configuration,
   record the missing support.
2. **Put published case drivers with their physical studies.** The original 189 files
   under `scripts/experiments/` mix case drivers, measurement code, debug
   probes and 41 patches. Start with the submerged weir. Keep reusable
   dynamics in warpSPH's registered case. Put the published setup, driver,
   measurement provenance and comparison instructions together under the
   paper in [warpSPHCases reproductions](../warpSPHCases/docs/PAPER_REPRODUCTIONS.md).
   Reuse the existing runner, measurement and plotting code. From the study
   directory, a documented command must run the case and write the measured
   and simulated water profiles at the same stations and times, a labelled
   comparison plot and numerical errors in physical units to ignored results.
   Verify the command from clean checkouts without importing a debug probe
   or applying a solver patch. A study manifest alone does not run a case.
   Retire one-off probes, temporary driver copies and equation-substitution
   patches at their recorded revisions. Remove the old entry point after
   checking its callers. Repeat by study for sloshing, impacts, rotating
   flows and wakes. Keep open-inlet and driven periodic wake comparisons
   distinct. The [archived wake experiments](docs/validation.md#freestream-cylinder-wake)
   include the floor patch that failed against the clean solver.
   Keep library operator benchmarks with their owning library.
3. **Remove retired implementations from the checkout.** Survey
   `parked/src`, `parked/warpSPH-consumer` and `parked/tests` first.
   Only 168 of 309 parked files have a byte-identical file somewhere at
   `pre-cleanup-20261128`; the integrated boundary revision preserves all
   309. Check imports, packaging, command paths and documentation links
   before each deletion. Keep unique, still-used derivations and contracts at
   their maintained locations. Update historical references to a verified
   revision. Check package installation, public imports and the surviving
   physical benchmarks without the retired tree. Reconcile the status here
   with the interface contract: its opening paragraph describes active
   element-only wall assembly, while step 15 is recorded as blocked.
   Trace element-only and mixed rosters separately before publishing a
   corrected statement of implemented and physically qualified behavior.
4. **Review the solver and Core scripts at their owners.** warpSPH has 423
   tracked files under `scripts/`, including 86 named `probe*`. Core has
   164 under `scripts/` and 73 under `higherOrderSPH/`. For each family
   identify the consuming case, public command, independent reference or
   build job. Retain required source. Move campaign evidence to the owner's
   evidence directory, retire one-off analysis, and remove copied infrastructure
   only after checking Core, warpSPH and warpSPHPlotting. Retire the
   `surfaceActive` and `surfaceActiveDeltaU` modes in warpSPH's
   `probe_squarePatchAreaConservation.py`. Both disable detection on a
   free surface and fail the case setup. Trace scene-owned
   kernel, integration and diffusion selections through the runner before
   changing them. Verify each surviving command works from a clean checkout.
   Review older branch changes individually before any merge.
5. **Retain cylinder support and identify its flow consumer.** The registered
   planar cylinder wake uses a 2D disc. Preserve the disc operators and the
   3D cylinder prototypes in `experimental/`, their derivations and
   independent references. Trace
   the intended 3D flow-past-obstacle case at its configured resolution and
   record the inputs, missing wall terms and physical observable, including
   obstacle drag. Qualify it in the existing geometry order. The planar
   wake does not exercise a 3D cylinder evaluator.
6. **Exact disc terms and reduced tensile and special-function
   machinery.** Exact polynomial kernels, finite Bernstein and polynomial
   contractions and the Carlson reductions stay. The straight-edge tensile
   gradient split each edge interval into up to three pieces to keep the
   Gauss argument convergent, with two `₂F₁` evaluations per piece.
   [Survey measurements](results/gauss-audit-20261215/). Each sub-step ends
   in a review.
   1. **Exact disc gradient.** `disc_kernel_gradient` evaluates the factored
      Carlson arc reduction of `discs/factored.py` for every radius. Disc
      `C − λI` and the C4 tensile gradient have no exact evaluator yet and
      are rejected at setup. No support-domain check remains, so
      `require_term_domains` and warpSPH's `requireContinuityDomains` go.
      **Acceptance:** exact Maple references on the same representable
      inputs on registered disc geometries, including `openFlow`'s
      one-support obstacle, and FP32/FP64 CUDA throughput.
   2. **Exact disc affine trace.** Derive `C − λI` from the same shared
      exact radial and angular moments. Cover concentric, contained,
      intersecting and exterior-solid configurations. **Acceptance:** exact
      Maple references and the step 13 caller checks.
   3. **Straight-edge tensile gradient, triangles then polygons.** Keep the
      fifth-power kernel identity and the exact Bernstein algebra. Remove
      the artificial interval subdivision and repeated special-function
      evaluation in `edges/tensile_trace.py`. The elementary line-moment
      recurrence with a monomial contraction fails at degree 40, so keep
      the positive Bernstein charts: the Euler chart on the interval itself
      and prefixes from the foot of the perpendicular. Seed each chart's
      moments from one pair of `₂F₁` values, at most two pairs per
      interaction. A prefix starts from an elementary logarithm only where
      its upward recurrence stays accurate. Avoid monomial conversion,
      which cancels.
      **Acceptance:** [`maple/72_triangle_tensile_shift.mpl`](maple/72_triangle_tensile_shift.mpl)
      on the same inputs and a repeated FP32/FP64 CUDA scaling sweep. The
      surveyed FP64 rates are 0.10–0.29 M/s.
   4. **Exact disc tensile gradient.** Reduce the degree-42 C4 and degree-27
      C2 fifth powers through the shared Carlson moments and a stable finite
      contraction.
      **Acceptance:** [`maple/73_disc_tensile_shift.mpl`](maple/73_disc_tensile_shift.mpl)
      on the same inputs on the registered `obstaclePair` discs, including
      contact, both tangencies and $R<h$, and a FP32/FP64 CUDA scaling sweep.
   5. **Special-function library.** The Carlson forms, the complete and
      incomplete elliptic integrals and the real Gauss `₂F₁` are approved
      special functions. Qualify them as library functions independently
      of the wall tests. Wall terms use them only where an exact reduction
      needs a non-elementary value, once per interaction and shared across
      terms. For `₂F₁`, declare the supported parameters, branches, poles
      and terminating cases. An unresolved finite value inside that domain
      is a failure. The current driver reports such inputs as unsupported
      and exits successfully. Replace the four-approximant agreement test
      with justified error criteria. User decisions of 2026-12-16: `hyp2f1` is
      certified. Each series it sums carries its absolute term mass, and a
      chart returns a value only when that mass is at most $64|F|$, so
      cancellation in a chart never produces an unbounded value. Otherwise
      it returns NaN. Genuine poles and non-real inputs ($z>1$ except
      terminating polynomials) also give a non-finite result. A finite
      result must satisfy $|\tilde F-F|\le64u|F|(1+\kappa)$, with $\kappa$
      the relative condition number from Maple. The declared domain is the
      largest parameter box $|a|,|b|,|c|\le L$ on the whole real axis in
      which every input with $\kappa\le64$ is certified; $L$ is set by
      measurement. Near the real zeros of $F$, $\kappa$ is unbounded and no
      evaluator is certified. Inside the domain an uncertified finite
      value is a failure. Outside it, coverage of certified values is
      reported by region, and the consumer parameters must be certified.
      Measured on a prototype, transforms and series lose accuracy far
      beyond the conditioning of $F$ for parameters above about 8–16.
      Parameter recurrences that would cover larger parameters are research
      work and are not scheduled. Each chart may iterate up to a fixed cap
      of 128 steps in FP32 and 256 in FP64, stopping early on its error
      bound. This cap applies to `hyp2f1` only, not to wall-term code. Qualify parameter regions,
      transitions, near-integer gaps and consumer parameters against Maple,
      with CPU and CUDA agreement and per-region cost. Audit the reciprocal
      gamma. Appell $F_3$, Lauricella and dilogarithm evaluators wait for
      their 3D milestones.

   Pinned, not scheduled: the forward recurrence in
   `edges/line_moments.py` (edge `G`, `L`, occupancy, coverage, first
   moments) loses relative accuracy on edges near the support rim, by
   roughly $((1+d)/(1-d))^k$. W6 in FP32 has 15% error at $d=0.8$; the
   absolute error stays near rounding of the full chord. The tensile
   trace's positive Bernstein charts are a candidate route.

7. **Separate experimental work from maintained scripts.** `scripts/` keeps
   maintained drivers: `bench_continuity_wall.py`, its resource capture,
   and the special-function benchmark. Library tests replaced the `₂F₁`
   and Carlson check drivers in 6.5.
   A root-level `experimental/` holds derivation work and experimental
   scripts. It receives the 3D cylinder and polyhedral prototypes, their
   check drivers and offline references, and the 2D helpers they import.
   The tank fixture that tests import moves into `tests/`. Delete
   the 2D Warp prototypes and check drivers, the HTML and plot report
   builders, the case drivers that belong with warpSPHCases, Maple files
   nothing references, and the notebooks. Check
   imports, commands and documentation links before each move or
   deletion. **Acceptance:** no source or test imports `scripts/` or
   `experimental/`, the tank-fixture tests pass in FP32 and FP64 on CUDA,
   and no documentation link points at a removed file.

## Order of work

Each step ends with its acceptance met, tests green and a review stop.
Tests run on CPU and CUDA in FP32 and FP64 unless a step says otherwise.

| Step | Scope | Status |
| --- | --- | --- |
| 1 | Park the library and the warpSPH consumer | Done |
| 2 | World-space element state | Done |
| 3 | Independent particle–element adjacency per discretization | Done |
| 4 | Interaction pipeline: read-only continuity rate in the δ⁺ step | Done |
| 5 | Consistency across 2D geometries and registered cases | Done |
| 6 | Bodies in the state, stage loads, per-primitive loads, wall acceleration | Done |
| 7 | Finalization against the accepted pose | Done |
| 8 | Sampled-body setup built once | Done |
| 9 | Simulation time as a device tensor | Done |
| 10 | Whole-step CUDA graph replay with bodies | Done |
| 11 | Term interface from the derivations | Done |
| 12 | Capability contract and setup rejection | Done |
| 13 | Read-only term callers in the warpSPH operations | In progress |
| 14 | Geometry evaluators behind the callers | In progress |
| 15 | Activation in a solver | Blocked on physical qualification |

The [interaction contract](docs/discretization-interface.md) specifies
the interfaces delivered in steps 1–10.

### 11. Term interface from the derivations

Start from the live region 13 continuity call, the region 14 pressure-force
call, and the shared `BoundaryAdjacency.evaluate` and `kernel_gradient`
interfaces. Keep the request and ownership traces in the contract for review.

Specify the quantities shared by WCSPH, projection, body loads, linear fields
and permeable boundaries from the
[coupling inventory](docs/derivations/boundary-coupling-integrals.md#summary-of-the-core-moment-integrals):
the bulk families $I_\alpha[W]$, $I_\alpha[K_1]$, $I_\alpha[W_{rr}]$ with
$K_1=-W_r/r$; $G_j=I_{e_j}[K_1]$ for continuity and constant-contact
pressure, $C_{ja}=I_{e_j+e_a}[K_1]$ for affine pressure and the direct
Laplacian $L_\alpha=I_\alpha[W_{rr}]-(d-1)I_\alpha[K_1]$ for initial
viscosity. For each give equation, sign, units, kernel and support, measure,
frame and index, in terms of ambient dimension $d$ and
[unit support](docs/derivations/boundary-coupling-integrals.md#evaluate-the-moments-at-unit-support),
and whether a consumer needs it per interaction, per particle, or with
element or body ownership kept until a force or torque is applied. Record it
in the [interaction contract](docs/discretization-interface.md) as a typed
request beside the existing continuity term.
**Acceptance:** the user reviews the contract; G from a triangle and a
directed polygon traces through the continuity and pressure call sites with
the fluid sum and the reaction's ownership identified; the same request
traces through a tetrahedral volume mesh and an oriented triangle boundary
mesh with dimension-appropriate force and torque (three-component torque in
3D) at the same solver call site. This review needs no 3D evaluator.

### 12. Capability contract and setup rejection

Each discretization declares which requested terms, dimensions, kernels
and applicable geometry/support domains it supports. The runner rejects
unsupported requests before the first step. Bodies are rigid, disc radii
are fixed and δ⁺-SPH keeps supports constant, so every current domain is
decided at setup, on the state that takes the first step (after any
checkpoint restore). No run-time check inspects a term's output: the
runner's per-step read covers the maximum speed and the boundary-search
status.
Extend the existing setup chain from the runner through
`requireContinuityWall` to `fluxbridge.require_terms`, rejecting other
schemes before their setup uses the bodies and checking the roster again
after checkpoint restore.
**Acceptance:** an unsupported request fails at setup, before any search
work.

### 13–14. Read-only boundary evaluation

The caller and evaluator phases form one step. Review the analytic terms
and their assembled physical outputs together on registered cases before
proceeding to solver activation.

#### 13. Read-only term callers in the warpSPH operations

Each operation that will consume a boundary term gets its caller now, in its
own module, working through the rows of the
[δ⁺ wall dependencies](docs/discretization-interface.md#δ-wall-dependencies), declaring the terms it needs and assembling them read-only beside
the sampled output; requests a geometry cannot serve are rejected at setup
(step 12). Start with constant-contact pressure in the δ⁺ pressure-force
module and its element reaction, which uses the existing G; add the element
load section (force and torque per element) with it. The first target is
fixed obstacles in `obstaclePair` (both variants), with the rows and the
shifting sequence recorded in the inventory. Qualify the zero-shift policy
first, then replace it with the qualified normal projection. Use the contact
pressure and atomic load accumulation recorded in the
[term requests](docs/discretization-interface.md#term-requests-plan-step-11).
The contact pressure needs each body's closest point to the query, a
geometric contact quantity of this library: add its evaluator for triangles,
directed polygon edges and discs with the caller.
Bring the measured disc `L_0` into the shared term entry point here for the
artificial mirror-viscosity caller on both `obstaclePair` variants, as
approved on 4 December 2026. The remaining term coverage follows step 14.
**Caller checks:** on registered cases, the closest point matches its exact
closed form for every geometry. Each element's `G` matches Maple on the
same representable inputs, and the step's contribution equals that `G`
contracted with the step's own pair pressure. Per body, the reaction force
and torque about the body centre equal the opposite fluid force and torque
about that centre. For balanced results, check the individual contributions
and the absolute residual against the physical load scale. Sampled-body
results are bitwise unchanged. Element and body loads agree between replay
and eager runs within their summation-order tolerance. Unsupported requests
fail at setup.

#### 14. Geometry evaluators behind the callers

Implement each requested Warp term in geometry order (table below), behind
the shared entry point. Numerical preparation for triangles and directed
polygons proceeds in parallel on the existing geometry and Maple inputs; see
the [parked moment inventory](docs/derivations/parked-moment-portability.md).
Track implementation coverage separately from qualification. Keep missing
and rejected terms visible in the baseline and continue the coverage pass
where qualification fails.

At each geometry milestone, report complete operation throughput for each
implemented operator in million query–element interactions per second,
following the device and precision requirements in [AGENTS.md](AGENTS.md).
Sweep large CUDA batches for throughput, use small batches for latency, and
explain rates below one million/s. Compare retained intermediates with
interaction-local evaluation and bounded recomputation on matched-accuracy
workloads before adoption. Report storage per interaction and applicable
register use, occupancy, spills, local-memory traffic and launch costs.
[Validation and benchmark drivers](docs/validation.md) ·
[Live continuity throughput baseline](../warpSPHDevelopment/curvatureBoundaries/results/continuity-wall/README.md)

**Qualification per term and geometry:** the analytic term matches independent
Maple references on the same representable inputs, and the caller's
physical output passes its caller check above. Run the straight-sided
qualification checks before the exact disc evaluator.

#### Diagnose the solver discrepancies within Steps 13–14

Use the existing callers, saved trajectories and standard replay to compare
physical outputs. Element probes leave the accepted solver update unchanged.
Use ordinary runner configurations for sampled or periodic controls. Keep the
coverage pass moving where a check fails. Record results and full run inputs
under `results/` and bring the findings to the joint review before proposing
a change to the live wall law.
[Confirmed runs, references and missing comparisons](results/solver-case-audit/case-audit.md)

1. **Match the baseline inputs.** Start with the sampled Re = 10 Poiseuille
   run, the walled inviscid Taylor–Green pair and the existing registered
   straight-sided probes. For each replay, capture source revisions, fluid
   initialization, kernel and support, precision, timestep and integration
   stages, wall representation and contour, EOS, viscosity, diffusion,
   shifting and rate corrections, free-surface and contact policies, and
   forcing. Match initial fluid fields and physical sampling times before
   attributing differences to a wall. Record admission failures as such.
   Set comparison tolerances from measurement uncertainty, reference
   resolution or an independently computed scale for the physical output.
2. **Locate the first departure in a straight-sided flow.** Use warpSPH's
   `tgv-wc` for the periodic Taylor–Green control. Tile the same slip cell
   and verify spacing, phase, Mach number, EOS, timestep, bulk operators
   and shift settings against the walled benchmark before comparing.
   Compare velocities, pressure offset and pressure shape, signed wall
   clearance, and energy histories from startup through the first departure.
   Use the saved wall states to replay common stencils and trace the
   terms before integrating them. Account for pressure work, the barotropic
   energy change implied by continuity, diffusion, physical and artificial
   viscosity, shift transport and rate terms, and contact impulse where
   enabled. Use the integrator's stage weights and retain the near-wall and
   interior signals. If the wall-free control shares the defect, trace the
   shared solver terms first. If the error appears only with walls, find the
   first differing stage contribution, test it on a frozen flat support and
   the registered triangle cases, then use the directed-polygon wall probes.
   Keep the constant-pressure tank as a stencil check and the hydrostatic
   tank as the activation gate. Do not introduce a pressure fit to make
   either diagnostic pass.
3. **Check circular wall momentum and load transfer after the straight-sided
   probes.** Recover the historical Taylor–Couette setup and compare archival
   and current profiles at common inputs before calling the difference a
   code regression. Compare one recorded change at a time on matched states.
   Check inner and outer azimuthal and radial profiles and the angular
   momentum budget. Check the reaction torque per wall against the exact
   Couette stress once steady flow is established. On the existing wakes,
   separate pressure and viscous drag, lift and shedding period, startup
   clearance and seam recirculation. Verify the applied force and moment
   using the consumer's stage loads. Record unavailable reaction channels
   as gaps. A measured net force cannot establish a distributed torque.
4. **Check whether the same effects explain the transient benchmarks.**
   Use the matched analytic and sampled Lobovský and sloshing recordings.
   Match the probe, dry-state handling and smoothing before comparing
   pressure peaks, timing and impulse. Report instantaneous volume change
   and its history separately from mass conservation. Use the hump gauge
   elevations and bore arrival to check free-surface kinematics against
   Dal et al. and the lab on the same stations. Where both wall treatments
   miss the physical reference, check shared settings and observation
   methods before attributing extra error to analytic walls. Leave the
   unrun open-channel case and interrupted square sill outside this pass.

Report the first resolved discrepancy, the affected operator or open
dependency, and the control that distinguished it from shared solver error.
Include the raw physical outputs, existing-renderer comparisons, and the
relevant FP32/FP64 CUDA throughput measurements at the geometry milestone.
Use this evidence to decide at review which change, if any, to test next.

**Joint review:** present the implemented and qualified requests with their
assembled read-only outputs, replay comparisons and operation costs. Keep
missing and failed requests visible. Stop for review here before Step 15.

### 15. Activation in a solver

Use the hydrostatic rest checks on the existing planar terms before
qualifying driven or moving-wall cases. Complete the required analytic
primal coverage before solver activation. Include δ⁺ comparisons for
polygon domains alongside the unfinished triangle terms and preserve the
geometry order.

**Acceptance:** make a non-particle body authoritative once every row of
the [δ⁺ wall dependencies](docs/discretization-interface.md#δ-wall-dependencies)
used by the selected solver configuration is covered and qualified, and the
open model choices on those rows are decided by the user, including
the call sites used by alternate stages and finalization. Review the
registered case's physical outputs against the sampled baseline on
matched inputs. Check containment with the no-penetration fallback
disabled, and report the frequency and magnitude of actual corrections
with it enabled. Investigate reproducible crossings as wall-solver
failures before relying on the fallback in a comparison.

#### Hydrostatic rest qualification

Use the open-top tank with periodic horizontal boundaries and a stationary
flat floor. Start the water at rest. Keep the sampled and analytic runs
matched, with gravity as the sole forcing and shifting and the
no-penetration impulse off.

1. **Constant pressure.** On the frozen lattice, impose a positive
   uniform pressure and measure the pressure acceleration alone through
   every floor row, including the periodic seam. Check for zero force with
   equal particle volumes, then compare the sampled and analytic residuals
   using the tank's density weights. Check the fluid and wall contributions
   separately. [Measured gradient sums](maple/67_hydrostatic_floor.mpl)
2. **Hydrostatic rest.** With the hydrostatic pressure profile and gravity,
   check pressure plus gravity, viscosity, continuity and density diffusion
   at the first force evaluation. Compare the row-by-row residuals with the
   sampled control and explain any residual against the hydrostatic
   reference for the configured equation of state. Keep proposed force
   changes read-only until this check passes. [Flat-floor reference](maple/67_hydrostatic_floor.mpl)
3. **Resting trajectory.** After the first force evaluation passes, run
   to $t=2$ through ordinary runner admission and surface detection. Check
   the wetted floor and the free surface classification, pressure profile,
   fluid speed, free-surface motion and floor clearance against the sampled
   control. Use the measured startup residual to interpret any motion.
   [Sampled control](results/step15-periodic-hydrostatic-tank/open-top-sampled/)

After the resting tank passes, use `obstaclePair` and its sampled baseline
to exercise containment in the compact mean-driven periodic box. Compare
the `cylinderWake` element disc and sampled wall in the low-blockage box
with the same freestream seam prescription.
[Scope of the compact comparison](docs/validation.md#obstacle-cases)
· [Freestream cylinder comparison](docs/validation.md#freestream-cylinder-wake)

## Ownership

| Owner | Responsibility |
| --- | --- |
| warpSPHCore | Particle search, adjacency and its sizing conventions, pair operators, kernel definitions and point evaluation, lattice factors, linear algebra, precision, periodic arithmetic and device status conventions. Fluid and sampled-wall neighbours share the existing particle operation. |
| `warpSPHBoundaries.fluxbridge` | Place world elements from the consumer's poses, search particles against elements, evaluate requested analytic terms and geometric contact quantities, and perform shared polynomial and material contractions. Keep formulas in their geometry subfolders and geometry dispatch behind the shared entry point. |
| Existing warpSPH operation modules | Choose analytic terms, supply live fields and body-dependent coefficients, and assemble particle and element results into the operation's physical output. Keep the density, pressure, dissipation, and other numerical policies in their existing owners. |
| warpSPH runner and rigid-body code | Own stage lifetime, acceptance, load reductions by body, integrator weighting, and body motion. |

For each operation the contract records its call site, evaluation frequency
and dependencies; inputs and outputs with units; representation ownership,
counting each body's contribution once; assembly order, summing raw terms
before a normalization that depends on the total and applying body-dependent
coefficients while the body is known; for pressure projection, combining
terms at each operator application and deriving the source, diagonal and
accepted acceleration from the same composed operator; and lifetime, reusing adjacencies and
terms only while their declared inputs are valid and keeping the existing
host-read and CUDA graph rules.

## Geometry milestones for the Warp primal sweep

| Order | Survey result and work at that milestone |
| --- | --- |
| 1. 2D triangles | All specified integrals for the surveyed polynomial kernels and fields have elementary edge primitives. Start with the live continuity gradient for contact pressure and its reaction. Use the term inventory to distinguish parked formulas from operators already exercised through the frontend. [Straight-sided inventory](docs/derivations/triangle-polygon-moments.md#straight-sided-moment-inventory) |
| 2. Directed 2D polygons | Reuse the oriented edge primitives with the polygon’s solid-side convention, including inner loops. Check the same physical outputs and units through the shared assembly. [2D Maple reference](docs/validation.md#maple-reference-for-2d-wall-integrals) |
| 3. 2D discs | Include public analytic Wendland C2 occupancy through the shared frontend. The exact reduction needs at most two incomplete elliptic values, $F,E$, from Carlson $R_F,R_D$, shared across requested moments at each arc endpoint. Start with $G$ on registered geometries including `openFlow`. Check endpoint values and the final arc sum against Maple on the same representable inputs. Every disc term is exact for every radius. Report a request without an exact evaluator as missing at setup. [Exact disc reduction](docs/derivations/disc-moments.md) |
| 4. 3D tetrahedra | Reduce the volume to oriented planar faces, then faces to edges. Ordinary bulk moments, direct viscosity and the assembled Hessian are elementary. A separately requested projected tensor can require a dilogarithm. The same derivation covers planar-faced hexahedra and other closed polyhedra. [Polyhedral derivation](docs/derivations/polyhedral-moments.md) |
| 5. Oriented triangle meshes | Reuse the tetrahedral face evaluator. Closed, outward-oriented shells define a solid by winding. Local surface laws use the candidate face’s orientation and physical area for sidedness, traction and membrane flux. [Mesh orientation and local sidedness](docs/derivations/polyhedral-moments.md#local-sidedness-and-solid-winding) |
| 6. Infinite cylinders | For an ungated off-axis interaction, complete elliptic values $K,E,\Pi$ as needed and one real Appell $F_3$ value per kernel knot suffice for ordinary moments. Separate angular tensors can require two further $F_3$ values in this reduction. Stable bounded-cost evaluation at Core precision remains open. Fixed caps and oblique cuts change the endpoints and have their own derivation. [Infinite-cylinder endpoints](docs/derivations/infinite-cylinder-endpoints.md) · [Caps and one-sided cuts](docs/derivations/capped-cylinder-and-one-sided-moments.md) |
