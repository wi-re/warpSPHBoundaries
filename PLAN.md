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

Steps 1–12 are implemented. Qualification of steps 13–14 remains open.
Element-only runs execute wall assembly. Mixed rosters use sampled walls
and observe the element contributions. Matched tank diagnostics, containment
and driven-flow qualification remain open before step 15.
[Case audit](results/solver-case-audit/case-audit.md)

Test audit cleanup awaits review. Keep the current projected-affine
triangle evaluator. The streamed recurrence remains experimental given
its measured CUDA cost. The C4 rim checks still fail in FP32 and FP64.
The significance of these local errors for solver use remains open.
Gauss coverage remains sampled.
[Test audit](results/test-repair-20261217/README.md) ·
[Streamed derivation](docs/derivations/triangle-polygon-moments.md#streamed-pole-moments-on-the-short-interval) ·
[Projected recurrence investigation](results/projected-recurrence-20261217/README.md)

Exposed free-surface qualification, the solver and Core inventory, and the
3D cylinder case remain open.
[Earlier analytic review](results/consolidation-20261217/README.md) ·
[Published studies](../warpSPHCases/docs/PAPER_REPRODUCTIONS.md#executable-studies) ·
[Experimental scripts](experimental/README.md)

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
6. **Exact boundary terms and independent special functions.** Review
   each item separately. Keep the exact kernel polynomials, finite
   contractions and Carlson reductions. Reject any substitution for
   the physical geometry. Match independent Maple on the same
   representable inputs and measure FP32 and FP64 CUDA scaling.
   1. **Disc gradient.** Use the factored arc flux for all radii. Verify
      signed discs and the one-support obstacle in `openFlow` through
      setup and the continuity and pressure callers.
      [Gradient evidence](results/disc-exact-gradient-20261215/)
   2. **Disc affine trace.** Check the two principal components of
      `C − λI` against exact area moments for centred, nearly centred,
      contained, intersecting and exterior-solid configurations. The
      surface detector must share the Carlson endpoint across occupancy,
      cover and trace. Check the step 13 assembly independently.
      Preserve the whole-arc half-width when the two radii round together.
      Check the joint covariance on the filled disc and the exterior trace
      in the Couette cavity. Bound the [Carlson tail](docs/derivations/disc-wendland6.md)
      for every retained moment coefficient. The independent detector check
      compares the live disc covariance increment against Maple on the
      registered `obstaclePair` case with Barecasco active.
      [Live covariance test](tests/test_wall_occupancy.py) ·
      [Earlier trace evidence](results/disc-affine-trace-20261216/) ·
      [Maple evidence](results/arc-tail-reference-20261217/README.md) ·
      [Runtime checks and CUDA scaling](results/arc-tail-runtime-20261217/README.md)
   3. **Straight-edge tensile gradient, triangles then polygons.** Keep
      positive Bernstein contractions over the physical interval. Count
      work per clipped edge and per triangle. Share each distinct endpoint
      once. Wall seeds must have short bounded cost, without artificial
      subdivision or the general Gauss evaluator's long series. The
      [Euler reduction](docs/derivations/triangle-polygon-moments.md#fifth-power-trace-on-a-clipped-line)
      uses two twelve-stage fractions per seed pair, at most two pairs per
      clipped edge and six per triangle. Retain the transition checks and
      isolate the FP64 cost of the shared dispatch. The sparse FP64 triangle
      action measured below 1 M active query–element interactions per second.
      [Maple 72](maple/72_triangle_tensile_shift.mpl) ·
      [Transition checks](results/tensile-check-20261217/README.md) ·
      [Work counts and CUDA scaling](results/tensile-edge-work-20261217/README.md) ·
      [CUDA dispatch controls](results/tensile-dispatch-20261217/README.md)
   4. **Disc tensile gradient.** Qualify the exact C2 and C4 fifth powers
      using the shared Carlson measure. The final weighted polynomials
      have degrees 27 and 42. Check signed `obstaclePair` discs, contact,
      both tangencies and $R<h$. The shared Carlson update improved matched
      CUDA throughput. Sparse FP64 disc tensile still runs below 1 M active
      query–element interactions per second. [Maple 73](maple/73_disc_tensile_shift.mpl) ·
      [Physical checks](results/disc-tensile-check-20261217/README.md) ·
      [Dispatch and row layout](results/disc-tensile-perf-20261217/README.md) ·
      [Carlson update and measurements](results/disc-tensile-work-20261217/README.md) ·
      [Measurements](results/disc-tensile-20261216/README.md)
   5. **Special-function library.** Qualify the Carlson and Legendre
      functions on their stated charts and the general real Gauss function
      independently. The per-chart allowance of 128 FP32 or 256 FP64
      iterations applies only to standalone `hyp2f1`. It never extends
      to calls made by wall terms. [Maple 75](maple/75_reciprocal_gamma.mpl)
      derives the reciprocal gamma coefficients and estimates truncation.
      Check arithmetic error separately. Use geometric tail bounds for
      the series and a terminal bracket for the Gauss fraction. Term mass
      screens cancellation. Luke's recurrence was removed because rounded
      stationarity and observed contraction ratios supplied only a heuristic
      remainder estimate.

      The Gauss target is $|a|,|b|,|c|\le2$ and terminating
      $F(-m,b;c;z)$ for $m\le16$, $|b|,|c|\le2$, on the real branch
      with $\kappa\le64$ and the [stated output range](docs/derivations/gauss-hypergeometric.md).
      Require a finite value throughout that domain and for the former
      wall parameter families retained as library regressions. Check every
      finite result against $64u|F|(1+\kappa)$, including outside the box.
      Report unresolved inputs by region.
      Check poles, limits, transitions and near-integer gaps on CPU and
      CUDA. Continuous-domain qualification remains open.
      [Carlson and Legendre](results/elliptic-qualification-20261217/README.md) ·
      [Gauss checks and CUDA scaling](results/gauss-remainder-20261217/README.md)
      Defer Appell, Lauricella and dilogarithm work to the 3D milestones.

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
   The 3D cylinder and polyhedral prototypes, their check drivers,
   offline references and necessary 2D helpers live in `experimental/`.
   The tank fixture lives in `tests/`. Keep source and tests independent
   of both driver directories. Verify the installed wheel, prototype imports,
   local documentation links and CUDA tank checks in both precisions.
   [Separation evidence](results/cleanup-stage7/README.md) ·
   [Package](results/cleanup7-package-20261217/README.md) ·
   [Drivers and links](results/cleanup7-prototypes-20261217/README.md) ·
   [Tank checks](results/cleanup7-tank-20261217/README.md) ·
   [Consolidated checks](results/consolidation-20261217/README.md)

## Compressible branch review

**Integration, 27 December.** The user requested merging the opt-in wall
work through dev into main with the paired solver and Core revisions.
Sampled walls remain the default. Physical qualification remains open.

**Merge criterion, 26 December.** The 2D Sod case accepts one isolated
strictly convex polygon. All seven reflected schemes ran the wedge.
CRKSPH ran sampled and reflected walls on the wedge and pentagon.
Setup rejects overlaps and concavity. A narrow gap can still exclude
required donors. Containment and cost remain open. Defer 3D.
[Polygon comparisons](results/crk-polygons-20261226/comparison.md) ·
[Derivation](docs/derivations/crk-planar-live.md#convex-polygon-obstacles)

**Current coverage, 26 December.** CompSPH, Monaghan, pressure-energy
PESPH, standard GSPH, MFM and MFV ran the reflected compression, impact
and moving-disc examples. The authorized linked Core worktree exposes
raw meshless moments before inversion. Wall physics stays in the solver.
In periodic gas the effective faces lose local pressure balance near
the shock. The kinetic deficit is mostly behind the front. Flat-wall
balance, containment and FP64 disc gradient cost remain open.
[Gas-only diagnosis](results/meshless-gas-20261226/comparison.md) ·
[Dynamics and synchronized videos](results/meshless-dynamics-20261226/comparison.md) ·
[SPH](results/compressible-walls-20261226/comparison.md) ·
[MFM and MFV](results/meshless-walls-20261226/comparison.md) ·
[Derivation](docs/derivations/crk-applications.md#meshless-finite-mass-and-finite-volume)

**Scope.** Evaluate analytic walls with conventional CRKSPH. Keep
the same gas volume, density, EOS, pair force and compatible work
laws everywhere. No proximity switch or replacement gas scheme.
Use matched controls to separate wall errors from inherited fluid
errors. Record the latter without making their repair a wall task.

**CRKSPH area trial.** Using the gas fit's area in all reflected 2D
tractions removed observed outer-box exits in the Sod runs. Obstacle
penetration increased, including passage across a pentagon corner.
Halving the timestep left that depth nearly unchanged. Moving-disc
work closes. The CUDA FP32 bow-shock side torque fails its independent
check. The fine sampled failure and nose-pressure convergence remain
open. The fitted area remains specific to opt-in reflected 2D CRKSPH.
[Results and videos](results/crk-sidewalls-20261226/matched.md) ·
[Original applications](results/crk-applications-20261226/comparison.md) ·
[Wake and blast](docs/derivations/crk-wake-work.md)

**Wall crossing.** A real gas particle centre passes from the gas side
or the surface into the solid. Use the physical surface at the same
time as the particle for both sampled and analytic walls. The signed
gap is positive in gas. Zero is contact. A change from a nonnegative
gap to a negative gap is a crossing. Kernel overlap alone is normal.
For Sedov use `min(1 - abs(x), 1 - abs(y))`. For the disc use
`norm(x - centre(t)) - radius`. Count each penetrating gas particle
once per check. Report the first observed negative gap, particle ID,
time and depth separately for trial stages and accepted states.
A rejected midpoint is a trial penetration. Discrete observations
alone do not establish the exact crossing time.

The [continuous solid](docs/derivations/crk-live.md) loses equilibrium
in the stationary box. The [reflected gas experiment](docs/derivations/crk-reflected-live.md)
approved on 22 December brings drift close to sampled levels and
retains compatible work. Load concentration, cost and a shock overshoot
at the initial mass jump remain. Keep sampled defaults.
[Initial force split](results/crk-rest-20261222/README.md) ·
[Stationary comparisons](results/crk-reflected-20261222/README.md)

The approved [1D piston comparison](docs/derivations/crk-piston.md)
closes against measured work in both directions. Small startup gaps,
concentrated loads and local entropy decreases remain.
[Piston measurements](results/crk-piston-20261222/README.md) ·
[Disc search and force derivation](docs/derivations/crk-disc-reach.md).
The [2D trial](docs/derivations/crk-planar-live.md) preserves the
pre-contact work balance. The Mach-three disc crosses resting gas in
the first midpoint. The Sedov box crosses at shock arrival.
[2D evidence](results/crk-bow-20261222/README.md)

The [discrete pressure analysis](docs/derivations/crk-planar-compatibility.md)
gives an aligned flat construction. The registered disc retains a
constant-pressure gas torque. The gas areas preclude exact affine
response everywhere with the physical wall load. Prioritize
constant-pressure equilibrium, conservative traction and compatible
work. Measure affine errors. The [1D face shares](docs/derivations/crk-support-crossings.md)
can jump at support crossings. Containment remains open. Preserve
sampled defaults and the main geometry order. The extension order above supersedes the earlier scheme exclusions.
[Pressure checks](results/crk-pressure-20261225/README.md)

The [interval integrals](docs/derivations/crk-intervals.md),
[pressure constraints](maple/82_crk_pressure_compatibility.mpl),
[weak pressure and work comparison](docs/derivations/weak-traction-review.md)
and [adaptive replay](docs/derivations/crk-adaptive-replay.md) give the
basis for the experiment.

## Order of work

Each step requires its acceptance criteria, passing tests and review.
Follow `AGENTS.md` for when to pause for user review.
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
   Use the constant-pressure tank to check the stencil and the hydrostatic
   tank to diagnose the discrete startup acceleration. Do not introduce a
   pressure fit to change either diagnostic.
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

Use the matched tank diagnostics on the existing planar terms before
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

<a id="hydrostatic-rest-qualification"></a>

#### Tank diagnostics and trajectory comparison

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
2. **Hydrostatic startup.** With the hydrostatic pressure profile and
   gravity, record the net acceleration at the first force evaluation.
   Compare it row by row with the sampled control in physical units and
   use the pressure, gravity and viscosity contributions, continuity and
   density diffusion to explain the departure from the hydrostatic
   reference for the configured equation of state. Use the acceleration
   as a diagnostic of startup motion from the discrete initial state.
   [Flat-floor reference](maple/67_hydrostatic_floor.mpl)
3. **Trajectory.** Run to $t=2$ through ordinary runner admission and
   surface detection. Check the wetted floor and the free surface
   classification, pressure profile, fluid speed, free-surface motion and
   floor clearance against the sampled control. Use the measured startup
   acceleration to interpret the motion.
   [Sampled control](results/step15-periodic-hydrostatic-tank/open-top-sampled/)

After the tank comparisons, use `obstaclePair` and its sampled baseline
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
