# ACSPH: remove the remaining 2D restrictions

Status: packages 1–2 are closed in the current fixed-rectangle CPU/CUDA FP32/FP64
domain. The [shifting contract](../docs/fluxbridge-acsph-shifting.md) records the finite
cap maximum, typed Core neighbor-list execution, independent checks, complete
simulations and directly readable cost/storage tables. Package 3 is in progress:
[pressure selectors and wall/contact policies](../docs/fluxbridge-acsph-pressure.md).
All six operator contractions exist. The `i` component is not a standalone
pressure-gradient model; conservative has failed complete-solve qualification
and remains rejected at step entry. Wall-only cavitation also remains rejected:
the earlier local diagonal fails at step 680. The current implicit zero-pressure
switch passes the saved step 680 on CPU/CUDA. Fresh CPU FP32 first caps at
step 1829; its exact CUDA replay fails too. The later solve needs 537 diagnostic
iterations. The applied exact zero-candidate check removes a demonstrated false
stationary iteration, but alone still fails cap400. An unadopted local pressure-mass
prototype reaches the saved solve in 159 CPU/CUDA FP32 iterations and completes a fresh
2000-step CPU run without a cap, max159. The existing contact projection separately
passes the saved solve in 49 CPU/CUDA FP32 iterations and a fresh 2000-step CPU run,
max85. At `nx=272`, 16,000 CUDA FP32 steps of 0.0625 ms reach 1 s with zero
caps and advective CFL 0.162. One centre finishes outside and the final
maximum momentum defect is 2.46 m/s². Wider qualification and physical
assessment remain package 3 work; ordinary wall-only entry remains guarded.
[Impact receipt](../../warpSPHDevelopment/curvatureBoundaries/results/ac-contact-timestep-20261127/README.md)
The pressure contract separates these results. Packages 3–12
are not closed. The
[contact contract and evidence](../docs/fluxbridge-acsph-contacts.md)
record actual gates and limits. The starting
point is the [qualified unshifted C2 tank](../docs/fluxbridge-acsph.md). This continuation
covers its rejected 2D configurations, including moving and periodic walls.
3D is excluded. Warp primals remain first; native and AD keep their later
sweeps in the [main plan](plan-fluxbridge-analytic.md). These packages do not
reopen F1–F6 or declare the unfinished triangle terms complete.

Package 3's six pressure components, contact traces and matching MG/Morris
viscosity consumers pass CPU/CUDA FP32/FP64 operator and accepted-model startup
checks. Geometric/complement Morris no-slip also complete 600 CPU FP32 steps.
Conservative stability and the remaining active-contact combinations stay open.
Wall-only force/continuity share the pressure active set. The earlier smooth
source diagonal missed the discontinuous query-pressure switch at zero. Current
execution resolves that switch analytically and locally, with the explicit RK
base-pressure tensor and no added arrays or launches. Fresh CPU FP32 completes 1828 steps
(max165 iterations), then caps at step1829; CUDA reproduces that saved-step cap.
An isolated long continuation converges only at iteration537. Do not increase
the production cap400 or count that as accepted support. Use the complete-input
single-step replayer for the right-wall-tip slow mode next. Operator checks pass
CPU/CUDA FP32/FP64, including zero gravity and target-specific kernel ownership.
Full current-source FP64 trajectories and the remaining contact qualification
are pending. Wall-only entry remains guarded. The most negative
pressure row did not identify the previous stall; the pressure contract gives
the measured one-sided source rates at the actual worst residual row. Coupled
pressure/velocity and pair-sum clipping candidates failed and were discarded.
The matched-source audit distinguishes correct Git ancestry from the different
numerical model used by the historically qualified dynGPUSPH path. Package 11
remains separate. Package 3 stays open; do not advance package 4.

## Order and completion rules

Work in the numbered order below. Close each package's actual operator and
consumer gates before advancing; a constructor or a removed guard is not a
completed package. Record dependencies explicitly rather than enlarging an
in-progress package. The inventory below is the fixed starting scope.

For each new operation: derive its smallest required term set, implement and
check that operation on CPU FP32, check CUDA FP32, then connect the real solver.
Fix correctness before timing intermediate candidates. Once the package works,
make one FP64 pass and a matched performance/storage comparison. Do not build a
large generic coefficient pack in anticipation of later packages.

Keep analytic runtime integration, ordinary selected precision, the canonical
geometry/request/search interface, shared Core particle CSR/hash, and the
unchanged 1e-5/1e-10 budgets. No quadrature, host numerical fallback, transfers,
paired arithmetic, restored provider bridge or new analytic scratch packs.
Retain only live requested physical outputs; reuse rate/acceleration slots when
lifetimes permit. A neighbor-dependent auxiliary field needs an explicit
lifetime/slot assignment before implementation, not an extra default workspace.

## Implementation packages

| Order | Deliverable | Existing machinery to extend | Completion gate |
|---|---|---|---|
| 1 | Requested contact geometry and wall-support classification | Canonical `contact_device`, polygon edge CSR, existing surface/support moments | Exact distances/normals/features and support flags at faces, corners, ties and outside points; changed-query checks; no default contact arrays for modes that do not consume them. |
| 2 | External Michel shifting with pressure/velocity transport | `shifting/michel.py`, characteristic-velocity Warp kernel, existing W^5 gradient, `shifting/transport.py` and BDF shift-history correction | Analytic wall maximum, tensile gradient, surface projection and remap checked independently; shifted hydrostatic and dam-break runs; constant-field preservation, units and Galilean checks. |
| 3 | All pressure selectors and wall/contact policies | Core `_sums`, AC `wallClosure.py`, package 1 | Independent wall force/divergence/mask tests for every component and policy; algebraic component combinations checked in the complete consumer; complete pseudo-time runs for standalone models and policies; no sampled wall rows. |
| 4 | AC-2 pressure smoothing | Existing `densityOnly` pair formula and G/M wall continuation | Independently correct plain pressure Laplacian, including its nonzero hydrostatic truncation response; explicit negative-control simulation result. |
| 5 | AC-4 pressure smoothing | AC-2 composition in `pressureSmoothing.py`, package 4 | Derive the auxiliary field's wall continuation; validate both passes and composed operator; reuse existing output slots; characterize standalone stability without changing its sign/coefficient. |
| 6 | AC-JST | Existing switch and blend, AC-2L, packages 4–5 | Analytic nonlinear wall sensor, normalization, free-surface selection and both configured blend conventions checked; stable working-variant simulation compared with AC-2L. |
| 7 | Remaining surface detectors, normal sources and calibrated volumes | Existing surface modules, canonical support/cone/G/M outputs and Core normalization | Each detector/source uses its own defined criterion; masks, normals, matrix and physical volume normalization checked separately and together with AC-2L/shifting. |
| 8 | Other kernels and general fixed polygon tanks | Existing four-kernel analytic producers and canonical directed polygons | Cubic/C2/C4/C6 required term matrix; rotated walls, concave loops and holes; no rectangle-specific force/normal assumptions. Missing W^5 cells stay visible and are repaired before their shifting cells are accepted. |
| 9 | Semi-periodic and periodic 2D walls | Existing Core periodic domain, element-image search and spanning-wall rules | Top/bottom channel with one periodic axis, seam crossings and compact obstacle images; no missing/doubled integrals, winding, contacts or shifts. |
| 10 | Moving/rotating 2D bodies | Existing Scene/Body pose and kinematics, device frames, shared body-load reducers | Relative-velocity reflection, accelerating-wall pressure continuation, transformed moments and force/torque/work balance; prescribed translating and rotating body simulations. |
| 11 | Currently unimplemented equation variants and explicit dynGPUSPH model | Existing AC stage/BDF/transport functions and isolated reference implementation | Separate gates for k3, tilde advection, internal shifting and the reference model; no claim that passing the standard ACSPH route accepts these variants. |
| 12 | Reusable full iteration and CUDA graph execution | Existing dual-time map, stream/buffer ownership and graph wrapper | Warmed numerical iteration allocates nothing; graph replay handles changed inputs/geometry with correct invalidation and scalar stopping policy; consolidate the complete supported configuration matrix. |

Packages 4–6 are separate gates. Difficulty deriving JST must not delay the
already independent shifting/contact packages. Packages 9–10 reuse foundation
frame/search work; they do not introduce a second spatial index.

### 1–3: contact, shifting and pressure semantics

Contact geometry is a requested physical result, computed only for its actual
consumers. Distinguish contact (support reaches solid), isolation (no effective
neighbors, accounting for solid coverage), and penetration (signed distance).
Do not use the current diagnostic's 0.5-dx threshold as an algorithmic contact
criterion. Keep deterministic feature ties and handle simultaneous corner
constraints rather than averaging opposing normals into zero.

Michel needs two different wall operations. Its tensile gradient uses existing
G and W^5 gradients with the fluid operator's exact W0 and volume weighting.
Its `U_char` is a maximum over directions, not a volume moment: derive a finite
geometric extremum over support-clipped wall directions using the chosen ghost
velocity law. Reuse closest-feature/edge predicates, evaluate candidates locally
and reduce one scalar maximum. Specify body/feature normal conventions before
porting the historical `wallUChar`; its FP64/provider code is not reusable runtime.
Check pressure and vector-velocity Taylor remaps at the unshifted state and
preserve the distinction between shifting velocity and dt-scaled displacement.

Package 3 includes all six `PressureForceScheme` values: `nonConservative`,
`conservative`, `Antuono`, `i`, `j`, `symmetric`. Derive their wall contractions
from their actual pair weights; constant-density coincidences are not substitutes
for the configured formula. Antuono must consume its real surface/sign mask.

The `i` and `j` selectors also expose algebraic components of the summed
pressure force. In particular, `i` alone cannot respond to neighboring pressure
variation on a complete interior stencil. Its gate is independent component
accuracy and the `i+j=nonConservative` identity in the actual consumer, including
wall terms. It must reject as a standalone incompressible model. A failed
standalone model such as the current conservative solve stays a named rejected
cell; neither correct isolated algebra nor increasing its iteration cap accepts it.

Qualify complete free-slip and no-slip runs, not only their isolated MG operators.
Connect the already derived fixed-C2 Morris/geometric no-slip alternatives as
explicit physical-model choices, reusing the incompressible consumer contractions
and checking the corresponding fluid law and units. Do not silently substitute
one viscosity law for another.

Include `cavitationProjection=wall/contact/vicinity/fluid`, isolated-zero pressure,
edge relaxation `zero/lambda`, bounce targets `position/stage/both` with hard and
ramped variants, and `noPenetrationShift`. Apply unilateral force and divergence
consistently and test approach/separation independently at corners. Translate
sampled proximity/ghost rules into explicitly documented analytic contact laws;
do not create hidden wall particles to keep the old helper callable. Preserve
mutually exclusive edge-relaxation/cavitation settings as invalid combinations.

### 4–6: smoothing formulas and real dependencies

AC-2 is a plain pressure Laplacian; AC-4 applies that operator to its own output
with the existing -h^2 factor. AC-4's auxiliary wall values are not automatically
zero because the wall pressure continuation is affine. Derive the composed
boundary closure first and document the exact model. Assign the inner scalar,
AC-2L result and final blend to existing rate/acceleration/diffusion slots with a
written lifetime diagram; do not retain separate generic gradient/Laplacian packs.

The existing JST sensor is a weighted average of
`abs(p_i-p_j)/max(abs(p_i+p_j),eps)`. Its wall counterpart is nonlinear in the
continued pressure and cannot be reconstructed from G/M alone. First derive and
validate one scalar wall-sensor numerator/denominator for a straight wall,
including pressure-zero lines and the denominator guard. Use exact finite
analytic partitions, not samples or an unbounded special-function series. Then
extend to polygons and blend. A failed analytic derivation is a named package-6
blocker with its precise integral recorded, not permission for a fluid-only sensor.

Source comments and the repository equation inventory describe AC-2 as a negative
control and report standalone AC-4 instability. Reproduce those findings on the
matched workload rather than assuming them as fresh evidence. Correct operators
can be exposed as explicit comparison controls; production stability requires
its own evidence. Do not change coefficients, tolerances or the model to make a
control look like AC-2L. Test `jstUsePrintedMin` separately from the working blend.

### 7–10: remove configuration and geometry special cases

Cover `ColorField`, `ColorFieldGrad`, `Barecasco`, `Maronne`, and the `Native`,
`ColorFieldGrad`, `LambdaGrad`, `Maronne` normal choices where defined by each
detector. Preserve truly invalid detector/source pairs as configuration errors.
Specify continuum counterparts of sampled neighbor counts/means and geometric
occupancy tests; do not silently substitute Barecasco or manufacture wall samples.
Calibrated volumes must apply the same normalization to fluid and wall terms,
including gradient matrices, sensor denominators, pressure and viscosity.

For package 8 audit the complete requested bundle per kernel; raw ordinary
moments alone do not accept powered shifting terms. Reuse the existing polygon
constructor and Green producer. Two-dimensional discs remain in the ordered
geometry sweep after polygons and pending triangle gates; apply this consumer
matrix when their analytic geometry is implemented, without polygon tessellation.

Periodic polygon winding/complements require explicit image ownership; generic
triangle frame support alone does not qualify them. Start with the practically
required spanning top/bottom walls, support below half the periodic extent, and
reuse the existing nearest-image convention. No invented extreme-period cases.
For moving bodies use relative fluid/body velocities, spatially varying rigid
rotation and body acceleration, including its pressure contribution. Extend the
fixed-control adapter to matching typed device gravity/body-force/kinematics
inputs rather than extracting their scalars on the host. Keep moment
components, query derivatives, normals and reactions in consistent frames. Check
geometry/pose/kinematics changes separately; pointer reuse cannot conceal stale
integrals or body forces.

### 11–12: equation extensions and execution

Finish and accept these subpackages individually:

- **k3:** derive the pseudo-time divergence derivative and its wall contribution
  from the equation definition. Inspect the existing optional grad-div pair
  machinery, but do not identify grad-div with a time derivative without proof.
- **Tilde advection:** implement the scalar/vector fluxes in Eqs. 27–31 and their
  wall continuations, with manufactured residual/transport tests and work checks.
- **Internal shifting:** reuse accepted Michel/remap operations inside the
  pseudo-iteration, derive the BDF/history coupling and stopping residual, and
  check that shift convergence is not mistaken for physical convergence.
- **dynGPUSPH:** enumerate the reference model's distinct stage order, surface
  updates, shift history and pressure/bounce laws. Reuse canonical analytic wall
  operations and shared solver components. Remove its host scalar validation,
  widened metrics and sampled closures on the new route. Preserve explicit
  reference semantics; do not silently relabel standard ACSPH as source parity.
  Report selected-type differences against the historical widened arithmetic;
  this cannot be advertised as bitwise arithmetic parity with that old path.

Keep these optional variants off by default. Compare them to their own matched
controls and report adverse stability/conservation results as such.

Package 12 reuses genuinely required physical stage/history tensors with explicit
lifetimes. No per-stage copies of entire moment bundles or new global scratch.
Capture the reusable numerical iteration before attempting whole-step capture;
query refresh, fluid-CSR validity/rebuild and outputs must obey the same graph
contract. Keep convergence/status readback explicit at documented checkpoints;
do not hide synchronization or replace convergence with a fixed iteration count.
Small-batch launch tuning follows correctness and the existing user priority.

## Qualification and reporting

Each package delivers independent operator checks, changed-input/lifetime tests
and a complete relevant simulation. Use hydrostatic balance and manufactured
fields first; then dam-break/sloshing, a periodic channel, and prescribed moving
bodies as applicable. Chaotic particlewise drift remains diagnostic. Report actual
crossings separately from thresholded penetration counts, pressure residuals,
volume/work/energy changes and pseudo-time convergence/caps. A capped solve is
not a converged solve. Do not claim stable production support from an operator
identity or a reference implementation's behavior.

Once correctness passes, publish FP32/FP64 CPU/CUDA matched tables of complete
action and query-refresh rates in million actual interactions/s, stage costs,
launch count, retained/peak bytes, bytes/interaction, registers and compiler
stack/spills. Use a CUDA scaling sweep; do not count three passes as three times
the physical interaction count. Separate executed counter measurements from
static compiler data and flag unavailable hardware counters. Explain submillion
rates; defer Warp CPU tuning to native multicore. Compare compute-bound FP64
against the device's 1/64 peak ratio without imposing it on mixed pipelines.

Keep current status in this plan and the [ACSPH contract](../docs/fluxbridge-acsph.md),
with a short HANDOFF link. Exact sources, commands, receipts, failed candidates
and detailed experiments stay in the external development archive. Remove each
rejection only after its named gate passes. Do not grow an unlisted remainder:
record any newly discovered dependency against the package that consumes it.

## Source map

Paths below are in the sibling `warpSPH` repository unless linked otherwise:

- `modules/artificialCompressible/{fluxbridgeStep,pressureSmoothing,wallClosure,dualTime,wp_residual}.py` under `src/warpSPH/`.
- `src/warpSPH/modules/shifting/{michel,wp_michelUChar,transport,wrapper}.py`;
  `analyticBoundary/{shifting,fluxbridgeDevice}.py` provides the current wall hooks.
- `src/warpSPH/configurations/artificialCompressible.py`,
  `moduleConfigurations/surfaceDetection.py`, and `src/warpSPH/enumTypes.py`.
- `src/warpSPH/modules/artificialCompressible/{dyngpusphReference,dyngpusphOperators}.py`
  and `referenceExecution/` define the distinct comparison model.
- `docs/acsph/PAPER_EQUATIONS.md` records the equation inventory and existing
  model cautions; verify the referenced source before deriving new terms.
- Canonical [polygon](../docs/derivations/fluxbridge-polygon-domain.md),
  [frames/periodic walls](../docs/fluxbridge-frames.md), [search](../docs/fluxbridge-search.md)
  and [storage/execution](../docs/fluxbridge-execution.md) contracts supply shared foundations.
