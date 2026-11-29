# ACSPH pressure selectors and contact policies

This document records the package-3 pressure investigation. ACSPH solver
stability remains open and is deferred in the [root plan](../PLAN.md).
The captured failures and source revisions are in the
[pressure-policy archive](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-ac-pressure-policies-20261120/README.md).
The replay and diagnostic drivers cited below are available at Git tag
`pre-cleanup-20261128`.

## Actual pair weights

The source of the six selectors is warpSPH's
`modules/pressure/_warp_surfaceAware.py`, also used by AC's `_sums`.
All return acceleration `-sum_j V_j P_ij grad_i W_ij / rho_i`.
The selector named `symmetric` here is not Core's separate
`GradientScheme.Symmetric` operator. Preserve the configured expression:

| Selector | Actual `P_ij` | Wall coefficient b | Wall coefficient c |
|---|---|---:|---:|
| nonConservative | p_j+p_i | 2 | 1 |
| conservative | p_j−p_i | 0 | 1 |
| Antuono | p_j+p_i if p_i≥0 or mask_i=1; otherwise p_j−p_i | 2 or 0 | 1 |
| i | p_i | 1 | 0 |
| j | p_j | 1 | 1 |
| symmetric | rho_j (p_j/rho_j²+p_i/rho_i²) | rho0/rho_i²+1/rho0 | 1/rho0 |

For the current fixed wall, `rho_wall=rho0`, `p_wall=p_i+rho0 g.z` and
`A=rho0 M g`, so its signed pressure acceleration is
`-mu/rho_i (b p_i G+c A)`. This uses the existing G/M integrals; it adds no
requests or moment storage. Antuono reads the actual bool/int32 surface field.
Refreshed stage detection supplies that stage's mask, rather than retaining the
previous real-step classification. Configuration changes select the current
pair weight without invalidating geometry or reallocating outputs.

Do not infer dimensional equivalence between the configured selectors. In
particular, the density-scaled `symmetric` expression is preserved exactly,
including the library's final division by rho_i. Varying densities and rho0≠1
are required checks; unit-density coincidences cannot establish equivalence.

All six individual operators have independent wall-area/fluid-pair checks.
Complete three-step startup solves converge for nonConservative, Antuono, j
and symmetric in CPU/CUDA FP32, with both slip laws. This is startup coverage,
not impact or full package qualification. Conservative fails every
400-iteration cap on that workload and rejects at full-step entry. The `i`
component also rejects as a standalone model. Both remain available as
individual algebraic operators. The reproducible simulation driver
has an explicit `--compare-unqualified-selector` diagnostic override of that
guard; it changes no numerical kernel or other model guard.

The i term has no response to neighboring pressures: on a complete interior
stencil its geometry sum vanishes, leaving no pressure-gradient force. It is
useful as a contribution in a linear decomposition, not evidence of a complete
incompressible pressure model. The conservative wall continuation cancels the
query-pressure constant, so changing the wall-adjacent pressure offset does not
change its wall force. Neither failed solve is accepted by changing tolerance,
the cap, viscosity or the pair formula. The component gate checks
`i+j=nonConservative` in the actual fluid-plus-wall residual, with varied density,
pressure, geometry and masks. The full solver uses the summed force. Requiring
the query-only component to solve an incompressible problem by itself was an
incorrect acceptance condition, corrected in the package plan.

## Analytic contact laws

`contact` projects pressure on rows whose support has positive solid overlap.
`vicinity` projects the dilated surface set plus truly isolated rows. `fluid`
projects every fluid row. `isolatedZeroPressure` sets pressure to zero only when
there is neither an effective fluid neighbor nor positive solid coverage. A
lone wall-supported row is a contact, not an isolated droplet. These policies
request package 1's real support result; ordinary signed runs retain none of
its contact arrays. Projection is reapplied at the existing stage/iteration
checkpoints.

Bounce evaluates the four directed face constraints with the original stage
velocity. Each approaching face contributes its own normal reversal; corner
normals are not averaged. The current fixed-rectangle law uses `abs(d_e)` and
`distance*dx`, a hard switch or the existing C2 quintic ramp. Position/stage/both
retain their original dual-time meanings. The resulting stage velocity is a
live physical field, allocated as in the existing solver; it is not analytic
scratch or whole-iteration allocation acceptance.

The no-penetration safeguard uses the existing law
`delta_v=-[3-4 clamp(1/2+d_e/dx,1/4,1)] min(v.n_e,0) n_e`
for each face with `d_e<dx/4` and solid overlap. It enters body acceleration as
`delta_v/dt`, separately from external Michel displacement. Its temporary
velocity correction uses the acceleration slot, which body-force assembly
consumes before the residual reuses it. No contact or per-face pack is retained.

## Positive wall pressure

Wall-only cavitation must integrate `max(p_i+rho0 g.z,0)` over solid volume;
clamping just p_i is a different force. The finite analytic construction clips
each directed segment by that affine inequality and adds its pressure-zero
segment. The original Green edge primitive, coefficients and requested G/M
routes are borrowed. A support-containing square supplies the full positive
half-plane; subtracting the clipped convex fluid polygon gives the positive
solid contribution. All clipped endpoints and sums are local. There is no new
profile, polygon, moment, translation or global workspace allocation.

The pressure plane supplies its signed distance directly. Re-crossing rounded
collinear endpoints at p_i=0 can invent a tiny nonzero distance and a false
half-turn in the angular primitive. Using the known plane distance removes this
error without promotion, paired arithmetic or a numerical fallback.

The implementation is internal to the fixed C2 rectangle consumer; it does not
accept concave/hole clipping or other kernels. Its independent polar oracle
checks both the pressure integral and active-region gradient, including corners,
boundary/outside queries, zero gravity and scales .7/1/2. Quadrature remains
validation-only. Force and continuity share the same six live G/M moments.

The matching continuity coefficient is
`C=H(p_i)G+integral_solid,positive grad_i W`. The raw operator selects `H(0)=0`;
the implicit iteration completes its nonsmooth zero-pressure graph as described below.
The wall pressure rate uses `beta_i^2 rho_i mu v_i.C` for both approach and
opening. Fully positive pressure recovers the signed reflected-wall law `C=2G`;
at zero gravity, nonpositive pressure releases the wall contribution. The old
velocity-direction clamp did not match the force's pressure active set and
prevented pressure release during opening. A zero-gravity work identity checks
the matching force/rate signs, density factors and inactive pressure convention.

Pressure-active coupling alone still stalls the dam release at step 21, in both
precisions. At the actual failed state the local pressure-source derivative is
about `-22210.94 s^-1`; this is close to the midpoint iteration's stiff response.
The analytic pressure-zero-chord integral now supplies that derivative locally.
`acParams.wallPressureImplicit=True` now treats its negative part and the
query-pressure switch implicitly in the existing RK pressure slope. The stage
receives the existing RK base-pressure tensor explicitly. At zero pressure the
contact equation uses `H(0) in [0,1]`; this is a declared interval inclusion,
replacing the old single-valued inactive convention. There is no smoothing
parameter, pressure predictor, global pressure clamp or retained active-fraction
field. Nonzero-pressure steady equations and the pressure force are unchanged.
The -6 stopping target and 400-iteration cap remain unchanged.
`spatialResidual(..., pressure_step=0)` returns the raw `H(0)=0` representative;
final-equation diagnostics also report distance to the zero-pressure interval.
Wall-only complete-solver entry remains guarded during qualification.

The chord uses finite polynomial/log antiderivatives, with a collected
half-angle cap chart to avoid FP32 cancellation. It adds no moment columns,
profile tables, global intermediates, physical output arrays or launches.
The local diagonal is consumed in the resident thread. See the
[derivation and coefficient bounds](derivations/fluxbridge-ac-pressure-coupling.md).

### Initial conditions and corner diagnosis

The comparison driver now defaults ACSPH to a continuum dam-release pressure
field, with zero pressure on both exposed faces. `--initial-pressure zero`
reproduces the former startup. `--initial-pressure hydrostatic` changes pressure
only; `--hydrostatic` also fills the tank width. The hydrostatic surface is the
prescribed fill plane, rather than the highest particle centre (a half-cell bias).
The [initial-data derivation](derivations/fluxbridge-ac-initial-pressure.md)
specifies the mixed boundary problem and finite-series convergence check.
This diagnostic initial-data expansion is outside boundary integration; no
production force, divergence, precision or stopping law changes.

The tank is a sharp rectangle in both the SDF and FluxBridge, with no geometric
fillet. The first nx24 particle row has dx/2 clearance on each adjoining wall.
The old explosive growth began at the wall/free-surface contact, not a rounded
bottom corner. Its initial-condition controls and spatial traces are retained
as [historical failure evidence](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-ac-pressure-policies-20261120/startup-initial-conditions/README.md).
The [pressure-active baseline](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-ac-pressure-policies-20261120/pressure-active-coupling/README.md)
separates the repaired opening law from the later stiff-source stall.

Contact-point pressure gathers, their volume-weighted transpose and matching
smoothing closures were investigated. They did not pass the complete balanced
pool/dam-release gates and have been removed from AC production. No extra
contact-pressure model, pressure predictor or scratch buffer remains from
those experiments. The adopted formulation keeps the self-affine pressure
continuation and repairs its shared active set and pseudo-time source treatment.

### Predecessor source-only diagonal controls

At nx24, dt=.0005, CFLtau=.5, unchanged cap 400 and target -6:

| Control | Result |
|---|---|
| Pressure-active coupling, local source treatment disabled | First cap step 21, residual -5.03317 |
| Local source treatment, CPU FP32/FP64 | 600 steps to t=.3; maximum 83 iterations; all stopping residuals below -6 |
| Local source treatment, CPU FP32 no-slip | 600 steps; maximum 83 iterations |
| Balanced pool, CPU FP32 | 60 steps; maximum 236 iterations; final vmax .038776 (signed control .038749) |
| Extended CUDA FP32 | First cap step 680, t=.34; residual -5.59307 |
| Extended CUDA FP64 | First cap step 680, t=.34; residual -5.63799 |

### Current zero-pressure switch repair

The -102.7 pressure minimum was not the row preventing convergence. The worst
position-residual row is particle 7, near `(-.660126,-.916196)`, which repeatedly
crosses zero pressure. Independent frozen-state evaluation gives pressure-rate
limits +95439.57 below zero and -47791.34 above it (pressure units/s). Selecting
`H(0)=0` explicitly leaves no stationary value between these limits. The local
implicit graph solve resolves this jump using a finite scalar branch calculation.
The [derivation](derivations/fluxbridge-ac-pressure-coupling.md) states the stage
base, graph and solution. Further qualification results are recorded in the
[matched-source and switch archive](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-ac-matched-switch-20261120T201713Z/README.md).

The switch treatment completes 1828 fresh CPU FP32 steps (maximum 165
iterations), then caps at step 1829, t=.9145, with residual -5.266539. The same
captured step on CUDA caps at -5.266443. The original step-680 input now passes
on CPU and CUDA. At the later failure, the worst row is particle 31 at the
right-wall jet tip, with five support neighbors; pressure falls from 7.779 to
-10309.9 in that solve. Its maximum reconstruction condition is not singular
(the whole-state maximum is 3.602). This is a different failure from the
zero-pressure switch.

An isolated continuation reaches -6 at iteration 537 with pmin -10420 and
vmax 5.0374: a slow-convergence control, not accepted support at cap 400.
Signed pressure converges on the same input in 55 iterations. Halving dtau
with beta/diffusion held fixed still caps; the historical query-gradient wall
closure and fully inactive-wall smoothing probes also fail. None was adopted.
Production cap and tolerances stay unchanged. The archived
`scripts/bench/fluxbridge_ac_replay.py` replayed a complete captured step without its trajectory;
its diagnostic cap override did not qualify cap 400.
Full current-source FP64 trajectories and the remaining contact matrix remain
open. The existing ordinary wall-only guard remains in place.

The zero-candidate test now evaluates the continued wall susceptibility at
zero itself. Extrapolating from a wholly released midpoint can otherwise
invent a stationary iteration: the captured diagnostic had base pressure 0,
midpoint pressure -8.8023, a true continuity-inclusion error 6.2625/s and
momentum error 18.615m/s². One exact candidate evaluation and finite secant
retry reject that false root. The independent straight-wall regression fails
on the saved predecessor and passes after the correction, without changing
force, precision, buffers, launches or budgets. This correction alone still
caps on the saved step 1829 at -5.266597; it addresses the false root rather
than accelerating the weak mode.

The archived `scripts/bench/fluxbridge_ac_frozen_mode.py` independently assembled the actual
state's frozen pressure/velocity tangent, including its smoothing taper.
It predicts a slow-mode multiplier 0.987975 versus the replay's 0.987737,
concentrated on rows 31/39/47. Position feedback and viscosity are explicitly
omitted; angular-order 96→192 changes that multiplier by 2.5e-15.
The earlier untapered 0.987714 calculation is superseded as a matched reference.

An **external, unadopted** local pressure-mass prototype accumulates the
acoustic self-coupling in the existing pair loop and rescales the complete
pressure equation only on fully released rows. It uses the actual BDF
momentum diagonal, changes no steady equation or force, and retains no new
array. Together with the exact zero-candidate correction it solves the saved
step 1829 in 159 CPU FP32 iterations at -6.026849. A fresh CPU trajectory
completes 2000 steps to 1s with no cap and maximum 159 iterations; step 1829
in that trajectory needs 51. These are different inputs and must not be mixed.
The maximum crossing is 0.15213 particle spacings; the existing diagnostic
counts crossings only above 0.5 spacings. This is not strict containment.
Saved-step final true continuity-inclusion and momentum maxima improve from
0.011414/s and 1.1675m/s² (537-iteration predecessor) to 0.0029533/s and
0.70874m/s² (159-iteration prototype). These are measured equation defects,
not new tolerances. The pressure minimum remains about -10445, so faster
iteration does not establish the model's physical adequacy. The same saved step
passes CUDA FP32 in 159 iterations at -6.026847; the earlier step 680 passes in
68. Full GPU trajectories, the wider contact/precision matrix and cost remain
qualification work before adoption.

The existing, explicitly selected `contact` projection is a separate physical
control: pressure is nonnegative only on rows whose support overlaps solid.
It solves the saved input in 49 CPU/CUDA FP32 iterations, with pmin=0,
pmax=163.806 and vmax=9.68077m/s. A fresh current-production CPU FP32 run
completes 2000 steps to 1s, no cap, maximum 85 iterations. At 1s its projected
pressure-constraint defect is 2.84963e-6/s and momentum defect .00342095m/s²;
pressure range is [0,26.8213]. The diagnostic now checks the correct one-sided
condition at projected zeros (`rate<=0`), separately from the wall-only interval.
Maximum crossing is .202266 particle spacings, below the existing .5dx counting
threshold but nonzero. This is a promising existing model, not a silent
replacement for wall-only clipping or completed GPU/FP64 impact qualification.
The [wall-tip investigation](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-ac-wall-tip-mode-20261120T211805Z/README.md)
pins exact sources, failed controls, full residuals and reproduction commands.

A higher-resolution diagnostic runs the same contact preset on CUDA FP32 with
16,471 particles (`nx=272`), 8,000 fixed 0.125ms steps to 1s. No solve hits the
400-iteration cap; maximum iteration count is 71. Final paired fraction falls
from 14.0625% to 5.16697%, using the existing nearest-distance/median-distance
threshold of .5. Maximum crossing falls from .202266dx (16.8555mm) to
.101068dx (.743151mm); one particle centre remains outside at the final frame
in each run. This demonstrates a useful visual refinement, not impact
qualification. Peak speed 14.2576m/s gives advective CFL .324377, above the
configured .2 target. At 1s, momentum defects are 9.40117m/s² maximum and
.0780652m/s² RMS; pressure-constraint defects are .0519920/s maximum and
.000439993/s RMS. The global stopping test passes despite these local outliers.
Its `1/N` normalization permits an 11.3437-fold larger RMS velocity residual
at equal reference speed for this particle-count change. The preset also makes
viscosity proportional to spacing: nu changes from .0267055 to .00235637m²/s.
CPU/CUDA order, time step and lattice-aligned wall extent also differ. The
[resolution archive](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-ac-contact-resolution-20261120T220059Z/README.md)
contains the video, all frames, matched-time raw checks and exact unchanged
runtime-source hashes. Shifting stays off; no numerical kernel is changed.

The 27 November CUDA FP32 run at the same resolution used 16,000 steps of
0.0625 ms and completed one second with zero caps, a maximum of 71 pressure
iterations and peak advective CFL 0.162004. At one second the maximum
pressure-constraint defect was .00545899/s and the maximum momentum defect
was 2.45876 m/s². The maximum momentum defect increased at .0105, .34 and
.9145 s relative to the archived 0.125 ms run. Peak crossing increased to
.186500dx (1.371 mm), with one centre outside at the final readback.
The earlier run used a different source snapshot. The
[timestep comparison](../../warpSPHDevelopment/curvatureBoundaries/results/ac-contact-timestep-20261127/README.md)
records the source differences and all matched samples. This contact preset
passes the cap and advective CFL checks. Local equilibrium, containment and
broader pressure-policy qualification remain open.

The earlier switch inventory below predates the exact zero-candidate correction;
its CPU checks have been rerun. The new candidate regression passes CPU FP32/FP64
and CUDA FP32 (9.39e-8 FP32 scaled error on both devices). Its FP64 CUDA check
awaits the consolidated pass after FP32 outliers; old receipts do not qualify it.

| Earlier implicit graph check | CPU | CUDA | Budget |
|---|---:|---:|---:|
| FP32 maximum scaled residual | 4.48e-7 | 4.05e-7 | 1e-5 |
| FP64 maximum scaled residual | 2.38e-14 | 1.04e-14 | 1e-10 |

These checks include zero gravity, changed RK base pressures, force preservation,
reused outputs and zero analytic scratch. CPU→CUDA→CPU execution also passes:
the resident factory now owns separate Kernel objects per execution target,
avoiding a stale CPU entry symbol after a CUDA compilation. This changes only
static compilation ownership, with no extra launch or numerical storage.

### Matched implementation provenance

The active warpSPH branch is `codex/analytic-boundary-ad`, HEAD `de1ad655`, with
matched ancestor `a271a5bf` from `codex/acsph-newmark`. Committed ACSPH solver
files match that ancestor; the dirty FluxBridge changes were preserved. Current
FluxBridge uses `referenceModel='none'`. Historical restored-source qualification
uses `dyngpusph-static-2d`, rejects cavitation policies, and has different RK,
startup, acoustic damping and Shepard wall closure. It remains package 11.
No checkout or numerical model switch was made. The
[external audit](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-ac-matched-switch-20261120T201713Z/README.md)
pins branches, sources, qualified r2/source-counts receipts and matched controls.
On the same failed input, source warm-up/point-implicit placement still cap,
while signed pressure converges. The independent AC-2L matrix has no growing
mode beyond roundoff; reconstruction's maximum condition is 1.797. These isolate
the observed switch failure, without establishing general ACSPH stability.

Independent final chord errors are at most 2.49e-6 FP32 /9.43e-15 FP64 on
CPU/CUDA. The actual stiff-source pressure-rate test passes at 2.03e-6 FP32 /
3.45e-14 FP64, with unchanged1e-5/1e-10 budgets and reusable outputs.
CPU FP32 step 600 raw modified continuity is 8.51e-5/s and momentum residual is about
.00510m/s²; raw diagnostics use pressure_step=0 rather than the smaller
preconditioned slope. These are measured physical residuals, not new tolerances.

The earlier source-only diagonal (before this switch repair) measured 7458M fluid-plus-wall
interactions/s in CUDA FP32 at 262144 queries (earlier baseline 7594M/s), and
1682 M/s in FP64. Six launches, zero warmed native allocations and zero analytic
scratch remain. These totals are dominated by fluid CSR work, not wall-only
integration. The switch repair has no current throughput qualification; correctness is first.
Compilation takes minutes per specialization; whole-solver
allocation-free/graph support is not accepted. The
[full tables, failures, raw residuals, compiler resources and exact sources](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-ac-pressure-policies-20261120/implicit-pressure-final-analytic-source/README.md)
retain the complete evidence, including the unsuccessful longer runs.
The [compiler supplement](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-ac-pressure-policies-20261120/implicit-pressure-final-analytic-source/compiler-resources.md)
records register/stack use, precision instructions and matched baseline cost.

## Edge-pressure relaxation

`zero` and `lambda` use the existing Core particle hash at the actual closest
directed wall point. The former sets the trace factor to zero when a raw-surface
particle contributes there. The latter uses the existing Shepard average of
`max(0,2 lambda_j-1)`, over contributing fluid volumes. The continuation is
`s p_wall+(1-s) max(p_wall,0)`, with this contact trace `s` held constant over
the query's solid integral. This is the explicit analytic contact model; it is
not equality to a sampled-wall quadrature. Divergence keeps its signed law.

The same integer hash lookup and selected-type support/kernel predicates serve
both operations. There is no wall-particle population, contact neighbor list,
stored factor field or new spatial index. Actual raw surface flags and lambdas
are required; stale or fabricated fields are not substitutes. Independent
Shepard/polar tests check changed inputs, and complete startup runs exercise
both policies. Cavitation and edge relaxation remain mutually exclusive.

## Matching viscosity laws

ACSPH's explicit `viscousTerm` chooses the existing Monaghan–Gingold law or
`morris1997`; the default remains MG. Morris uses the library's row-coefficient
formula `V_j nu_i (rho_i+rho_j)/rho_i (x_ij.gradW)/(r²+.0025 h_i²) (v_i-v_j)`.
This preserves the existing convention; it does not introduce a different
variable-viscosity model. Its reflected wall has `rho_wall=rho_i`, giving
`4 nu_i mu M0 R(v_i)`. Pressure retains its separate `rho_wall=rho0` convention.

`noslipMoment` requires no-slip and reuses the existing geometric quadratic
balance, calibration and conditioning guards. The resident residual supplies
only its local fluid viscous acceleration to that balance. Pressure and body
acceleration bypass it. Morris's optional discrete complement reuses the real
square fluid CSR, coverage blend and passivity guards. No auxiliary fluid-sum
array or extra residual pass is introduced.

| Physical choice | Requested values/query before surface/shifting | Extra contact geometry | Analytic workspace |
|---|---:|---|---:|
| MG reflection | 9 | none | 0 |
| Morris reflection | 7 | none | 0 |
| MG geometric no-slip | 18 | existing requested contact result | 0 |
| Morris geometric no-slip | 12 | existing requested contact result | 0 |
| Morris discrete complement | 13 | existing requested contact result and fluid CSR | 0 |

The first six entries are the existing pressure G/M components. MG geometric
viscosity adds exactly its twelve degree-2–4 tensor moments; Morris adds its six
degree-0–2 moments. The complement alone adds ordinary W0 for coverage. Surface
detection adds three entries, and Michel adds two; compiler offsets follow the
requested layout. Profile changes invalidate preparation. Independent polar
integrals, manufactured quadratic balance, manual pair sums and complement
references check the models before complete-solver comparisons.

CPU/CUDA FP32/FP64 operator and accepted-model startup checks pass. The largest
viscosity scaled errors are 9.909e-7 in FP32 and 1.649e-15 in FP64, against
unchanged 1e-5/1e-10 budgets. Both CPU FP32 Morris no-slip variants complete
600 steps with no capped solve. This does not accept the two rejected pressure
models or the remaining active-contact and cost matrix.

These widths are not total prepared-batch storage. The current consumer also
retains one same-width result per reserved edge interaction for query reduction.
In the 128-query FP32 Morris runs with surface detection, geometric/complement
variants retain 112,481/115,073 boundary bytes, including 30,720/32,768 bytes
of edge results and 7,680/8,192 bytes of query integrals. This excludes the fluid
CSR and solver state. Zero analytic workspace is not a claim of zero intermediate
storage; large-batch retained/peak cost qualification remains open.

## Deferred package-3 work

- Repair the wall-only nonlinear solve and conservative complete-solver failure
  without changing their physical laws or numerical budgets. Their accurate
  individual operators do not qualify either rejected solver configuration.
- Complete active impact/contact comparisons and the matched cost/storage
  survey for the new policies and viscosity choices. Clipped CUDA branches
  still take 169–198 seconds each to compile, despite isolated kernel modules.
  Startup runs alone do not close these gates.

The whole numerical iteration's allocation/graph gate remains package 12.
No native or AD work is included.

The [readable accuracy/storage tables and exact source checkpoints](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-ac-pressure-policies-20261120/README.md)
keep long-run receipts, rejected controls, compiler diagnostics and reproducible
commands outside this checkout. New-policy throughput is still unmeasured;
package-2 rates must not be reused as its qualification.
