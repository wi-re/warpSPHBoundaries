# Boundary validation

Write validation output and benchmark measurements under the checkout’s
git-ignored `results/` directory. Commit the inputs, independent references
and runnable drivers. The original local experiment reports are indexed in
[the evidence archive](../results/consistency-audit/history/validation.md).
The reports and their original relative paths are also recoverable from
commit `ffd65ec`.

See the [solver benchmark references](benchmark-references.md) for the
published SPH comparisons, measured data and exact physical solutions.

## Current checks

The active tests cover world-space placement, particle-to-element adjacency
and the shared element stage on registered warpSPH cases. Run in the
warp environment with CUDA available to exercise the replay check
alongside the CPU and CUDA overlap tests.

```bash
python -m pip install -e '.[test]'
warpSPHCore_PRECISION=float32 python -m pytest -q -p no:cacheprovider
warpSPHCore_PRECISION=float64 python -m pytest -q -p no:cacheprovider
maple -q maple/25_element_adjacency.mpl
```

CPU runs of registered cases take minutes each, single-threaded on Warp's
CPU backend, and are marked `slow` (modules marked `registered_case`). During a
step, run the rest in both precisions in parallel, plus the test files that
touch the change in full; at a review gate, run everything:

```bash
# per step
warpSPHCore_PRECISION=float32 python -m pytest -q -p no:cacheprovider -n 4 -m "not slow" &
warpSPHCore_PRECISION=float64 python -m pytest -q -p no:cacheprovider -n 4 -m "not slow" &
wait
# review gate: drop -m "not slow"
```

Maple-referenced tests skip without Maple, as in CI.

The Maple script evaluates the exact rational overlap expectations in
`tests/test_adjacency.py`. The integral and wall-law suites remain under
[parked/](../parked/).

The registered-case checks also require the sibling warpSPH checkout on
the Python path and Maple on `PATH` or at `MAPLE_BIN`. They run at the cases'
configured resolutions and compare world placements, live overlaps,
owning bodies and periodic levers on selected particle rows against
`maple/26_registered_geometry.mpl`. The channel has multiple triangle or
polygon bodies alongside its fixed disc. The moving-obstacle and driven
square cases use their existing box or circle options to check rotation,
periodic seams and translation. These short probes retain the cases'
sampled walls for the fluid equations. The multi-disc group has an exact
library test and a registered flow case.

`obstaclePair` drives streamwise flow through a periodic box with two fixed
obstacles side by side. At `nx=128` the gap is six particle spacings wide.
The default uses two circles. Run `warpsph-run obstaclePair --upperObstacle box`
for the circle and square, also available as the `circleBox` configuration
variant. The geometry checks compare two discs, a disc with directed edges,
and a disc with an area mesh against Maple. They check the sum from all
geometry dispatches on the same fluid particles in the gap.

`tests/test_continuity_wall.py` qualifies the first boundary operation, the
δ⁺-SPH continuity wall term, on triangle, directed-edge and disc probe bodies.
It evaluates the term read-only at the scheme's region-13 call in `openFlow`,
`movingObstacle`, `drivenSquare` and `obstaclePair`, and compares it against
`maple/27_continuity_wall.mpl` on the same inputs.
`tests/test_wall_laplacian.py` checks the kernel Laplacian `L_0` on the same
stages' boundary adjacencies for triangles and directed edges in
`openFlow`, `movingObstacle` and `obstaclePair`, and for discs in
`obstaclePair`. Its reference is
`maple/54_wall_laplacian.mpl`, which forms `L_0` from the separate area
moments `I_0[W_rr]` and `I_0[K_1]`. `tests/test_wall_viscosity.py` uses
those area moments to check the returned mirror acceleration, each
element's reaction and the reductions by body in both `obstaclePair`
variants, including the square as directed edges and as a triangle mesh.
`tests/test_affine_trace.py` checks
`C − λI` the same way against `maple/62_affine_trace.mpl`: triangles from
the area moments `I_{e_j+e_k}[K_1]` and `I_0[W]`, directed edges from their
exact line share. `tests/test_pressure_wall.py` qualifies the read-only δ⁺
pressure wall against `maple/61_pressure_wall.mpl`. `tests/test_wall_shift.py`
uses `maple/65_element_wall_shift.mpl` to check the read-only exterior
projection at the unshifted accepted positions of both `obstaclePair`
variants. It checks that the inward component is removed and the remaining
shift agrees with Maple, and compares the step with a sampled-only run.
A moving `drivenSquare` element checks the projection on accepted CUDA
replays. For Warp throughput, run
`scripts/bench_continuity_wall.py --device cuda:0` in FP32 and FP64, sweeping
`--levels` through large batches, with `--term laplacian` for `L_0`,
`--term viscosity` for mirror acceleration and reaction reduction, and
`--term pressure` for the pressure caller and its element-to-body load
reduction. `--renormalized` measures the opt-in acceleration with its
reaction channel unmeasured. The pressure timings reuse prepared element
adjacencies. `--term shift` measures the contact-normal projection,
including placement, eager validity checks and the read-only output copy.

The benchmark driver writes to the checkout's `results/` directory.
For viscosity, `--allocation` records compiled CUDA function attributes
and offline spill counts when `ptxas` is available. The sampled-wall and
ghost-particle tests live in [warpSPH](../../warpSPH).

## Planar first moments and C2 occupancy

`tests/test_first_wall_moments.py` checks the first kernel moment $m_1$
and first Laplacian moment $L_j$ on the registered `obstaclePair` discs
and square for all seven layered kernels. Maple evaluates the area
moments per disc and triangle, the independent integral per directed
edge, and the closed polygon total. Both requests pass the same setup
check on the mixed rosters. The comparison uses the same representable
inputs and the dimensionless outputs $m_1/h$ and $h L_j$.
[FP32 first moments](../results/step14/audit/first-wall-moments-current-float32.log)
· [FP64 first moments](../results/step14/audit/first-wall-moments-current-float64.log)

`tests/test_wall_occupancy.py` evaluates C2 occupancy on the geometry,
particle positions and supports from registered `obstaclePair` runs.
These checks cover the public C2 request on filled triangles and discs.
The running case
uses its configured Wendland4 kernel and continuity density. Controls
cover support tangency, exact wall contact, interior points, the triangle
partition and a disc smaller than the support. The same CUDA test runs
also exercise the existing read-only impulse and moving-wall replay.
[FP32](../results/step14/planar-float32.log) · [FP64](../results/step14/planar-float64.log)

Use `--term first-mass` and `--term first-laplacian` for each planar
geometry. C2 occupancy uses `--term occupancy --kernel Wendland2` on
triangles and discs.

## Open hydrostatic tank with mirrored pressure

Use the registered dam-break fluid initialization with a full-width column,
a floor and two side walls. The analytic run uses filled triangles and the
solver's mirrored pressure and continuity pair. The sampled control uses
the same fluid pressure sum. Both run with delta-SPH particle shifting,
the normal contact impulse, Barecasco surface detection and the case's
density and velocity dissipation. Analytic walls project the proposed
shift at contact. The runner records the resolved settings and exports the
standard particle video. Use `--isolate-pressure` to disable both shifting
and the impulse for a separate force diagnostic.

```sh
python scripts/check_mirrored_hydrostatic_tank.py analytic results/mirrored-open-tank/analytic --until 2
python scripts/check_mirrored_hydrostatic_tank.py sampled results/mirrored-open-tank/sampled --until 2
python scripts/check_mirrored_hydrostatic_tank.py split-rectangles results/split-rectangle-tank/full --until 2
```

The `split-rectangles` case gives the floor, two side walls and dry ceiling
one stationary body each. The floor and ceiling span the outer width, and
the side walls fit between them. Each rectangle uses filled analytic
triangles and a closed contact perimeter. The trajectory records the
clearance between the ceiling and the nearest fluid support.

For the split tank, add `--particle-stride 48` to save particle IDs,
positions and velocities as a ParaView time series. Open `particles/tank.pvd`
to inspect any region or run the following command from the checkout for
four particle-resolved close-ups of the waterlines and bottom corners.
The views stay fixed and share a speed scale in m/s. Each frame sets the
upper limit to the 99th percentile of the visible particle speeds.

```sh
python scripts/experiments/render_tank_velocity.py results/split-rectangle-tank/full/particles/tank.pvd results/split-rectangle-tank/velocity-detail
```

Use `--periodic-x` for a single floor spanning one horizontal period.
For a release from uniform rest density, add `--initial-pressure zero`.
The driver checks the initial fluid EOS pressure before stepping. Gravity
and pressure evolution are active for both initializations.

Compare the initial fluid field hashes in `summary.json`. The trajectory
records wall crossings by face, RMS speed, pressure RMS error relative
to the initial hydrostatic head, and the dilated surface flags at wetted
walls and contact lines. The pressure profile is a diagnostic. The solver
uses the evolving EOS pressure. `tests/test_mirrored_tank.py` checks the
first floor row against an independently integrated Maple kernel chord.
The older periodic floor driver retains its fluid-only detector for the
historical reconstruction experiments.

## Periodic hydrostatic tank

For the field reproduction check, run `bash maple/verify_scripts.sh 70_affine_field_reproduction`.
It applies raw kernel interpolation and the raw kernel gradient to the same
three fields on both sides of the floor, using the tank's equal-volume lattice
and support. In query-centred coordinates the fields are $1$, $x-x_i$ and
$y-y_i$. The rows of the reported matrix are value, tangential derivative and
normal derivative. The exact target is the identity matrix.

To plot the separate wall integral and fluid particle sum for the unit field,
sweep a query along a particle column from the fluid through the floor into
the solid. Signed depth is positive in the solid and is scaled by the kernel
support radius.

```sh
mkdir -p results/affine-field-reproduction
profile=results/affine-field-reproduction/constant-field.csv
CONSTANT_FIELD_PROFILE="$profile" bash maple/verify_scripts.sh 70_affine_field_reproduction
python scripts/plot_constant_field_profile.py "$profile"
```

For the kernel and support-radius sweep, evaluate the analytic wall share in
Maple, then run Core's uncorrected FP64 interpolation on CUDA. Its two field
components select either the fluid rows or the whole lattice. The driver
writes signed profiles, sampled peak errors and a comparison plot beside the
Maple CSV. The odd part is half the difference in signed error at opposite depths.

```sh
mkdir -p results/affine-field-reproduction
walls=results/affine-field-reproduction/wall-profiles.csv
CONSTANT_FIELD_WALL_PROFILES="$walls" bash maple/verify_scripts.sh 70_affine_field_reproduction
warpSPHCore_PRECISION=float64 python scripts/compare_constant_field_kernels.py "$walls"
```

The open-top configuration of the registered dam-break case has a flat
stationary floor and a horizontal periodic seam. The full-width fill is at
rest with gravity, the configured hydrostatic initialization, shifting off
and the no-penetration impulse off.

Run the frozen pressure check at each Core precision. It observes the first
sampled right-hand side with the polygon floor attached as a read-only probe.
The sampled and element evaluations use the same fluid rows. For the
hydrostatic replay the probe uses the sampled stage’s pressure gradient.
The two unit-pressure measurements set the contact gradient to zero. One
keeps the stage's density weights, and one assigns each particle one lattice
cell of volume. The report records both wall forces, the fluid force, their
sums, and the extrema across every particle of each floor row.

The same frozen probe measures a normalization of the fluid contribution.
For sampled fluid weight $S_i=\sum_j V_j W_{ij}$ and analytic solid weight
$\lambda_i$, let $\beta_i=(1-\lambda_i)/S_i$. Exterior points use the
existing signed polygon occupancy flux. With $G_w=\nabla\lambda_i$ the
product rule gives $\nabla\beta_i=(-G_w-\beta_i\nabla S_i)/S_i$.
For positive Antuono pressure, hold $p_i+p_j$ fixed when differentiating
the kernel. The fluid acceleration becomes

$$
\beta_i a_{i,\mathrm{fluid}}
-\frac{\nabla\beta_i}{\rho_i}
 \left(p_i S_i+\sum_j V_jp_jW_{ij}\right).
$$

The report compares scaling alone and the full product rule with the same
wall force and gravity. Its domain is the exterior, wetted floor band with
positive sampled weight. The free surface is outside these supports.

```sh
for precision in float32 float64; do
    warpSPHCore_PRECISION=$precision python scripts/check_periodic_hydrostatic_tank.py \
        results/tank/$precision --pressure-balance --precision $precision
done
bash maple/verify_scripts.sh 67_hydrostatic_floor
```

The same `--pressure-balance` run exports the first-stage fluid column.
Evaluate the Mayrhofer and Chiron pressure operators on that column with

```sh
TANK_BALANCE=results/tank/float64 bash maple/verify_scripts.sh 68_hydrostatic_wall_laws
```

The comparison holds the fluid positions, masses, EOS and floor fixed.
For Mayrhofer it resolves the fluid, half-mass vertex and segment terms
with a first-order hydrostatic Neumann reconstruction. For Chiron it
evaluates the characteristic pressure coefficient with the exact flat-face
integral, compares pressure-sum and first-order acoustic fluid fluxes,
and bounds the effect of minmod reconstruction at rest. The summed force
from explicit wall terms and the integrated face pressure are separate
observables. [Mayrhofer et al., Eqs. 11, 37, 66–74](https://arxiv.org/pdf/1304.3692) ·
[Ferrand et al., §3.1.2](https://doi.org/10.1002/fld.3666) ·
[Chiron et al., Eqs. 18–23, 35–37, 107](https://doi.org/10.1016/j.cpc.2018.08.001)

The independent Maple calculation evaluates the half-plane integral and the
finite fluid lattice sum. For positive constant pressure the acceleration
is $-2p(G_{fluid}+G_{wall})/\rho_i$. Check each term, the absolute residual,
and the sampled control, including the periodic seam.

The element-only trajectory is a separate diagnostic. Its setup wrapper
permits free-surface detection and directional gravity in this open tank.
Both remain active during evolution. The surface-cutoff experiment explicitly
alters the flags and should be identified on comparisons that use it.

```sh
python scripts/check_periodic_hydrostatic_tank.py results/tank/sampled --sampled-until 2 --local-only
python scripts/check_periodic_hydrostatic_tank.py results/tank/element-kick \
    --element-diagnostic-until 2 --kick-audit --normalized-pressure-audit --local-only
```

The normalized-stage snapshots contain the raw and diagnostic accelerations
at both stages of the ordinary element-only kick. The integrator advances
with the original force.

On the same element-only kick, `--pcbi-pressure-audit` writes
`pcbi-floor.json` for the frozen initial state. It evaluates Boregowda and
Liu’s Eqs. 40–42 using the fluid covariance and the analytic floor integral.
For a flat floor, the tangential first moment vanishes about the closest
point. The wall part of their matrix is therefore the outer product of the
offset to that point and the integral of the fluid outward normal times
the kernel. The oblique linear-field check excludes supports crossing the
periodic cut. All other fields include the seam. The report evaluates the
hydrostatic gradient with both the prescribed floor pressure and the stage’s
contact extrapolation. It also recomputes the ordinary pressure-sum force
with the latter gradient and checks the decomposition
$p_i+p_j=2p_i+(p_j-p_i)$ against the measured unit-pressure response.
[Boregowda and Liu, §3.3](https://doi.org/10.1016/j.matcom.2023.03.018)

To evolve the same contact-pressure reconstruction on the fixed polygon
floor, run the diagnostic below. It evaluates the difference gradient,
particle covariance, analytic wall trace and contact pressure at each stage.
Fluid supports that miss the floor retain the case's pressure-sum force.
The experiment loads a temporary copy of the installed δ-SPH step and writes
the normal tank trajectory, final particle fields and a speed-and-density
video. The `video` entry in `summary.json` gives the MP4 path.
Use `--no-video` for measurements alone.
Pressure reaction on the fixed body is unmeasured.

```sh
warpSPHCore_PRECISION=float32 python scripts/experiments/run_pcbi_tank.py \
    results/pcbi-evolution/floor --until 10
python scripts/plot_periodic_hydrostatic_tank.py results/tank-settling/element \
    --element results/pcbi-evolution/floor --settling
```

For a settling trajectory, start both floors from hydrostatic rest and
measure every accepted step. Compare speed averaged over complete 0.5 s
windows, minimum signed floor clearance and error against hydrostatic
pressure. The speed average is the square root of the time mean of the
particle mean squared speed.

```sh
python scripts/check_periodic_hydrostatic_tank.py results/tank-settling/sampled \
    --sampled-until 10 --local-only --no-video
python scripts/check_periodic_hydrostatic_tank.py results/tank-settling/element \
    --element-diagnostic-until 10 --local-only --no-video
python scripts/plot_periodic_hydrostatic_tank.py results/tank-settling/sampled \
    --element results/tank-settling/element --settling
```

### Ferrand pressure in the overpressurised pipe and hydrostatic tank

The pipe uses the lattice shown in Fig. 3. Its support, initial pressure,
sound speed and duration are explicit comparison inputs. The frozen
control records the geometric support fraction and the three Eq. (23)
pressure contributions. Eqs. (17) and (23) then run with the same masses,
time step and closed-pipe density evolution from Eq. (42). The geometric
support fraction comes from the analytic occupancy at each position.
[Ferrand et al., Fig. 3 and §§3.1–3.5](https://doi.org/10.1002/fld.3666)

```sh
out=results/ferrand-published-pressure
mkdir -p "$out"
python scripts/experiments/run_overpressurised_pipe.py "$out/frozen" \
  mirror --rest-density 1 --until 0.0002 --no-video
FERRAND_PIPE_INPUTS="$PWD/$out/frozen/mirror/pipe-inputs.mpl" \
  bash maple/verify_scripts.sh 76_ferrand_pipe_pressure > "$out/maple.log"
for equation in eq17 eq23; do
  python scripts/experiments/run_overpressurised_pipe.py "$out/trajectory" \
    "$equation" --rest-density 1 --until 0.25 --no-video
done
python scripts/experiments/plot_overpressurised_pipe.py "$out/trajectory" \
  --frozen "$out/frozen/mirror/summary.json" --maple "$out/maple.log"
```

The hydrostatic pressure experiment uses Ferrand's Eqs. (23) and (32)
with the existing tank's δ-SPH continuity, diffusion, shifting and
contact settings. Wall vertices lie one particle spacing apart on
the physical inner faces. A split-tank corner shares a quarter-volume
vertex between its faces.

The pressure reconstruction at each vertex follows GPUSPH. It clips
each donor's hydrostatically extrapolated gauge pressure at zero
and divides the weighted sum by the larger of the Shepard weight and
`0.1 * gamma` at the vertex. The tank's isothermal EOS determines the
vertex density. An empty stencil gives zero gauge pressure and reference
density. Ferrand's endpoint average supplies the segment state.
[GPUSPH vertex reconstruction](https://github.com/GPUSPH/gpusph/blob/master/src/cuda/boundary_conditions_kernel.cu#L2215-L2243)

```sh
python scripts/experiments/run_hydrostatic_pressure_pair.py \
  path/to/tank/caseSpec.json "$out/hydrostatic" ferrand
```

### Lobovský dam-break impact pressure

The 300 mm fill uses the 1.61 m by 0.60 m tank and 0.60 m reservoir in
[Lobovský et al.](https://arxiv.org/html/1308.0115#S2). The matched 2D runs
use instantaneous gate removal, a closed rectangular tank, 5 mm particle
spacing and the existing no-slip δ-SPH wall settings. Shifting and wall
impulse are enabled. The 2D comparison uses the four centreline gauges at
3, 15, 30 and 80 mm above the bed. The off-centre gauge requires spanwise
resolution.

The existing dam-break diagnostic evaluates the fluid pressure at each
gauge every accepted timestep using the 4.2 mm transducer diameter. It
also records a Shepard estimate and an in-fluid companion probe. These
reconstructed gauge traces measure fluid pressure. The force applied by
the wall operator is a separate observable. The default spacing exceeds
the transducer diameter, so the lowest gauge and sharpest pressure peaks
need a spatial refinement check. Compare the raw peak with the experimental
peak range in [Table 2](https://arxiv.org/html/1308.0115#S5.SS1). For the
filtered comparisons, use 5, 10 and 20 ms Gaussian full widths at half
maximum on a common time grid. Set dry gauge samples to ambient pressure.
The plot uses 10 ms and shows both spatial resolutions. The fixed-window
impulse from 0.40 to 0.60 s compares the two simulation traces before and
after filtering. The published peak range includes unfiltered measurements.

```sh
out=results/lobovsky-impact-h300
python scripts/experiments/run_lobovsky_impact.py "$out/analytic" analytic
python scripts/experiments/run_lobovsky_impact.py "$out/sampled" sampled
fine=results/lobovsky-impact-h300-nx240
python scripts/experiments/run_lobovsky_impact.py "$fine/analytic" analytic --nx 240
python scripts/experiments/run_lobovsky_impact.py "$fine/sampled" sampled --nx 240
python scripts/experiments/plot_lobovsky_impact.py "$fine" --coarse "$out"
```

Add `--record` on both runs and choose a fresh output directory to save the
velocity movies and particle states. The analytic run uses warpSPHPlotting's
VTK export because the standard HDF5 trajectory writer requires mass and
inertia on static analytic bodies. The sampled run uses the runner's HDF5
trajectory. Both movies use the same viewport and frame cadence, with a
speed scale that updates on each frame.

Compute volume per unit span as the sum of `mass / density` over fluid
particles and measure its signed change from the recorded initial state.
Compare pressure against the black ISPH curves in [Simone, Cannata and
Fourtakas (2026), Figure 13](https://www.mdpi.com/2077-1312/14/9/863).
Use the [full-size Figure 13 image](https://mdpi-res.com/jmse/jmse-14-00863/article_deploy/html/images/jmse-14-00863-g013.png)
to digitize the visible trace. The red experimental line obscures parts of
the ISPH curve near impact. The comparison displays the published curve as
drawn and the local runs at 10 ms FWHM, on a common dimensional time and
pressure scale.

```sh
recording=results/lobovsky-impact-h300-nx240-recorded
python scripts/experiments/run_lobovsky_impact.py "$recording/analytic" analytic --nx 240 --record
python scripts/experiments/run_lobovsky_impact.py "$recording/sampled" sampled --nx 240 --record
python scripts/experiments/analyze_lobovsky_recording.py "$recording" --published-figure "$recording/reference/simone-figure13.png"
```

For a longer volume measurement, use `--until 2` for both recorded runs and
omit `--published-figure` in the analysis command. The volume report gives
the final change, extrema over the recorded frames, and the time-weighted
mean over the last 0.25 s.

Use `--case-spec` with a saved `caseSpec.json` to vary existing solver
parameters on this geometry. For a comparison with [Antuono et al., §8.3
and Fig. 8.7](https://doi.org/10.1201/9781351119542-5), use `Wendland2`,
`params.wallBC=freeSlip`, `params.shifting=false`,
`schemeOverrides.diffusionParams.densityDiffusionTerm=deltaSPH`, and
`schemeOverrides.mdbcNoPenShiftMode=off` on the sampled-wall case. The
pressure sum and the kernel support radius of four particle spacings are
shared with the baseline. Run the time-integrator and sound-speed changes
separately to show their effects. This comparison still uses warpSPH's
sampled wall model. The active analytic solver has no coverage for the
published density-diffusion term or free-slip mirror viscosity.
`scripts/experiments/compare_lobovsky_impact_controls.py` reads completed
run directories and compares the first-impact peak at P1 for the wall probe,
its Shepard estimate, and the probe one particle spacing inside the fluid.

### SPHERIC lateral water sloshing

The comparison uses the registered sloshing initialisation and measured roll
history for [SPHERIC Test Case 10](https://www.spheric-sph.org/tests/test-10),
with a 0.093 m fill in the 0.900 m by 0.508 m tank. Both runs use the
registered `nx=200`, 20 m/s sound speed and 0.1 ms timestep, with no-slip
walls, the delta-SPH shift and wall impulse. The analytic run uses split
rectangles and mirrored pressure and continuity. Roll enters through the
registered tank-frame rotating gravity model. The laboratory tank rolls
physically.

Compare Sensor 1 using the same fluid-side Shepard probe in both runs, with
the registered 20 mm probe radius. A dry probe contributes ambient gauge
pressure. Apply the warpSPHCases TC10 Gaussian standard deviation of 10 ms to
both the measured trace and the simulations. Integrate raw pressure in the
same 0.20 s windows centered on each observed impact. Compute volume per
unit span from the sum of fluid `mass / density`. The optional numerical
reference uses the visible mDBC trace from [English et al., Fig. 9](https://link.springer.com/article/10.1007/s40571-021-00403-3/figures/9),
at their 2 mm spacing and original plot limits.

```sh
out=results/spheric10-sloshing-current-nx200
python scripts/experiments/run_spheric_sloshing.py "$out/analytic" analytic
python scripts/experiments/run_spheric_sloshing.py "$out/sampled" sampled
python scripts/experiments/analyze_spheric_sloshing.py "$out" ../warpSPHCases/cases/free-surface/sloshing-tank
```

## Startup Poiseuille flow against DualSPHysics

Use the Re = 10 periodic channel at the coarsest spacing in Chiron et al.
§8.2. The full gap is 1 m, the spacing is 0.02 m, the kinematic viscosity
is 0.1 m²/s and the streamwise acceleration is 0.8 m/s².
Both solvers start from rest on 25 × 50 fluid sites with a support radius
of 0.08 m. The exact steady peak is 1 m/s. The transient profile, bulk
velocity and wall traction follow from the [Maple calculation](../maple/75_poiseuille_startup.mpl).
[Published setup and Fig. 17](https://doi.org/10.1016/j.cpc.2018.08.001)

Run from this checkout with `GenCase_linux64` and
`DualSPHysics5.4CPU_linux64` on the path and the warpSPH CUDA environment
active. The sampled-wall driver uses the registered openFlow setup with
the channel geometry and fluid configuration in `run_channel_drag.py`.
The element case requires a straight-wall Morris viscosity integral.

```bash
root=results/poiseuille-re10
mkdir -p "$root/dualsphysics"
GenCase_linux64 scripts/experiments/dualsphysics/Poiseuille_Def "$root/dualsphysics/Poiseuille"
DualSPHysics5.4CPU_linux64 "$root/dualsphysics/Poiseuille" "$root/dualsphysics/run" -ompthreads:4 -sv:binx,info,csv -svres:1
python scripts/experiments/run_channel_drag.py "$root/sampled-no-contact" sampled --poiseuille --contact off --audit-transverse --no-video
python scripts/experiments/compare_dualsphysics_poiseuille.py "$root/dualsphysics/run" "$root/sampled-no-contact" "$root/contact-matched-comparison"
python scripts/experiments/run_channel_drag.py "$root/sampled-viscosity-probe" sampled --poiseuille --frozen-wall-probes --no-video
python scripts/experiments/trace_poiseuille_startup.py "$root/short-sampled"
```

For the original warpSPH channel control use `--contact impulse`.
The transverse audit measures pressure and viscosity power on every 32nd
accepted kick and compares their sum with the change in accepted velocity.
The 64-step startup trace records both RHS evaluations per step. It
replays continuity with only streamwise velocity, then with the initial
streamwise row alignment and a rebuilt Core adjacency. The frozen steady
probe measures the actual wall and fluid viscosity contributions and changes
only the supplied wall velocities in its two stencil controls.
[Runs and comparison](../results/poiseuille-re10/dual-comparison/report.md)

### Measure the DualSPHysics force on the steady profile

Use the same generated particle file and a copy of its XML. Under
`case.execution`, add the following initializer. For height $z$ in metres
above the floor it gives the fluid the exact velocity $4z(1-z)$ m/s.

```xml
<special><initialize><fluidvelocity mkfluid="0">
  <direction x="1" y="0" z="0"/>
  <velocity3 z="0" v="0" z2="0.5" v2="1" z3="1" v3="0"/>
</fluidvelocity></initialize></special>
```

Apply the [force observation patch](../scripts/experiments/dualsphysics/observe_frozen_viscosity.patch)
with `patch -p1` in a build copy of DualSPHysics 5.4.355
(`ef3721a8`, `src/source`). Build the CPU executable and run it on this
case with `-ompthreads:1 -tmax:0.0001 -sv:binx,info,csv`. The probe reads
the first predictor force before any particle moves. It excludes periodic
copies. `PROBE_PAIR` records fluid ID, wall-neighbor flag, height, velocity,
pressure, streamwise viscous acceleration and total pair acceleration.
`PROBE_WALL` records wall ID, height, tangential velocity supplied to
viscosity, boundary mode and pressure. The physical wall stays stationary.

Average each force over the 25 fluid particles at a given height and
add the two neighbor contributions and the 0.8 m/s² drive. The exact
steady net acceleration is zero. At −0.01 m both codes supplied a wall
velocity of −0.083039 m/s to viscosity. At +0.01 m both produced a net
acceleration of −4.2014 m/s². The stock and instrumented DualSPHysics
builds wrote byte-identical particle CSVs before and after the first step.
[Measured wall velocity and first-row forces](../results/poiseuille-frozen-dual/summary.json) · [All 50 row means](../results/poiseuille-frozen-dual/row-means.csv)

### Isolate the existing particle shift

For each solver, start the channel from rest twice with Wendland C2, the
sampled no-slip walls and no-penetration disabled. Change only the shifting
switch between runs. The exact solution has zero transverse velocity. Also
measure the streamwise RMS error at the actual particle heights and the
error in bulk velocity. Smoother particle motion alone does not establish
a more accurate streamwise profile.

For these settings, the two implementations form the following raw
displacements before applying their shift limits. $H$ is the compact
support radius, $W_{ij}$ is the kernel, and $m_j$ and $\rho_j$ are the
neighbor's mass and density.

$$
\Delta\mathbf{x}^{\rm Dual}_i =
  -\Delta t\,H\,|\mathbf u_i|
     \sum_j \frac{m_j}{\rho_j}\nabla_i W_{ij}.
$$

DualSPHysics full shifting uses the individual particle speed and includes
fixed-wall neighbors. The coefficient is −2 with smoothing length $H/2$.
It clips each component to 0.1 initial spacings.
[DualSPHysics shift](../../DualSPHysics/src/source/JSphShifting.cpp)

$$
\Delta\mathbf{x}^{\rm warp}_i =
 -2\,\mathrm{CFL}\,M h_w^2 \sum_j
 \frac{m_j}{2(\rho_i+\rho_j)}
 \left[1+0.25\left(\frac{W_{ij}}{W_0}\right)^4\right]\nabla_i W_{ij}.
$$

This is warpSPH's existing `deltaSPH` shift in this case. It uses CFL
0.3 and a common Mach number $M=U_{\max}/c_0$ (set to 0.1 when below
$10^{-6}$). For Core's kernel scale $s$, $h_w=H/s$ and the equal-mass
channel has $W_0=W(\Delta p/s)$, with initial spacing $\Delta p$. The
solver caps the displacement magnitude at $0.5 U_{\max}\Delta t$ when
the cap is positive and each component at half a spacing. Density and
velocity transport corrections are disabled in both warpSPH runs.
[Pair sum](../../warpSPH/src/warpSPH/sample/_warp_deltaShift.py) · [Scaling](../../warpSPH/src/warpSPH/modules/shifting/delta.py) · [Limits](../../warpSPH/src/warpSPH/modules/shifting/wrapper.py)

For the DualSPHysics pair, use one copy of the generated channel with
`DtIni` and `DtFixed` both set to the warpSPH nominal step,
0.001264910766528468 s. Set `case` to its GenCase output prefix.
The warpSPH pair uses the existing channel time-step selection.

```bash
root=results/poiseuille-native-shift
DualSPHysics5.4CPU_linux64 "$case" "$root/dual-off" -shifting:none -ompthreads:4 -sv:binx,info,csv -svres:1
DualSPHysics5.4CPU_linux64 "$case" "$root/dual-on" -shifting:full -ompthreads:4 -sv:binx,info,csv -svres:1
python scripts/experiments/run_channel_drag.py "$root/warp-off" sampled --poiseuille --contact off --no-shifting --no-video
python scripts/experiments/run_channel_drag.py "$root/warp-on" sampled --poiseuille --contact off --shifting --no-video
for shift in off on; do
    python scripts/experiments/compare_dualsphysics_poiseuille.py "$root/dual-$shift" "$root/warp-$shift" "$root/compare-$shift"
done
```

Turning on the existing shift reduced transverse velocity and vertical
particle drift in both codes. At 20 s the shifted streamwise velocity
profiles differed by 0.048 mm/s RMS across all 50 height bins. Both had
an 8.90 mm/s RMS streamwise error against the exact solution at the
particles' heights. This measures what enabling each shift does.

With shifting **disabled**, the cause of the discrepancy remains open.
At 10 s the streamwise RMS errors agreed within 0.009 mm/s, but the RMS
transverse speeds were already 0.171 mm/s in warpSPH and 0.031 mm/s in
DualSPHysics. At 20 s warpSPH exceeded DualSPHysics by 0.594 mm/s in
streamwise RMS error and by 0.693 mm/s in RMS transverse speed. Splitting
the streamwise mean-square error by distance from the walls shows that
the excess at 20 s comes from particles beyond one kernel support (0.08 m)
from the walls. This locates the final error, without identifying where it
originated. [Four-run comparison](../results/poiseuille-native-shift/report.md) · [Unshifted transverse velocity history](../results/poiseuille-native-shift/unshifted-crossflow.csv) · [Unshifted streamwise error by region](../results/poiseuille-native-shift/unshifted-regions.csv)

### Unshifted density and pressure rates at 5 s

At 5.00019226 s the independent trajectories still have similar RMS transverse
speeds (warpSPH 0.0256 mm/s, DualSPHysics 0.0287 mm/s). Take the accepted
DualSPHysics state at this time and evaluate the next predictor once in each
solver. Compare the same 1,250 fluid IDs. All fluid velocities and densities
round-trip exactly in FP32. Translating to warpSPH's centered FP32 coordinates
changes fluid positions by at most 15 nm. Common stationary wall sites differ
by at most 34 nm. Both solvers reconstruct their own wall fields.

For each ID, split the density rate as $\dot\rho_i=C_i+D_i$, with $C_i$ the
continuity contribution from relative particle velocity and $D_i$ the density
diffusion. Measure $a^p_{z,i}$, the wall-normal component of acceleration
from pressure alone. The final column is $\sqrt{\sum_i (q_i^W-q_i^D)^2/N}$.

| Predictor quantity | DualSPHysics RMS | warpSPH RMS | Paired RMS difference |
|---|---:|---:|---:|
| Continuity, kg/(m³ s) | 2.67132e−4 | 2.67134e−4 | 1.70e−7 |
| Density diffusion, kg/(m³ s) | 9.57057e−5 | 6.48640e−5 | 3.15e−5 |
| Total density rate, kg/(m³ s) | 2.63726e−4 | 2.61399e−4 | 3.15e−5 |
| Pressure acceleration, mm/s² | 3.28452 | 3.28439 | 0.02317 |

**Where the original density-rate difference came from.** The channel has
zero wall-normal gravity. DualSPHysics supplies the streamwise drive through
its gravity vector, and warpSPH supplies it as a body force.
Writing $\mathbf r_{ij}=\mathbf x_i-\mathbf x_j$, both diffusion sums contain
$2\delta c_0 h\,(m_j/\rho_j)(\rho_i-\rho_j)\,\mathbf r_{ij}\cdot\nabla_i W_{ij}$
in real arithmetic. They evaluate it differently.

- DualSPHysics uses $h=H/2=0.04000$ m for support radius $H=0.08$ m, divides
  by $r_{ij}^2+(0.1h)^2$, and includes fluid and active mDBC wall neighbors.
  Its implementation forms the density factor as $m_j(\rho_i/\rho_j-1)$.
  [Pair sum](../../DualSPHysics/src/source/JSphCpu.cpp) · [Constants](../../DualSPHysics/src/source/JSph.cpp)
- The original warpSPH run used $h=H/\xi=0.028355$ m, with $\xi$ the 2D Wendland C2 packing
  ratio times its kernel scale. Its configured Fourtakas sum uses fluid
  neighbors, forms the density difference before volume weighting, and
  divides by $(r_{ij}+10^{-14}H)^2$.
  [Length and neighbor selection](../../warpSPH/src/warpSPH/modules/deltaSPH/densityDiffusion.py) · [Pair sum](../../warpSPH/src/warpSPH/modules/deltaSPH/_warp_densityDelta.py)

The DualSPHysics probe records the fluid and wall sums separately. Comparing
only the fluid contributions gives a paired RMS difference of 2.467e−5
kg/(m³ s). Multiplying the recorded warpSPH fluid sum by the independently
determined length ratio $0.04/0.028355$ reduces that to 2.479e−6 kg/(m³ s).
This isolates the linear prefactor while preserving every pair weight.
DualSPHysics' wall contribution alone has RMS 9.879e−6 kg/(m³ s) over all
particles. These RMS values are correlated and do not add linearly.

**Where the pressure-acceleration difference comes from.** Re-evaluate the
warpSPH pressure force on the same stage with just one pressure field
substituted. Using DualSPHysics fluid pressures gives 0.02317 mm/s² paired
RMS error. Using its wall pressures gives 0.00001479 mm/s². For the 1,050
particles beyond one kernel support of both walls, the native pressure-force
difference is already 0.00001445 mm/s². This locates the discrepancy in the
wall pressure supplied to the force at this instant. A single predictor does
not establish the effect of either discrepancy on the 20 s velocity errors.

To reproduce, apply the [rate observation patch](../scripts/experiments/dualsphysics/observe_channel_rates.patch)
with `patch -p1` inside a disposable copy of DualSPHysics 5.4.355
(`ef3721a8`, `src/source`) and build its CPU executable. Use the same fixed-step
input as the four-run comparison above. The probe records step 3953 before the
predictor advances the fluid. Set `probe_exe` to the instrumented executable.

```bash
root=results/poiseuille-same-state
mkdir -p "$root"
"$probe_exe" "$case" "$root/dual" -shifting:none -ompthreads:4 -tmax:5.501 -sv:binx,info,csv -svres:1 > "$root/dual.log"
python scripts/experiments/run_channel_drag.py "$root/warp" sampled --poiseuille --no-shifting --contact off --no-video --replay-rates "$root/dual.log" "$root/dual"
```

All 12 particle CSVs through 5.5 s matched the stock executable and the
previous unshifted trajectory byte for byte. The replay writes per-ID values,
paired statistics for the wall and interior regions, and input checks.
[Particle rates](../results/poiseuille-same-state/warp/particles.csv) · [Paired statistics](../results/poiseuille-same-state/warp/paired-rms.csv) · [Wall pressures](../results/poiseuille-same-state/warp/walls.csv) · [Input checks](../results/poiseuille-same-state/warp/inputs.json)

### What DualSPHysics DensityDT=1 does at an mDBC wall

The XML selects density-diffusion **mode** 1 and coefficient $\delta=0.1$.
The earlier warpSPH option added in commit `3b0d6202` was reverted in
`8f9c9c13`. The subsequent half-support change only matched the length
prefactor. The default warpSPH channel selects `fourtakas2019`.

Let $F_i$ be the fluid neighbors, $B_i$ the participating fixed mDBC
neighbors, $\mathbf r_{ij}=\mathbf x_i-\mathbf x_j$, $r=|\mathbf r_{ij}|$,
and $H=2h=0.08$ m. With the hydrostatic correction zero in this channel,
define the common numerator

$$
A_{ij}=2\delta h c_0\,\frac{m_j}{\rho_j}(\rho_i-\rho_j)
           \,\mathbf r_{ij}\cdot\nabla_i W_{ij}.
$$

The two implemented contributions to $\dot\rho_i$, in kg/(m³ s), are

$$
D_i^{\rm Dual,1}=\sum_{j\in F_i\cup B_i}\frac{A_{ij}}{r^2+(0.1h)^2},
\qquad
D_i^{\rm warp}=\sum_{j\in F_i}\frac{A_{ij}}{(r+10^{-14}H)^2}.
$$

DualSPHysics computes $m_j(\rho_i/\rho_j-1)$, which equals
$(m_j/\rho_j)(\rho_i-\rho_j)$ in real arithmetic. The neighbor set and
denominator differ even in exact arithmetic. At the 0.02 m lattice
spacing the Dual pair weight is $0.02^2/(0.02^2+0.004^2)=0.96154$
times the warpSPH weight, for identical density and gradient inputs.
The comment in warpSPH that all DualSPHysics modes exclude wall neighbors
is incorrect for mode 1 with mDBC.
[DualSPHysics CPU pair sum](../../DualSPHysics/src/source/JSphCpu.cpp) · [warpSPH neighbor selection](../../warpSPH/src/warpSPH/modules/deltaSPH/densityDiffusion.py) · [warpSPH pair sum](../../warpSPH/src/warpSPH/modules/deltaSPH/_warp_densityDelta.py)

At the 8.50020035 s predictor, DualSPHysics' measured wall-neighbor sum
was $4.1205\times10^{-5}$ kg/(m³ s) RMS across the 200 near-wall
fluid particles and zero on the remaining 1,050. Evaluate warpSPH at those
same fluid positions (rounded to FP32), velocities and densities. Comparing
the two native sums gives a near-wall paired RMS difference of
$3.7662\times10^{-5}$ kg/(m³ s). Subtracting the recorded wall sum from
the DualSPHysics side of that comparison leaves $5.9333\times10^{-6}$
kg/(m³ s). To reproduce, change the observation step in the rate patch
from 3953 to 6720, build as above, set `-tmax:8.501` and replay the rates.
All 18 particle frames from the instrumented run matched the mode-1
baseline byte for byte.
[Measured particle contributions](../results/poiseuille-ddt/warp-onset/particles.csv) · [Paired RMS rates](../results/poiseuille-ddt/warp-onset/paired-rms.csv)

DualSPHysics' built-in mode 3 provides a trajectory comparison. In this
channel it uses the same regularized denominator and sums over $F_i$,
including fluid targets next to a wall. Its hydrostatic term depends on
vertical gravity, which is zero. Mode 3 also forms the density difference
before dividing by $\rho_j$, so changing modes is a wall-neighbor control
in real arithmetic with a different floating-point evaluation of fluid pairs.
Both runs used the same executable, generated input, fixed step, mDBC walls
and disabled shifting and contact. All 41 mode-1 particle frames reproduced
the original run byte for byte.

| Near-wall RMS transverse speed (mm/s) | Dual mode 1 | Dual mode 3 | warpSPH |
|---|---:|---:|---:|
| 8.5 s | 0.01797 | 0.01880 | 0.14213 |
| 10 s | 0.06600 | 0.06030 | 0.40289 |

The wall band is one compact support from either wall. Across the five
half-second frames from 8 to 10 s, the RMS gap in **whole-channel** transverse
speed between warpSPH and DualSPHysics was 0.07459 mm/s with mode 1 and
0.07500 mm/s with mode 3, a change of about 0.5%. Including mDBC wall
neighbors in density diffusion is therefore unlikely to be the main cause
of the early transverse growth. Both Dual modes use the same denominator,
so its effect on the trajectory remains unmeasured in isolation.

At the 20 s Dual output
the whole-channel RMS speed was 3.818 mm/s in mode 1 and 2.158 mm/s in
mode 3. The corresponding streamwise RMS errors against the startup solution
were 8.881 and 7.017 mm/s. To reproduce, run the fixed-step unshifted
reference command above with `-ddt:1` and `-ddt:3` in separate directories.
Pass the two directories, the warpSPH run directory, and an output CSV path
to `scripts/experiments/compare_channel_ddt.py`.
[Step-matched transverse speeds](../results/poiseuille-ddt/transverse.csv) · [Mode 1 profile errors](../results/poiseuille-ddt/profile-1/metrics.csv) · [Mode 3 profile errors](../results/poiseuille-ddt/profile-3/metrics.csv)

### Effect of the diffusion length on the unshifted trajectory

The original warpSPH run used $D_i=\delta c_0 (H/\xi) S_i$. Commit
`983cf23d` uses $D_i=\delta c_0 (H/2) S_i$, where $S_i$ is the existing
density-diffusion pair sum and $H$ is the compact support radius. For this
Wendland C2 channel the two lengths are 0.028355 m and 0.040000 m. Fourtakas
et al. define the Wendland support as $2h$ in Eq. (5) and use $\delta h c_i$
in Eq. (8). This run tests the shared density-diffusion coefficient in the
sampled channel at 0.02 m spacing. [Paper](../../warpSPH/literature/fourtakas2019_lust-boundary-condition-ddt-correction.pdf)

On the same 5 s predictor, the new diffusion rates matched the old rates times
1.4106924 on every fluid ID to FP32 rounding. The paired RMS difference from
DualSPHysics' complete diffusion sum fell from 3.153e−5 to 8.842e−6 kg/(m³ s).
The measured continuity and pressure accelerations were identical across the two
warpSPH replays. [Particle-level check](../results/poiseuille-diffusion-length/coefficient-check.json)

All three trajectories start from rest with shifting and contact off. Each
streamwise error uses the exact transient velocity at each particle's height
and time. The exact transverse speed is zero. All entries are in mm/s.

| RMS quantity | DualSPHysics | warpSPH original | warpSPH half support |
|---|---:|---:|---:|
| Streamwise error at 10 s | 8.9142 | 8.9061 | 8.8998 |
| Transverse speed at 10 s | 0.0311 | 0.1708 | 0.1723 |
| Streamwise error at 20 s | 8.8814 | 9.4749 | 9.2360 |
| Transverse speed at 20 s | 3.8175 | 4.5108 | 3.7553 |

At 20 s the absolute gap in streamwise error fell by 40% and the absolute
gap in transverse speed by 91%. Over the 21 half-second outputs from 10 to
20 s, the RMS difference between the solvers' transverse-speed histories
fell from 1.302 to 1.170 mm/s (10%). The coefficient brings the endpoint
closer and leaves the early transverse growth unexplained.
[Trajectory metrics](../results/poiseuille-diffusion-length/comparison.csv) · [Transverse-speed history](../results/poiseuille-diffusion-length/crossflow.png)

The early transverse-speed excess is concentrated near the walls. Match
the half-support warpSPH trajectory to the DualSPHysics particle frames by
completed step count. At 8.5 s the RMS transverse speeds within 0.08 m of
either wall were 0.1421 mm/s in warpSPH and 0.0180 mm/s in DualSPHysics.
In the central half of the channel they were 0.0146 and 0.0113 mm/s.
At 10 s each solver had 200 of 1,250 fluid particles in the wall band.
Its fraction of the difference in domain mean-square transverse speed was
$(200/1250)(0.40289^2-0.06600^2)/(0.17231^2-0.03107^2)=0.880$.
The region measurements locate the growing motion. Identifying the force
that amplifies it requires measuring the work on that motion during onset.
[Step-matched regional speeds](../results/poiseuille-diffusion-length/early-wall-crossflow.csv)

To reproduce, use the unshifted commands above with warpSPH revisions
`e418b0d1` and `983cf23d`, separate output directories and the same
DualSPHysics input. Apply the same-state replay to both revisions with
the same DualSPHysics probe log. The two warpSPH runs here used the same
pre-existing working-tree changes, starting particle hashes and resolved
numerical settings. The original warpSPH profiles and all 41 DualSPHysics
particle frames reproduced the previous unshifted comparison byte for byte.
Each run retained all 1,250 fluid particles. [Source and input record](../results/poiseuille-diffusion-length/baseline-provenance.json)

The warpSPH runs took 186.53 s and 186.61 s for 15,814 steps (11.80 ms/step
for each). DualSPHysics CPU took 12.17 s for 15,812 steps (0.77 ms/step).
Five of six focused CPU diffusion tests passed in both trees. The
uncorrected-gradient cancellation test gave 0.221898 against a limit of 0.2
in both. [Original test log](../results/poiseuille-diffusion-length/baseline-tests.log) · [Changed test log](../results/poiseuille-diffusion-length/diffusion-tests.log)

### Source of the wall-pressure difference at 5 s

On the same unshifted predictor at 5.00019 s, both solvers used a matrix
fit at all 250 common wall sites. Their ghost positions agreed within 16 nm.
For these stationary horizontal walls the normal component of the body force
is zero, so pressure cloning adds no normal acceleration term.

Let $A$ be the ghost's moment matrix and
$b(f)=\sum_j (m_j/\rho_j) f_j(W_j,\partial_x W_j,\partial_z W_j)^T$.
The first row of $A^{-1}$ gives the fitted value. DualSPHysics accumulates the
absolute-density right-hand side using $m_j$ and stores the fitted density
in FP32. warpSPH fits the offset $\rho_j-\rho_0$ and supplies that offset
directly to the Tait equation. In exact arithmetic the fits differ by
$\rho_0$, since $b(1)$ is the first column of $A$.

Two controls separate the fit from the equation of state. First, evaluate
warpSPH's pressure equation using each solver's stored wall densities. Second,
accumulate $b(\rho-\rho_0)$ alongside the native DualSPHysics fit, with its
actual neighbors, weights and inverse matrix. The extra sum only writes to
the observation log. Feed its fitted offset into the same warpSPH equation.
The reference wall pressure has RMS 855 µPa in DualSPHysics.

| Wall pressure supplied | RMS difference from DualSPHysics wall pressure (µPa) | RMS difference from warpSPH wall pressure (µPa) |
|---|---:|---:|
| Native warpSPH | 12.03 | 0 |
| warpSPH equation on stored warpSPH density | 12.20 | 3.42 |
| warpSPH equation on stored DualSPHysics density | 0.0000463 | 12.03 |
| warpSPH equation on the centered DualSPHysics fit | 12.03 | 0.000144 |

The native wall-pressure difference comes from the finite-precision density
fit and the density supplied to the pressure equation. Rounding warpSPH's
fitted offset into its stored density alone leaves almost the entire
difference. Feeding DualSPHysics' stored wall densities through warpSPH's
pressure equation reduces the paired fluid pressure-acceleration difference
from 0.02317 to 0.00001481 mm/s². The native DualSPHysics wall-normal pressure
acceleration has RMS 3.285 mm/s². This test isolates one predictor and does
not measure how that discrepancy accumulates in the trajectory.
[Wall pressures by ID](../results/poiseuille-wall-pressure/warp/walls.csv) · [Wall statistics](../results/poiseuille-wall-pressure/wall-summary.json) · [Fluid acceleration controls](../results/poiseuille-wall-pressure/warp/paired-rms.csv)

To reproduce, apply both the existing rate observation patch and the
[wall fit observation patch](../scripts/experiments/dualsphysics/observe_channel_wall_fit.patch)
to the CPU build copy, then run the 5 s predictor recipe above with
`root=results/poiseuille-wall-pressure`. The replay reads the additional
`WALL_FIT` records when present. All 12 saved particle frames through 5.5 s
matched the stock unshifted run byte for byte. The earlier wall and fluid
rate observations also reproduced exactly.

### Move the subtraction outside the wall fit

On warpSPH `983cf23d`, the [experimental patch](../scripts/experiments/poiseuille-absolute-wall-fit.patch)
changes the matrix-fit input from $\rho_j-\rho_0$ to $\rho_j$ and subtracts
$\rho_0$ after the fit. Thus the wall offset becomes $L_g(\rho)-\rho_0$.
The pressure equation, FP32 arithmetic, Shepard fallback, diffusion length
$H/2$, and particle initialization are the same in both runs. Shifting and
contact are off. The experiment loads the patch into a temporary copy of the
wall module.

At the same 5 s predictor, all 250 wall pressures changed. The paired wall
pressure difference from DualSPHysics went from 12.03 to 15.49 µPa RMS. The
wall-normal pressure-acceleration difference over the 1,250 fluid particles
went from 0.02317 to 0.02199 mm/s². Subtraction order alone does not reproduce
the rounding of the DualSPHysics CPU sums in warpSPH's GPU implementation.
[Replay measurements](../results/poiseuille-wall-fit-order/replay-comparison.json)

| RMS quantity (mm/s) | DualSPHysics | Centered fit | Absolute-density fit |
|---|---:|---:|---:|
| Transverse speed at 10 s | 0.0311 | 0.1723 | 0.2049 |
| Transverse speed at 20 s | 3.8175 | 3.7553 | 4.6189 |
| Streamwise error against the exact profile at 20 s | 8.8814 | 9.2360 | 8.4626 |

Moving the subtraction lowered the 20 s streamwise error and increased
the transverse speed. Across the 21 half-second outputs from 10 to 20 s,
the RMS gap to the DualSPHysics transverse-speed history increased from
1.170 to 1.209 mm/s. The two warpSPH runs started with identical particle
fields. Matching particles by ID at 20 s gives an RMS difference of
7.72 mm in height and 28.35 mm/s in streamwise velocity. Both retained
all 1,250 particles and completed 15,814 steps, taking 186.61 s for the
centered fit and 185.60 s for the reordered fit (11.80 and 11.74 ms/step).
The reordering has a measurable trajectory effect and gives mixed accuracy
on this case. The centered fit remains the production choice.
[Velocity errors](../results/poiseuille-wall-fit-order/comparison.csv) · [Transverse history](../results/poiseuille-wall-fit-order/crossflow-history.csv) · [Paired particle differences](../results/poiseuille-wall-fit-order/paired-particles.csv)

Run the following from the checkout root in the channel benchmark environment
with `scripts/experiments` on `PYTHONPATH`. Use `mode = "replay"` for the
5 s state and `mode = "trajectory"` in a fresh process for the 20 s run.

```python
from pathlib import Path
from run_channel_drag import run_channel
from run_pcbi_tank import experiment_solver

root = Path("results/poiseuille-wall-fit-order")
dual = Path("results/poiseuille-wall-pressure")
mode = "replay"
inputs = (dual / "dual.log", dual / "dual") if mode == "replay" else None
with experiment_solver(changes=["poiseuille-absolute-wall-fit.patch"],
                       extra_modules=["warpSPH.modules.mdbc.english2025"]):
    run_channel(root / mode, "sampled", 50, 20., None, False, shifting=False,
                poiseuille=True, contact="off", rate_replay=inputs)
```

### Viscous acceleration on the unshifted 5 s state

Use the centered wall fit and the half-support density-diffusion coefficient.
At the 5.00019226 s predictor, measure the production laminar viscous
acceleration in both spatial directions. Record the fluid and wall neighbor
sums separately. For $\mathbf r_{ij}=\mathbf x_i-\mathbf x_j$, both solvers use

$$
\mathbf a_i^\nu =
\sum_j C_{ij}\,
\frac{\mathbf r_{ij}\cdot\nabla_i W_{ij}}{r_{ij}^2+\eta^2}
(\mathbf v_i-\mathbf v_j^*),
\qquad \nu=0.1\ \mathrm{m^2/s},\qquad \eta=0.004\ \mathrm m .
$$

Here $\mathbf v_j^*$ is the neighbor's fluid velocity or the velocity
assigned to a wall neighbor for viscosity. For these stationary no-slip
walls the tangential fluid velocity sampled at the ghost is reversed. The
two coefficients for common masses and densities are

$$
C_{ij}^{D}=\frac{4\nu m_j}{\rho_i+\rho_j},\qquad
C_{ij}^{W}=\nu m_j\frac{\rho_i+\rho_j}{\rho_i\rho_j},\qquad
\frac{C_{ij}^{W}}{C_{ij}^{D}}-1=\frac{(\rho_i-\rho_j)^2}{4\rho_i\rho_j}.
$$

The observed density extrema bound this relative coefficient difference
by $6.3\times10^{-11}$ on the shared state. This calculation isolates the
density weighting; the measured acceleration also depends on the kernel
gradients, reconstructed wall fields and accumulation precision.
[DualSPHysics pair force](../../DualSPHysics/src/source/JSphCpu.cpp) · [warpSPH pair force](../../warpSPH/src/warpSPH/modules/deltaSPH/_warp_viscosityDelta.py)

| Viscous acceleration (mm/s²) | DualSPHysics RMS | warpSPH RMS | Paired RMS difference |
|---|---:|---:|---:|
| Streamwise | 795.4116 | 795.4143 | 0.008814 |
| Wall-normal | 0.853222 | 0.853225 | 0.000003545 |

For the 200 fluid particles within 0.08 m of a wall the paired wall-normal
gap was 0.000006795 mm/s². Exchanging only the wall reference velocities
reduced the paired gap in the wall-neighbor contribution from
$1.58\times10^{-10}$ to $9.42\times10^{-11}$ m/s² over all particles.
The mass-specific rate of work on transverse motion,
$N^{-1}\sum_i v_{z,i}a^\nu_{z,i}$ for these equal masses, was
$-6.42980\times10^{-9}$ W/kg in DualSPHysics and
$-6.42983\times10^{-9}$ W/kg in warpSPH. Both viscosity operators damp
the measured transverse motion at essentially the same instantaneous rate.

Rebuild the DualSPHysics CPU executable with the updated
[rate observation patch](../scripts/experiments/dualsphysics/observe_channel_rates.patch)
and use the same-state recipe with `root=results/poiseuille-viscosity-state`.
The probe logs the two laminar force components accumulated inside the actual
neighbor loop and the wall velocity used by viscosity. The replay reads the
ordinary warpSPH predictor's viscous acceleration and repeats the force
evaluation with fluid neighbors, wall neighbors and the measured DualSPHysics
wall velocities. The probe reproduced all 12 stock particle frames through
5.5 s byte for byte and retained the previous predictor observations.
[Per-particle forces](../results/poiseuille-viscosity-state/warp/particles.csv) · [Wall inputs](../results/poiseuille-viscosity-state/warp/walls.csv) · [Regional RMS differences](../results/poiseuille-viscosity-state/warp/paired-rms.csv) · [Force and work comparison](../results/poiseuille-viscosity-state/comparison.json)

### Kick and drift in the unshifted channel

warpSPH's `velocityVerlet` kicks the velocity through half a timestep,
drifts the position through a full timestep with that velocity, evaluates
acceleration at the drifted position, then applies the second half kick.
The shifted and unshifted warpSPH channel runs both inherited
`symplecticEuler` from the dam-break preset through `openFlowCase`.
Their saved configurations record the same integrator with shifting enabled
and disabled. [Shifted configuration](../results/poiseuille-native-shift/warp-on/resolvedConfiguration.json) · [Unshifted configuration](../results/poiseuille-native-shift/warp-off/resolvedConfiguration.json)

warpSPH's `symplecticEuler` and the DualSPHysics reference case's
`Symplectic` both evaluate acceleration at a predicted midpoint and
advance the original velocity with that midpoint acceleration. With
$h=\Delta t/2$, the position and velocity stages are

$$
x_m=x_n+h v_n,\qquad v_m=v_n+h a_n,\qquad
v_{n+1}=v_n+\Delta t\,a_m,\qquad
x_{n+1}=x_n+h(v_n+v_{n+1}).
$$

DualSPHysics adds one displacement to a double-precision position. The
warpSPH run adds $h v_n$ and $h v_{n+1}$ separately to a single-precision
position. [warpSPH integrators](../../warpSPHIntegrators/src/warpSPHIntegrators/drivers/mechanics/verlet.py) · [DualSPHysics CPU predictor and corrector](../../DualSPHysics/src/source/JSphCpu.cpp)

At 5.00019226 s the two runs started the step with identical fluid
velocities and densities for all 1,250 IDs. Repacking the positions into
warpSPH's precision introduced a 6.60 nm RMS transverse difference at
the start. The timestep was 1.26491 ms. The table compares measured
changes within each solver, pairing particles by their original IDs.

| Transverse quantity | DualSPHysics | warpSPH |
|---|---:|---:|
| RMS velocity change (mm/s) | 0.00377350 | 0.00377588 |
| RMS displacement required by the trapezoidal drift (nm) | 38.63 | 38.63 |
| RMS error in the stored displacement relative to that drift (nm) | <0.000001 | 9.30 |
| Particles whose stored height stayed the same | 0 | 150 |

The paired RMS velocity-change difference was 0.00003743 mm/s. Multiplying
the measured midpoint acceleration difference by the timestep reproduces
that gap to the quoted precision. Holding warpSPH's two velocities fixed
and rounding the position just once in an offline calculation changed 349
final heights and reduced the drift error to 5.13 nm RMS.

The density correctors also differ. Write $R_m$ for the total midpoint
density rate, $C_m(v)$ for its velocity-linear continuity term evaluated on
midpoint geometry and density, and $\bar v=(v_n+v_{n+1})/2$. The updates are

$$
\rho_{n+1}^{\rm Dual}=\rho_n\frac{1+\epsilon}{1-\epsilon},
\quad \epsilon=\frac{hR_m}{\rho_m},\qquad
\rho_{n+1}^{\rm warp}=\rho_n+\Delta t\,[R_m-C_m(v_m)+C_m(\bar v)].
$$

Evaluating each expression in its implementation's arithmetic reproduced
every stored fluid density. Applying the DualSPHysics expression to warpSPH's
own midpoint inputs changed 18 of 1,250 final densities. The corrector runs
after the midpoint force evaluation. This one-step replay measures the
immediate differences and leaves their accumulated effect at 20 s open.

To reproduce, apply the [step observation patch](../scripts/experiments/dualsphysics/observe_channel_step.patch)
alongside the rate observation patch in the same disposable CPU source tree.
Run the same-state recipe above with `root=results/poiseuille-integrator-step`.
All 12 DualSPHysics particle CSVs through 5.5 s matched the uninstrumented run byte for byte.
[Recorded stages by particle ID](../results/poiseuille-integrator-step/warp/integrator-stages.csv) · [Step statistics](../results/poiseuille-integrator-step/warp/integrator-step.json)

### Pressure and viscosity work during unshifted transverse growth

Start both solvers from rest using the half-support warpSPH run and the
DualSPHysics mode-1 reference configuration above. Track the 200 fluid
particles initially within one kernel support (0.08 m) of either wall and
also the full set of 1,250 fluid particles. Each particle has the same mass.
At every measured step the same IDs still make up the wall band.

For either cohort let $\langle\cdot\rangle$ be its particle mean. The
specific kinetic energy of transverse motion is $K_z=\langle v_z^2\rangle/2$.
For each accepted kick use its actual midpoint force and the two accepted
velocities to measure the signed work per unit mass in J/kg,

$$
W^q_z=\sum_n \Delta t_n
\left\langle \frac{v_{z,n}+v_{z,n+1}}{2}\,a^q_{z,m}\right\rangle,\qquad
q\in\{\text{pressure},\text{viscosity}\}.
$$

Positive work supplies transverse energy. Compare the sum to the independent
endpoint change $K_{z,\rm end}-K_{z,\rm start}$. Both force terms include
fluid and wall neighbors. The streamwise drive has zero transverse component.

Over the 1,581 kicks between the 8 s and 10 s output frames, pressure
supplied transverse energy and viscosity removed it on both trajectories.

| Cohort | Solver | Pressure work (µJ/kg) | Viscous work (µJ/kg) | Measured energy change (µJ/kg) |
|---|---|---:|---:|---:|
| Near-wall | DualSPHysics | +0.385498 | −0.383460 | +0.002038 |
| Near-wall | warpSPH | +15.666032 | −15.586749 | +0.079283 |
| All fluid | DualSPHysics | +0.093185 | −0.093421 | −0.000236 |
| All fluid | warpSPH | +3.239872 | −3.226205 | +0.013667 |

The budgets were already different in the first measured half-second,
6–6.5 s. Near-wall pressure supplied 0.03806 µJ/kg in warpSPH and
0.00971 µJ/kg in DualSPHysics. From 7.5 to 8 s their near-wall energy
changes had opposite signs (+0.001277 and −0.000253 µJ/kg respectively).
From 8 to 10 s warpSPH had about 41 times as much near-wall pressure work
and 41 times as much viscous energy loss. Dividing each by the trapezoidal
time integral of $\langle v_z^2\rangle$ gives pressure and viscosity rates
of +198.53 and −197.52 s⁻¹ in warpSPH versus +124.97 and −124.31 s⁻¹ in
DualSPHysics. Those rates depend on the spatial pattern of velocity and
pressure. In the final half-second the pressure rates were already close
(198.40 and 198.05 s⁻¹), although the absolute pressure work was 8.050 and
0.255 µJ/kg. The measurement identifies what supplies and removes energy
on each trajectory. The cause of the earlier difference in motion remains open.

For 8–10 s the near-wall work sum agreed with the endpoint energy change
within $2.2\times10^{-15}$ J/kg on both runs. All 21 DualSPHysics particle
CSVs matched the uninstrumented reference byte for byte. The warpSPH
whole-channel and wall-band RMS transverse speeds matched the prior run
at every accepted step through 10 s. With observation enabled warpSPH took
125.75 s for 7,906 steps (15.91 ms/step) and DualSPHysics took 11.37 s for
7,907 steps (1.44 ms/step). The comparison ends at completed step 7,906.
[Half-second budgets](../results/poiseuille-transverse-work/windows.csv) · [Every accepted kick](../results/poiseuille-transverse-work/steps.csv) · [Near-wall work figure](../results/poiseuille-transverse-work/wall-work.png)

To reproduce, apply the [rate observer](../scripts/experiments/dualsphysics/observe_channel_rates.patch)
and then the [work observer](../scripts/experiments/dualsphysics/observe_channel_work.patch)
to a build copy of the DualSPHysics CPU source. With the fixed-step generated
case and instrumented executable from the recipe above, run

```bash
root=results/poiseuille-transverse-work
mkdir -p "$root"
set -o pipefail
"$probe_exe" "$case" "$root/dual" -shifting:none -ompthreads:4 -tmax:10.001 -sv:binx,info,csv -svres:1 | gzip -1 > "$root/dual.log.gz"
python scripts/experiments/run_channel_drag.py "$root/warp" sampled --poiseuille --no-shifting --contact off --steps 7906 --until 10.001 --work-steps 4744 7906 --no-video
python scripts/experiments/compare_channel_work.py "$root"
```

### Where the excess transverse pressure work develops

Track the same 200 near-wall fluid IDs from rest for 7,906 kicks. Each of
the eight initial heights has 25 particles spaced along the periodic
channel. At every kick, write $v=(v_{z,n}+v_{z,n+1})/2$ and $a=a^p_{z,m}$.
Subtract each initial row's instantaneous mean to obtain $v'$ and $a'$.
The pressure work separates exactly into two measured contributions,

$$
W^p_z=\sum_n\Delta t_n
\left(\langle\bar v_r\bar a_r\rangle_r+\langle v'a'\rangle_i\right).
$$

The first term measures motion shared by a row. The second measures how
pressure accelerates particles differently along that row. By 6–6.5 s
the shared contributions are close. The along-row contribution accounts
for 98.5% of the inter-solver work difference in this interval.

| 6–6.5 s, near-wall fluid | DualSPHysics | warpSPH |
|---|---:|---:|
| RMS fluid pressure departure from its row mean (mPa) | 0.0208 | 0.2484 |
| Work on motion shared by each row (µJ/kg) | 0.00948 | 0.00990 |
| Work on motion varying along each row (µJ/kg) | 0.00023 | 0.02817 |

Over 8–10 s, $W^p_z=T\,v_{\rm rms}a_{\rm rms}C$, where $C=\langle
va\rangle/(v_{\rm rms}a_{\rm rms})$ averages over particles and kicks
of equal duration. Relative to DualSPHysics, warpSPH has 5.06 times the
transverse speed, 6.18 times the transverse pressure acceleration and
1.30 times the alignment. Their product gives the observed 40.64-fold
work ratio. DualSPHysics itself already applies a transverse pressure
acceleration on kick zero, earlier than warpSPH's first on kick 58.

To identify which pressure values supply the work, reevaluate warpSPH's
configured pressure force on each actual midpoint,

$$
a^p_{i,z}=-\frac{1}{\rho_i}\sum_j\frac{m_j}{\rho_j}
(p_i+p_j)\,\partial_{z_i}W_{ij}.
$$

Replace pressure values by their current row mean, first on wall particles
alone, then on both wall and fluid particles. Use the same particle IDs,
positions, densities, neighbors and endpoint velocities for each evaluation.
Only the original forces advance the trajectory.

| Pressure supplied to warpSPH | Work at 6–6.5 s (µJ/kg) | Work at 8–10 s (µJ/kg) |
|---|---:|---:|
| Measured fluid and wall pressure | 0.03806 | 15.66603 |
| Measured fluid pressure, row-mean wall pressure | 0.03464 | 13.05727 |
| Row-mean fluid and wall pressure | 0.00992 | 0.03338 |

At fixed geometry the operator is linear in pressure. Subtraction therefore
attributes 13.02389 µJ/kg (83.1%) to along-row fluid pressure variation and
2.60877 µJ/kg (16.7%) to along-row wall pressure variation at 8–10 s. Grouping
forces by neighbor type assigns 7.71619 µJ/kg to wall neighbors because
each wall pair also acts through the target fluid
particle's own pressure $p_i$.

One full rerun changed the velocity used for the continuity part of the
density corrector. The default uses $C_m((v_n+v_{n+1})/2)$. The existing
midpoint option uses $C_m(v_m)$, so $\rho_{n+1}=\rho_n+\Delta t\,R_m$.
Here $C_m$ is the continuity term and $R_m$ is the full midpoint density
rate including diffusion. This change increased 8–10 s pressure work to
17.81333 µJ/kg and 10 s near-wall RMS transverse speed from 0.40289 to
0.43463 mm/s, compared with 0.06600 mm/s in DualSPHysics. The default time-centering thus
reduces the observed growth in this test. The upstream source of the
along-row fluid pressure variation remains open.

All 21 DualSPHysics particle CSVs matched the reference byte for byte. The
observed warpSPH baseline reproduced its previous near-wall and whole-channel
RMS transverse speeds at all 7,907 recorded states. For both solvers the new
particle-level work sums reproduce the previous wall-band pressure work at
every overlapping kick (3,162 kicks).
[Pressure history](../results/poiseuille-pressure-onset/pressure-onset.png) · [Interval measurements](../results/poiseuille-pressure-onset/pressure-windows.csv) · [Work by initial row](../results/poiseuille-pressure-onset/pressure-layers.csv) · [First nonzero kick by field](../results/poiseuille-pressure-onset/first-kicks.csv)

For reproduction apply the [pressure observer](../scripts/experiments/dualsphysics/observe_channel_pressure.patch)
after the rate and work patches in the disposable DualSPHysics CPU tree,
rebuild, and repeat the preceding DualSPHysics command with
`root=results/poiseuille-pressure-onset`. Use the same case and executable
settings. Run the following from the checkout root with the benchmark
Python environment active.

```bash
root=results/poiseuille-pressure-onset
args=(sampled --poiseuille --no-shifting --contact off --steps 7906 --until 10.001 --work-steps 0 7906 --pressure-trace --no-video)
python scripts/experiments/run_channel_drag.py "$root/warp" "${args[@]}"
driver=$(mktemp -d)
cp scripts/experiments/run_channel_drag.py "$driver/"
patch --fuzz=0 -d "$driver" -p1 < scripts/experiments/poiseuille-midpoint-continuity.patch
PYTHONPATH="$PWD/scripts/experiments:${PYTHONPATH:-}" python "$driver/run_channel_drag.py" "$root/warp-midpoint" "${args[@]}"
python scripts/experiments/compare_channel_pressure.py "$root" results/poiseuille-transverse-work
```

### Padé density corrector in the unshifted channel

Use the same 1,250 fluid particles, timestep, midpoint predictor, forces
and mDBC wall update as the pressure-onset run. At each full-step
corrector, set the accepted fluid density from the starting density
$\rho_n$, midpoint density $\rho_m$ and complete midpoint rate $R_m$
(continuity and diffusion). For $d=\Delta t\,R_m$ the DualSPHysics
Symplectic update and its increment form are algebraically identical,

$$
\rho_{n+1}=\rho_n\frac{1+d/(2\rho_m)}{1-d/(2\rho_m)}
=\rho_n+\frac{d\,(\rho_n/\rho_m)}{1-d/(2\rho_m)} .
$$

DualSPHysics evaluates the ratio in double and stores the result in FP32.
To evaluate the same equation in the FP32 solver, let $g$ be the rounded
explicit midpoint result and $b=g-\rho_n$. Subtract $g$ from the Padé
equation and solve for the remaining increment,

$$
\rho_{n+1}=g+
\frac{(d-b)+(d/\rho_m)(\rho_n-\rho_m+b/2)}
     {1-d/(2\rho_m)}.
$$

The GPU evaluates $d-b$ with one fused multiply-add. This retains the
rounding information from $\Delta t R_m$ when $d$ and $b$ nearly agree.
At the saved 5 s DualSPHysics step, the increment form reproduces all
1,250 accepted fluid densities. On that same step, the explicit midpoint
update $\rho_n+d$ also rounds to those same densities.
[DualSPHysics fluid corrector](../../DualSPHysics/src/source/JSphCpu.cpp) · [Per-particle stages](../results/poiseuille-integrator-step/warp/integrator-stages.csv)

Over 7,906 steps from rest, all 9,882,500 accepted fluid densities matched
the rounded DualSPHysics formula evaluated on the same warpSPH inputs.
On this trajectory, explicit midpoint would round to a different density
on just two particle updates. After feedback through later steps, near-wall
pressure acceleration first differs between the Padé and explicit midpoint
runs on kick 2,200 (2.783 s).

| Channel run | Near-wall transverse pressure work, 8–10 s (µJ/kg) | Near-wall RMS transverse speed at 10 s (mm/s) | Whole-channel RMS streamwise error at 10 s (mm/s) |
|---|---:|---:|---:|
| DualSPHysics | 0.38550 | 0.06600 | 8.9142 |
| warpSPH default | 15.66603 | 0.40289 | 8.8998 |
| warpSPH explicit midpoint | 17.81333 | 0.43463 | 8.8981 |
| warpSPH Padé | 17.49032 | 0.43750 | 8.8989 |

The Padé corrector increases the default run's excess pressure work on
this case. A preliminary evaluation using the direct FP32 increment form
gave 17.68134 µJ/kg and differed from the rounded reference by one FP32
spacing on four updates. Evaluating the residual removed those four
same-input mismatches as a source of uncertainty in the final comparison.
[Pressure work and velocity errors](../results/poiseuille-pade/warp-checked/comparison.csv) · [Density verification](../results/poiseuille-pade/warp-checked/density-check.json) · [Half-second measurements](../results/poiseuille-pade/warp-checked/comparison-windows.csv)

With the pressure-onset runs above available, run the following commands
in the same benchmark environment. The temporary experiment replaces only
the final fluid density before normal step finalization. The observer
checks the density *after* finalization against the DualSPHysics arithmetic
on the actual inputs to each step.

```bash
root=results/poiseuille-pade/warp-checked
python scripts/experiments/run_channel_pade.py "$root"
python scripts/experiments/compare_channel_pade.py "$root" results/poiseuille-pressure-onset
```

### First operator in the warpSPH DualSPHysics scheme

The named scheme in warpSPH commit `55d135e6` uses DualSPHysics 5.4.355's
`DensityDT=1` equation for the density rate at fluid particle $i$,

$$
D_i=\delta H c_0\sum_{j\in F_i\cup B_i} m_j
\left(\frac{\rho_i}{\rho_j}-1\right)
\frac{\mathbf r_{ij}\cdot\nabla_i W_{ij}}{|\mathbf r_{ij}|^2+(0.05H)^2}.
$$

$H=2h$ is the compact support radius, $\mathbf r_{ij}=\mathbf x_i-\mathbf
x_j$, $m_j$ is particle mass, and $B_i$ contains the physical sampled mDBC
wall particles within support. Ghost interpolation sites carry no mass in
this sum. The shared diffusion traversal supplies the actual neighbor
masses, positions and uncorrected gradients. Its ordinary exterior scale is
$\delta h c_0$, so the pair module supplies the factor of two. The ordinary
channel control diffuses over fluid neighbors using the Fourtakas option
with zero hydrostatic correction and a different denominator, as derived
above. This first change leaves the pressure, viscosity and time integration
on the existing warpSPH step.
[DualSPHysics pair equation](https://github.com/DualSPHysics/DualSPHysics/blob/ef3721a8/src/source/JSphCpu.cpp#L925-L936)

The replay evaluates the rate at each of the same 1,250 fluid IDs. In one
evaluation warpSPH uses the densities that DualSPHysics assigned to the
walls, in the other it reconstructs them from the same fluid state. All
entries below are RMS density rates in kg/(m³·s). The last two columns
are paired per-particle errors.

| Predictor time | DualSPHysics rate | Shared wall densities | warpSPH wall densities |
|---:|---:|---:|---:|
| 5.00019 s | 9.57057e−5 | 3.91e−10 | 7.16e−7 |
| 8.50020 s | 1.78629e−4 | 7.30e−10 | 6.76e−7 |

At 8.5 s the wall-neighbor contribution alone had RMS $4.1205\times10^{-5}$
on the 200 near-wall fluid particles. Its paired error with shared wall
densities was $1.50\times10^{-10}$ there. The frozen-state inputs preserve
fluid velocities and densities exactly in FP32, with up to 15 nm of position
rounding at fluid sites and 34 nm at wall sites.
[5 s rates](../results/dual-case-survey/scheme/5s/paired-rms.csv) ·
[8.5 s rates](../results/dual-case-survey/scheme/8.5s/paired-rms.csv)

For 2D Wendland C2, Core computes the analytic gradient coefficient
$-35/(4\pi h^4)$ and DualSPHysics stores $-2.7852/h^4$. The coefficient
ratio is 0.999995870. Multiplying the already saved warpSPH rates by
that known ratio gives paired errors of $4.96\times10^{-11}$ and
$5.47\times10^{-11}$ on the shared 5 and 8.5 s states respectively.
The integrated trajectory below uses the ordinary Core kernel.
[DualSPHysics Wendland constants](https://github.com/DualSPHysics/DualSPHysics/blob/ef3721a8/src/source/FunSphKernel.h#L198-L229)

The second supported kernel, cubic spline, was exercised with a separate
DualSPHysics run on the same channel and lattice. Match the fixed timestep to
warpSPH's cubic run (1.34982972 ms). At step 3,953 (5.33588 s) the reference
rate was $1.30542\times10^{-3}$ kg/(m³·s) RMS. The per-particle difference
was $2.95\times10^{-10}$ with matched wall densities and $4.90\times10^{-7}$
with warpSPH's own wall densities. This compares the diffusion term only.
[Matched cubic rates](../results/dual-case-survey/scheme/cubic/warp/paired-rms.csv) ·
[Cubic inputs](../results/dual-case-survey/scheme/cubic/warp/inputs.json)

Starting again from rest, 7,906 full steps give the following results.
Near-wall means within one support radius. Pressure work is the sum of
the wall-normal pressure acceleration times the mean pre/post-kick
wall-normal velocity and the step duration, averaged over that fluid band.
The streamwise error is relative to the exact startup profile at the
actual particle positions.

| Run | Near-wall pressure work 8–10 s (µJ/kg) | Near-wall RMS transverse speed at 10 s (mm/s) | Whole-channel RMS streamwise error (mm/s) |
|---|---:|---:|---:|
| DualSPHysics 5.4.355 | 0.38550 | 0.06600 | 8.9142 |
| warpSPH control | 15.66603 | 0.40289 | 8.8998 |
| warpSPH with mode 1 | 8.29948 | 0.24585 | 8.9116 |

Changing only the diffusion operator removes 47% of the control's
pressure work. The resulting pressure work is still 21.5 times the
DualSPHysics value. These measurements qualify fixed-support diffusion on sampled channel walls
for both kernels and its trajectory effect with Wendland C2. The symplectic integrator, wall
reconstruction and remaining force operators require their own checks.
[Warp ablation](../results/dual-case-survey/scheme/trajectory/comparison.csv) ·
[DualSPHysics control](../results/poiseuille-pade/warp-checked/comparison.csv)

Using this warpSPH branch and the DualSPHysics rate probes from the
preceding sections, reproduce both evaluations with the channel driver.

```bash
root=results/dual-case-survey/scheme
channel=(python scripts/experiments/run_channel_drag.py)
opts=(sampled --poiseuille --no-shifting --contact off --scheme DualSPHysics)
"${channel[@]}" "$root/5s" "${opts[@]}" --no-video --replay-rates results/poiseuille-same-state/dual.log results/poiseuille-same-state/dual
"${channel[@]}" "$root/8.5s" "${opts[@]}" --no-video --replay-rates results/poiseuille-ddt/onset.log results/poiseuille-ddt/onset
"${channel[@]}" "$root/trajectory" "${opts[@]}" --steps 7906 --until 10.001 --work-steps 6325 7906
python scripts/experiments/compare_channel_ddt1.py "$root/trajectory" results/poiseuille-pressure-onset/warp
```

For the cubic run, copy the fixed-step input pair from the preceding
sections and set the timestep to the cubic channel value in the copy.
The output interval saves the accepted state at the observed step.

```bash
mkdir -p "$root/cubic/case"
cp results/poiseuille-re10/dualsphysics-dt/Poiseuille.bi4 "$root/cubic/case/"
sed 's/value="0.001264910766528468"/value="0.0013498297225513916"/' \
    results/poiseuille-re10/dualsphysics-dt/Poiseuille.xml > "$root/cubic/case/Poiseuille.xml"
"$probe_exe" "$root/cubic/case/Poiseuille" "$root/cubic/matched" -cubic -shifting:none \
    -ompthreads:4 -tmax:5.34 -tout:5.33574 -sv:binx,info,csv -svres:1 > "$root/cubic/matched.log"
"${channel[@]}" "$root/cubic/warp" "${opts[@]}" --no-video --kernel CubicSpline \
    --replay-rates "$root/cubic/matched.log" "$root/cubic/matched"
```

### Symplectic predictor and density corrector in the reference scheme

warpSPH commit `4ace15b0` reuses the existing symplectic position and velocity
updates. DualSPHysics 5.4.355 evaluates the full density rate $R$ (continuity
and diffusion) once at each force stage. For unshifted fluid with contact off,
write $m$ for the predicted midpoint and $a$ for total acceleration:

$$
(x_m,v_m,\rho_m)=(x_n,v_n,\rho_n)+\tfrac12\Delta t\,(v_n,a_n,R_n),
\qquad v_{n+1}=v_n+\Delta t\,a_m,
\qquad x_{n+1}=x_n+\tfrac12\Delta t\,(v_n+v_{n+1}).
$$

The corrector uses the dimensionless fractional density change
$q=\Delta t R_m/\rho_m$ and accepts
$\rho_{n+1}=\rho_n(1+q/2)/(1-q/2)$.
The earlier DDT1-only scheme integrated density with an extra continuity
evaluation at $(v_n+v_{n+1})/2$. The intermediate control disables that
evaluation and uses $\rho_n+\Delta t R_m$. The production corrector
uses the same $R_m$ with the rational update.
[Reference predictor and corrector](https://github.com/DualSPHysics/DualSPHysics/blob/ef3721a8/src/source/JSphCpu.cpp#L1687-L1931) · [DualSPHysics time integration, §3.7](https://github.com/DualSPHysics/DualSPHysics/wiki/3.-SPH-formulation#37-time-stepping)

| Re = 10 unshifted channel | Near-wall transverse pressure work, 8–10 s (µJ/kg) | Near-wall RMS transverse speed, 10 s (mm/s) | RMS streamwise error, 10 s (mm/s) |
|---|---:|---:|---:|
| DDT1 with drift-velocity continuity | 8.29948 | 0.24585 | 8.91159 |
| DDT1 with explicit midpoint density | 9.36666 | 0.28805 | 8.90841 |
| DDT1 with symplectic density corrector | 9.34717 | 0.28693 | 8.90860 |
| DualSPHysics 5.4.355 | 0.38550 | 0.06600 | 8.91417 |

The three warpSPH runs started from the same fluid state and used the same
DDT1, kernel, pressure force, viscosity, walls, forcing and fixed timestep.
All completed 7,906 steps. All three forced the summed-pressure option in
the benchmark. The rational update alone changed work by −0.01949 µJ/kg.
Using the reference time update as a whole increased pressure work on this
trajectory. [Ablation CSV](../results/dual-case-survey/symplectic/comparison.csv)

Two stage checks identify what the trajectory comparison can establish:

* At the recorded 5.00019 s channel state, warpSPH recalculated the forces
  itself. Its midpoint densities matched those of all 1,250 DualSPHysics
  fluid particles. RMS differences in transverse velocity were
  $1.47\times10^{-8}$ m/s at the midpoint and $3.64\times10^{-8}$ m/s at
  acceptance. [All stages by ID](../results/dual-case-survey/symplectic/step/integrator-stages.csv)
* During the 5 mm Lobovský wall impact, the CPU reference recorded both
  acceleration and density rate for all 7,200 fluids at step 6,800,
  $t=0.4444473$ s. Their RMS density change was
  0.10997 kg/m³. Feeding those measured rates to the registered warpSPH
  integrator isolated the update from the force laws. The accepted RMS
  errors were $2.44\times10^{-8}$ m per position component,
  $1.20\times10^{-9}$ m/s per velocity component, and
  $2.85\times10^{-6}$ kg/m³ in density against the logged values.
  For particle 11666 the starting density was 942.22650 kg/m³.
  DualSPHysics and the registered corrector both gave 939.31982 kg/m³,
  while explicit midpoint gave 939.32002 kg/m³. Particle frame 334
  immediately following this step matched the uninstrumented benchmark
  binary byte for byte. [Impact replay and reference increments](../results/dual-case-survey/symplectic/impact/integration-cuda-0.json)

To recreate the intermediate control with warpSPH at `8bd4c09b`, copy the
channel driver and apply the existing single-line midpoint patch in that copy.
Use the normal benchmark environment with the checkout selected on its
Python path. Use warpSPH at `4ace15b0` for the production run and replay:

```bash
root=results/dual-case-survey/symplectic
trial=$(mktemp -d)
cp scripts/experiments/run_channel_drag.py "$trial/"
patch --fuzz=0 -d "$trial" -p1 < scripts/experiments/poiseuille-midpoint-continuity.patch
export PYTHONPATH="$PWD/scripts/experiments:$PWD/scripts:${PYTHONPATH:-}"
opts=(sampled --poiseuille --no-shifting --contact off --scheme DualSPHysics)
runopts=(--steps 7906 --until 10.001 --work-steps 6325 7906)
# warpSPH 8bd4c09b
python "$trial/run_channel_drag.py" "$root/midpoint" "${opts[@]}" "${runopts[@]}"
# warpSPH 4ace15b0
python scripts/experiments/run_channel_drag.py "$root/symplectic" "${opts[@]}" "${runopts[@]}"
python scripts/experiments/run_channel_drag.py "$root/step" "${opts[@]}" --no-video \
    --replay-rates results/poiseuille-integrator-step/dual.log results/poiseuille-integrator-step/dual
python scripts/experiments/compare_channel_symplectic.py "$root" \
    results/dual-case-survey/scheme/trajectory results/poiseuille-pade/warp-checked/comparison.csv
```

For the impact replay, apply the existing
[stage observer](../scripts/experiments/dualsphysics/observe_channel_step.patch)
in a separate DualSPHysics 5.4.355 CPU source build. Set the observer's
`Nstep` to 6800. Use the [5 mm Lobovský input](dualsphysics-dambreak.md#lobovský-h300-impact).

```bash
mkdir -p "$root/impact"
"$probe_exe" results/dual-case-survey/dambreak/dp5mm/Lobovsky "$root/impact/run" \
    -cpu -ompthreads:4 -tmax:0.445 -sv:binx,info -svres:1 > "$root/impact/dual.log"
python scripts/experiments/dualsphysics/replay_symplectic.py "$root/impact" --device cuda:0
```

### Pressure equation selected by the reference preset

For the unshifted Wendland reference, DualSPHysics 5.4.355 computes
$\mathbf a_i^p=-\sum_j m_j (p_i+p_j)\nabla_i W_{ij}/(\rho_i\rho_j)$.
The channel driver explicitly selects this existing warpSPH operator.
The named warpSPH reference preset at `4ace15b0` still inherits the
Antuono pressure option. For a negative-pressure query outside the
surface class that option uses $p_j-p_i$ in the numerator. The force
difference for those queries at fixed inputs is consequently
$2p_i\sum_j m_j\nabla_i W_{ij}/(\rho_i\rho_j)$, which can be small on
an approximately symmetric lattice. [DualSPHysics force](https://github.com/DualSPHysics/DualSPHysics/blob/ef3721a8/src/source/JSphCpu.cpp#L859-L865)

In the saved 5.00019 s channel predictor, supplying the same recorded
fluid and wall pressures to each operator changed the transverse
acceleration of 600 of 1,250 particles. The RMS discrepancy against
DualSPHysics was $4.08\times10^{-6}$ m/s² with the inherited option and
$1.47\times10^{-8}$ m/s² with the pressure sum, on a reference signal of
$3.28\times10^{-3}$ m/s². Both operators gave the same results on the
200 near-wall particles in that state. The pressure-choice difference
affects the public preset. The channel pressure-work comparison above
already uses the pressure sum throughout.
[Per-particle pressures and accelerations](../results/dual-case-survey/symplectic/step/particles.csv) · [Errors by region](../results/dual-case-survey/symplectic/step/paired-rms.csv)

### Why the unshifted channel still has excess transverse pressure work

With the reference density corrector and DDT1, the near-wall fluid receives
9.347 µJ/kg of transverse pressure work in warpSPH and 0.3855 µJ/kg in
DualSPHysics from 8 to 10 s. The eight material rows contain 200 particles.
Work uses every accepted velocity increment and the midpoint pressure force.
The work ratio is the product of the ratios of RMS transverse speed (3.96),
RMS transverse pressure acceleration (4.75) and their alignment (1.29).
The first half-second interval above a factor of ten is 7.5–8 s (20.1×).
Pressure already varies along a material row at 3–3.5 s, with RMS 0.0119 mPa
in warpSPH and 0.00363 mPa in DualSPHysics, while work differs by only 1.5%.
[Half-second work and pressure](../results/channel-density-source/pressure-windows.csv) · [Pressure and work histories](../results/channel-density-source/pressure-onset.png)

For this 2D channel write $u,w$ for streamwise and transverse velocity and
$V_j=m_j/\rho_j$. The reference continuity equation and its streamwise
contribution from the row-mean velocity profile are

$$
C_i=\rho_i\sum_j V_j\big[(u_i-u_j)\partial_{x_i}W_{ij}
                       +(w_i-w_j)\partial_{z_i}W_{ij}\big],\qquad
S_i=\rho_i\sum_j V_j(\bar u_{r(i)}-\bar u_{r(j)})\partial_{x_i}W_{ij}.
$$

Here $r(i)$ is the particle's initial row and bars are instantaneous row
means. The physical walls have zero velocity in continuity. For an exactly
uniform row, contributions to $S_i$ can be nonzero as neighbouring rows
slide past it, but a translation by one particle spacing repeats the same
sum at the next particle. Unequal spacing or heights can therefore turn
the same mean shear into different density rates along the row.

For each contribution $Q$ to the density rate, the signed covariance
$\langle\rho' Q'\rangle$ measures its instantaneous contribution to
$\tfrac12 d\langle(\rho')^2\rangle/dt$. A prime subtracts the current
mean of the same material row. A positive value amplifies existing density
variation. We sampled every eighth corrector, separately accumulating the
existing terms in each solver. These are sampled rate contributions;
time integration of the Padé update can also affect accepted density.

| Contribution at 6–6.5 s | warpSPH | DualSPHysics |
|---|---:|---:|
| Streamwise continuity, entire $u$ field | 966.5 | 9.15 |
| From mean shear $S$ | 935.2 | 7.31 |
| From departures from row-mean $u$ | 31.2 | 1.83 |
| Transverse continuity | −422.6 | −4.29 |
| DDT1 density diffusion | −540.3 | −4.99 |

Units are $10^{-12}$ (kg/m³)²/s. Mean shear supplies 97% of the streamwise
contribution in warpSPH during this interval. Its share varies with time,
reaching 66% for the pooled 8–10 s interval. During 8–10 s, reevaluating
only the warpSPH pressure force with each wall row's mean pressure leaves
7.820 of the original 9.347 µJ/kg. Using the row means for fluid pressures
as well leaves 0.0168 µJ/kg. These evaluations hold velocities, volumes and
neighbours fixed. [Covariances, RMS rates and split residuals](../results/channel-density-source/density-windows.csv)

To separate velocity profile from particle arrangement, we evaluated $S_i$
with the same warpSPH continuity operator on accepted particle states from
each solver. DualSPHysics positions and densities in this replay come from its
exported particle CSVs. The covariance measurements above use the native
corrector directly. At 8.00056 s, switching between the two measured row-mean velocity
profiles gives 2181.34 and 2181.37 on the warpSPH state and 340.14 on the
DualSPHysics state with either profile. The table gives the RMS of
$S_i-\bar S_{r(i)}$ in $10^{-6}$ kg/(m³ s), using each state's own profile.
Each coordinate control acts on fluid positions and rebuilds the neighbours.
Uniform spacing retains each row's streamwise translation, and uniform height
retains its current mean height. The density control retains each row's
mean density and the original particle masses.

| Input to the same continuity sum at 8.00056 s | warpSPH state | DualSPHysics state |
|---|---:|---:|
| Observed positions and densities | 2181.34 | 340.14 |
| Uniform streamwise spacing only | 791.69 | 196.88 |
| Uniform height within each row only | 1775.19 | 228.30 |
| Both position controls together | 8.86 | 1.06 |
| Uniform density within each row only | 2188.71 | 341.13 |

At 4.0009 s the original values are already 46.73 and 8.52. Uniform spacing
alone reduces the warpSPH value to 10.16 then. The intervening calculation
identifies how differences in particle arrangement feed pressure. It leaves
open which earlier update first produces the excess relative displacement
in warpSPH. Both solvers evolved freely. The observed DualSPHysics run
reproduced all 21 uninstrumented particle CSVs byte for byte, and the warpSPH
near-wall RMS speed matched its uninstrumented run at every accepted step.
[Velocity profiles exchanged between states](../results/channel-density-source/crossed/crossed-states.csv) · [All position and density controls](../results/channel-density-source/crossed/shear-replay.csv)

Use the same fixed-step input, CPU build and warpSPH environment as for the
symplectic comparison above. In a separate stock DualSPHysics 5.4.355 CPU
source tree, apply the [density observer](../scripts/experiments/dualsphysics/observe_channel_density.patch)
from `src/source` with `patch -p1` and rebuild. In the commands below,
`probe_exe` is the resulting executable. The earlier uninstrumented CPU
frames and pressure trace supply the independent trajectory control.

```bash
root=results/channel-density-source
prior=results/poiseuille-pressure-onset
mkdir -p "$root"
"$probe_exe" results/poiseuille-re10/dualsphysics-dt/Poiseuille "$root/dual" \
    -shifting:none -ompthreads:4 -tmax:10.001 -sv:binx,info,csv -svres:1 > "$root/dual.log"
python scripts/experiments/run_channel_drag.py "$root/warp" sampled --poiseuille \
    --no-shifting --contact off --scheme DualSPHysics --steps 7906 --until 10.001 \
    --work-steps 0 7906 --pressure-trace
python scripts/experiments/compare_channel_density_source.py "$root" "$prior" \
    results/dual-case-survey/symplectic/symplectic
python scripts/experiments/replay_channel_shear.py "$root/crossed" "$prior/dual"
```

### Minimum-image displacement and the streamwise seam

The unshifted, contact-off channel uses continuous particle coordinates.
The predictor and corrector advance $x$ in the same coordinate system.
For interactions on the periodic streamwise axis of length $L=0.5$ m,
Core evaluates the signed pair displacement

$$
r_{ij}=(x_i-x_j)-L\left\lfloor (x_i-x_j)/L+1/2\right\rfloor .
$$

The transverse axis is nonperiodic. The pressure and continuity kernel
gradients, DDT1 diffusion, Morris viscosity and mDBC ghost fits consume
minimum-image pair separations. Extrapolation between a wall sample and
its own ghost uses the stored body-relative offset.

The drift audit compares the stored coordinates directly with
$x_m=x_n+\tfrac12\Delta t\,u_n$ and
$x_{n+1}=x_n+\tfrac12\Delta t\,(u_n+u_{n+1})$.
An erroneous jump of a whole period would appear in this residual.
The independent neighbour check constructs three images of a copy of
the particle positions and compares physical row IDs inside support
with the live Verlet list. The read-only rerun reproduced all 21 saved fluid frames.
Across 7,906 steps the maximum absolute streamwise drift residual was
0.954 µm. On 46 sampled force calls the independent query found
5,116,718 directed in-support pairs, including 344,404 across the seam.
All appeared exactly once in the live lists.
[Drifts by step](../results/channel-periodic/restored/drifts.csv) · [Neighbour checks by stage](../results/channel-periodic/restored/neighbors.csv)

Near-wall transverse pressure work from 8–10 s is 9.3472 µJ/kg in warpSPH
and 0.3855 µJ/kg in DualSPHysics. The earlier 1.2169 µJ/kg result came
from an experiment that rewrote stored fluid positions. That change was
reverted. To locate the discrepancy on the continuous-coordinate trajectory,
the analysis bins copies of the midpoint coordinates by distance to the seam.

| Distance to seam | Sample share | warpSPH work (µJ/kg) | DualSPHysics work (µJ/kg) | Paired transverse velocity difference, RMS (mm/s) |
|---|---:|---:|---:|---:|
| 0–0.02 m | 8% | 5.956 | 0.216 | 0.1073 |
| 0.02–0.08 m | 24% | 6.413 | 0.254 | 0.1118 |
| 0.08–0.25 m | 68% | 10.782 | 0.452 | 0.1443 |

Work is the interval duration times the mean of $v_z a_z^p$ in each
solver's own spatial bin. Weighting those values by occupancy puts 78.4%
of the excess work at least one support radius (0.08 m) from the seam.
The velocity comparison follows matching particle IDs and bins by their
DualSPHysics position. During the first 0.5 s the paired spacing error
was larger within one particle spacing of the seam (0.085 µm versus
0.045 µm in the interior). The late distribution leaves open where the
perturbation started. [Work by distance](../results/channel-periodic/work-by-distance.csv) · [Paired errors](../results/channel-periodic/paired-by-distance.csv) · [Space-time map](../results/channel-periodic/transverse-error-by-position.png)

Using the restored reference scheme and the fixed-step benchmark environment:

```bash
root=results/channel-periodic
prior=results/poiseuille-pressure-onset
python scripts/experiments/audit_channel_periodic.py "$root/restored" "$prior/dual"
python scripts/experiments/compare_channel_seams.py "$root" results/channel-density-source/warp "$prior" --frames "$root/restored"
```

### FP64 channel with continuous coordinates

The restored warpSPH reference scheme at `6039ae36` ran from rest in
FP64 for the same 7,906 steps as the FP32 control. Both use native
initialization in the selected precision, continuous coordinates, the
same minimum-image pair operators, Wendland C2, DDT1, sampled mDBC
walls, and the symplectic density update. Shifting and contact are off.
The input specifications agree after accounting for precision and the
output directory. The benchmark checked the runtime dtype of positions,
velocities, densities, masses and supports. The DualSPHysics 5.4.355 CPU
reference uses double positions and single-precision velocity and density.

| Re = 10 startup channel | warpSPH FP32 | warpSPH FP64 | DualSPHysics |
|---|---:|---:|---:|
| Near-wall transverse pressure work, 8–10 s (µJ/kg) | 9.34717 | 0.01972 | 0.38550 |
| Near-wall RMS transverse speed, 10 s (mm/s) | 0.28693 | 0.00905 | 0.06600 |
| Whole-channel RMS transverse speed, 10 s (mm/s) | 0.12874 | 0.01489 | 0.03107 |
| Streamwise RMS error against exact startup profile, 10 s (mm/s) | 8.90860 | 8.90801 | 8.91417 |

Work is the signed total over the same 1,581 kicks on the eight near-wall
rows. Increasing precision reduced the absolute difference from the
reference from 8.962 to 0.366 µJ/kg. The FP64 work is 5.11% of the
reference value. Its positive kicks contributed +0.03347 µJ/kg and its
negative kicks −0.01375 µJ/kg. The streamwise error against the analytic
solution changed by less than 0.001 mm/s between warpSPH runs. [Measured totals](../results/channel-precision/comparison.csv) · [Transverse speed history](../results/channel-precision/transverse-speed.png)

Against the analytic startup solution itself, the whole-channel streamwise
RMS errors over 20 equally weighted snapshots from 0.5 to 10 s were
8.2127 mm/s (warpSPH FP32), 8.2072 mm/s (warpSPH FP64) and 8.2104 mm/s
(DualSPHysics). Each comparison uses the particle’s measured height and
the solver’s recorded time. The exact transverse velocity is zero, so the
corresponding transverse RMS errors are the measured speeds of 0.05121,
0.03221 and 0.03322 mm/s respectively. The exact transverse pressure work
also vanishes. FP64 has the lowest errors on these measures, with the
largest separation in the late near-wall measurements above.
[Analytic errors by snapshot](../results/channel-precision/analytic-by-frame.csv) ·
[Pooled analytic errors](../results/channel-precision/analytic-rms.csv)

Matching the 1,250 fluid particles by initial lattice site and following
their IDs gives a second comparison. Across 20 equally weighted snapshots
from 0.5 to 10 s, the RMS velocity difference from DualSPHysics fell from
0.1050 to 0.0172 mm/s streamwise and from 0.0357 to 0.00766 mm/s
transversely. The transverse difference was larger in FP64 at the first
eight snapshots and smaller at the following twelve. The pooled RMS
density difference increased from 6.48e−6 to 9.68e−6 kg/m³.
[Paired RMS differences](../results/channel-precision/paired-velocities-and-density.csv) · [FP64 differences by frame and position](../results/channel-precision/fp64/fluid-by-distance.csv)

Each run initialized the same nominal lattice. The largest difference
in a starting fluid coordinate was 3.22e−8 m. The initial timestep was
0.00126491076653 s in FP32 and 0.00126491079480 s in FP64. At the
last accepted step the clocks read 10.000148 s (FP32), 10.000385 s
(FP64) and 10.000385 s (DualSPHysics). This comparison measures the
combined effect of precision in initialization and evolution. It leaves
the source of the residual pressure-work difference open.

Use the channel benchmark environment in a fresh process so Core selects
FP64 before importing the solver:

```bash
root=results/channel-precision
prior=results/poiseuille-pressure-onset
warpSPHCore_PRECISION=float64 python scripts/experiments/audit_channel_periodic.py "$root/fp64" "$prior/dual"
python scripts/experiments/compare_channel_precision.py results/channel-periodic/restored "$root/fp64" "$prior"
```

## Obstacle cases

Use `scripts/check_active_obstacle_pair.py` for the compact mean-driven
periodic box. Compare `default` with `elementDiscs` and `circleBox` with
`elementCircleBox` on the same initial fluid lattice. Use `--impulse off`
for the containment check and a separate output directory per run.
`--continuity-uids` records the midpoint rates on the entering rows.

## Unforced periodic triangle decay

Start the fluid at 1 m/s in the streamwise direction in a doubly periodic
2 m square. A fixed, centered triangle has a 0.5 m chord and 0.25 m span.
The sampled and single filled-element runs share the fluid lattice, shifting
and pressure scheme. Each accepted step records kinetic energy, mean velocity,
peak speed and signed distance to the exact triangle outline in the periodic
box. The first crossing records that distance before and after shifting. For a
sampled wall, a fluid centre can cross the outline in a gap between occupied
lattice sites. Assess entry into the sampled obstacle against its wall rows.

```sh
for wall in analytic sampled; do
    python scripts/experiments/run_triangle_decay.py "results/triangle-periodic-decay/$wall" --wall "$wall" --until 6
done
python scripts/experiments/plot_triangle_decay.py results/triangle-periodic-decay
```

Add `--pressure-only` to both triangle runs to disable shifting, fluid and
wall viscosity, and density diffusion. Use `--frame-stride 5` for a closer
look at the onset of an instability. Set `--velocity-x -1` for flow toward
the flat face or `--velocity-x 0` for a quiescent start. For the perturbation
test use `--random-speed 1e-3` or `--random-speed 1e-2` (initial peak fluid
speed in m/s). Both walls use the same initial velocities from warpSPH’s
rotated-gradient Perlin sampler on the sampled triangle geometry, including
its wall-distance taper. The run summary records the seed and the hash of
the unit-peak fluid velocity field.

To test a stationary wall at rest density, run the isolated FP64 experiment
on the same uniform-flow case. The sampled wall keeps its initial density
through the usual zero wall-density update. The analytic wall uses the
isothermal EOS value at rest density (zero gauge pressure) as its contact
pressure. Both retain the configured fluid pressure and continuity operators.

```sh
warpSPHCore_PRECISION=float64 python scripts/experiments/run_triangle_rest_wall.py \
    results/triangle-rest-wall/forward/analytic --wall analytic --velocity-x 1
```

Repeat with `--wall sampled` and `--velocity-x -1` in separate directories.
Use `--pressure-form conservative` to advance both fluid and wall pairs with
$p_j-p_i$ throughout, or `--pressure-form nonConservative` for $p_i+p_j$.
The default is Antuono. The triangle trajectory records fluid kinetic energy and
isothermal compression energy relative to rest density. For the analytic wall,
`--power-audit` evaluates the pressure sum on the same states as the selected
force. The sampled midpoint powers include kinetic work and barotropic
compression, summed over fluid particles.

## Freestream cylinder wake

The registered low-blockage case has a streamwise Dirichlet seam buffer and
a periodic transverse seam. Compare the element disc with the sampled disc
at matched resolution, forcing, timestep and pressure form. Check the first
signed crossing, exterior speeds and energy as well as whole-domain extrema.

```sh
for variant in default elementDisc; do
    python scripts/check_cylinder_element_wake.py "$variant" "results/wake/$variant" \
        --energy-audit --end-time 0.6 --local-only
done
python scripts/plot_cylinder_wake_energy.py results/wake
```

To rerun a saved cylinder configuration and compare loads, pass its
`launch.json` with `--configuration` and enable `--measure-loads`. The CSV
keeps unavailable load channels empty. The sampled δ-SPH wall records a
pressure reaction and the analytic disc also records its viscous reaction.
Use the same averaging window for both walls. The load report estimates the
Strouhal number from lift peak intervals and a Hann-windowed lift spectrum.

```sh
for variant in default elementDisc; do
    python scripts/check_cylinder_element_wake.py "$variant" "results/wake-load-rerun/$variant" \
        --configuration "results/wake-loads/$variant/launch.json" --measure-loads --local-only --no-closeup
    python scripts/experiments/plot_wake_loads.py "results/wake-load-rerun/$variant" --average-from 45
done
```

To evolve the tank pressure reconstructions on the fixed analytic disc,
run each model into its own directory. The volume probes need Wendland C2
for analytic disc occupancy. Compare each with its own kernel control.
The trajectories measure containment and fluid motion. A reconstruction
that replaces the pressure force does not supply a corresponding body load.

```sh
for model in control wall whole contact contact-difference contact-sum; do
    python scripts/experiments/run_pcbi_wake.py "results/wake/c4-$model" --model "$model"
done
for model in control scale product affine-volume; do
    python scripts/experiments/run_pcbi_wake.py "results/wake/c2-$model" --model "$model" --kernel Wendland2
done
```

Each work channel uses the applied kick and the mean of its endpoint velocities.
The unit-pressure replay freezes the midpoint stencil. Multiplying its response
by the query pressure on the Antuono sum branch isolates the constant part
of the force. The element remainder measures the Taylor contact increment.
Add the fluid and wall constant terms before attributing net work to them.
The sampled pair channel includes sampled wall rows. At the first accepted
element entry the audit writes the midpoint pressure, continuity and normal
acceleration on the entering particles, along with their clearances before
and after shifting.

## Surge over a submerged weir

Cantero-Chinchilla et al.'s [flume experiment, S1E2U](https://doi.org/10.1038/s41597-025-05783-2)
uses closed end gates. Use `UnsteadyExperiments_Pan_Plots/Setup1/Exp2/data.xlsx`
from the [authors’ archive](https://zenodo.org/records/16210418). Both runs
use the bed coordinates in the 2 s profile and a reservoir level from the
initial profile. The sampling box includes the full wall band below the
lowest measured bed point. The benchmark starts with the release gate removed and
uses no-slip walls in a 2D longitudinal section. The laboratory release
has a finite gate travel time. The comparison samples the first accepted
state at or after each experimental profile and estimates elevation from
the highest nearby fluid centre plus half a particle spacing.

```sh
for walls in analytic sampled; do
    python scripts/experiments/run_cantero_weir.py "results/cantero-weir-s1e2/$walls" "$walls" \
        results/cantero-weir-s1e2/reference/data.xlsx
done
python scripts/experiments/plot_cantero_weir.py results/cantero-weir-s1e2
python scripts/experiments/plot_cantero_weir.py results/cantero-weir-s1e2 --detail-at 8
```

For the 5 mm refinement, rerun both resolutions with the same bed padding
and compare the wave train and returning bore through 10 s. The refinement plot
evaluates both resolutions at the experimental stations with the same 20 mm
search half-width.

```sh
for walls in sampled analytic; do
    python scripts/experiments/run_cantero_weir.py "results/cantero-weir-s1e2-dx005/$walls" "$walls" \
        results/cantero-weir-s1e2/reference/data.xlsx --nx 200 --until 10 --cuda-graph --snapshot-at 8.458
done
for walls in sampled analytic; do
    python scripts/experiments/run_cantero_weir.py "results/cantero-weir-s1e2-padded-dx020/$walls" "$walls" \
        results/cantero-weir-s1e2/reference/data.xlsx --nx 50 --until 10 --cuda-graph --snapshot-at 8.458
done
python scripts/experiments/compare_cantero_weir_resolution.py \
    results/cantero-weir-s1e2-padded-dx020 results/cantero-weir-s1e2-dx005
```

## Dry-bed dam break over a triangular hump

[Özmen-Çağatay et al. (2014)](https://doi.org/10.1016/j.jher.2014.01.005)
released a 0.25 m deep reservoir into an 8.90 m flume through a gate at
x = 4.65 m. The symmetric hump starts at x = 6.15 m, rises 0.075 m over
0.50 m, and ends at x = 7.15 m. The benchmark uses a longitudinal section,
starts with the gate removed, and retains the free-falling discharge in an
empty region beyond and below the outlet. Both runs use the same fluid
lattice, Wendland C4, shifting, and the no-penetration impulse. The dynamic
video color scale describes speeds within the flume view. The runner records
the highest fluid centre within one particle spacing of each gauge in
Figs. 8–9 and adds half a spacing to estimate stage. The plot uses approximate
measurements digitized from the lab traces reproduced in Fig. 5 of
[Yılmaz et al. (2017)](https://doi.org/10.22161/ijaers.4.12.30). The profiles at
3.68 and 5.72 s use experimental markers from the original Fig. 7(d, f).
[Dal et al. (2018), Fig. 3](https://www.academia.edu/figures/50552415/figure-3-comparison-of-the-experimental-results-and-the-nu)
compares three stations with DualSPHysics. Their P1, P2 and P3 are the
original experiment's P1, P3 and P5, at x = 4.50, 5.40 and 6.40 m.

```sh
for walls in sampled analytic; do
    python scripts/experiments/run_triangular_bump.py "results/triangular-bump/dx005/$walls" "$walls"
done
python scripts/experiments/plot_triangular_bump.py results/triangular-bump/dx005
```

Pass `--dual-figure` with the original 763 × 912 JPEG from the Fig. 3 page
to overlay the warpSPH traces on the published plots after converting the
axes to seconds and centimetres.

## Local signed contact and impulse

`tests/test_wall_impulse.py` checks the read-only impulse on both
`obstaclePair` variants, using the registered radius, spacing, support and
body poses. It queries the face, the interior, the cutoff, the square corner
and a point closer to the triangle partition than to the exposed wall.
The separate validation queries include a wall translation and rotation.
[Maple](../maple/63_signed_wall_contact.mpl) evaluates the corresponding
exact circle or square, rigid contact velocity and impulse on the same
representable inputs. The moving `drivenSquare` replay compares the
read-only result with eager execution. The sampled-state comparison uses
the original sampled case and the same case with read-only element probes.

## Maple reference for 2D wall integrals

Use the same physical query, support, world geometry and kernel as the implementation. Supply coordinates as integers or exact fractions, including the exact binary fractions represented by FP32/FP64 inputs. The Maple reference returns an analytic expression. Apply `evalf[80]` to the assembled result for comparison and increase the precision to check convergence on a poorly conditioned input. [Callable reference](../maple/moment_reference.mpl) · [Worked checks](../maple/32_moment_reference.mpl)

From a Maple session at the repository root:

```maple
read "maple/moment_reference.mpl":
disc := ["disc", [1/2,0], 1/2]:
mass := MomentReference:-Moment(disc, [0,0], 1, "CubicSpline", "W", [0,0]):
evalf[80](mass);

vertices := [[-3,-1],[5,-1],[1,3]]:
tri := ["triangle", vertices]:
poly := ["polygon", [vertices]]:
MomentReference:-EdgeGradient(vertices[1], vertices[2], [1,-1], 2, "Wendland2");
MomentReference:-Gradient(poly, [1,-1], 2, "Wendland2");
MomentReference:-Laplacian(tri, [1,-1], 2, "Wendland2");
```

The first query lies on the disc contour and crosses the cubic knot. Its occupancy is about $0.381143008861806565$. The straight-sided example covers the upper half of the support. The directed bottom edge contributes the entire gradient $(0,7/(3\pi))$ in inverse length units. The direct Laplacian is zero by symmetry.

| Call | Returned quantity |
| --- | --- |
| `Moment(geometry, query, h, kernel, profile, [i,j])` | $\int_S y_1^i y_2^j K(r)\,dA$ in world axes, with $y=s-x$. Profiles are `W`, `K1` ($-W_r/r$), `Wrr`, `Wr/r^3`, `Wrr/r^2`, `unit` (area) and `coneK1` ($3/(\pi h^3r)$). Tensor indices include both coordinate factors. |
| `Gradient(geometry, query, h, kernel)`, `Laplacian(...)`, `HessianComponent(..., j, k)` | Integrated query gradient, direct Laplacian or Hessian component. An optional final spatial index weights the kernel derivative. Hessian axes are 1 and 2. |
| `EdgeGradient(a, b, query, h, kernel)` | One directed edge's physical contribution $-\int Wn\,d\ell$ with solid on the left. Summing these vectors around a contour gives its integrated gradient. |

The seven simulation kernels share one set of [exact radial profiles](../maple/kernel_profiles.mpl). Triangles accept either vertex order. Polygon input is a list of closed loops, each given by its vertices with an implicit closing edge. Orient outer loops counterclockwise and holes clockwise. The bulk moment uses the full oriented contour, including edges outside support when the support lies wholly inside the solid. Disc moments assemble elementary terms and Maple's Legendre elliptic endpoint values. The exact geometry includes concentric discs, tangencies, and queries on the contour. [Straight-edge derivation](derivations/triangle-polygon-moments.md) · [Disc derivation](derivations/disc-moments.md)

Run `bash maple/verify_scripts.sh 32_moment_reference` to check assembled values against independent analytic calculations. The registered continuity tests call the same directed-edge reference and compare the approved disc model with the analytic disc gradient on observed geometry. The current reference covers the ungated bulk families and directed-edge gradient. Field-dependent clipping, wedge-restricted counts and separately prescribed surface loads remain to be added.

## Sweeping straight-sided moment candidates

The [comparison driver](../scripts/check_straight_moments.py) evaluates occupancy $\lambda$, the signed affine boundary matrix $B$, its assembly $C=B+\lambda I$, and the constant direct Laplacian $L$. Generate the reference once per precision. Reuse it when comparing successive formulations. Each case supplies world coordinates rounded to that precision. Maple then uses their exact rational differences to centre the query at the origin and set support to one. A candidate receives the original world coordinates, so the comparison exercises its own normalization. The reference quantities are dimensionless, including $h^2 L$.

The deterministic cases cover both sides of every spline knot, the representable neighbours of tangency, full and partial chords, short edges, thin and degenerate triangles, both triangle windings, polygons with holes, queries on edges and vertices, and changes of scale and translation. Vary `--seed` and `--samples` for additional oblique triangles. Use repeated `--input` arguments to add captured consumer rows. Each capture is JSON with `precision`, `q`, `h`, and `triangles`. An optional directed `polygon` and its `polygon_base` add the same body's boundary-mesh evaluation. The base is the local occupied angle divided by $2\pi$.

```bash
work=results/straight-moments/sweep-float32
mkdir -p "$work"
driver=scripts/check_straight_moments.py
python "$driver" reference --precision float32 --seed 2503 --samples 32 \
    --output "$work/ref.json"
python "$driver" measure --reference "$work/ref.json" --family occupancy \
    --adapter "$occupancy_adapter" --output "$work/mass.json"
python "$driver" measure --reference "$work/ref.json" --family affine \
    --adapter "$affine_adapter" --output "$work/trace.json"
python "$driver" measure --reference "$work/ref.json" --family laplacian \
    --adapter "$laplacian_adapter" --output "$work/lap.json"
python "$driver" compare --reference "$work/ref.json" --occupancy "$work/mass.json" \
    --affine "$work/trace.json" --laplacian "$work/lap.json" --output "$work/errors.csv"
```

Set the three adapter variables to the Python files for the candidates under test. Each runs in its own process at Core's scalar type. Its `evaluate(cases, kernels)` handles triangles and `evaluate_polygons(cases, kernels)` handles directed loops. Both return a mapping from `(case_id, kernel_name)` to one physical scalar or the four row-major entries of $B$. Each case has `id`, `query`, `h` and either `triangle` or `loops` and `base`. An individual family can be measured and compared alone. Providing both occupancy and affine measurements also checks each entry of $C$ with the diagonal addition rounded to the target type.

Maple computes $C$ from bulk $K_1$ moments independently of the candidate's boundary traces. It evaluates $B_{jj}=C_{jj}-\lambda$ before printing. The CSV preserves every component, its absolute error and the change in its reference at two working precisions (180 and 220 digits by default, printed to 41 significant figures). Relative error is reported for nonzero references exceeding ten times that change. A separate classification identifies nonfinite values, out-of-range mass and resolved reference values that would round to zero in the target type. The precision difference is a convergence diagnostic. Report both absolute and relative errors, and distinguish registered cases from conditioning probes when interpreting the maxima.

The short-edge triangle and the sliver also run as directed loops with identical vertices. A thin strip is represented by two triangles, by a four-edge contour and by the same contour with one edge split. Each representation has its own Maple evaluation.

Pass `--device cuda:0` to `measure` to run an adapter on the active Warp GPU. The driver checks for kernel launches on that device for each geometry. The default is CPU. Compare measurements from the same device and reference.

For a matched timing sweep, point the [benchmark driver](../scripts/bench_straight_moments.py) at the same adapter and reference. The adapter's `prepare_benchmark(cases, kernel)` prepares one row per query on the active device and returns the kernel, launch dimension, inputs and outputs. For example, with registered `drivenSquare` captures included in the reference:

```bash
python scripts/bench_straight_moments.py --reference "$work/ref.json" --adapter "$affine_adapter" \
    --device cuda:0 --sizes 1 2048 32768 131072 --output "$work/affine-rates.csv"
```

The CSV reports warmed standalone launch times including synchronization, CUDA event times, compiler registers and local bytes per thread. One triangle counts as one query–element interaction. A directed loop counts each edge visited, including edges outside support. Select `--workload short-edge` to exercise the near-cancelling geometry independently of the registered workload. Kernel timing excludes allocation, adjacency search and physical assembly.

## Checking the ported elementary edge fragments

Run the [fragment checker](../scripts/check_straight_edge_fragments.py) from the checkout in the Warp environment. It evaluates normalized line inputs on the requested device and compares each returned value with the [Maple line reference](../maple/40_straight_edge_fragments.mpl). The Maple input is generated from the exact binary input values. Results go to `results/straight-moments/<device>-<precision>/`. The errors CSV records the input interval, the independent reference and both errors where defined.

```bash
python scripts/check_straight_edge_fragments.py --precision float32 --device cpu
python scripts/check_straight_edge_fragments.py --precision float64 --device cuda:0
```

| Tracked Warp fragment | Output before physical kernel normalization |
| --- | --- |
| [Occupancy angle](../src/warpSPHBoundaries/fluxbridge/edges/occupancy.py) | $\int_a^b d/(d^2+s^2)\,ds$ for a directed interval, with the contour case defined separately |
| [Affine tangential trace](../src/warpSPHBoundaries/fluxbridge/edges/affine_trace.py) | $\int_a^b s\,w(\sqrt{d^2+s^2})\,ds$ summed over the kernel layers |
| [Inner spline Laplacian flux](../scripts/straight_moments/laplacian.py) | $d\int_a^b w'(r)/r\,ds$ on an interval supplied inside the innermost spline knot |

The checker also records the normalized compact occupancy flux in `occupancy_flux`. Maple obtains it independently from the original kernel profiles with `MomentReference:-OccupancyFlux`. In the `grazing-0.875` case, the chord contains the same nonzero contribution as the configured `drivenSquare` query 13491. The geometry sweep uses `scripts/straight_moments/occupancy_adapter.py` with the existing `sweep-32.json` and `sweep-64.json` in the occupancy archive. The adapter calls the same edge evaluator as the fragment checker.

The source reuses Core's scalar type and kernel IDs, and the library's kernel layers and signed asinh primitive. Core, warpSPH and warpSPHPlotting provide no corresponding straight-edge integrations. The fragments are numerical preparation for step 13. The checker measures each primitive independently of geometry dispatch. In particular, forming a grazing clipped interval at a rational knot needs separate verification. The first port trial that also rounded the clipping radius produced about 22% FP32 error in the isolated QuinticSpline inner contribution near $1/3$. That result is under `results/straight-moments/clipping-diagnostic/` in this checkout.

Run `bash maple/verify_scripts.sh 47_laplacian_log_seed` to check the constant Laplacian's line primitives, identify the knot pieces that reduce to polynomials in the tangent coordinate, and measure sensitivity to the asinh seed. The direct boundary calculation is checked against the independent area moment on a wall rectangle and a short partial-chord triangle.

### Baseline inventory of straight-edge terms

The inventory evaluates a directed segment in query-centred support units. It shares the exact FP32-representable signed heights and tangent endpoints across both precisions and Maple. The 769 by 513 grid includes the edge, both endpoints for length one, and the support boundary. Each kernel page shows the signed FP64 field, the absolute FP32–FP64 difference divided by the field peak, the pointwise relative difference wherever FP64 is nonzero, and the largest neighboring change in the difference divided by the field peak. Each field has four independent Maple checks at a peak disagreement, a resolved partial chord, the edge line, and a grazing chord.

```bash
driver=scripts/plot_straight_edge_fields.py
for device in cpu cuda:0; do
    for precision in float32 float64; do
        python "$driver" measure --inventory --device "$device" --precision "$precision" \
            --length 1 --nx 769 --ny 513 --repeats 5
    done
    python "$driver" plot --inventory --device "$device" --length 1 --maple "$HOME/maple2026/bin/maple"
done
```

Open the [interactive CPU and CUDA report](../results/straight-moments/inventory/edge-report-length-1-portable.html) in a browser. Choose the device, precision and metric, then select a term and kernel. For remote previews the portable HTML contains all full-resolution fields inline and decodes the selected field. The [Wendland6 edition](../results/straight-moments/inventory/edge-report-length-1-Wendland6-portable.html) and corresponding per-kernel files reduce the transfer size. For local on-demand loading, extract the [complete ZIP](../results/straight-moments/inventory/edge-report-length-1.zip) and open its index.html beside the fields directory. Selecting a cell keeps the viewport in place and marks the Maple sample that determines its reported error, or the peak grid disagreement for the precision comparison. The spatial selector includes two views normalized by the FP64 grid peak. The dense view shows the FP32–FP64 difference at every query. The Maple view shows the selected precision’s reference error at the checked coordinates, with unmeasured space in gray. The colorbar uses the units of the selected view. Hover or use the arrow keys to read the coordinates, both field values and the percentage at a query. To rebuild the report from saved arrays and CSVs, run `python scripts/plot_straight_edge_fields.py overview --inventory --device cuda:0 --length 1` and repeat with `--device cpu`.

The local percentage is $100|f-r|/|r|$ for Maple value $r$ on the same representable input. The grid-peak percentage uses $100|f-r|/\max_{x,y}|f_{64}|$ at the same sampled point. The accuracy overview selects the largest **absolute** error among the checked points for the chosen precision. A zero reference has no local percentage. Dense FP32–FP64 disagreement can locate conditioning problems. A decision on ordinary FP32 uses the physical output of a registered consumer and its physical scale. These figures supply no accuracy tolerance or authorization to change arithmetic.

The performance views compare median warmed wall-time rates, count support misses, and include per-field CUDA event times. Repeat measurement with `--timings-only` at 129 × 129 and 1025 × 1025 for the CUDA scaling sweep. The driver records kernel-wide allocation and theoretical occupancy using warpSPH’s `chain_resources` and reads the offline assembler log using Core’s `parse_ptxas`. The dense field and grid-size timing sweep share one runtime-dispatched forward entry per precision. The registers heatmap instead uses a separately compiled and launched entry for each term/profile pair. Its table records the isolated timing and its maximum absolute output change from the shared field on identical coordinates. With the sibling checkouts available, run the following before regenerating the HTML:

```bash
for precision in float32 float64; do
    python scripts/plot_straight_edge_fields.py resources --inventory --device cuda:0 \
        --precision "$precision" --length 1 --nx 769 --ny 513 --ptxas "$(command -v ptxas)"
done
```

Repeat the command with `field-resources` in place of `resources` to collect isolated entries in `field-resources/<field>/`. The driver saves `inventory-resources.json` and, when an assembler and cached PTX are available, `ptxas.log` beside each precision’s timing CSV. Hardware counter access is reported separately. The HTML reads a capture failure from `cuda-0-float32/nsight-counters.log` when present.

All values use unit support. Occupancy includes Core's planar normalization and uses the positive-deficit sign for positive height. Other radial bulk fields show the **additive compact edge share** before kernel normalization. Completing an area moment requires the occupied-direction moment at the query. Surface fields use supplied exposed intervals, and the plot clips them to support. The example approach gate and half-disk sector use the half-plane $s>0$. A translated pressure cutoff can introduce new edges, and a general affine approach gate can introduce a conic arc. Those domain constructions belong to a separate comparison.

### Closed planar component matrix

```bash
for precision in float32 float64; do
    warpSPHCore_PRECISION="$precision" python scripts/check_polygon_moment_matrix.py measure --device cpu
    warpSPHCore_PRECISION="$precision" python scripts/check_polygon_moment_matrix.py measure --device cuda:0 --sizes 129 513 1025
done
python scripts/check_polygon_moment_matrix.py compare
```

### Interactive triangle and polygon fields

Open the [triangle and polygon notebook](../notebooks/triangle_polygon_fields.ipynb) in a live Jupyter session using the Warp environment with `ipympl` and `ipywidgets`. Drag a vertex or enter its coordinates to recompute the closed-element fields. The notebook compares occupancy, gradient components, the scalar Laplacian and the first spatial moments of the Laplacian. The two first-moment formulas can be compared at a fixed probe. Seven presets include the archived oblique triangle and a concave polygon. The triangle readout gives the minimum angle and longest-edge to shortest-altitude ratio.

The CPU or CUDA workers evaluate the same representable vertices and grid points at unit support in FP32 and FP64. Both field panels share a color scale. The third panel shows absolute disagreement or its percentage of the local FP64 magnitude or FP64 grid peak. **Check point in Maple** evaluates the selected query against the independent closed-domain reference, including at a vertex or edge. This diagnostic measures the assembled field of one element. Physical qualification uses the registered consumer case.

### Dense straight-edge fields

The [field driver](../scripts/plot_straight_edge_fields.py) evaluates an edge $(0,0)\to(\ell,0)$ in support units. It plots the signed occupancy angle, all seven tangential traces and the four inner-spline Laplacian contributions. The last group includes experimental clipping to the rounded inner knot. For the grids below every sample and tangent interval is shared exactly by FP32 and FP64. Use Matplotlib in the Warp environment to render the stored fields.

```bash
driver=scripts/plot_straight_edge_fields.py
for precision in float32 float64; do
    python "$driver" measure --length 1 --device cuda:0 --precision "$precision"
    python "$driver" measure --length 8 --nx 2048 --device cuda:0 --precision "$precision"
done
python "$driver" plot --length 1 --device cuda:0 --maple maple
python "$driver" plot --length 8 --device cuda:0 --maple maple
```

The default 513-row grid samples both boundaries and the exact $y/h=0$ line. The centreline figure shows that row and the rows immediately above and below. An even `--ny` uses cell centres. The driver saves the raw fields, synchronized wall and CUDA event times, and figures under `results/straight-moments/fields/`. Timings use warmed launches and include grid coordinates and the field evaluation. Allocation, host transfer and plot rendering are outside the launch timings. The precision diagnostic compares neighboring values of the FP32 minus FP64 residual. Maple spot-checks the largest residual steps, the exact centreline near both endpoints and the midpoint, and the rounded inner knot with eight FP32 neighbors on either side. The knot figure compares the exact clipping radius and the exact binary value of the FP32 radius with the same inner polynomial. The signed angle has an expected jump along the edge. The inner contributions have a physical square-root onset at the clipping footprint.

The Bernstein comparison uses the same grids and endpoint construction for both Wendland tangential contractions. The two columns show neighboring steps relative to the same FP64 truncated-power field. Maple also spot-checks the location of each contraction's largest absolute residual and largest residual step. Run `bash maple/verify_scripts.sh 41_wendland_bernstein_trace` for the exact positive coefficients and integration weights. The normal trace requires its own numerical experiment.

#### Full occupancy flux on a single edge

Use `--occupancy` to plot the shared `occupancy_interval` for all seven kernels on an edge from $(0,0)$ to $(L/h,0)$. Both Warp precisions receive the same stored binary line inputs, and the odd height grid includes the exact $y/h=0$ row. The longer grid includes the configured `drivenSquare` query 13491 at $(x/h,y/h)=(6.625,-0.875)$ after aligning the edge. The B7 midpoint slice includes the wrong-sign chord at the same height.

```bash
driver=scripts/plot_straight_edge_fields.py
for precision in float32 float64; do
    python "$driver" measure --occupancy --length 1 --nx 513 --device cuda:0 --precision "$precision"
    python "$driver" measure --occupancy --length 8 --nx 2561 --device cuda:0 --precision "$precision"
done
python "$driver" plot --occupancy --length 1 --device cuda:0 --maple maple
python "$driver" plot --occupancy --length 8 --device cuda:0 --maple maple
```

The figures show the signed FP64 field, the FP32 minus FP64 residual, and the largest change in that residual between adjacent queries. The sign check uses nonnegativity of the kernel inside support. Maple checks the worst residual, both endpoints of the largest residual jump, the largest wrong-sign sample for each kernel, and every sample along the two grazing slices. Use `--device cpu` for the CPU comparison. All figures, exact input axes, spot checks and warmed timings are written to `results/straight-moments/occupancy-fields/`.

#### Checking the grazing cap and partial chord

The same long-edge grid supplies the complete chord through `drivenSquare` query 13491 and a partial chord at $x/h=-1/8$. Maple verifies the factored half-angle cap against the original occupancy reference before reporting each partial-fraction term. The comparison plots the exact flux with its small factors divided out, alongside the grazing-limit polynomial. A separate rounding control forms the terms in Maple, rounds each to FP32 and sums them in Warp to expose cancellation in that particular elementary evaluation. This control uses the saved grid and introduces no dispatch threshold.

```bash
bash maple/verify_scripts.sh 43_grazing_occupancy
python scripts/plot_grazing_occupancy.py \
    --fields results/straight-moments/occupancy-fields/cuda-0-float32/length-8.npz --maple maple
```

The figure and per-query comparison are written to `results/straight-moments/occupancy-cap/`.

Run the same driver with `--enclosure --device cuda:0 --precision float32` to test the positive Bernstein evaluation and the fixed eight-term finite-distance enclosure. Use `float64` and `--device cpu` for the other runs. The CSV separates rounding of the exact limit polynomial, measured finite-distance error and the exact-arithmetic bound on omitted terms. Run `bash maple/verify_scripts.sh 44_grazing_enclosure` to check the coefficients and bounds. The experiment uses the original kernel and line inputs. It adds no solver path or dispatch threshold.

Run with `--domain --device cuda:0 --precision float32` to compare both evaluators across an entire saved edge grid. Pass either `length-1.npz` or `length-8.npz` as `--fields`. Maple exports grouped elementary endpoint coefficients at the exact binary heights. The reference evaluates those primitives in mpmath and checks the worst absolute errors and the grazing controls against direct Maple values. The output directory contains maps of signed flux, absolute and relative error, adjacent error jumps and the omitted-term bound. The eight-term calculation runs across the entire support without a conditioning switch.

Run `bash maple/verify_scripts.sh 45_occupancy_interval` to verify the direct interval identity and measure cancellation between its three elementary contributions. The check forms the coefficients and contributions at high precision and compares the sum with the independent occupancy oracle.

Run `bash maple/verify_scripts.sh 46_occupancy_backward` to check the scaled backward recurrence and the sensitivity of its starting moments to the angle term. The cases are the complete `drivenSquare` chord, a short partial chord to the rim, and a B7 knot crossing. Each recurrence starts from independent exact half-angle moments. The complete flux is checked against the area-derived occupancy reference.

### Occupancy precision and density scale

Run `bash maple/verify_scripts.sh 48_occupancy_appell` and then `python scripts/check_occupancy_precision.py --cases ../warpSPHDevelopment/curvatureBoundaries/results/occupancy-accuracy-20261201/common/sweep-32.json` in the Warp environment. The driver uses the saved CUDA elementary-occupancy sweeps, the length-eight FP64 edge field and its matched Maple domain reference. The registered geometry coordinates and supports coincide in the two precisions. Casting the saved FP64 output to FP32 measures widening the whole evaluation through final assembly. A local mixed-precision Warp operator would need a separate measurement.

The ideal paired control rounds intermediate results to the sum of two FP32 or two FP64 words and supplies the transcendental seeds at that accuracy. The Appell control computes its polynomial coefficients at the target precision, with high-precision special-function values rounded before contraction. Both are diagnostic controls. Per-query results, individual grazing cuts, a whole-domain absolute error plot and the constant-density closure comparison are in `results/straight-moments/occupancy-precision/interval/`. For $\rho_b=\rho_0$, the raw density error in units of rest density is $|\Delta\lambda|$. These measurements precede density correction, pressure assembly and time integration.

### Plotting the Wendland6 occupancy failure

The diagnostic calls the archived rejected triangle evaluator on the original `oblique-28` triangle. The $513\times513$ query grid includes the exact archived point. Both precisions use identical input coordinates. The figure shows the FP64 field, the signed FP32 minus FP64 residual, and its largest change between adjacent queries. The diagnostic checks the archived query, the grid's peak error, and both ends of the largest residual change against Maple at 180 and 220 digits on the exact binary inputs.

```bash
archive=../warpSPHDevelopment/curvatureBoundaries/results/occupancy-accuracy-20261201
driver=scripts/plot_occupancy_failure.py
for precision in float32 float64; do
    python "$driver" measure --reference "$archive/common/sweep-32.json" \
        --candidate "$archive/occupancy/sweep_adapter.py" --precision "$precision"
done
python "$driver" plot --reference "$archive/common/sweep-32.json" --maple maple
```

The figure, arrays, warmed timings and Maple comparison are written to `results/straight-moments/occupancy-failure/`.

Run both measurements and the plot command with `--elementary` to compare the shared edge evaluator with the archived control. Omit `--candidate` when measuring the elementary evaluator. The two error fields use one FP64 baseline and a common color scale. Maple checks the peak error and both ends of the largest error jump for each evaluator. Verify the algebra with `bash maple/verify_scripts.sh 42_wendland_bernstein_occupancy`. The earlier matched contraction-only experiment is recorded in commit `60dc5eb`.

To distinguish propagated moment error from rounding in the original contraction, record $V_9$ through $V_{13}$ inside its FP32 loop. Compute each moment independently in Maple on the exact binary line chart by expanding $(1-r)^j/r^2$ and applying the elementary line primitives at both endpoints. Evaluate the original contraction in high precision first with the captured moments and then with the Maple moments, using the same FP32 kernel normalization. Their difference is the moment error propagated through the old weights. The difference between the actual runtime edge result and the high-precision contraction of the captured moments is contraction rounding, including the subtraction within each weighted term.

## 3D derivation checks

Run `bash maple/verify_scripts.sh 22_mesh3d 23_radial_terms_3d 33_spatial_wall_moments` to verify the face and radial identities and the exact 3D examples. The examples compare a hexahedral skin with six tetrahedra and a Cartesian integral, and compare coaxial and offset cylinders with support-ball sections. The [planar-face inventory](derivations/polyhedral-moments.md) and [uncapped cylinder inventory](derivations/cylinder-moments.md) identify which endpoint integrals remain open. The callable geometry reference above covers 2D.

Run `bash maple/verify_scripts.sh 34_unit_support_and_cuts` for dimensional restoration, finite cap and side traces, offset rim moments and a one-sided projected force under affine strain. The [finite-cylinder reference](../maple/cylinder_reference.mpl) evaluates a complete coaxial bulk moment per kernel power and knot interval. The [derivation and worked call](derivations/capped-cylinder-and-one-sided-moments.md#maple-reference-and-checked-scope) distinguish these values from the remaining angular integrals on general offset or clipped geometries.

Run `bash maple/verify_scripts.sh 35_infinite_cylinder_endpoints` for the [whole-arc Appell reduction](derivations/infinite-cylinder-endpoints.md). Load `maple/cylinder_reference.mpl`, set `Digits := 50`, and call `CylinderReference:-InfiniteWeight("log",2,1,2)` for the logarithmic weight at offset 2, radius 1 and knot radius 2. The same reference provides `"angle0"` and `"angle1"`. The suite checks partially and fully covered rings against independent moment expansions, and compares an assembled Wendland gradient with its spherical-volume integral.

### Elementary 3D face traces

[Open the isolated-edge report](../results/polyhedral-face/edge-fields.html) for all seven kernels. The [full viewer](../results/polyhedral-face/tetrahedral-fields.html) also opens on edges and lets you select face or tetrahedron explicitly. Selecting a measured cell updates the preview beside the table. **Open full field** shows both precisions and the difference map. Browser Back and Forward restore the selected cell, filters and view. The query-plane selector also supports comparing the worst measured plane per cell. CUDA resource counts belong to the compiled geometry entry shared by its terms. The edge entry computes seven primitives for density, affine fields and direct viscosity through quadratic torque. [Definitions and assembly](derivations/polyhedral-moments.md#seven-edge-integrals-for-the-wall-requests) Build the full viewer with `python scripts/polyhedral_report.py` and the smaller edition with `python scripts/polyhedral_report.py --edge-only`.

Select **Edge** to start with $A=(0,0,0)$, $B=(1,0,0)$ in support units. Use `--edge` with the same measure and plot commands below. Changing the sign of $y/h$ reverses the signed face contributions and preserves the line moments. Each full-resolution grid compares the same representable queries in both precisions. At marked coordinates the viewer also reports absolute FP32 error against Maple, percent of the local Maple magnitude and percent of the same field’s peak at $z/h=0.25$. The last denominator is a fixed numerical comparison scale, without a solver tolerance attached. The default edge length is one support radius.

The [Maple reference and independent checks](derivations/polyhedral-moments.md#existing-evidence-and-the-reference-still-needed) cover both scalar face traces and the assembled tetrahedral gradient and constant Laplacian. The Warp face grid measures the two **face** traces together at unit support. The tetrahedron also integrates $J$ and assembles the three outward face fluxes across its four faces. Each knot layer uses its finite polynomial degree. The normalizations come from Core in dimension three. [Warp face evaluator](../scripts/polyhedral/face_traces.py) · [Slice driver](../scripts/plot_polyhedral_face.py)

For a layer $(R-r)^k$, put $a$ equal to the absolute face height, $A=R-a$ and $u=R-r$. The radial tails for $K_1$ and $W$ are $u^k$ and $R u^{k+1}/(k+1)-u^{k+2}/(k+2)$, respectively. On the interior edge interval each tail power uses

$$
\frac{A^k-u^k}{r^2-a^2}
=\frac{1}{r+a}\sum_{j=0}^{k-1} A^{k-1-j}u^j .
$$

Outside that interval the radial primitive retains the full tail at $a$, multiplied by the subtended angle. For signed edge offset $w$ and edge coordinate $t$, the interior evaluator starts from the elementary half-angle integral of $w/(r+a)$. It generates the next weighted integral using $V_{j+1}=(R+a)V_j-w\int u^j\,dt$, where $V_j=\int w u^j/(r+a)\,dt$. Close to grazing the two terms in this subtraction can each exceed the result. The dense comparison measures the combined effect of the recurrence and edge assembly.

Run the complete table sweep in the Warp environment with Maple available for the probes. It uses all seven simulation kernels for every edge, face and tetrahedron on both devices. The dense grids have 513 points per side at $z/h=-0.875,0,0.25,0.875$. Two 65-point grids cover coplanar vertices and the base-plane support limit at $z/h=0,1$. For the edge and face the entire $z/h=1$ field vanishes. Its absolute error is defined and its slice-relative percentage has a zero denominator.

```bash
for device in cuda:0 cpu; do
    for precision in float32 float64; do
        env warpSPHCore_PRECISION="$precision" python scripts/plot_polyhedral_face.py measure --all-slices --resources --device "$device"
        env warpSPHCore_PRECISION="$precision" python scripts/plot_polyhedral_face.py edge-timings --device "$device"
    done
    python scripts/plot_polyhedral_face.py plot --all-slices --device "$device"
done
python scripts/polyhedral_report.py
```

### Exact disc gradient and direct Laplacian

[Open the standalone normalized disc fields](../results/disc-moments/disc-fields.html). Each row of the grid fixes the radius $R/h$ and each column fixes the signed gap $(\lVert x-c\rVert-R)/h$. The dyadic grid covers 127,360 physical geometries, including exact contact. The two measured quantities are the signed radial gradient $hG$ and direct Laplacian $h^2L_0$. Both use the same arc moments. The broad fields compare precisions. The probe table measures error against independent Maple area integrals at the exact represented inputs. Its peak percentage uses the largest sampled reference magnitude at the same radius. A vanishing local reference leaves the local percentage undefined.

Reproduce from the checkout root with the Warp environment active and Maple available. Make CUDA's `ptxas` available on the path for the offline spill measurement.

```bash
mkdir -p results/disc-moments results/disc-factored
bash maple/verify_scripts.sh 55_disc_arc_flux > results/disc-moments/maple-identities.log 2>&1
cp results/disc-moments/maple-identities.log results/disc-factored/
for device in cpu cuda:0; do
    for precision in float32 float64; do
        env warpSPHCore_PRECISION="$precision" python scripts/check_disc_moments.py measure --device "$device"
        env warpSPHCore_PRECISION="$precision" python scripts/check_disc_moments.py primitives --device "$device"
        env warpSPHCore_PRECISION="$precision" python scripts/check_disc_factored.py measure --device "$device"
        env warpSPHCore_PRECISION="$precision" python scripts/check_disc_factored.py primitives --device "$device"
    done
done
python scripts/check_disc_moments.py reference
python scripts/check_disc_factored.py reference
python scripts/check_disc_factored.py verify
python scripts/disc_moment_report.py
```

The before/after view uses the radial-power fields under `results/disc-moments/` and the factored fields under `results/disc-factored/<kernel>/`. Its percentages compare the two evaluators at the same represented Maple locations for each kernel. The overview also offers locations common to all seven kernels. When using the original Maple probe CSVs, run `python scripts/check_disc_moments.py new-extrema` after measuring both devices to add the new extrema. The per-device `wendland6-contraction.csv` separates the contribution of the measured moments from the final kernel sum at two independently checked queries.

The normalized Maple suite checks the centre, both tangencies, an independently integrated contact, and restoration of units under rotation and translation. Additional probes straddle support and kernel-knot transitions by one representable step and include the largest precision disagreements at selected radii. The reference driver checks its area integrals at 165 and 215 decimal digits, rising to 215 and 265 for unresolved grazing probes. The factored verification checks all seven kernels in both precisions on CPU and CUDA, including a strictly negative Maple enclosure for the small-disc Laplacian and gradient. All checks passed. The earlier radial-power implementation has its own command, `python scripts/check_disc_moments.py verify`, which reports its outstanding violations. [Derivation and cost](derivations/disc-wendland6.md#checks-and-cost) · [Factored per-kernel checks](../results/disc-factored/) · [Radial-power checks](../results/disc-moments/bounds-check.csv) [Flux bounds and moment recurrence](derivations/disc-moments.md#normalized-gradient-and-direct-laplacian-experiment)

## Disc equivalents of the straight-edge inventory

The disc report uses the straight-edge inventory viewer. Its matrix covers 41 components and seven kernels on CPU and CUDA. Selecting a cell opens its measured field alongside the matrix. Each field contains both precisions on 127,360 valid grid positions. The horizontal axis is the signed gap $(d-R)/h$ and the vertical axis is $R/h$. The default matrix shows the largest sampled absolute FP32 error against Maple, divided by that component’s FP64 grid peak. The default spatial plot uses the same denominator for the dense FP32–FP64 difference. A diamond marks the selected extremum and the pointer reads the original floating-point values. The sample table identifies off-grid probes.

| Open the report | Contents |
| --- | --- |
| [Wendland6 quadratic Laplacian trace](../results/disc-inventory/disc-quadratic-laplacian-trace-Wendland6.html) | Single scalar trace with measured field, timing and compiler resources. |
| [B7 occupancy](../results/disc-inventory/disc-occupancy-B7.html) | Single-output request with occupancy measurements, timings and compiler resources. |
| [Wendland6 radial Hessian $xx$](../results/disc-inventory/disc-hessian-xx-Wendland6.html) | Small standalone file with both devices, Maple checks, the full field and timings for the tensor entry. |
| [Wendland6 inventory](../results/disc-inventory/disc-inventory-Wendland6.html) · [All seven kernels](../results/disc-inventory/disc-inventory.html) | Standalone HTML with every selected grid embedded. |
| [Downloadable inventory](../results/disc-inventory/disc-inventory.zip) · [Checkout index](../results/disc-inventory/disc-inventory/index.html) | Extract the ZIP and open `disc-inventory/index.html` to load individual fields on demand. The checkout index opens directly in a local browser alongside its `fields/` directory. |

Run the earlier factored flux sweep above for the two existing components. In the Warp environment, run the following commands from the checkout root for the additional groups.

```bash
python scripts/check_disc_inventory.py reference
for device in cpu cuda:0; do
    for precision in float32 float64; do
        env warpSPHCore_PRECISION="$precision" python scripts/check_disc_inventory.py measure --device "$device"
    done
done
python scripts/check_disc_inventory.py extrema
for device in cpu cuda:0; do
    for precision in float32 float64; do
        env warpSPHCore_PRECISION="$precision" python scripts/check_disc_surface.py benchmark --device "$device"
    done
done
python scripts/check_disc_inventory.py report
```

Maple evaluates the Legendre expressions at 70 and 105 digits. The fixed probes include concentric and nearly concentric discs, full containment, on-contour queries, an oblique cut at tangency, a miss and a narrow lens. The second reference pass selects the largest component-scaled discrepancy in each group and device on the grid and on the common off-grid probes. The gate is a through-query half-plane. An offset chord tests the field on a moving interface, and a support-clipped quarter arc exercises both first surface moments. [Equations and domains](derivations/disc-moments.md#normalized-evaluator) · [Maple checks](../maple/57_disc_inventory.mpl)

The [oriented-gate checks](../scripts/check_disc_tensor_gates.py) also exercise axis-aligned, oblique, scaled, complementary and empty cuts. The [surface controls](../scripts/check_disc_surface.py) cover wrapping and reflected arcs, zero-offset chords and centre displacements down to $2^{-53}h$. The near-concentric oracle for the geometry-only area uses independent circular segments.

The width control holds the B7 occupancy equation, inputs and scalar output fixed while varying the polynomial width, selectors and compiler unroll limit. At width 17 the polynomial product and quotient exceed Warp 1.17’s default unroll limit of 16. Run the control directly in each Core precision.

```bash
for precision in float32 float64; do
    env warpSPHCore_PRECISION="$precision" python scripts/check_disc_volume_cost.py
done
```

## Independent controls for closed geometries

The [Maple controls](../maple/closed_moment_controls.mpl) use the seven kernel profiles and direct angular and radial integration. They bypass the runtime edge, Carlson and face formulas. The coordinates are exactly representable in both Core precisions. The [checker](../scripts/check_closed_moment_controls.py) records every signed component and its absolute error.

| Control at unit support | What the comparison exercises |
| --- | --- |
| Reflected quadrant | A triangle and a square each fill the same quadrant of the support disk. Reflection fixes the sign of projected $xy$. Both projected diagonals and scalar Morris have independent closed values. |
| Disc with $R=d=5/8$ | On a radial shell the two angular weights are $\arccos z\pm z\sqrt{1-z^2}$ with $z=4r/5$. Integrating them against $r^3\Delta W$ gives the two diagonal quadratic Laplacian moments and their trace without Carlson functions. A rotation with direction $(3/5,-4/5)$ also fixes all three world-frame components. |
| Reflected octant of a cube | Six tetrahedra with alternating input windings and twelve independently constructed outward faces describe the same cube. Exact spherical octant moments at its corner check all 27 stored components, including mixed Cartesian signs, the zero constant Laplacian and occupancy $1/8$. |

From the checkout root in the Warp environment, generate the oracle and run each precision on the desired device.

```sh
mkdir -p results/closed-moment-controls
maple -q maple/closed_moment_controls.mpl > results/closed-moment-controls/reference.csv
for geometry in planar disc polyhedron; do
    for precision in float32 float64; do
        env warpSPHCore_PRECISION="$precision" python scripts/check_closed_moment_controls.py "$geometry" --device cpu
    done
done
```

## Support-local edge and face rows

A surface row supplies the oriented edges or triangles of one solid that meet the particle support. The evaluator sums their compact flux and adds the occupied-direction correction once. The correction on a planar corner includes the mixed tensor component. In 3D its scalar fraction $f$ contributes $f$ to occupancy, $fI$ to the affine moment, $2fI$ to the quadratic Laplacian and $6f$ to its trace. A filled triangle or tetrahedron can determine full containment from its own vertices. For an empty surface-only row, the contact calculation contributes zero under the local-interaction convention. The same empty list can describe a remote exterior or a deeply penetrated interior. A finite facet touching the support at exactly $h$ still identifies the side. Its compact flux is zero. A facet whose infinite plane touches the support but whose triangle misses it supplies no side information. Each intersecting triangle still uses its own three vertices to describe the finite face.

The [local-row checker](../scripts/check_support_local_moments.py) physically withholds distant facets from Warp. Maple integrates the complete solid for each probe and its complement for each reversed row. The checks include straight walls from either side, two opposing walls, convex and reentrant corners, oblique features, and filled elements containing the support. The mesh inputs give each triangle independent indices, including copies of shared vertices at identical represented coordinates. With only three incident outward faces the orthogonal corner gives occupancy $1/8$, and reversing those faces gives $7/8$. With two faces at the edge it gives $1/4$ and $3/4$. [Signed values](../results/support-local-controls/)

From the checkout root in the Warp environment:

```sh
python scripts/check_support_local_moments.py reference
for device in cpu cuda:0; do
    for precision in float32 float64; do
        for dim in 2 3; do
            env warpSPHCore_PRECISION="$precision" python scripts/check_support_local_moments.py measure --dim "$dim" --device "$device"
        done
    done
done
```

Percentages from this checker divide each absolute error by the largest absolute Maple value for the **same kernel and component across these controls**. The dense inventory viewers use a field-grid peak. The independent reflected-quadrant and cubical controls can also be rerun with `check_closed_moment_controls.py --output results/support-local-controls/closed`.

## Infinite cylinder inventory

Run these from the checkout root in the Warp environment. Both devices
are needed to select the combined reference extrema.

```bash
for precision in float32 float64; do
  export warpSPHCore_PRECISION="$precision"
  python scripts/check_cylinder_axis.py reference --output "results/cylinder-axis/reference-$precision"
  for device in cpu cuda:0; do
    python scripts/check_cylinder_geometry.py measure --device "$device"
    python scripts/check_cylinder_axis.py measure --device "$device" \
      --reference "results/cylinder-axis/reference-$precision/reference.csv"
  done
  python scripts/check_cylinder_axis.py bench --device cuda:0
done
python scripts/check_cylinder_geometry.py reference
python scripts/check_cylinder_geometry.py reference --volume
python scripts/cylinder_inventory_report.py
```

### Reproducing the off-axis cylinder gradient

The viewer compares all 4,000 whole-ring cells with the real elliptic
endpoint reference. Three independent positive volume integrals check that
reference, including the point at which Maple's direct complex continuation
differs most ($3.25\times10^{-12}$ at $R/h=1/4$, $d/h=7/256$).
The viewer retains the direct Maple values as a separate comparison.
On clipped arcs, 247 overlapping Maple values agree after rounding to
binary64. All 123,392 clipped reference cells also satisfy the elementary
enclosure. The report gives end-to-end timings for the whole-ring gradient.

```bash
set -o pipefail
mkdir -p results/cylinder-gradient results/cylinder-gradient-appell
bash maple/verify_scripts.sh cylinder_gradient_appell > results/cylinder-gradient-appell/maple.log
bash maple/verify_scripts.sh cylinder_gradient_bounds
bash maple/verify_scripts.sh cylinder_gradient_field > results/cylinder-gradient/direct-maple.log
python scripts/cylinder_whole_reference.py
python scripts/cylinder_gradient_reference.py
python scripts/cylinder_gradient_reference.py --verify
for precision in float32 float64; do
  export warpSPHCore_PRECISION="$precision"
  for device in cpu cuda:0; do
    python scripts/check_cylinder_gradient_clipped.py --device "$device"
    python scripts/check_cylinder_gradient_whole.py --device "$device" --maple
  done
done
python scripts/cylinder_gradient_report.py
python scripts/cylinder_inventory_report.py
```

### Solid capped-cylinder capability report

For the three K₇-based solid operators, run the all-kernel physical controls and the existing Wendland2 radius sweep first. From the checkout root, in the Warp environment with Maple on the path, use

```sh
mkdir -p results/capped-solid results/capped-wendland2 results/capped-weighted-side
maple -q maple/capped_wendland2_reference.mpl > results/capped-wendland2/maple.log
python scripts/check_capped_wendland2.py reference
maple -q maple/capped_weighted_side.mpl > results/capped-weighted-side/maple.log
python scripts/check_capped_weighted_side.py reference
maple -q maple/capped_solid_controls.mpl > results/capped-solid/maple.log
python scripts/check_capped_solid.py reference
for precision in float32 float64; do
    warpSPHCore_PRECISION="$precision" python scripts/check_capped_solid.py measure --device cpu
    warpSPHCore_PRECISION="$precision" python scripts/check_capped_solid.py measure --device cuda:0
done
python scripts/capped_cylinder_capability_report.py
```

### Solid capped cylinder on its axis

Run from the checkout root in the Warp environment with local Maple and CUDA.
Put the CUDA toolkit's `ptxas` on `PATH` to reproduce the offline spill counts.

```bash
mkdir -p results/capped-cylinder
bash maple/verify_scripts.sh capped_cylinder_axis > results/capped-cylinder/maple.log
for precision in float32 float64; do
  export warpSPHCore_PRECISION="$precision"
  python scripts/check_capped_cylinder.py --device cpu
  python scripts/check_capped_cylinder.py --device cuda:0
done
python scripts/capped_cylinder_report.py
```

### Solid capped cylinder through the rim

```bash
mkdir -p results/capped-cylinder-rim
bash maple/verify_scripts.sh capped_cylinder_rim > results/capped-cylinder-rim/maple.log
bash maple/verify_scripts.sh capped_cylinder_rim_controls > results/capped-cylinder-rim/trace-controls.log
for precision in float32 float64; do
  export warpSPHCore_PRECISION="$precision"
  python scripts/check_capped_cylinder_rim.py --device cpu --bench
  python scripts/check_capped_cylinder_rim.py --device cuda:0 --bench
done
python scripts/capped_cylinder_report.py --rim
```
