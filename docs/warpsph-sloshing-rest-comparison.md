# warpSPH and native DualSPHysics sloshing and rest comparison

**Free-surface setup failure.** The historical `run_warp_rest.py` overwrote
the sloshing case's enabled detector. The same callback disabled detection
for the open periodic hydrostatic floor and the English tank comparisons.
Results from that setup cannot qualify these free-surface cases. The Ferrand
pipe is filled between two walls. Historical runs made with other driver
copies require their own provenance check.
[Run inventory and evidence](../results/free-surface-correction/case-setup-audit.csv)

## Corrected open-tank runs

Driver `9434a76` and warpSPH `eeeac6fc` ran both schemes in FP32 with
surface detection enabled. The release hashes and fixed steps match the
corresponding earlier runs. The solver revisions also changed, so these
results cannot isolate the effect of enabling detection.

| Measurement | DualSPHysics executable | warpSPH `DualSPHysics` | warpSPH `deltaSPH` |
|---|---:|---:|---:|
| Periodic floor at 2 s, RMS speed (mm/s) | 0.119 | 1.003 | 0.597 |
| English wedge, 20 mm spacing at 4 s, pressure RMSE (Pa) | 65.17 | 64.69 | 30.69 |
| Rolling tank, three filtered pressure peaks (kPa) | 2.397 / 6.185 / 3.583 | 2.601 / 4.693 / 4.030 | 1.887 / 1.881 / 4.316 |

The measured peaks were 1.804, 2.346 and 1.168 kPa. The executable used
adaptive steps. Both warpSPH runs integrated prescribed angular acceleration
with an 80 µs step. The maximum sampled counts of particle centres outside
the moving tank were 5 and 30 respectively. At 7.2 s the counts were 0
and 18. Both wedge runs reached two centres outside the wall.

The [rolling-tank video](../results/free-surface-correction/sloshing/video/rolling-tank.mp4)
shows laboratory-frame speed at half speed. Red rings mark particle centres
outside the moving walls. The two replays reproduced all 3,601 recorded
observations and the saved final arrays exactly. Both used 5,175 fluid and
2,880 sampled wall particles, 4 mm spacing, 16 mm Wendland C2 support,
Tait pressure with exponent 7, sound speed 20 m/s and the summed pressure
force. The wall velocity followed the prescribed motion (`constant` in the
effective setup). The case's `freeSlip` default did not reach either wall
region. Shifting and the no-penetration correction were both off.

| Setting | [warpSPH DualSPHysics](../results/free-surface-correction/sloshing/physical-dp4/DualSPHysics/summary.json) | [Core δ-SPH](../results/free-surface-correction/sloshing/physical-dp4/deltaSPH/summary.json) |
|---|---|---|
| Wall density | Original mDBC | English et al. (2025) |
| Density diffusion (δ = 0.1) | Molteni–Colagrossi | Fourtakas et al. (2019) |
| Density update | Padé | Additive |
| First recorded crossing | 2.966 s | 1.768 s |
| Maximum distance outside | 2.61 mm | 15.99 mm |

At 2 s both periodic-floor runs flagged all 102 sampled waterline particles
and none of 2,040 interior particles. Their expanded masks also flagged
3 and 17 of the 256 particles in the submerged bottom row respectively.
The saved masks include the detector's neighbour expansion. The raw
classification at the floor is unresolved.

[Static comparisons](../results/free-surface-correction/static-comparison-partial.csv) ·
[Impact windows](../results/free-surface-correction/sloshing/physical-impacts.csv) ·
[Pressure traces](../results/free-surface-correction/sloshing/physical-pressure.png) ·
[Surface samples](../results/free-surface-correction/classification.csv)

### Rolling tank with a lower bound on midpoint wall density

This experiment used core `deltaSPH` at warpSPH `4da0a9c3` with the corrected
4 mm setup above. Both runs refitted the English et al. wall density at
both stages. In the second run only the midpoint wall values changed,
before evaluating the Tait equation of state and the interaction terms.

$$
\rho_b^* = \max(\widehat{\rho}_b,\rho_0), \qquad
p_b^* = \frac{\rho_0 c_0^2}{7}\left[\left(\frac{\rho_b^*}{\rho_0}\right)^7-1\right].
$$

The stored density perturbation used by the pressure calculation received
the same bound, $\rho_b^*-\rho_0\ge 0$. The first stage and fluid values
remained unrestricted. This differs from the warpSPH DualSPHysics scheme,
which advances a first-stage wall fit with continuity before applying
its midpoint bound. The experiment left the installed solver unchanged.

**Right-wall crossing.** Both replays started at 6.585112 s. All fluid
positions, velocities, densities and pressures matched at the first
midpoint. One wall sample had 11 fluid neighbours at 965.94–1004.09 kg/m³.
The ghost fit gave 927.98 kg/m³. The acceleration correction added only
2.1 Pa to the linear pressure estimate before conversion back to density.
The resulting Tait pressure was −23.28 kPa. Of the 23 wall neighbours
of particle 5614, 17 had negative pressure.

| First midpoint at 6.585152 s, outward positive | Unclamped | Midpoint bound |
|---|---:|---:|
| Acceleration from wall pressures alone (m/s²) | +672.35 | −69.33 |
| Fluid particle's own pressure in wall pairs (m/s²) | −158.08 | −154.53 |
| Total from pressure in wall pairs (m/s²) | +514.27 | −223.87 |
| Pressure from fluid pairs (m/s²) | −150.14 | −150.14 |
| Viscosity (m/s²) | −10.28 | −10.20 |

Changing density also changes the wall volume $m_b/\rho_b$. The largest
change came from the wall pressure contribution. Without the bound the
centre crossed after 3.36 ms. With the bound its minimum clearance was 0.84 mm
inside through 6.700 s. CUDA graph execution reproduced all 62 traced
steps and saved endpoint arrays for both variants.

**Other restarts.** The left-wall crossing of particle 2922 persisted.
Maximum depth fell from 0.601 to 0.076 mm and time outside from 253 to
31 ms. Both returned inside. In a separate restart at 6.646074 s,
particle 5614 went 17.99 mm past the roof without the bound. With it,
the particle crossed the right wall by 3.08 mm and stayed below the
roof. The unclamped replay from 6.585112 s reached 19.66 mm beyond the
right wall and missed the roof entirely. The later trajectory was
sensitive to the restart point.

**Full 7.2 s runs.** Both runs used the same initial arrays, settings,
time samples and tank angles. Each completed 89,915 steps. The table
uses 3,601 samples at 2 ms intervals. A crossing counts whenever the
particle centre lies outside the moving rectangle.

| Measurement | Unclamped | Midpoint bound |
|---|---:|---:|
| First recorded crossing (s) | 1.768 | 1.572 |
| Distinct particles outside at least once | 218 | 117 |
| Distinct particles more than one spacing (4 mm) outside | 10 | 3 |
| Most outside simultaneously | 30 | 10 |
| Outside at 7.2 s | 18 | 9 |
| Time outside summed over particles (s) | 47.13 | 8.33 |
| Maximum sampled distance outside (mm) | 15.99 | 4.95 |
| Peak RMS speed (m/s) | 0.763 | 0.754 |

At the end of the clamped run five centres were beyond the right wall
and four beyond the roof. One had remained outside for roughly 2.15 s.
The wall pressure bound reduced crossings overall and failed to contain
the fluid.

| TC10 sensor 1, impacts in time order | Measured | Unclamped | Midpoint bound |
|---|---:|---:|---:|
| Filtered peaks (kPa) | 1.804 / 2.346 / 1.168 | 1.887 / 1.881 / 4.316 | 1.931 / 3.124 / 2.528 |
| Impulses (Pa·s) | 116 / 136 / 91 | 100 / 159 / 193 | 99 / 227 / 223 |

Only the third peak moved closer to the measurement. Mean absolute
peak error fell from 1.232 to 0.755 kPa, while mean absolute impulse
error rose from 47.3 to 80.0 Pa·s. These are single runs. The matched
first midpoint isolates the local force change. Later impacts involve
different fluid configurations.

[Measurements and restart windows](../results/free-surface-correction/sloshing/midpoint-floor/comparison.json) ·
[First 5 ms at the right wall](../results/free-surface-correction/sloshing/midpoint-floor/right-wall.png) ·
[Speed video](../results/free-surface-correction/sloshing/midpoint-floor/rolling-tank.mp4)

To repeat, apply the [experiment patch](../scripts/experiments/english2025-midpoint-density.patch)
to a separate copy of warpSPH at the revision above. Run
[`run_warp_rest.py`](../scripts/experiments/dualsphysics/run_warp_rest.py)
twice with separate outputs, the same native TC10 release, and
`sloshing deltaSPH --precision float32 --drive physical`. Point
`--warp-source` at the original and patched copies in turn.

### Wall density floor at both force evaluations

The [experiment patch](../scripts/experiments/mdbc-density-floor.patch)
applies $\rho_b=\max(\widehat{\rho}_b,\rho_0)$ in the **wall reconstruction**.
For English et al. (2025) this bounds the pressure after the wall acceleration
term and before conversion back to density, including the density perturbation
passed to the equation of state. The older reconstruction bounds the blended
result. The DualSPHysics scheme in warpSPH already bounds the midpoint
continuity update, so only the first reconstruction changes there. The
floor never applies to fluid particles. The integrator, solver defaults
and native DualSPHysics executable were unchanged.

The 7.2 s pairs used warpSPH `4da0a9c3` and the corrected moving tank above.
All used physical wall motion, surface detection, 4 mm spacing, FP32,
a fixed 80 µs step and viscosity coefficient 0.01. The no-penetration
correction was off. The angle and sample times match exactly. The Tait and
DualSPHysics controls reuse the saved runs above. Other controls were
run again. Each pair changes only the floor.

- **Core** uses the English 2025 fit, linear equation of state, Antuono
  pressure force and Fourtakas diffusion. Shifting is off.
- **Michel shifting** enables the tank's Michel 2022 shifting and projection
  on that same core configuration.
- **Older fit** selects `ramped` on core. Its control already bounds the
  Shepard fallback. This checks the reconstruction previously associated
  with lockup using the current solver and the common tank inputs.
- **Tait** uses the earlier core comparison with the summed pressure force
  and viscosity restricted to approaching pairs.
- **DualSPHysics** is the warpSPH implementation with original mDBC,
  Molteni–Colagrossi diffusion and the Padé update.

Each entry shows control → clamped. The 3,601 samples per run are 2 ms
apart. Distinct counts use particle IDs. Outside time sums the time
outside over all particles. Energy is the mean laboratory-frame kinetic
energy per metre of tank width over 5.2–7.2 s. The links show speed videos.

| Configuration | Distinct outside | Peak count | Final count | Outside time (s) | Late energy (J/m) |
|---|---:|---:|---:|---:|---:|
| [Core](../results/free-surface-correction/sloshing/both-stages/core.mp4) | 198 → 72 | 27 → 7 | 13 → 1 | 50.52 → 11.16 | 11.18 → 11.16 |
| [Michel shifting](../results/free-surface-correction/sloshing/both-stages/shift.mp4) | 106 → 66 | 13 → 8 | 4 → 2 | 21.98 → 8.63 | 14.19 → 14.62 |
| [Older fit](../results/free-surface-correction/sloshing/both-stages/ramped.mp4) | 315 → 48 | 37 → 8 | 11 → 8 | 30.46 → 10.56 | 12.10 → 11.38 |
| [Tait](../results/free-surface-correction/sloshing/both-stages/tait.mp4) | 218 → 94 | 30 → 15 | 18 → 3 | 47.13 → 13.62 | 12.50 → 13.08 |
| [DualSPHysics](../results/free-surface-correction/sloshing/both-stages/dual.mp4) | 29 → 17 | 5 → 2 | 0 → 0 | 2.21 → 0.46 | 13.01 → 12.85 |

**Stability.** All pairs completed 89,915 steps. The older fit with the
floor maintained a median fluid density of 1000.28–1002.05 kg/m³ and a
late horizontal centre-of-mass excursion of 275 mm, down from 289 mm.
There was no lockup. With Michel shifting, however, oscillations in bulk
density $M/\sum_i(m_i/\rho_i)$ grew. The clamped run's standard deviation
rose from 0.45 to 1.05 kg/m³ between 4.2–5.2 s and 6.2–7.2 s. Its control
rose from 1.99 to 4.64 kg/m³. Longer-term stability remains open.

**First-stage effect.** Replaying the Tait crossing from 6.585112 s
changed the first wall pressure acceleration from +524 to −212 m/s²
(outward positive). Neither stage had negative wall pressure in 62 steps.
Particle 5614 stayed at least 0.837 mm inside with either midpoint-only
or both-stage clamping. The full Tait run still sent particle 8046 through
the roof by 12.53 mm. It ended 4.99 mm outside. The midpoint-only run
had fewer simultaneous crossings and less total time outside.

**Accuracy.** Mean absolute errors over the three experimental impacts
give mixed evidence. In particular, clamping reduced peak error in the
Tait run while increasing impulse error. These are single runs at one
resolution and timestep.

| Configuration | Filtered peak error (kPa) | Impulse error (Pa·s) |
|---|---:|---:|
| Core | 1.208 → 1.074 | 70.5 → 51.7 |
| Michel shifting | 1.161 → 0.921 | 108.5 → 112.8 |
| Older fit | 1.086 → 1.204 | 64.9 → 42.8 |
| Tait | 1.232 → 0.573 | 47.3 → 72.5 |
| DualSPHysics | 2.002 → 1.966 | 101.6 → 151.3 |

[Traces](../results/free-surface-correction/sloshing/both-stages/comparison.png) ·
[Per-impact measurements and timings](../results/free-surface-correction/sloshing/both-stages/comparison.json) ·
[Experiment driver](../results/free-surface-correction/sloshing/both-stages/run_warp_rest.py)

To reproduce, apply the patch to a copy of warpSPH at the revision above.
Use the moving tank invocation above with the experiment driver's
`--variant core`, `shift`, `ramped`, `tait` or `dual`, passing the
`DualSPHysics` scheme only for `dual`. The older fit ran eagerly after CUDA
graph capture failed. Runs shared a GPU, so wall times include contention.

### Michel shifting and NoPenShift in the rolling tank

All four runs used the **core** configuration and both-stage wall floor
above. Only Michel shifting and the existing NoPenShift impulse varied.
The impulse acts once per step on the integrated velocity, after any
position shift. It does not project the particle back inside the tank.
The two runs without the impulse are the corresponding controls from the
preceding comparison. Initial particle arrays, wall motion, step count
and output times matched. These runs use warpSPH throughout.

| Shifting | NoPenShift | Distinct outside | Outside at end | Late kinetic energy (J/m) | Filtered peaks (kPa) | Mean absolute impulse error (Pa·s) |
|---|---|---:|---:|---:|---|---:|
| Off | Off | 72 | 1 | 11.16 | 1.575 / 2.910 / 3.598 | 51.7 |
| Off | On | 0 | 0 | 11.58 | 1.581 / 2.145 / 3.201 | 58.6 |
| Michel | Off | 66 | 2 | 14.62 | 1.995 / 3.264 / 2.822 | 112.8 |
| Michel | On | 0 | 0 | 15.93 | 1.998 / 3.419 / 3.815 | 106.0 |

TC10 measured 1.804 / 2.346 / 1.168 kPa. Only three impact windows fit
within 7.2 s. The shifted runs show another pressure rise before the end.
The fourth experimental window is centred at 7.303 s and was excluded.
Late kinetic energy is the mean over 5.2–7.2 s. With NoPenShift on,
Michel shifting increased this mean by 38%. The kinetic energy of the
centre of mass, $M|\bar{v}|^2/2$, increased from 6.38 to 9.29 J/m,
accounting for two thirds of the increase. Over the first 1.5 s, total
mean kinetic energy differed by only 0.14%. The standard deviation of
bulk density over the last second rose from 0.26 to 0.92 kg/m³.
The third filtered pressure peak arrived 23 ms early without shifting
and 53 ms early with shifting, relative to the measured peak at 5.696 s.

**Containment.** The table uses 2 ms samples. Separate replays checked
all 89,915 accepted steps in each NoPenShift run. Every recorded
observation at the 3,601 shared times and every final particle array
matched the corresponding original run exactly. No particle centre
crossed a wall at an accepted step. Minimum clearances were 0.222 mm
without shifting and 0.103 mm with shifting. The impulse acted on
42,937 and 39,296 steps respectively. This does not test intermediate
predictor positions.

**Wave timing.** In tank coordinates, sum the volume per unit width
$m_i/\rho_i$ of fluid inside the tank into 1 mm horizontal bins. Divide
by bin length and smooth along the tank with a Gaussian of 12 mm standard
deviation. Track the advancing edge where this equivalent depth rises
through the 93 mm fill depth. Interpolate linearly between adjacent bins
for position and between samples for crossing time. This measures the main
wave independently of the fastest droplet.

With NoPenShift on, the wave reached the tank centre 3 ms earlier with
shifting on the first rightward sweep at 1.174 s, then 2 ms later on
the first leftward sweep. Both differences are close to the sampling
interval. On the next six sweeps it arrived 7, 16, 23, 44, 63 and 143 ms
earlier. At 7.000 s the left-moving front was at +6.6 mm without
shifting and −182.7 mm with it.
Varying the smoothing width from 8 to 16 mm or the depth threshold from
80 to 105 mm gave a lead of 183–194 mm. With NoPenShift off the final
centre crossing was 136 ms earlier with shifting.

On the last sweep, mean horizontal velocity in the tank frame changed
direction 94 ms earlier with shifting. The front took 169 ms to travel
from the centre to $x=-0.24$ m, compared with 177 ms without shifting.
Most of the lead had accumulated before this interval. At 7.000 s the
mean leftward velocity was 0.631 versus 0.409 m/s. At each run's own
centre crossing the values were much closer, 0.420 versus 0.416 m/s.

As a cross-check, integrate the mass-mean laboratory velocity with the
trapezoidal rule using the actual number of 80 µs steps between outputs.
At 7.000 s the difference between runs in horizontal centre-of-mass
displacement was 48.33 mm. Integrated velocities accounted for 48.81 mm.
This checks bulk transport only. It cannot isolate the local displacement
from shifting or the change in subsequent forces.

[Velocity video](../results/free-surface-correction/sloshing/shifting-contact/rolling-tank.mp4) ·
[Clearance, density and pressure](../results/free-surface-correction/sloshing/shifting-contact/comparison.png) ·
[Wave timing](../results/free-surface-correction/sloshing/shifting-contact/front.png) ·
[Measurements](../results/free-surface-correction/sloshing/shifting-contact/comparison.json)

To repeat with the [comparison driver](../results/free-surface-correction/sloshing/shifting-contact/run_warp_rest.py),
use the moving-tank command above with the patched solver and cross
`--variant core` or `--variant shift` with `--contact off` or
`--contact impulse`. For the checked-in runner these settings correspond to
leaving the core EOS, pressure force and viscosity defaults in place
(omit the Tait, summed-pressure and approaching-pair overrides), and
passing `shifting=False/True` and `noPenShift='off'/'impulse'` in the case
parameters. Use the [replay driver](../results/free-surface-correction/sloshing/shifting-contact/audit.py)
with `--every-step` to verify the minimum clearance.

## Historical configurations

The comparison uses registered warpSPH `deltaSPH` and `DualSPHysics` from
`ba88a2b6` with the runner correction `e933b172` for the moving-wall
runs, and stock DualSPHysics 5.4.355 from `ef3721a86`. Both warpSPH
schemes read the same sorted fluid particles and sampled wall and ghost
locations from the native initial state. Each warpSPH run records hashes
of the initial position, velocity, density, mass, support and ghost
offset arrays. Shifting and no-penetration are off. The base scheme uses
its Fourtakas density diffusion. The new scheme selects the native
mode-1 Molteni form, Padé density corrector and half-support artificial
viscosity length. This comparison exercises their combined effects. See the
[scheme plan](../../warpSPH/DUALSPHYSICS_PLAN.md) and the
[native benchmark report](dualsphysics-sloshing-and-rest.md).

## SPHERIC Test Case 10

The primary 4 mm geometry has a 0.9 m × 0.508 m tank, 0.093 m nominal
water depth, 5,175 fluid particles, 2,880 sampled wall particles, and
20 m/s sound speed. The three warpSPH fixed-tank runs and the primary
native fixed-tank run use 80 µs steps from release. A separate native
fixed-tank run retains the adaptive Symplectic steps, as does native
moving-tank. The original warpSPH comparisons below accumulated time in FP32. The comparison
uses each run's actual saved times and reports the clock drift and the
forcing angle at each peak.
The earlier native 2 mm rotating run is a separate literature cross-check.
[SPHERIC Test Case 10](https://www.spheric-sph.org/tests/test-10) ·
[English et al.](https://doi.org/10.1007/s40571-021-00403-3)

### Measured wall position and reconstructed density at each substep

The alternative uses the same 4 mm particle release, FP64 analytical Wendland C2 kernel, fixed 80 µs timestep, Tait pressure, artificial viscosity and mode-1 density diffusion as the warpSPH run with DualSPHysics wall motion. For acceleration $a$ and the full fluid density rate $R$, it keeps the half-step predictor

$$
(x_m,v_m,\rho_m)=(x_n,v_n,\rho_n)+\tfrac12\Delta t\,(v_n,a_n,R_n).
$$

The accepted velocity and position use $v_{n+1}=v_n+\Delta t\,a_m$ and $x_{n+1}=x_n+\tfrac12\Delta t(v_n+v_{n+1})$. The accepted fluid density uses $\rho_{n+1}=\rho_n+\Delta t\,R_m$. This is the existing additive midpoint update in warpSPHIntegrators.

At each force evaluation the prescribed wall position is $R(\theta(t))X$, where $X$ is the body-local point and $R$ is a planar rotation. The angle is linearly interpolated between the measured samples. Its interval slope gives the angular velocity, taking the right derivative at a sample time. The wall velocity is $\dot\theta(-z,x)$ about the rotation centre. Each ghost is placed at its own rotated location and carries its paired wall's physical velocity for the mDBC condition. The original mDBC ghost fit is evaluated on the current fluid and wall configuration before pressure and forces at both $t_n$ and $t_n+\Delta t/2$. The accepted wall densities are reconstructed once more from the accepted geometry and fluid density. All 2,880 wall rows have nonzero ghost offsets. Shifting and the no-penetration correction are off.

In the original computational box, fluid particle 7130 crossed the right wall at 3.484 s and was 16.022 mm past it at 3.728 s. The first particle left the neighbour-search box at 4.330 s. The last saved output at 5.118 s contained eight centres outside the tank, five by more than one kernel support. The most distant centre was 5.384 m below the tank floor in tank coordinates. The run ended with a CUDA illegal memory access. Increasing the search extent alone also produced a CUDA error, at approximately 1.362 s while the fluid was still inside. The run commands below include the wider search extent and disable CUDA graph replay. The tank dimensions, physical wall rows and prescribed motion are identical in these runs.

The larger-box run with graph replay disabled completed all 90,001 steps. Its first centre crossed a face at 2.654 s. Particle 7335 crossed the right wall at 3.522 s and reached one support length outside at 4.186 s. At 7.20008 s, 17 of the original 5,175 centres were outside and four were more than 16 mm outside. Particle 7061 had fallen 29.455 m beyond the floor in tank coordinates. Over the common prefix of the two alternative runs, particle positions already differed before any particle left the original search box; individual escape times and later peaks are trajectory-specific.

| Run | Peak-to-peak horizontal excursion of median particle position (mm) | Centres outside at end | Filtered gauge peaks, first / second / third (kPa) |
|---|---:|---:|---|
| DualSPHysics CPU | 478.7 | 0 | 2.432 / 4.547 / 7.106 |
| Previous warpSPH FP64 | 462.6 | 0 | 2.449 / 5.808 / 4.775 |
| Alternative warpSPH FP64 | 450.2 | 17 | 2.851 / 3.814 / 2.245 |
| SPHERIC tank measurement | — | — | 1.804 / 2.346 / 1.168 |

The excursion follows the median horizontal coordinate of the fluid centres in tank coordinates, sampled every 20 ms. This limits the influence of escaped outliers. Gauge peaks use the 93 mm sensor and the same 10 ms Gaussian filter for the experiment and all simulations. Over the 3,601 instrumented accepted steps, the maximum residual across fluid particles was zero for the midpoint position, velocity, density and the additive accepted density. At both stages the force input used the reconstructed wall densities exactly. The largest individual change from refitting the incoming midpoint wall density was 467.8 kg/m³ at 5.820 s. During the first impact it had already reached 138.3 kg/m³ at 2.388 s, before the first wall crossing. This comparison changes the stage geometry, velocity, wall density and fluid corrector together.

[Complete measurements](../results/dualsphysics-wall-alignment/substep-alternative/comparison.json) · [Full-run comparison video](../results/dualsphysics-wall-alignment/substep-alternative/rolling-tank.mp4) · [Original-box comparison video](../results/dualsphysics-wall-alignment/substep-alternative/original-search-domain/rolling-tank.mp4) · [Containment history](../results/dualsphysics-wall-alignment/substep-alternative/wall-crossings.png)

To reproduce from the same validation inputs and Python environment as the earlier video, run from the curvatureBoundaries checkout with a fresh output directory.

```bash
experiment=$(mktemp -d)
driver=scripts/experiments/dualsphysics
root=results/dualsphysics-wall-alignment
git -C ../warpSPH archive c0ed9b48 src | tar -x -C "$experiment"
cp "$driver/run_warp_rest.py" "$experiment/"
for change in tc10_warp_wall_motion tc10_record_movie_positions tc10_substep_alternative tc10_escape_search_extent; do
    patch -d "$experiment" -p1 < "$driver/$change.patch"
done
export PYTHONPATH="$driver:scripts/experiments:../warpSPHCases/src:${PYTHONPATH:-}"
export warpSPHCore_PRECISION=float64
python "$experiment/run_warp_rest.py" "$root/substep-alternative/run" \
    results/dual-case-survey/sloshing/physical-dp4/run sloshing DualSPHysics \
    --warp-source "$experiment" --drive physical --precision float64 --track-native-id 7312 --no-graph --checkpoint-steps 16000 35000 50000 70000
python "$driver/compare_tc10_substeps.py" "$root" ../warpSPHCases/cases/free-surface/sloshing-tank --movie
```

### Right-wall ablations from 3.100 s

Every warpSPH branch resumes the same accepted FP64 state at step 38,750, recovered from the alternative's 2.8 s checkpoint. All branches use the alternative's kernel, fluid predictor, fixed 80 µs timestep, larger search box and eager execution through 4.30008 s. The geometry arm holds only wall positions and ghost offsets at the second stage. The velocity arm supplies both stages with the wall displacement from the last completed step divided by its duration. The Padé arm changes only the accepted fluid density. The wall-density arm uses the predictor's original-mDBC wall density advanced by half a continuity step and bounded below by rest density. Each branch still refits the walls at the start and accepted end of the step.

The additional midpoint density comparison crosses two choices: the fresh mDBC reconstruction versus the half-step continuity prediction, and whether to apply $\rho_b\leftarrow\max(\rho_b,\rho_0)$ after that estimate. The density floor applies only to wall rows in this diagnostic. The fluid pressure field and EOS are unchanged.

At the 3.50–3.70 s roll, applying a rest-density floor to the midpoint reconstruction reduced the maximum right-wall crossing from 11.352 to 0.773 mm. With the half-step prediction, removing that floor took the maximum from zero to 13.215 mm. The right-wall count includes fluid centres beyond the right-hand face and between the floor and roof in tank coordinates. The final column includes all tank faces and follows escaped particles through 4.30008 s. Positions and velocities were recorded every 2 ms.

| Midpoint wall or fluid change from the alternative | Distinct centres beyond right face, 3.50–3.70 s | Maximum beyond right face at once | Maximum distance past right face in window (mm) | Maximum distance outside any face in full replay (mm) |
|---|---:|---:|---:|---:|
| Unchanged alternative, refit without a floor | 19 | 11 | 11.352 | 14.152 |
| Hold wall geometry for midpoint forces | 11 | 10 | 3.851 | 4.367 |
| Carry previous step's wall velocity | 17 | 13 | 12.504 | 15.614 |
| Restore Padé fluid density update | 12 | 11 | 681.542 | 4672.750 |
| Predict wall density with rest-density floor | 0 | 0 | 0.000 | 0.493 |
| Refit wall density with rest-density floor | 2 | 2 | 0.773 | 1.027 |
| Predict wall density without a floor | 25 | 24 | 13.215 | 7680.357 |

A separate one-step replay from 3.500 s held the incoming fluid state fixed. Predictor forces, midpoint particle coordinates, velocities and fluid densities agreed exactly across the four wall-density treatments. At the corrector, 112 of 476 right-wall samples away from the corners had negative pressure under the unbounded reconstruction. The minimum was −6.72 kPa. With the floor these pressures were at least zero. Of 265 interior fluid centres within 16 mm of that wall and away from its corners, three changed from outward to inward sampled-wall pressure acceleration. The largest change was on UID 4160, where that component decreased from +222.87 to +139.29 m/s². Positive points out through the right face.

At 3.100 s the replay's fluid coordinates differed from the uninterrupted alternative by 1.13×10⁻¹² m RMS, growing to 0.030 mm at 3.500 s, 6.35 mm at 3.700 s and 44.6 mm at 4.300 s. The unchanged replay reproduced the multi-particle impact failure, but stopped short of a full 16 mm support-length crossing through 4.30 s. All seven branches used the same checkpoint and had byte-identical initial fluid coordinates, velocities and UIDs. These comparisons identify sensitivity to the wall-density treatment for this impact.

[Fluid speed video, including DualSPHysics](../results/dualsphysics-wall-alignment/substep-alternative/ablation-3p1/fluid-speed.mp4) · [Wall-relative normal velocity and vectors](../results/dualsphysics-wall-alignment/substep-alternative/ablation-3p1/wall-normal-velocity.mp4) · [Particle counts, distances, stage checks and pressure forces](../results/dualsphysics-wall-alignment/substep-alternative/ablation-3p1/comparison.json)

**Reproduction.** Use the isolated source copy, directory variables and Python environment from the preceding section. Apply both additional patches, then run:

```bash
patch -d "$experiment" -p1 < "$driver/tc10_right_wall_ablations.patch"
patch -d "$experiment" -p1 < "$driver/tc10_wall_density_floor.patch"
out="$root/substep-alternative/ablation-3p1"
input=results/dual-case-survey/sloshing/physical-dp4/run
run_arm() {
    name=$1
    arm=$2
    stepfile=$3
    stop=$4
    shift 4
    TC10_ABLATION="$arm" python "$experiment/run_warp_rest.py" "$out/$name" "$input" sloshing DualSPHysics \
        --warp-source "$experiment" --drive physical --precision float64 --track-native-id 7312 \
        --no-graph --resume "$stepfile" --until "$stop" "$@"
}
run_arm checkpoint control "$root/substep-alternative/run/trajectory/step_35000.h5" 3.100001 --checkpoint-steps 38750
common="$out/checkpoint/trajectory/step_38750.h5"
for arm in control wall-position wall-velocity wall-density fluid-density refit-floor predicted-unfloored; do
    run_arm "$arm" "$arm" "$common" 4.300001
done
run_arm impact-checkpoint control "$common" 3.500001 --checkpoint-steps 43750
sed 's/from trace_sloshing_stage import record_stages/from trace_tc10_wall_pressure import record_stages/' \
    "$experiment/run_warp_rest.py" > "$experiment/run_wall_pressure_check.py"
for arm in control refit-floor predicted-unfloored wall-density; do
    TC10_ABLATION="$arm" python "$experiment/run_wall_pressure_check.py" "$out/impact-$arm" "$input" sloshing DualSPHysics \
        --warp-source "$experiment" --drive physical --precision float64 --track-native-id 7312 --no-graph \
        --resume "$out/impact-checkpoint/trajectory/step_43750.h5" --until 3.500040 --every-step --trace-stages
done
mkdir -p "$out/native-velocity"
../DualSPHysics/bin/linux/PartVTK_linux64 -dirdata "$root/dual-cpu-fixed80us/run/data" -first:1550 -last:2150 \
    -savecsv "$out/native-velocity/fluid" -onlytype:-all,+fluid -vars:-all,+idp,+vel
python "$driver/compare_tc10_right_wall.py" "$root"
python "$driver/render_tc10_velocities.py" "$root" speed
python "$driver/render_tc10_velocities.py" "$root" normal
```

### Wall position during the force evaluations and Wendland coefficients

Each experiment used the physically rolling 4 mm SPHERIC tank, original mDBC, 5,175 fluid particles, the same particle release and a fixed 80 µs step through 7.2 s. Shifting and the optional contact correction were off. We checked the particle centres at every saved frame, about 2 ms apart. All runs had centres cross the physical wall. All solver modifications were confined to experimental builds.

| Solver and boundary treatment | First centre outside (s) | Deepest crossing (mm) | Maximum centres outside | Outside at end | Sensor 1 filtered peaks, first / second / third (kPa) |
|---|---:|---:|---:|---:|---|
| DualSPHysics CPU, original coefficients, wall held | 2.854 | 1.469 | 3 | 0 | 2.432 / 4.547 / 7.106 |
| DualSPHysics CPU, original coefficients, midpoint wall | 3.016 | 2.555 | 3 | 1 | 2.598 / 4.233 / 4.923 |
| DualSPHysics CPU, analytical coefficients, wall held | 2.894 | 2.563 | 6 | 0 | 2.338 / 2.911 / 4.134 |
| DualSPHysics CPU, analytical coefficients, midpoint wall | 2.574 | 2.486 | 4 | 0 | 2.655 / 3.913 / 3.867 |
| warpSPH FP64, its usual midpoint wall | 2.682 | 2.318 | 4 | 1 | 2.461 / 4.372 / 3.955 |
| warpSPH FP64, hold wall position only | 2.918 | 3.682 | 5 | 0 | 2.721 / 5.127 / 4.752 |
| warpSPH FP64, integrated angle, held geometry and carried velocity | 3.272 | 1.322 | 2 | 0 | 3.264 / 3.050 / 3.827 |
| warpSPH FP64, use DualSPHysics wall motion | 2.818 | 1.451 | 3 | 0 | 2.449 / 5.808 / 4.775 |

**DualSPHysics 5.4.355 CPU.** With a held wall, the two force evaluations see the same wall coordinates. The midpoint experiment rotates the wall particles and their ghost offsets through the measured angle increment from $t$ to $t+\Delta t/2$ before the second evaluation. It keeps the wall velocity from the preceding accepted displacement, then restores the accepted wall geometry before the usual full-step rotation. For the sampled corner particle, the position supplied to the corrector changed by up to 4.98 µm over 93 sampled steps. The predictor inputs and the corrector velocity agreed exactly between treatments. Rebuilding the neighbour list with the wall held reproduced all 3,601 baseline particle snapshots byte for byte.

The coefficient experiment changes the 2D Wendland factors from $0.557$ and $-2.7852$ to $7/(4\pi)$ and $-35/(4\pi)$, retaining DualSPHysics' native field precision. Rebuilding the unmodified coefficients reproduced all 3,601 original snapshots exactly. With the original coefficients, moving the corrector wall increased maximum penetration by 1.087 mm. With the analytical coefficients, the same change reduced it by 0.077 mm. The effect on maximum depth changed sign. The two changes cannot be assigned independent additive shares of the discrepancy on this trajectory. The third pressure peak is measured at 93 mm with the same Gaussian filter ($\sigma=10$ ms) in all arms.

**warpSPH FP64.** The position-only experiment retains warpSPH's angular-acceleration input and stage velocities, and supplies the start-of-step wall and ghost geometry to the corrector. A replay from the same accepted particle state at 2.32 s moved the sampled corrector wall point by 1.85 µm with identical predictor inputs and corrector wall velocity. The difference in the accepted fluid velocity increment divided by 80 µs was 0.004395 m/s² RMS over all fluid velocity components, with a maximum vector difference of 0.037315 m/s². Keeping the integrated angle and held geometry, then computing wall velocity from the preceding accepted wall displacement, changed maximum penetration from 3.682 to 1.322 mm. Keeping that geometry and velocity rule, then reading the measured angle directly, gave 1.451 mm. The two force evaluations in this last run received the same wall position and velocity. Each consecutive pair of warpSPH rows changes one prescription.

The last run and unmodified DualSPHysics differed by just 0.017 mm in maximum penetration. Their worst crossings involved different particle IDs and occurred at 6.090 and 5.074 s respectively. Over the full run, the RMS difference in the minimum signed clearance across the tank at corresponding DualSPHysics output times was 0.973, 0.969, 0.877 and 0.806 mm for the four warpSPH rows in table order. Their complete trajectories and impact pressures remain different.

[All outcomes](../results/dualsphysics-wall-alignment/motion-ablation/all-controls.json) · [warpSPH stage measurements and one-step acceleration comparison](../results/dualsphysics-wall-alignment/motion-ablation/warp-comparison.json) · [DualSPHysics wall input check](../results/dualsphysics-wall-alignment/motion-ablation/native-wall-trace-check.json) · [Four DualSPHysics controls and repeatability checks](../results/dualsphysics-wall-alignment/motion-ablation/native-factorial-verification.json)

For the DualSPHysics controls apply the [midpoint diagnostic](../scripts/experiments/dualsphysics/tc10_midpoint_geometry.patch) and/or the [analytical coefficients](../scripts/experiments/dualsphysics/wendland2_analytical_constants.patch) to fresh CPU builds of 5.4.355. Use the fixed-step XML and command in the next section. Set `TC10_STAGE=midpoint` to move the wall at the corrector, `TC10_STAGE=held-resort` for the neighbour-list control or `TC10_STAGE=observe` to observe the normal stages. Score each with the every-frame clearance driver. For warpSPH apply the [wall-motion experiment](../scripts/experiments/dualsphysics/tc10_warp_wall_motion.patch), the same release, and the FP64 physical-roll command below with `ROLL_EXPERIMENT=baseline`, `held-position`, `integrated-carried` or `measured-held` as appropriate. [Exact warpSPH run and replay commands](../results/dualsphysics-wall-alignment/motion-ablation/warp-source/reproduce.md). [DualSPHysics stage comparison](../scripts/experiments/dualsphysics/check_tank_stage_trace.py) · [warpSPH stage comparison and one-step replay](../scripts/experiments/dualsphysics/compare_tc10_warp_wall_motion.py) · [Combined outcome comparison](../scripts/experiments/dualsphysics/compare_tank_motion_controls.py)

### Physically rolling tank with a fixed 80 µs step in both solvers

The DualSPHysics 5.4.355 CPU executable ran the same moving-wall input to 7.2 s with `DtIni=0.00008` and `DtFixed=0.00008`. Those were the only XML changes from the adaptive run. The particle release and measured angle file were byte-identical. The first output contained 25 steps at 0.002 s. The recorded minimum and maximum step in every output interval were both 80 µs. DualSPHysics CPU took 90,001 fixed steps, as did warpSPH FP64. warpSPH FP32 took 89,915 because its accumulated FP32 clock reached the stop time earlier in step count. Both warpSPH trajectories are the existing physically rolling runs at `c0ed9b48`.

Clearance is the signed distance of a fluid particle centre to the nearest interior tank face in tank coordinates. Each trajectory was checked at every saved frame (approximately 2 ms). At this cadence the adaptive DualSPHysics maximum is 1.592 mm. The 1.525 mm below used every tenth frame. Both DualSPHysics runs retained all 5,175 fluid particles and recorded zero exclusions.

| Solver | Step | Steps | First centre outside (s) | Deepest crossing (mm) | Maximum centres outside | Outside at end | Sensor 1 filtered peaks, first / second / third (kPa) |
|---|---|---:|---:|---:|---:|---:|---|
| DualSPHysics 5.4.355 CPU | Adaptive | 109,765 | 2.648 | 1.592 | 3 | 0 | 2.397 / 6.185 / 3.583 |
| DualSPHysics 5.4.355 CPU | Fixed 80 µs | 90,001 | 2.854 | 1.469 | 3 | 0 | 2.432 / 4.547 / 7.106 |
| warpSPH DualSPHysics scheme, FP32 | Fixed 80 µs | 89,915 | 2.966 | 2.606 | 5 | 0 | 2.601 / 4.693 / 4.030 |
| warpSPH DualSPHysics scheme, FP64 | Fixed 80 µs | 90,001 | 2.682 | 2.318 | 4 | 1 | 2.461 / 4.372 / 3.955 |

In the fixed-step DualSPHysics run particle 7979 crossed the roof by 1.469 mm at 5.07408 s. Its adaptive run reached 1.592 mm through the right wall at 4.91001 s. The fixed-step pressure peaks use the same 93 mm gauge height and 10 ms Gaussian smoothing as the adaptive comparison. The wall-motion inputs used by the two solvers still differ as described under “Wall trajectory and substage timing.”

[All four runs](../results/dualsphysics-wall-alignment/fixed-clock-comparison.json) · [DualSPHysics fixed-step log](../results/dualsphysics-wall-alignment/dual-cpu-fixed80us/run/Run.out) · [Fixed-step clearance for every saved frame](../results/dualsphysics-wall-alignment/dual-cpu-fixed80us/analysis/clearance.csv) · [Adaptive clearance for every saved frame](../results/dualsphysics-wall-alignment/dual-cpu-adaptive-every-frame/clearance.csv)

To reproduce from the completed adaptive input, copy `TC10.xml`, `TC10.bi4` and `TC10_Roll.dat` from `results/dual-case-survey/sloshing/physical-dp4` to a new working directory. Add the two timestep parameters above under `execution/parameters`. Run the same CPU executable and analyze all saved frames with the existing pressure and clearance driver:

```bash
"$dsp_cpu" "$working/TC10" "$working/run" -cpu -ompthreads:4 -tmax:7.2 -sv:binx,info -svres:1
PYTHONPATH="scripts/experiments:${PYTHONPATH:-}" python scripts/experiments/dualsphysics/compare_spheric10.py \
    "$working/analysis" "$working/run" ../DualSPHysics/bin/linux ../warpSPHCases/cases/free-surface/sloshing-tank \
    results/spheric10-sloshing-current-nx200/reference/english-figure9.png "$working/TC10_Roll.dat" --clearance-stride 1
```

### Moving-tank containment failed in FP32 and FP64

Fluid particle centres crossed the physical tank wall in both runs. The deepest observed penetrations were 2.606 mm in FP32 and 2.318 mm in FP64. Native DualSPHysics also crossed the wall (1.525 mm).

Both precisions ran the registered warpSPH DualSPHysics scheme at `c0ed9b48` from the stock 4 mm particle release, with original mDBC, the physical tank roll and constant downward gravity. Each warpSPH comparison used the same 80 µs step, sampled the fluid every 2 ms and continued through 7.2 s. The native 5.4.355 CPU run used its adaptive step with clearance saved about every 20 ms. For each precision the release hashes of positions, velocities, masses, densities, supports and ghost offsets matched the corresponding earlier run. Shifting and the optional no-penetration correction were off.

| Moving-tank run | First sampled centre outside (s) | Deepest on its own samples (mm) | Deepest at native output times (mm) | Maximum centres outside | Outside at 7.2 s |
|---|---:|---:|---:|---:|---:|
| Native DualSPHysics CPU | 2.660 | 1.525 | 1.525 | 2 | 0 |
| warpSPH FP32 before | 2.416 | 26,427.382 | 26,427.382 | 22 | 18 |
| warpSPH FP32 after | 2.966 | 2.606 | 2.528 | 5 | 0 |
| warpSPH FP64 before | 2.882 | 12.563 | 12.348 | 23 | 15 |
| warpSPH FP64 after | 2.682 | 2.318 | 2.318 | 4 | 1 |

In FP32, the first particle observed outside was 2893 at 2.966044 s. The deepest crossing was by particle 7741 at 5.674036 s. Particle 7312, which escaped in the previous FP32 run, finished 63.8 mm inside. The maximum difference in prescribed tank angle against the earlier warpSPH trajectory at the same precision was 0 radians.

In FP64, the first particle observed outside was 8046 at 2.682000 s. The deepest crossing was by particle 7039 at 3.600000 s. Particle 7312, which escaped in the previous FP32 run, finished 57.8 mm inside. At the endpoint, particle 6311 lay 0.996 mm beyond the right wall. The maximum difference in prescribed tank angle against the earlier warpSPH trajectory at the same precision was 0 radians.

The deepest crossing is the greatest distance of any fluid centre outside any of the four faces in instantaneous tank coordinates. The common-cadence column uses the nearest warpSPH observation to each of the 361 native outputs. All 5,175 initial fluid IDs were present at the end of both runs. Maxima among observations do not resolve shorter events between them.

[Measured clearances and particle counts](../results/dualsphysics-wall-alignment/rolling-containment.json) · [FP32 trajectory](../results/dualsphysics-wall-alignment/rolling-fp32/trajectory.json) · [FP64 trajectory](../results/dualsphysics-wall-alignment/rolling-fp64/trajectory.json)

To reproduce, use the warpSPH checkout at `c0ed9b48` and the stock SPHERIC Test Case 10 release already described below. The comparison driver is at `b007005` or later.

```bash
driver=scripts/experiments/dualsphysics
root=results/dualsphysics-wall-alignment
stock=results/dual-case-survey/sloshing/physical-dp4
for bits in 32 64; do
    warpSPHCore_PRECISION=float$bits python "$driver/run_warp_rest.py" "$root/rolling-fp$bits" \
        "$stock/run" sloshing DualSPHysics --warp-source "$rolling_source" \
        --drive physical --precision float$bits --track-native-id 7312 \
        --checkpoint-steps 29000 45000 46075 60000 75000
done
python "$driver/compare_tank_containment.py" "$stock/analysis/clearance.csv" \
    results/three-way-rest/sloshing "$root" > "$root/rolling-containment.json"
```

### Moving walls

The warpSPH DualSPHysics scheme fails to retain fluid on this benchmark.
Changing only the scheme on the 4 mm moving tank increases the deepest
sampled excursion from 12.715 mm with base deltaSPH to 26.43 m. The
first excursion greater than one tank height (0.508 m) occurs at 5.182 s.
The third pressure impact already includes escaped fluid.
[Named-scheme trajectory](../results/three-way-rest/sloshing/DualSPHysics-physical/trajectory.json)

The native solver follows the recorded angle directly. Both warpSPH schemes
use the measured angular acceleration in the prescribed rigid-body roster
to integrate wall and ghost poses about the floor midpoint. The runner's
original allowlist rejected `DualSPHysics` even though it calls the same
delta-SPH stage that evaluates the prescribed body acceleration. Runner
commit `e933b172` recognizes this capability. Over a 500-step check, the
named scheme's tank angle differed from the recorded angle by at most
$1.58\times10^{-7}$ degrees through 0.04 s.
[Pose check](../results/three-way-rest/sloshing/rolling-pose-check/trajectory.json)

Both warpSPH simulations reached 7.20003 s with matching release-state
hashes and the same calculated roll trajectory. The named scheme's peak times were 2.394,
4.029 and 5.649 s, against 2.392, 4.058 and 5.660 s in native DualSPHysics.
The named scheme's roll angles at those peaks were 3.053°, 3.092° and
3.267°, against 3.070°, 2.778° and 3.122° at the native peaks. Its FP32
clock ran ahead of the step count times 80 µs by 0.31, 2.53 and 4.72 ms
at those peaks. The maximum difference between the integrated tank angle
and the recorded angle at the actual saved times was 0.0783°.

| Impact | Lab filtered peak (kPa) | Native | warpSPH `deltaSPH` | warpSPH `DualSPHysics` | Lab / native / base / named impulse (Pa·s) |
|---|---:|---:|---:|---:|---:|
| 1 | 1.804 | 2.397 | 1.934 | 2.321 | 116.04 / 118.57 / 103.91 / 115.84 |
| 2 | 2.346 | 6.185 | 2.272 | 5.178 | 135.82 / 394.48 / 163.76 / 424.04 |
| 3 | 1.168 | 3.583 | 3.783 | 3.506 | 91.44 / 243.08 / 198.93 / 315.93 |

The named scheme's filtered peaks are closer to native at all three
impacts. Base warpSPH is closer to the laboratory peaks at the first two.
At the third impact every simulation overestimates the laboratory peak
by about threefold. The named scheme's impulse nearly matches the
lab on the first impact and is 3.12 and 3.46 times the lab at the next two.
[Pressure traces](../results/three-way-rest/sloshing/physical-pressure.png) ·
[Peak times, angles and impulses](../results/three-way-rest/sloshing/physical-impacts.csv)

The named-scheme run first sampled a fluid centre outside the tank at
2.416 s. At most 22 centres were outside at once. At 7.2 s one centre
was 26.43 m below the floor in tank coordinates, and 18 centres were
outside. The base scheme's deepest crossing was 12.715 mm at 5.676 s.
Base warpSPH had up to 23 centres outside and six remained outside at
7.2 s. Native DualSPHysics kept all 5,175 particles in the run, with at
most two centres sampled outside and a deepest crossing of 1.525 mm.
The named scheme's volume per metre of span stayed within 0.277% of the
initial value, even with the escaped centres.
[Containment and roll measurements](../results/three-way-rest/sloshing/physical-comparison.json)

#### Equations selected by the moving-tank runs

The 4 mm SPHERIC Test Case 10 runs two different wall-density equations. Stock DualSPHysics 5.4.355 CPU selects original mDBC with `SlipMode=1` (logged as `DBC vel=0`) and `mDBC-Corrector=False`. In warpSPH at `1fbdb361`, the registered `DualSPHysics` scheme inherits the `english2025` wall-density operator. The moving-tank driver selects constant-velocity boundary treatment on the sampled rows and supplies their rigid-body velocity. Both runs disable shifting and the separate no-penetration correction. The four experimental substitutions used for the **fixed-wall** comparison below are absent from these moving-tank runs.
[Stock configuration](../results/dual-case-survey/sloshing/physical-dp4/TC10.xml) · [Stock startup log](../results/dual-case-survey/sloshing/physical-dp4/run/Run.out) · [warpSPH benchmark driver](../scripts/experiments/dualsphysics/run_warp_rest.py)

**Wall density and pressure.** Put $d=x_b-x_g$ for a wall particle and its ghost point. For a valid first-order fit, let the two occurrences of $\rho_g$ denote each solver’s fitted ghost density. The two wall densities are

$$
\rho_b^{\rm stock}=\rho_g+\nabla\rho_g\cdot d,\qquad
\rho_b^{\rm warp}=\rho_g+\frac{\rho_0}{c_0^2}(g-a_b)\cdot d .
$$

Stock fits the gradient to neighbouring fluid densities. warpSPH fits the value at the ghost, then uses gravity and the local acceleration of the solid to extend it to the wall. The two extensions agree when the fitted fluid gradient along $d$ equals the assumed accelerating-frame hydrostatic gradient. A resolved impact pressure gradient need not satisfy that condition. Wall density enters the Tait equation, so this difference changes the pressure supplied to the fluid momentum equation even with identical particles, wall pose and timestep.

The fit and fallback also differ. For a wall with a nonzero ghost offset, stock accepts the fit for $|\det A|\ge 10^{-3}$, otherwise uses the volume-weighted Shepard value if the weight sum is positive, and uses $\rho_0$ for an empty stencil. warpSPH takes the fitted value for an invertible matrix with $\Delta x^2\kappa_\infty(A)\le 50$, positive neighbour count and finite value. In its fallback it multiplies the regularized Shepard density perturbation by $\operatorname{clamp}(N-4,0,1)$ before adding the acceleration term. It returns $\rho_0$ for an empty stencil. The condition-number limit of 50 in the **stock dam-break** analysis belongs to another stock mDBC branch. Source at the revisions above: stock `JSphCpuSingle.cpp::MdbcBoundCorrection` and `JSphCpu_mdbc.cpp::InteractionMdbcCorrectionT2`; warpSPH `configurations/weaklyCompressible.py::DualSPHysicsConfig` and `modules/mdbc/english2025.py::_boundaryDensity`.

**Wall density during the fluid step.** Let $R_b=\sum_{j\in F}m_j(\rho_b/\rho_j)(v_b-v_j)\cdot\nabla_b W_{bj}$ and let $\widehat\rho_b^n$ be the stock wall density after predictor reconstruction. Stock supplies the midpoint force with

$$
\rho_b^m=\max\left(\rho_0,\widehat\rho_b^n+\tfrac12\Delta t\,R_b^n\right).
$$

The midpoint skips ghost reconstruction. At acceptance stock applies its rational density corrector to the wall with $R_b^m$ and floors the result at $\rho_0$. warpSPH masks the wall continuity update, reconstructs from the midpoint fluid at the midpoint wall pose, and carries the reconstructed density into the accepted wall state. Even if both predictor fits returned exactly the same density, the corrector could see different wall pressures. Source: stock `JSphCpu.cpp::InteractionForcesBound`, `ComputeSymplecticPre`, `ComputeSymplecticCorr`; warpSPH `schemes/weaklyCompressible/deltaSPH.py::_deltaSPH_rhs`, `modules/deltaSPH/updates.py::maskFluidUpdate`, `modules/dualsphysics/symplectic.py::_correctDensity`.

**Wall trajectory and substage timing.** The DualSPHysics 5.4.355 CPU executable interpolates the measured angle, holds the accepted wall coordinates and normals through both fluid evaluations, and applies the new rotation after the fluid corrector. Both fluid stages see the carried wall velocity $(x_b^n-x_b^{n-1})/\Delta t_{n-1}$ after the preceding motion update. In warpSPH the rolling-tank driver prescribes the measured angular acceleration and integrates $\dot\theta=\omega$, $\dot\omega=\alpha(t)$. Each fluid evaluation uses its own stage pose and $v_b=\omega Jr$, where $r$ is the vector from the pivot and $J$ rotates by 90 degrees. Thus the midpoint evaluates a different wall position, ghost position and wall velocity. Stock's `DBC vel=0` label still permits a moving wall to contribute its carried velocity to continuity and artificial viscosity. Source: stock `JMotionObj.cpp::DfGetNewAng`, `JSphCpuSingle.cpp::ComputeStep_Sym` and its outer `RunMotion` call; warpSPH `rigidBody/update.py::placeBodyParticles` and the benchmark's `roll_acceleration`.

**Fluid equations.** Write $H=2h=16$ mm, $r=x_i-x_j$, $G=\nabla_i W_{ij}$, $u=v_i-v_j$ and $\bar\rho=(\rho_i+\rho_j)/2$. The following expressions compare the selected pair laws for the same particle fields. The actual wall inputs and the kernel coefficients are separate entries in this comparison.

| Term | Source comparison for this configuration |
|---|---|
| Fluid pressure and gravity | Both use $p=(\rho_0c_0^2/7)[(\rho/\rho_0)^7-1]$ and uniform vertical gravity $-9.81$ m/s². |
| Pressure acceleration | Both use $-\sum_j m_j(p_i+p_j)G/(\rho_i\rho_j)$. The benchmark explicitly sets warpSPH's `pressureForceTerm=nonConservative` to obtain the sum. The named configuration inherits the Antuono pressure default, which can select a difference for a negative-pressure interior particle. |
| Fluid continuity | Both use $\sum_j m_j(\rho_i/\rho_j)u\cdot G$ over fluid and wall neighbours. |
| Mode-1 density diffusion | Both add $\delta Hc_0\sum_j m_j(\rho_i/\rho_j-1)(r\cdot G)/(r^2+0.0025H^2)$ over fluid and mDBC wall neighbours, with $\delta=0.1$. This term enters the total density rate alongside continuity. |
| Artificial viscosity | Put $C=m_j\alpha c_0(H/2)\min(0,u\cdot r)G/\bar\rho$. Stock adds $C/(r^2+0.0025H^2)$. warpSPH adds $(\rho_0/\rho_j)C/(r^2+10^{-14}H^2)$. Both use $h=8$ mm. The mass/density weighting and the short-distance denominator still differ. |
| Kernel | Both select the same 2D Wendland C2 polynomial on $H$. With $h=H/2$, stock hard-codes the value and gradient prefactors $0.557/h^2$ and $-2.7852/h^4$. warpSPHCore uses $7/(4\pi h^2)$ and $-35/(4\pi h^4)$. This is a coefficient difference even in exact arithmetic. |
| Fluid integration | For a supplied $\Delta t$ and stage rates, both use an explicit half-step predictor, $v^{n+1}=v^n+\Delta t\,a_m$, $x^{n+1}=x^n+\tfrac12\Delta t(v^n+v^{n+1})$ and $\rho^{n+1}=\rho^n(1+q/2)/(1-q/2)$ with $q=\Delta t\,\dot\rho_m/\rho_m$. |
| Timestep selection | The warpSPH benchmark fixes $\Delta t=80$ µs. Stock starts at 400 µs and takes the smaller next-step limit from the two stages. The stage limit is $\mathrm{CFL}\min(\sqrt{h/a_{\max}}, h/[\max(c_0,10v_{\max})+h\,D_{\max}])$ subject to the configured minimum, where $D_{\max}$ is the maximum pairwise $(u\cdot r)/(r^2+0.0025H^2)$ including the zero floor. |
| Particle exclusion | Stock checks fluid density against 700–1300 kg/m³ and tracks particle exclusions. Its run records zero exclusions for all reasons. The warpSPH run retains the release fluid roster. |

For the pair formulas see stock `JSphCpu.cpp::InteractionForcesFluid`, `JSphCpu.cpp::DtVariable`, and `FunSphKernel.h::GetKernelWendland_Ctes` at `ef3721a86`. The warpSPH implementations are `modules/dualsphysics/ddt1.py`, `modules/deltaSPH/{densityDiffusion,velocityDissipation,_warp_viscosityDelta}.py`, `modules/pressure/_warp_surfaceAware.py::pairPressure`, and `modules/dualsphysics/symplectic.py` at `1fbdb361`. The mechanical integrator is warpSPHIntegrators `103ecf7`. Kernel normalization is in warpSPHCore `74035f2`, in `kernels/kernelFunctions/wendland2.py`. These results concern the active Wendland moving-tank case. Neither shifting nor cubic-spline tensile correction enters its force balance.

#### Full warpSPH scheme in FP64 from release

Both warpSPH runs read byte-identical stock release CSVs, use the moving-wall benchmark above and request 80 µs steps. The FP64 run uses double precision for the particle fields, rigid pose and simulation clock, verified from its full-state checkpoint. The FP32 run took 89,915 steps through 7.200026 s and FP64 took 90,001 through 7.200080 s. The stock CPU run uses double positions, mixed-precision interaction arithmetic and adaptive steps. The precision change also changes the times at which warpSPH evaluates the forcing.

| Measurement through 7.2 s | Stock DualSPHysics | warpSPH FP32 | warpSPH FP64 |
|---|---:|---:|---:|
| Deepest penetration on the stock's 361 saved clearance times | 1.525 mm | 26.427 m | 12.348 mm |
| Outside at the last output | 0 | 18 | 15 |
| Sensor 1 filtered pressure peaks, impacts 1 / 2 / 3 (kPa) | 2.397 / 6.185 / 3.583 | 2.321 / 5.178 / 3.506 | 2.606 / 3.599 / 3.791 |

For the clearance comparison, each stock output uses the nearest warpSPH observation, at most 80 µs away. On its own finer 2 ms output grid, FP64's deepest penetration was 12.563 mm at 6.722 s (particle 8026). Particle 7312, which fell 26.427 m outside in FP32, finished **124.9 mm inside** in FP64. The catastrophic escape is precision-sensitive. FP64 still penetrates about eight times deeper than stock on the common cadence, and its second pressure peak is farther from stock. These results establish sensitivity of the trajectory. They do not attribute the residual to an individual equation.
[FP64 trajectory](../results/three-way-rest/sloshing/DualSPHysics-physical-fp64/trajectory.json) · [Compared clearances and pressure peaks](../results/three-way-rest/sloshing/DualSPHysics-physical-fp64/precision-comparison.json)

To reproduce from the checkout root, set `rolling_source` to the warpSPH checkout at `1fbdb361` and use the same Python environment as the FP32 benchmark.

```bash
warpSPHCore_PRECISION=float64 python scripts/experiments/dualsphysics/run_warp_rest.py \
  results/three-way-rest/sloshing/DualSPHysics-physical-fp64 \
  results/dual-case-survey/sloshing/physical-dp4/run sloshing DualSPHysics \
  --warp-source "$rolling_source" --drive physical --precision float64 --track-native-id 7312 \
  --checkpoint-steps 23000 43750 45000 46075
```

#### Where the escaping particle leaves the tank

The fluid particle that finishes 26.43 m below the floor has native ID
7312 and starts at $(x,z)=(0.320,0.066)$ m. Replays of both warpSPH
schemes through 5.35 s reproduce every previously recorded common
diagnostic at the overlapping saved times. The earlier wall crossing
at 2.416 s in the named scheme involves particle 3455.

For particle 7312, the two warpSPH horizontal positions first differ by
one particle spacing (4 mm) at 1.852 s. At 3.688 s the named scheme
places the particle 1.319 mm inside the right wall. At the next sample,
3.690 s, it is 0.212 mm outside, 114 mm above the floor. At that time
base deltaSPH places it 39.6 mm inside the right wall and native
DualSPHysics places it 66.7 mm inside (nearest sample, 3.69002 s).
In the named scheme the particle remains outside at every subsequent
sample through 5.35 s. It is the first particle with clearance worse
than one kernel support (16 mm), at 4.342 s. Its density ranges from
985.9 to 1007.0 kg/m³ through the first crossing. This spatial separation
predates the crossing, so the three pressures at 3.690 s are evaluated
on different particle configurations.
[Particle paths and signed wall clearance](../results/three-way-rest/sloshing/particle-7312.png)

To reproduce, append `--track-native-id 7312 --until 5.35` to the physical
warpSPH commands below using separate output directories. Extract the
native track using PartVTK on the physical 4 mm run with `-last:2675
-savecsv <native-frames>/track -onlyid:7312 -vars:-all,+idp,+vel,+rhop,+press`.
Run the [plot driver](../scripts/experiments/dualsphysics/plot_sloshing_particle.py)
with the output figure, native frames directory, native roll table and
the two warpSPH run directories.

#### Restart immediately before the right-wall crossing

At step 46,075 (3.688063 s), particle 7312 is 1.319 mm inside the
right wall and moving outward at 0.778 m/s relative to it. Restarting
the named scheme from its own full state gives the first outside
position 22 steps later, at 3.689825 s. At step 46,100 its clearance
matches the uninterrupted run at −0.212163 mm. Across all rows the
maximum position difference at that step is 1.49 × 10⁻⁸ m, and the
body pose and velocity match exactly. Starting base deltaSPH from that
same state produces a crossing in 21 steps. Starting either scheme
from the base run's state at step 46,075 keeps this particle at least
38.9 mm inside through 3.692 s.
[Full pre-crossing checkpoint](../results/three-way-rest/sloshing/replay/source-DualSPHysics/trajectory/step_46075.h5) ·
[Every accepted step](../results/three-way-rest/sloshing/replay/DualSPHysics-as-DualSPHysics-46075/trajectory.json)

Positive normal acceleration points out of the tank. At the first
predictor stage both schemes give the same +533.65 m/s² wall-pressure
contribution and −278.54 m/s² fluid-pressure contribution on the named
state. The wall pair pressure uses $p_i+p_j$. The fluid particle's
$p_i=-2.410$ kPa contributes +223.30 m/s² to the wall sum, and the
wall particles' $p_j$ contribute +310.35 m/s². Through the named
scheme's first crossing, summing the actual corrector accelerations
times 80 µs along the instantaneous outward normal gives +0.185 m/s
from wall pressure, −0.247 m/s from fluid pressure, −0.032 m/s from
viscosity and −0.001 m/s from gravity. The particle retains outward
momentum through the crossing.
[Stage forces and density rates](../results/three-way-rest/sloshing/replay/DualSPHysics-as-DualSPHysics-46075/stages.json)

An earlier named checkpoint at step 45,000 (3.601946 s) distinguishes
the density-diffusion operators. All three replays start with 3.753 mm
of clearance, take the same 80 µs steps and end at 3.800055 s.
The two base runs differ only in their registered density-diffusion
selection. They use the same density integrator and viscosity.

| Scheme run from step 45,000 | First crossing (s) | Minimum signed clearance (mm) |
|---|---:|---:|
| Base deltaSPH, Fourtakas | Stayed inside | +2.386 |
| Base deltaSPH, DualSPHysics mode 1 | 3.700720 | −12.360 |
| Full warpSPH DualSPHysics preset | 3.689825 | −8.317 |

For $\mathbf r=\mathbf x_i-\mathbf x_j$, compact support radius $H$,
and noncoincident pairs, define
$K_{ij}=-\delta H c_0(m_j/\rho_j)\,\mathbf r\cdot\nabla_i W_{ij}$.
The two density-rate terms evaluated by warpSPH here are

$$
D_i^{\rm Fourtakas}=\sum_{j\in\mathrm{fluid}} K_{ij}
\frac{\rho_j-\rho_i+\rho_0\,\mathbf g\cdot\mathbf r/c_0^2}
{(|\mathbf r|+10^{-14}H)^2},\qquad
D_i^{\rm mode\,1}=\sum_{j\in\mathrm{fluid,wall}} K_{ij}
\frac{\rho_j-\rho_i}{|\mathbf r|^2+(0.05H)^2}.
$$

At the first predictor on the common state, continuity is +10.63 kg/(m³·s)
in both base runs. The diffusion rate changes from +22.46 to −5.70 kg/(m³·s).
For mode 1 the fluid contribution is −19.54 and the wall contribution
is +13.83 in the same units. The initial pressure, velocity, pressure
acceleration, viscosity and gravity agree across the two base runs.
Switching the density operator is sufficient to reproduce a crossing
in this replay window. The native run also uses mode 1 with $\delta=0.1$
and retains this particle. A comparison of the native and warpSPH rates
on a common state is still needed to attribute the inter-solver difference.
The named self-replay from the earlier checkpoint reproduces the crossing,
with at most 0.286 mm difference from its uninterrupted track at the 100
overlapping sample times through 3.8 s.
[Fourtakas replay](../results/three-way-rest/sloshing/replay/window-deltaSPH-fourtakas2019/trajectory.json) ·
[Mode-1 replay](../results/three-way-rest/sloshing/replay/window-deltaSPH-dualsphysicsDDT1/trajectory.json) ·
[Fluid and wall contributions](../results/three-way-rest/sloshing/replay/ddt1-split-45000/stages.json)

To reproduce from the checkout root with the environment below, capture
the two states once, then reuse the same HDF5 file for each comparison.
The clock limit in a restart is absolute.

```bash
p=results/three-way-rest/sloshing/replay
driver=scripts/experiments/dualsphysics/run_warp_rest.py
release=results/dual-case-survey/sloshing/physical-dp4/run
opts=(--warp-source "$rolling_source" --drive physical --track-native-id 7312)
python "$driver" "$p/source-DualSPHysics" "$release" sloshing DualSPHysics "${opts[@]}" \
    --until 3.692 --checkpoint-steps 45000 46075 46100
for scheme in deltaSPH DualSPHysics; do
    python "$driver" "$p/DualSPHysics-as-$scheme-46075" "$release" sloshing "$scheme" "${opts[@]}" \
        --resume "$p/source-DualSPHysics/trajectory/step_46075.h5" --until 3.692 --every-step --trace-stages
done
for term in fourtakas2019 dualsphysicsDDT1; do
    WARPSPH_DEFAULT_DDT="$term" python "$driver" "$p/window-deltaSPH-$term" "$release" sloshing deltaSPH \
        "${opts[@]}" --resume "$p/source-DualSPHysics/trajectory/step_45000.h5" --until 3.8 --every-step
done
```

### Replay of the earlier sampled-wall benchmark

The 11 December warpSPH run used base deltaSPH, 4.5 mm spacing,
4,200 fluid particles, Wendland C4, shifting, a stationary tank and
rotating gravity. Its recorded warpSPH revision was `fdddd4b9` with
uncommitted changes. Replaying the same case on `aebc369a` reproduced all
five initial fluid-field hashes and all 69,978 steps. The only differences
in the requested case specification were the plot setting and output path.
The deepest crossing increased from 0.130 to 0.304 mm. Both runs kept every
particle within the original half-spacing tolerance of 2.25 mm. The
three filtered pressure peaks changed from 1.54, 2.81 and 2.65 kPa to
1.52, 2.55 and 2.33 kPa.

Selecting the DualSPHysics preset on this archived configuration stops
at setup because the preset supports Wendland C2 and cubic spline.
The matched moving-wall runs above establish the loss of containment
when selecting the preset under the supported Wendland C2 configuration.
[Earlier run and current replay](../results/spheric10-sloshing-current-nx200/current-scheme-branch-sampled/historical-comparison.json) ·
[Archived configuration with the named preset](../results/spheric10-sloshing-current-nx200/current-scheme-branch-named.log)

### Fixed walls and rolling gravity

All three hold the sampled tank at a fixed pose and apply the measured
angle $\theta(t)$ through $\mathbf g(t)=(-g\sin\theta,-g\cos\theta)$,
$g=9.81$ m/s². Exported release coordinates, velocities, densities and
ghost geometry agree with the moving-tank input. Native changes the
wall classification from moving to fixed. The stationary warpSPH
states have matching hashes. Attaching the rigid body causes the moving
warpSPH run's position and ghost-offset hashes to differ. Native
`accinputs` adds the correction
$(-g\sin\theta,g(1-\cos\theta))$ to fluid acceleration, while wall
reconstruction retains its constant vertical gravity. warpSPH updates its
directional gravity at accepted step times. The fixed-tank drive omits the
Euler, centrifugal and Coriolis accelerations of a rotating frame. Lab
pressure provides physical context for this control. Agreement for the
actual moving tank is assessed separately.

The primary fixed-tank `DualSPHysics` warpSPH arm includes the four
dam-break comparison substitutions. The two mDBC substitutions change
the wall density when the dimensionless ghost volume sum is between 0
and 0.1, and use a Shepard estimate when the determinant falls below
0.001 or the shared matrix fit is invalid. The two viscosity substitutions
use a $0.01h^2$ denominator regularizer and the native $m_j$ and
mean-density weighting. The separate unpatched registered-preset arm
retains the differences measured by these substitutions. The rest
comparisons use the unpatched registered preset.

The fixed-step native control reached the first impact. Its filtered peak
was 3.276 kPa at 2.381 s, with impulse 151.18 Pa·s. The native moving-tank
run gave 2.397 kPa at 2.392 s and 118.57 Pa·s. The fixed-tank warpSPH
runs were interrupted before saving full trajectories. These measurements
quantify the drive's effect in native DualSPHysics.
[Native fixed-tank first impact](../results/three-way-rest/sloshing/effective-native-fixed/analysis-first-impact/comparison.json)

Both comparisons use the left wall gauge at $(x,z)=(-0.45,0.093)$ m in
tank coordinates. Native MeasureTool and the warpSPH observation use the
fluid-only Shepard pressure

$$
p_g = \frac{\sum_i (m_i/\rho_i)W_i p_i}{\sum_i (m_i/\rho_i)W_i},\qquad
W_i=\frac{7}{\pi H^2}(1-q_i)^4(1+4q_i),\quad q_i=r_i/H<1,
$$

with $H=0.016$ m and ambient gauge pressure for a kernel volume sum below
0.01. The pressure traces are sampled about every 2 ms. A 10 ms Gaussian
filter gives the compared peak. The unfiltered trace gives the impulse
over ±0.1 s about each lab impact. Containment uses the signed clearance
of particle centres. Native clearance uses approximately 20 ms snapshots,
while the warpSPH observation uses the 2 ms analysis samples.

## Rest controls

Ferrand's periodic pipe tests return to a 25 Pa uniform-pressure reference.
With 200 particles at 10 mm spacing, all three retain every particle
and the minimum sampled clearance remains 10.000 mm to the precision
shown. Ferrand Fig. 3 supplies a qualitative pressure reference.
[Ferrand et al.](https://doi.org/10.1002/fld.3666)

| Ferrand at 0.25 s | Native | warpSPH `deltaSPH` | warpSPH `DualSPHysics` |
|---|---:|---:|---:|
| RMS speed (mm/s) | 0.005387 | 0.011899 | 0.008873 |
| RMS pressure error (Pa) | 0.00004967 | 0.00006674 | 0.00005286 |

The 4 m periodic hydrostatic floor retains all 16,384 fluid particles
in each solver through 2 s. The minimum sampled clearance is between
7.790 and 7.813 mm. The named scheme reduces RMS speed by 21.8% from the
base result, leaving 10.5 times the native residual motion and a 4.2%
higher pressure RMS error than base warpSPH.

| Periodic hydrostatic floor at 2 s | Native | warpSPH `deltaSPH` | warpSPH `DualSPHysics` |
|---|---:|---:|---:|
| RMS speed (mm/s) | 0.1193 | 1.6059 | 1.2557 |
| RMS pressure error (Pa) | 0.02344 | 0.02442 | 0.02545 |

| Periodic floor speed RMS over particles and time (mm/s) | Native | warpSPH `deltaSPH` | warpSPH `DualSPHysics` |
|---|---:|---:|---:|
| 0–1.0 s | 0.16933 | 0.16840 | 0.17214 |
| 1.5–2.0 s | 0.12705 | 0.98513 | 0.74579 |

For each solver, these time-window values integrate the square of its
piecewise-linear, saved particle RMS speed. Early residuals are within 2.3%
of native. Both warpSPH residuals increase in the late window while the
native residual decreases. These speed norms describe the magnitude of
motion in each run.
[Time-window measurements](../results/three-way-rest/periodic-hydrostatic-speed.csv)

A separate field comparison pairs each warpSPH particle with the same
native particle ID. The native and warpSPH snapshots are 89.55 µs apart,
at 2.0000285 and 2.0001180 s. Both show a predominantly vertical difference
in the upper half of the water column. The base error is larger within one
kernel support of the periodic seam. That band contains 9.3% of its total
squared error across 3.1% of the particles.

| Velocity difference from native near 2 s | warpSPH `deltaSPH` | warpSPH `DualSPHysics` |
|---|---:|---:|
| Vector RMS (mm/s) | 1.61128 | 1.25149 |
| Horizontal / vertical RMS (mm/s) | 0.44320 / 1.54913 | 0.35907 / 1.19887 |
| RMS within one support of seam (mm/s) | 2.77873 | 1.14871 |
| RMS elsewhere (mm/s) | 1.55913 | 1.25466 |
| Squared difference in upper half | 98.637% | 99.702% |

[Base paired velocity measurements](../results/three-way-rest/periodic-hydrostatic/mdbc/deltaSPH-velocity/paired-velocity.json) ·
[Named paired velocity measurements](../results/three-way-rest/periodic-hydrostatic/mdbc/DualSPHysics-velocity/paired-velocity.json)

[Ferrand pressure profile](../results/three-way-rest/ferrand-pipe/mdbc-first-step/pressure-comparison.png) ·
[Periodic hydrostatic pressure profile](../results/three-way-rest/periodic-hydrostatic/mdbc/pressure-comparison.png)

The periodic hydrostatic floor and English tank pressure errors use the
same [independent Tait hydrostatic reference](../maple/79_dualsphysics_rest_pressure.mpl)
at the final particle heights. Their pressure and kinetic-energy units
depend on the initial density. The archived flat and wider-wedge pair use
1 kg/m³ and $c_0=20\sqrt{gH}$, while the paper-geometry wedge uses
1,000 kg/m³ and $c_0=10\sqrt{gH}$. The published comparison for the
paper geometry uses the Fig. 5 end of the energy curve at 4 s.
[English et al., Figs. 3–5](https://doi.org/10.1007/s40571-021-00403-3)

| English wedge at 20 mm and 4 s | Native | warpSPH `deltaSPH` | warpSPH `DualSPHysics` |
|---|---:|---:|---:|
| RMS speed (mm/s) | 3.079 | 1.348 | 1.439 |
| RMS pressure error (Pa) | 65.17 | 30.53 | 62.38 |
| Kinetic energy (J per metre of span) | 0.005391 | 0.001034 | 0.001177 |
| Deepest sampled crossing (mm) | 2.529 | 2.939 | 3.072 |

Each solver retains all 2,844 particles, with at most two centres
sampled outside. The approximate kinetic energy read from Fig. 5 is
0.000738 J. Base warpSPH is closest to that plotted value and to the
analytic hydrostatic pressure at this spacing.
[Measured and published pressure markers](../results/three-way-rest/english-wedge/mdbc-dp20/pressure-comparison.png)

Native results also exist for the 10 mm wedge and the archived flat-floor
and wider-wedge cases. Complete three-way warpSPH trajectories are available
for the 20 mm paper-geometry wedge, periodic floor and Ferrand pipe.
[Available static measurements](../results/three-way-rest/static-comparison-partial.csv)

## Reproduce

Run from the checkout root with the benchmark dependencies, and set
`warp_source` to the checkout at `ba88a2b6`, `rolling_source` to the
checkout containing `e933b172` and `dsp_cpu` to the native executable.
Prepare or reuse the native moving and static inputs using
the [native benchmark report](dualsphysics-sloshing-and-rest.md).
The matched benchmark used the dam-break source copy. Its denominator
patch selects epsilon inline. The checked-in patch expresses the same
condition and values with a local variable.

```bash
export PYTHONPATH="scripts/experiments:scripts:src:${PYTHONPATH:-}"
root=results/three-way-rest
native=results/dual-case-survey
tools=../DualSPHysics/bin/linux
motion=../warpSPH/examples/sloshingTank/SPHERIC_TestCase10/data_files/lateral_water_1x.txt
reference=../warpSPHCases/cases/free-surface/sloshing-tank
figure=results/spheric10-sloshing-current-nx200/reference/english-figure9.png
driver=scripts/experiments/dualsphysics
run_native_stationary() {
    local d=$1
    shift
    python "$driver/prepare_spheric10.py" "$d" "$motion" --dp .004 --effective-gravity --record-timesteps "$@"
    "$tools/GenCase_linux64" "$d/TC10_Def" "$d/TC10"
    "$dsp_cpu" "$d/TC10" "$d/cpu-run" -cpu -ompthreads:4 -tmax:7.2 -sv:binx,info -svres:1
    python "$driver/compare_spheric10.py" "$d/analysis" "$d/cpu-run" "$tools" "$reference" "$figure" \
        "$d/TC10_Roll.dat" --stationary
}
run_native_stationary "$root/sloshing/effective-native"
run_native_stationary "$root/sloshing/effective-native-fixed" --fixed-dt .00008
release="$native/sloshing/physical-dp4/run"
for scheme in deltaSPH DualSPHysics; do
    python "$driver/run_warp_rest.py" "$root/sloshing/$scheme-effective-gravity" "$release" \
        sloshing "$scheme" --warp-source "$warp_source"
done
python "$driver/run_warp_rest.py" "$root/sloshing/deltaSPH-physical-complete" "$release" \
    sloshing deltaSPH --warp-source "$rolling_source" --drive physical
python "$driver/run_warp_rest.py" "$root/sloshing/DualSPHysics-physical" "$release" \
    sloshing DualSPHysics --warp-source "$rolling_source" --drive physical

matched_source=$(mktemp -d)
cp -R "$warp_source/src" "$matched_source"
for substitution in low_volume fit_rejection viscosity_denominator viscosity_density_weight; do
    patch -d "$matched_source" -p1 < "$driver/lobovsky_$substitution.patch"
done
python "$driver/run_warp_rest.py" "$root/sloshing/DualSPHysics-matched-effective-gravity" "$release" \
    sloshing DualSPHysics --warp-source "$matched_source"

for entry in ferrand-pipe/mdbc-first-step periodic-hydrostatic/mdbc english-wedge/mdbc-dp20 \
             english-wedge/mdbc-dp10 english-wedge-archive/mdbc-dp20 english-flat-archive/mdbc-dp20; do
    case=${entry%/*}
    for scheme in deltaSPH DualSPHysics; do
        python "$driver/run_warp_rest.py" "$root/$entry/$scheme" "$native/$entry/run" \
            "$case" "$scheme" --warp-source "$warp_source"
    done
done
python "$driver/compare_warp_rest.py" "$root" "$native" static
python "$driver/compare_warp_rest.py" "$root" "$native" sloshing --drive physical
python "$driver/compare_warp_rest.py" "$root" "$native" sloshing --drive effective-gravity
```
