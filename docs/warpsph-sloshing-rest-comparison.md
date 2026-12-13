# warpSPH and native DualSPHysics sloshing and rest comparison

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
moving-tank. The warpSPH solver accumulates time in FP32. The comparison
uses each run's actual saved times and reports the clock drift and the
forcing angle at each peak.
The earlier native 2 mm rotating run is a separate literature cross-check.
[SPHERIC Test Case 10](https://www.spheric-sph.org/tests/test-10) ·
[English et al.](https://doi.org/10.1007/s40571-021-00403-3)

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

#### Where the escaping particle leaves the tank

The fluid particle that finishes 26.43 m below the floor has native ID
7312 and starts at $(x,z)=(0.320,0.066)$ m. Replays of both warpSPH
schemes through 5.35 s reproduce every previously recorded common
diagnostic at the overlapping saved times. The earlier shallow crossing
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
