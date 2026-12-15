# DualSPHysics sloshing and rest tests

These runs use the DualSPHysics source checkout at
`ef3721a861fda961f0e2f9ec4cd317b19de99086` (solver 5.4.355) and
GenCase and MeasureTool from the same package. The papers describe
geometries and measurements. The input generators reconstruct those
geometries and record the solver settings used locally. The authors'
original case XMLs were unavailable in the local source package.

## SPHERIC Test Case 10

The 0.9 m × 0.508 m tank rolls about its floor midpoint. Laboratory roll
comes from the original 20 kHz lateral-water record `lateral_water_1x.txt`.
The water has nominal depth 0.093 m. The 2 and 4 mm midpoint lattices
both occupy 0.092 m vertically. The 2 mm case has 20,700 fluid and 5,696
boundary particles, compared with 26,791 total reported in the paper.
Both cases use Wendland C2 with $h/dp=2$, $c_0=20$ m/s, artificial
viscosity $\alpha=0.01$, density diffusion mode 1 with $\delta=0.1$,
Symplectic stepping, original mDBC with the wall-particle velocity
prescribed by its rigid motion, and zero shifting. The sound speed matches
the previous local warpSPH experiment. Here the walls physically move in
the inertial frame. [SPHERIC Test Case 10](https://www.spheric-sph.org/tests/test-10) · [English et al., §4.2 and §4.5](https://doi.org/10.1007/s40571-021-00403-3)

MeasureTool tracks a gauge on the moving left wall at 93 mm (SPHERIC
geometry) and a second at 91 mm (English et al. Fig. 6). It computes
Shepard interpolation from fluid particles with its native smoothing
kernel. Samples with kernel volume sum below 0.01 use ambient gauge
pressure. The earlier warpSPH experiment used a 20 mm Gaussian fluid-side
probe. For the lab comparison, both time series receive the same 10 ms
Gaussian temporal smoothing. The impulse integrates the unsmoothed signal
within ±0.1 s of the measured impact. Fig. 9 shows three impacts and clips
its first two numerical peaks at 4 kPa. The as-plotted comparison preserves
the figure's amplitude grid, timing and pressure limits. Its visible peak
range is a curve-reading estimate. A 2 ms numerical output interval and
the unknown plotting filter in the paper limit comparisons of brief raw
peaks. [English et al., Fig. 6](https://link.springer.com/article/10.1007/s40571-021-00403-3/figures/6) · [Fig. 9](https://link.springer.com/article/10.1007/s40571-021-00403-3/figures/9)

The repeatability register contains 102 experiments. Their first four
raw peaks are $3.71\pm0.73$, $4.82\pm1.50$, $4.69\pm1.71$ and
$4.64\pm1.32$ kPa (mean and sample standard deviation). These numbers
describe shot-to-shot scatter at 20 kHz. The filtered comparison uses
the measured run that supplied the forcing. [SPHERIC repeatability data](https://www.spheric-sph.org/tests/test-10)

The containment check rotates exported coordinates back into the tank
frame and checks signed distances to all four walls about every 20 ms.
It reports the worst sampled clearance and the number of particles outside
the tank, along with exact saved particle counts and the volume per unit
span, $\sum m_i/\rho_i$, at each 2 ms output. The roll check compares the
entire tracked gauge trajectory with rigid rotation of the lab coordinates.

| Impact | Lab filtered peak (kPa) | 2 mm filtered peak (kPa) | 2 mm peak time error (ms) | Lab / 2 mm impulse (Pa·s) | 4 mm filtered peak (kPa) |
|---|---:|---:|---:|---:|---:|
| First | 1.804 | 5.136 | +9 | 116.0 / 258.8 | 2.397 |
| Second | 2.346 | 2.797 | −11 | 135.8 / 215.7 | 6.185 |
| Third | 1.168 | 2.461 | +2 | 91.4 / 168.3 | 3.583 |
| Fourth | 1.695 | 3.375 | −37 | 114.4 / 266.4 | — |

The 2 mm run places the first three filtered peaks within 11 ms of the
measured times and overestimates all four impulses by 59–133%. For the
third impact, the only main Fig. 9 peak below the plot's upper limit,
the 91 mm gauge gave an 8.441 kPa raw sample at 5.628 s against a visible
2.55 kPa at about 5.64 s. The first two published numerical peaks reach
the 4 kPa plotting limit. The figures and run support agreement in the broad impact
sequence, with sizeable pressure-amplitude differences. The 2 mm GPU
run and 4 mm CPU run use different numerical backends, so the pressure
differences between them combine spacing and backend effects.
[2 mm pressure comparison](../results/dual-case-survey/sloshing/physical-dp2/analysis/sensor-1.png) · [4 mm comparison](../results/dual-case-survey/sloshing/physical-dp4/analysis/sensor-1.png)

Both simulations completed. The 2 mm case retained 20,698 of 20,700 fluid
particles. DualSPHysics recorded two position exclusions in frame 1900
at 3.80003 s, with no density or motion exclusions. The excluded IDs,
22796 and 22844, first appeared outside the right wall at sampled times
3.32003 and 3.34001 s. The deepest sampled escape was ID 22844
at 3.78000 s. It was 325.04 mm below the floor and 1.03 mm beyond the
right wall in tank coordinates. A sampled frame had at most six centres
outside and the largest volume-per-span change was 0.194%. The 4 mm run
retained all 5,175 fluid particles, with at most two sampled outside,
maximum crossing 1.525 mm and maximum volume change 0.256%.
[2 mm measurements](../results/dual-case-survey/sloshing/physical-dp2/analysis/comparison.json) · [Excluded particle IDs and states](../results/dual-case-survey/sloshing/physical-dp2/analysis/excluded.csv) · [4 mm measurements](../results/dual-case-survey/sloshing/physical-dp4/analysis/comparison.json)

### Reproduce the sloshing runs

Run from the checkout root. Use a locally installed DualSPHysics
GPU-capable solver as `dsp_gpu`, a CPU solver as `dsp_cpu` and the analysis environment
with warpSPHCases importable. The 4 mm CPU run ends at 7.2 s, which covers
all three impacts in Fig. 9. The 2 mm GPU run extends to 7.5 s to include
the fourth laboratory impact. Omit `--published-figure "$figure"` to score
only the laboratory record when the original Fig. 9 image is unavailable.

```bash
root=results/dual-case-survey/sloshing
raw=../warpSPH/examples/sloshingTank/SPHERIC_TestCase10/data_files/lateral_water_1x.txt
tools=../DualSPHysics/bin/linux
study=../warpSPHCases/reproductions/soutoiglesias2011/specialized/spheric10
figure=results/spheric10-sloshing-current-nx200/reference/english-figure9.png
for mm in 2 4; do
    run="$root/physical-dp$mm"
    python "$study/prepare.py" "$run" "$raw" --dp ".00$mm"
    "$tools/GenCase_linux64" "$run/TC10_Def" "$run/TC10"
    if [ "$mm" = 2 ]; then
        solver_output="$run/gpu-native"
        "$dsp_gpu" "$run/TC10" "$solver_output" -gpu -sv:binx,info -svres:1
    else
        solver_output="$run/run"
        "$dsp_cpu" "$run/TC10" "$solver_output" -cpu -ompthreads:4 -tmax:7.2 -sv:binx,info -svres:1
    fi
    python "$study/measure.py" "$run/analysis" "$solver_output" "$tools" "$run/TC10_Roll.dat" \
        --published-figure "$figure"
done
```

On CUDA 13, the benchmark used `-arch=sm_120` and the
[device-information patch](../scripts/experiments/dualsphysics/cuda13-device-info.patch)
in a disposable DualSPHysics copy. It queries fields removed from
`cudaDeviceProp` through the CUDA runtime attribute API. The GPU source
build also uses `g++ -include cstdint` for the host toolchain, with
Chrono, WaveGen and MoorDynPlus disabled. None of these features enters
the benchmark. The figure input SHA-256 is
`ca4088898044db4bc6e091499f5a17e76940485e723c5fc838d33137091746e2`.

## Uniform pressure and hydrostatic equilibrium

### Ferrand overpressurised periodic pipe

DualSPHysics uses the same numerical inputs as the previous local Ferrand
comparison. The period is 0.10 m, gap 0.21 m, fluid lattice 10 × 20,
$dp=0.01$ m, support 0.04 m, $\rho_0=1$ kg/m³, $c_0=20$ m/s,
initial pressure 25 Pa, and timestep 0.2 ms. The simulation runs to
0.25 s without gravity, shifting or no-penetration correction. The mDBC
particles continue the lattice from the physical walls at $z=0$ and
$z=0.21$ m. The innermost ghost displacement is one $dp$ to provide
the mirror stencil for this vertex-aligned lattice. The local Fig. 3
reconstruction chose the pressure, sound speed, support and duration.
The published figure supplies a qualitative uniform-pressure comparison.
[Ferrand et al., Fig. 3](https://doi.org/10.1002/fld.3666) · [Previous replay](validation.md#ferrand-pressure-in-the-overpressurised-pipe-and-hydrostatic-tank)

| At 0.25 s | DualSPHysics mDBC | Local Ferrand Eq. (23) |
|---|---:|---:|
| Peak speed (m/s) | 0.00000862 | 0.02728 |
| Maximum wall-normal displacement ($dp$) | 0.0000090 | 0.02172 |
| Pressure RMS departure from 25 Pa (Pa) | 0.0000497 | 0.53879 |

DualSPHysics retains all 200 particles with positive wall clearance
throughout. The first kick's peak acceleration from the velocity change
is 0.00256 m/s². This run recovers the stationary uniform-pressure state
to within those numerical errors, consistent with Fig. 3(b).
[DualSPHysics measurements](../results/dual-case-survey/ferrand-pipe/comparison/comparison.json) · [Prior equation replay](../results/ferrand-published-pressure/trajectory/comparison.json)

### Periodic hydrostatic floor

Use the local open-top test with the same nominal 4 m period, 1 m initial
depth, 0.015625 m spacing, 0.0625 m support, 62.64184 m/s sound speed,
and 0.157756 ms timestep as the warpSPH reference. The DualSPHysics
half-cell lattice contains 16,384 fluid particles. The solver uses
sampled mDBC with no-slip, shifting and no-penetration disabled, and
Tait pressure with $\gamma=7$. For a hydrostatically compressed fluid
at depth $d$ below the free surface, $dp/dz=-\rho g$ combined with the
Tait EOS gives

$$
\rho(d)=\rho_0\left(1+(\gamma-1)g d/c_0^2\right)^{1/(\gamma-1)},\qquad
p(d)=\frac{\rho_0 c_0^2}{\gamma}
      \left[\left(\frac{\rho(d)}{\rho_0}\right)^\gamma-1\right].
$$

The endpoint pressure comparison evaluates the hydrostatic reference with
35-digit mpmath arithmetic at the observed particle heights. Maple checks
the derivative, the free-surface pressure and the constant-density limit.
[Hydrostatic identity](../maple/79_dualsphysics_rest_pressure.mpl) · [Maple output](../results/dual-case-survey/rest-maple.log)

At 2 s, RMS speed was 0.1193 mm/s and RMS pressure error was 0.02344 Pa,
about 0.239% of the initial hydrostatic head. Peak speed at 2 s was
0.5700 mm/s. The floor clearance stayed positive and the volume per unit
span drifted −0.000515%. The earlier warpSPH sampled run measured
0.4091 mm/s RMS speed and 0.06446 Pa RMS pressure error under its own
EOS and pressure diagnostic. This is a local equilibrium comparison.
The published English tank adds a wedge and sidewalls.
[DualSPHysics measurements](../results/dual-case-survey/periodic-hydrostatic/comparison/comparison.json) · [Earlier warpSPH floor](../results/step15-periodic-hydrostatic-tank/summary.json) · [English et al., §4.1](https://doi.org/10.1007/s40571-021-00403-3)

### English still-water wedge

The paper's tank has width 2.4 m, height 1.2 m, water depth 0.5 m and
an upstanding 0.24 m wedge. Symmetric 45° faces were read from the figures.
At both published spacings, 10 and 20 mm, use $h/dp=2$, Tait pressure,
and the same time integration, diffusion and viscosity settings as
the sloshing runs, with $c_0=10\sqrt{gH}$ and stationary walls. The wall
variants use original mDBC and original DBC. Red pressure markers are
digitised from Fig. 4(b,d), and the visible end of the red kinetic-energy
curve at 4 s from Fig. 5. The ink contributes a finite plotting interval
and the published simulation's lattice and exact solver parameters may
differ. [English et al., Figs. 3–5](https://doi.org/10.1007/s40571-021-00403-3)

| At 4 s | DBC, 10 mm | mDBC, 20 mm | mDBC, 10 mm |
|---|---:|---:|---:|
| Pressure RMS error (% of initial head) | 2.78 | 1.33 | 0.66 |
| RMS speed (mm/s) | 6.154 | 3.079 | 0.457 |
| Fluid kinetic energy (J per m span) | 0.02159 | 0.005391 | 0.0001190 |
| Fig. 5 mDBC energy (J, approximate) | — | 0.00074 | 0.00040 |

At 10 mm, mDBC reduces pressure RMS error by 76% compared with DBC
and reduces the final fluid kinetic energy by more than 99%. The
direction agrees with the published result. The end energy at 20 mm
is about seven times the plotted value. At 10 mm it is about 30% of
the plotted value. All mDBC fluid particles remain in the simulation.
At most two particle centres at either spacing sampled inside the
geometric wedge. The deepest sampled crossings were 2.53 mm at 20 mm
and 1.32 mm at 10 mm.
[Pressure profiles and kinetic energy](../results/dual-case-survey/english-wedge/comparison/rest-balance.png) · [Static measurements](../results/dual-case-survey/english-wedge/comparison/comparison.json)

The prior warpSPH wedge uses approximately 0.2773 m half-base and
$c_0=20\sqrt{gH}$ at 20 mm. Two separate DualSPHysics runs use that
measured geometry, the same sound speed and normalised density, one with
the wedge and one with a flat bed. These runs retain DualSPHysics's free
slip, Tait pressure and mode-1 diffusion, while the earlier warpSPH
configuration used isothermal pressure and Fourtakas diffusion.
[Prior wedge geometry and diagnostics](../../warpSPH/scripts/probe_englishWedge.py)

The archived-geometry runs had bulk pressure RMS errors of 0.760% of the
hydrostatic head with a flat floor and 0.853% with the wedge, using the same
bulk mask and constant-density hydrostatic reference as the previous
warpSPH probe. Final RMS speeds were 0.750 and 1.386 mm/s respectively.
Four particles entered the wider wedge, with a 13.36 mm deepest sampled
crossing. The flat-floor run kept every particle within the physical tank.
[Flat-floor results](../results/dual-case-survey/english-flat-archive/comparison/comparison.json) · [Wider-wedge results](../results/dual-case-survey/english-wedge-archive/comparison/comparison.json)

### Reproduce the static runs

`dsp_cpu` is the stock solver built for CPU. Run from the checkout root.
The image inputs for the wedge analyzer come from the primary article's
PDF using pages 6 and 7, counting from one.

```bash
out=results/dual-case-survey
tools=../DualSPHysics/bin/linux
run_static() {
    local kind=$1 tag=$2
    shift 2
    local run="$out/$kind/$tag"
    python scripts/experiments/dualsphysics/prepare_static_cases.py "$run" "$kind" "$@"
    "$tools/GenCase_linux64" "$run/Case_Def" "$run/Case"
    "$dsp_cpu" "$run/Case" "$run/run" -cpu -ompthreads:2 -sv:binx,info,csv -svres:1
}
run_static ferrand-pipe mdbc-first-step
run_static periodic-hydrostatic mdbc
run_static english-wedge mdbc-dp20 --dp=.02
run_static english-wedge mdbc-dp10 --dp=.01
run_static english-wedge dbc-dp10 --dp=.01 --dbc
run_static english-wedge-archive mdbc-dp20 --dp=.02
run_static english-flat-archive mdbc-dp20 --dp=.02

pdftoppm -f 6 -l 7 -scale-to 1400 -png \
    ../warpSPH/literature/english2022_mdbc-general-purpose-sph.pdf "$out/english-paper"
python scripts/experiments/dualsphysics/compare_static_cases.py ferrand-pipe "$out/ferrand-pipe/comparison" \
    "$out/ferrand-pipe/mdbc-first-step/run"
for kind in periodic-hydrostatic english-wedge-archive english-flat-archive; do
    python scripts/experiments/dualsphysics/compare_static_cases.py "$kind" "$out/$kind/comparison" \
        "$out/$kind"/*/run
done
python scripts/experiments/dualsphysics/compare_static_cases.py english-wedge "$out/english-wedge/comparison" \
    "$out/english-wedge"/*/run --english-page "$out/english-paper-06.png" --english-energy "$out/english-paper-07.png"
```
