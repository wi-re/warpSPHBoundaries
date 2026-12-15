# DualSPHysics dam-break benchmarks

Run the stock DualSPHysics 5.4.355 CPU solver from
[source ef3721a](https://github.com/DualSPHysics/DualSPHysics/tree/ef3721a861fda961f0e2f9ec4cd317b19de99086)
with GenCase 5.4.354.01 and MeasureTool/PartVTK 5.4.266.01. The four cases
start from hydrostatic water at rest with instantaneous gate release,
gravity of 9.81 m/s², Tait exponent 7, Wendland C2, Symplectic stepping,
artificial viscosity $\alpha=0.01$ and density diffusion mode 1 with
coefficient 0.1. Shifting and no-penetration are off. Lobovský uses
no-slip mDBC2, Martin and Moyce and Marrone use free-slip mDBC2 and the Cruchaga
run uses DBC, as the 2018 DualSPHysics study predates mDBC.

## Lobovský H300 impact

The 1.61 m × 0.60 m tank holds a 0.60 m × 0.30 m initial reservoir.
Five wall rows place the nominal contact face midway between the first
fluid row and last wall row. The sound speed of 24.2611 m/s matches the
earlier warpSPH runs. The 5 mm and 2.5 mm simulations reached 0.70 s and
retained all 7,200 and 28,800 fluid particles, respectively. Fluid volume
per unit span, $\sum_i m_i/\rho_i$, changed by +0.145% and +0.153%. The
largest sampled incursion across a tank face was 3.28 mm and 3.73 mm.

For the surge tip, take the maximum streamwise fluid centre within two
spacings of the bed plus half a spacing. Front location RMSE against the
H300 data underlying Fig. 12 was 24.5 mm and 30.4 mm. The fitted front
speed after $t\sqrt{g/H}=1$ was 1.638 and 1.648 in units of $\sqrt{gH}$,
against the lab's 1.56. Experimental time starts when the finite gate lift
begins. The solver removes the gate at $t=0$. Both use the original time
origin. [Laboratory paper, §4](https://arxiv.org/html/1308.0115#S4) · [Lab front and pressure archive](https://canal.etsin.upm.es/papers/lobovskyetaljfs2014/data_ASCII/)

MeasureTool reconstructs the four centreline pressures with normalized
fluid-only kernel interpolation. Compare the wall plane and one particle
spacing inside. Below a kernel volume sum of 0.10 the reported pressure
is ambient. Results at thresholds 0.05, 0.10, 0.20 and 0.30 are retained.
Output intervals are about 0.25 ms near impact. A laboratory diaphragm
averages over a 4.2 mm disc, while the interpolation has a support radius
of 20 or 10 mm. Compare raw values against the raw Table 2 range from
100 laboratory trials.

| Gauge height (mm) | Lab peak median [95% range], kPa | 5 mm raw peak, kPa | 2.5 mm raw peak, kPa |
| --- | ---: | ---: | ---: |
| 3 | 9.144 [7.506, 13.098] | 60.20 | 35.84 |
| 15 | 5.749 [5.326, 6.331] | 54.00 | 22.16 |
| 30 | 4.376 [3.979, 4.962] | 16.09 | 7.34 |
| 80 | 3.015 [2.418, 3.632] | 2.26 | 1.78 |

The estimate depends on probe position and support. At the 2.5 mm wall
P1 raw peak the kernel sum was 0.197. P1 one spacing inside peaked at
28.56 kPa. At the wall probe raising the threshold to 0.20 removes the
35.84 kPa sample. The wall P1 first reached 1 kPa at 0.44151 s at 5 mm
and 0.43576 s at 2.5 mm. At that same threshold, 99 unfiltered lab
histories in the published archive give a median of 0.42785 s and a
95% range of 0.42324–0.43245 s.

After the same 10 ms Gaussian FWHM filter on the solver and each lab
history, wall P1 peaks were 10.80 and 10.22 kPa. The filtered experimental
median peak is 6.70 kPa with a 95% range of 6.19–7.27 kPa. Wall P1 pressure
impulses over 0.40–0.60 s were approximately 644 and 658 Pa·s. The
experimental median is 650 Pa·s with a 95% range of 616–745 Pa·s.
Thus the pressure impulse agrees despite the late arrival and excessive
peak. For the 2.5 mm run, filtered tail RMSE against the lab median is
0.93 kPa over 0.445–0.595 s and 23% of the tail lies in the measured range.
[Laboratory pressure statistics](https://arxiv.org/html/1308.0115#S5.SS1) · [Filtered P1 against the lab](../results/dual-case-survey/dambreak/dp2p5mm/experimental-p1.png) · [Front against the lab](../results/dual-case-survey/dambreak/dp2p5mm/experimental-front.png)

The four fine filtered DualSPHysics traces give RMSE 1.16, 0.96, 0.60
and 0.58 kPa against the ISPH ordinates visible in Simone, Cannata and
Fourtakas Fig. 13 over 0.44–0.65 s. The published experimental curve
obscures some peak ordinates. The paper applies no filter to its traces.
[Published ISPH, Figure 13](https://doi.org/10.3390/jmse14090863) · [Solver and ISPH traces](../results/dual-case-survey/dambreak/dp2p5mm/pressure-comparison.png)

### P1 sensing area

Keeping the native particle trajectories fixed, move the pressure sampling
points vertically across the 4.2 mm circular sensing face centred 3 mm above
the bed. For each point apply the same $K\ge0.10$ wetting rule. Average the
resulting gauge pressure over the entire diaphragm, assuming no spanwise
variation as in the 2D solver. A horizontal strip at vertical offset $s$ has
width $2\sqrt{R^2-s^2}$ for $R=2.1$ mm. The existing warpSPH seven-point
disc sampling gives the first estimate. Refining the chord integration from
21 to 63 points changes the filtered peak by at most 0.05 kPa across the two
resolutions. The table uses 63 points and the established 10 ms filter.
[Lobovský et al., experimental sensor](https://arxiv.org/html/1308.0115#S2.SS5.SSS2)

| Particle spacing | First 1 kPa, centre / disc (s) | Filtered peak, centre / disc (kPa) | Signed impulse, centre / disc (Pa·s) |
| --- | ---: | ---: | ---: |
| 5 mm | 0.44151 / 0.44129 | 10.80 / 8.76 | 644.0 / 613.7 |
| 2.5 mm | 0.43576 / 0.43552 | 10.22 / 9.45 | 657.6 / 640.9 |

At both resolutions the finite diaphragm lowers the filtered peak and
changes the recorded arrival by less than 0.25 ms. Both filtered disc
peaks exceed the laboratory median of 6.70 kPa and the central 95% upper
limit of 7.27 kPa. At 5 mm the disc impulse also falls just below the
experimental lower bound of 616.2 Pa·s.
[5 mm samples](../results/lobovsky-reference/wall-velocity-normalization/sensor/dp5mm/sensor-comparison.csv) ·
[2.5 mm samples](../results/lobovsky-reference/wall-velocity-normalization/sensor/dp2p5mm/sensor-comparison.csv)

Run the same measurement for each saved stock particle resolution.

```sh
export PYTHONPATH="scripts/experiments:scripts${PYTHONPATH:+:$PYTHONPATH}"
for spacing in dp5mm dp2p5mm; do
  python scripts/experiments/dualsphysics/compare_lobovsky_sensor.py \
    "results/dual-case-survey/dambreak/$spacing" ../DualSPHysics/bin/linux/MeasureTool_linux64 \
    "results/lobovsky-reference/wall-velocity-normalization/sensor/$spacing"
done
```

### Comparison with the warpSPH reference scheme at 5 mm

The primary observable is the signed pressure impulse at the 3 mm wall sensor,
$I=\int_{0.40\,\mathrm{s}}^{0.60\,\mathrm{s}} p_{\mathrm{P1}}(t)\,dt$.
For warpSPH, reconstruct the sensor from the recorded fluid particles with
$p_{\mathrm{P1}}=\sum_i (m_i/\rho_i)W_i p_i \,/\, \sum_i(m_i/\rho_i)W_i$,
using Tait pressure and the same 0.10 wetting threshold as MeasureTool.
On 28 wet native particle snapshots in the impulse window, this reconstruction
reproduced MeasureTool within 0.020 Pa. The arrival column uses the first raw
1 kPa crossing. Only the peak column uses the 10 ms Gaussian filter.

| H300 at 5 mm | P1 impulse (Pa·s) | P1 arrival (s) | P1 filtered peak (kPa) | Front RMSE (mm) |
| --- | ---: | ---: | ---: | ---: |
| Laboratory median [central 95%, 99 trials] | 650 [616–745] | 0.42785 [0.42324–0.43245] | 6.70 [6.19–7.27] | — |
| DualSPHysics 5.4.355 CPU | 644 | 0.44151 | 10.80 | 24.47 |
| warpSPH FP32 | 1,015 | 0.43944 | 13.58 | 24.41 |
| warpSPH FP64 | 1,018 | 0.43943 | 13.81 | 24.43 |

The first warpSPH particle centre observed more than one spacing below the
bed appeared at 0.12730 s in both precisions, about 0.31 s before the P1
arrival. At 0.70 s, 468 FP32 and 463 FP64 fluid centres were more than 5 mm
outside the tank. The greatest distances outside were 831 and 796 mm.
DualSPHysics retained all its fluid particles, with a maximum recorded
incursion of 3.28 mm over the 5 ms containment snapshots. The surge-front
histories nevertheless nearly coincide. Whether leakage accounts for the
excess pressure impulse remains open.

Both solvers started on the same 7,200 fluid lattice sites (largest coordinate
difference 0.05 µm). Their hydrostatic initial densities differ by 0.069 kg/m³
RMS. Each uses its own adaptive stepping and no-slip mDBC wall construction
(4,520 native boundary sites versus 4,983 in warpSPH). This comparison
measures the complete schemes at one resolution with shifting and the optional
contact correction off.
[Pressure and front curves](../results/lobovsky-reference/matched/impact.png) · [Measurements](../results/lobovsky-reference/matched/comparison.csv)

With warpSPH revision `6039ae36` installed and the native 5 mm reference
generated by the commands below, reproduce both precisions in fresh processes.

```sh
export PYTHONPATH="scripts/experiments:scripts${PYTHONPATH:+:$PYTHONPATH}"
out=results/lobovsky-reference/matched
for bits in 32 64; do
  warpSPHCore_PRECISION=float$bits python scripts/experiments/run_lobovsky_impact.py \
    "$out/fp$bits" sampled --dualsphysics --record
done
python scripts/experiments/compare_lobovsky_reference.py "$out" results/dual-case-survey/dambreak/dp5mm
```

### Ablating the ghost-placement spacing

At warpSPH revision `6039ae36`, `addBoundaryGhostParticles` passes
$\bar m^{1/d}$ to the grid-snap placement routine as the lattice spacing.
In 2D water, $m=\rho_0\Delta x^2=0.025$ kg/m, so this expression gives the
numerical value 0.15811. The configured spacing is 0.005 m. The first bed
particle is at $z=-2.5$ mm. At $x=0.6975$ m its ghost was at $z=79.06$ mm,
well above the 20 mm kernel support of the advancing thin sheet. The native
`CfgInit_NormalsGhost.vtk` records a 5 mm displacement, placing its ghost
at $z=2.5$ mm. Passing `config.dx` to the existing warpSPH placement routine
gives the same ghost position.

Around 0.110 s, that ghost had 0 fluid neighbours in the original run, 26 in
the corrected run and 25 in DualSPHysics. The corresponding wall-particle
gauge pressures from the saved densities were 0, 352 and 333 Pa. For the
fluid particle starting at $(0.5875,0.0075)$ m, the upward acceleration
contributed by the wall pressures alone,
$-\sum_b m_b p_b\,\partial_z W_{ib}/(\rho_i\rho_b)$, was 0, 31.5 and
31.0 m/s² on the three respective trajectories. The particle heights were
−1.71, +2.77 and +3.34 mm. [Bed samples](../results/lobovsky-reference/spacing-ablation/bed-sample.csv)

| H300, 5 mm | Original FP64 | FP64 with configured spacing | Stock DualSPHysics |
| --- | ---: | ---: | ---: |
| Fluid centres more than 5 mm outside at 0.70 s | 463 | 0 | 0 |
| Maximum incursion at 0.70 s (mm) | 795.65 | 3.29 | 3.28 |
| P1 impulse (Pa·s) | 1,017.68 | 607.96 | 644.02 |
| P1 arrival (s) | 0.43943 | 0.43665 | 0.44151 |
| P1 filtered peak (kPa) | 13.81 | 8.95 | 10.80 |
| Front RMSE against experiment (mm) | 24.43 | 27.45 | 24.47 |

The single spacing correction reduced the absolute impulse gap to stock
DualSPHysics from 374 to 36 Pa·s. The corrected impulse is 8 Pa·s below the
laboratory central 95% range. The front RMSE increased by 3 mm. Both FP64
runs used the same initial fluid state and took 8,056 steps to 0.700032 s.
To reproduce the ablation, apply the benchmark patch to an isolated warpSPH
checkout at the revision above. Repeat the FP64 command with that checkout
and a fresh output root, then run the same comparison with `--precisions fp64`.
[Experimental patch](validation.md#historical-experiment-sources) (`warp_ghost_spacing.patch`) · [Measurements](../results/lobovsky-reference/spacing-ablation/comparison.csv) · [Pressure and front curves](../results/lobovsky-reference/spacing-ablation/impact.png)

The [comparison of the equations](lobovsky-equations.md) traces the remaining
differences through the predictor and corrector on the same fluid-particle states.

## Marrone and Buchner dry-bed wall impact

The October notebook and stored warpSPH series used the distinct
Marrone §3.1 geometry. Water of depth $H=0.6$ m fills a reservoir
$2H$ wide. The right wall is at $5.366H$. Use sound speed
$40\sqrt{gH}$ and $\Delta p=H/40$, the coarsest panel in Marrone
Fig. 5. The open top extends to 1.8 m in the present input. The
historical notebook used an approximately 1 m tall numerical box and
compared surge and kinetic energy with saved warpSPH runs.
[Marrone et al., §3.1 and Figs. 2–5](https://doi.org/10.1016/j.cma.2010.12.016)

The right-wall pressure probes are at 0.160, 0.584 and 1.000 m above the
bed. MeasureTool supplies fluid-only pressures at nine points across
each 90 mm transducer. Under the 2D assumption, area-average the sampled
pressure using the exact circular-strip area of each 10 mm interval.
A kernel-volume sum below 0.10 represents dry exposure and contributes
ambient pressure. The P0 point sits at the bottom of the
right wall. The coarsest SPH curve and Buchner measurements are digitized
from Fig. 5. Their uncertainties include plot resolution and possible
overlap at the pressure maxima.

| Gauge | RMSE in $p/(\rho_0 gH)$ against Marrone $H/\Delta p=40$ | RMSE against Buchner |
|---|---:|---:|
| P1 | 0.250 | 0.283 |
| P2 | 0.040 | 0.057 |

The P1 signal underestimates the first measured plateau and then
overshoots after the plunging wave. P2 reproduces the slower pressure
rise with a later overshoot. The bottom corner peak is $4.74\rho_0gH$,
versus $2.3\rho_0gH$ from the small-angle theory and approximately
$2.7$–$3.0\rho_0gH$ in the higher-resolution SPH curves of Marrone
Fig. 4. The surge reaches within one particle spacing of the wall at
time $t\sqrt{g/H}=2.446$. In Fig. 4, Marrone's numerical tongue is
just upstream at 2.36. The simulated
pre-impact bed-front speed is $1.68\sqrt{gH}$, compared with the
simulated near-impact maximum horizontal velocity of about
$1.95\sqrt{gH}$ quoted by Marrone. These velocities measure different
properties. The solver ran to 1.90 s and retained 3,199 of 3,200 fluid
particles. The excluded particle crossed the right wall below its
crest. Recorded area per unit span fell by 0.0083%.
[Pressure comparison](../results/dual-case-survey/marrone/h40/pressure-comparison.png) · [Particle and front checks](../results/dual-case-survey/marrone/h40/physical-summary.json)

## Martin and Moyce rectangular dry-bed release

The local case is the prior 4 m × 2 m closed 2D tank with a 2/3 m wide,
4/3 m high column and 15.625 mm spacing. The laboratory columns in Table 2
were 1⅛ in and 2¼ in wide. Compare the aspect-ratio-2 columns in terms
of dimensionless front coordinate $Z=x/a$, where $a$ is the column width,
and $\Delta T=\Delta t\sqrt{2g/a}$ from the common station $Z=1.44$.
The 11-station RMSE against the mean of the 1⅛-inch experiment is 0.118
in $\Delta T$ (21.8 ms on the simulation scale). The 9-station RMSE
against the mean of the 2¼-inch experiment is 0.0697. At $Z=5.89$ the
solver reaches the station in $\Delta T=3.203$ against 3.420 and 3.250.

The downstream front reached within one spacing of the wall at 0.765 s.
The 4 s run lost 21 of 3,655 particles by position and volume per unit
span fell 0.44%. Exported centres crossed the 2 m lid by up to 71.9 mm
before exclusion. The laboratory front data assess the pre-impact surge,
while the local solver shows poor containment later in the closed tank.
[Martin and Moyce, Table 2](https://www.math.ntu.edu.tw/~shyue/orch08/benchmarks/lowmach/broken-dam/91519.pdf#page=7) · [Station comparison](../results/dual-case-survey/dambreak/martin-moyce/front-stations.csv) · [Physical metrics](../results/dual-case-survey/dambreak/martin-moyce/physical-summary.json)

## Cruchaga square sill

The local case uses the previous geometry with a 0.420 m long open-top
tank, 0.228 m water depth and 0.114 m column length $L$. A 0.057 m square
sill centred 0.285 m downstream of the left wall sits on the bed. The
spacing is 2 mm and $h=\sqrt{2}\,\Delta p$ uses the 2D SPH coefficient
given by Vargas et al. Vargas gives 0.144 m for initial column length and
3.5 m/s for gate opening. Cruchaga's original notes report 0.35 m/s.
The local case retains the prior geometry and instantaneous release.
[Cruchaga laboratory case](https://doi.org/10.1115/1.3057439) · [Cruchaga workshop, slides 15–17](https://web.stanford.edu/group/ahpcrc/workshop2013/Presentations/AHPCRC-Cruchaga.pdf#page=15) · [Vargas et al., Table 4 and Figure 4(c), case 2](https://patrimonio.uff.br/wp-content/uploads/sites/205/2022/05/Comparative-Study-of-the-Material-Point-Method.pdf#page=9)

The first run used the default simulation bounds from the wall particle
extents. It excluded 214 of 6,498 fluid particles at $z\approx0.443$ m
after the sill impact, while their horizontal positions stayed inside the
tank. The open-top rerun raised only the upper computational boundary
to 1.2 m. It excluded 87 particles by position, all beyond the right
wall and above its crest, and one particle by density (699.0 kg/m³).
Fluid volume per unit span decreased 1.27% by 1.20 s. The saved
snapshots show no fluid centres inside the square sill.

The elevation is the highest fluid particle centre within two spacings
of each station plus half a spacing. Compare it with the red experimental
means in Cruchaga's slide 17. The comparison with Vargas Fig. 4(c), case 2
uses occupied cells on the same normalized box raster for the cyan
publication image and the local particles.

The local jet overtops the sill and reaches the downstream wall too
quickly. At 0.40 s, its 99th-percentile occupied-cell front and height
are 0.993 of tank length and 0.935 of tank height. The published SPH
panel gives 0.678 and 0.500. At 1.20 s, the corresponding heights are
0.193 and 0.190 of tank height. Against Cruchaga's experimental means,
the elevation RMSE is 0.348, 1.848 and 1.352 times the column length
at the upstream wall, over the sill and at the downstream wall. Spray
intermittently crosses the two downstream gauges and contributes to
the numerical height signal. The instantaneous gate and the incomplete
Vargas run settings limit like-for-like comparison of the rising phase.
[Stage curves against Cruchaga](../results/dual-case-survey/dambreak/cruchaga-open/experimental-stage.png) · [Vargas overlays](../results/dual-case-survey/dambreak/cruchaga-open/published-frames.png) · [Physical metrics](../results/dual-case-survey/dambreak/cruchaga-open/physical-summary.json)

## Reproduce

Build the CPU source in a disposable checkout. The local GCC build
injects the standard integer header and disables optional Chrono, wave
generation and mooring modules.

```bash
make -C /path/to/disposable/DualSPHysics/src/source -f Makefile_cpu -j 8 \
  CC='g++ -include cstdint' COMPILE_CHRONO=NO COMPILE_WAVEGEN=NO COMPILE_MOORDYNPLUS=NO
solver=/path/to/disposable/DualSPHysics/bin/linux/DualSPHysics5.4CPU_linux64
root=results/dual-case-survey/dambreak
scripts=scripts/experiments/dualsphysics
mkdir -p "$root/reference"
curl -fL https://canal.etsin.upm.es/papers/lobovskyetaljfs2014/data_ASCII.tar.gz \
  -o "$root/reference/lobovsky-data.tar.gz"
tar -xzf "$root/reference/lobovsky-data.tar.gz" -C "$root/reference" --wildcards \
  './data_ASCII/Fig12_01_ETSIN_Front_Dressler_Martin_2.dat' \
  './data_ASCII/Fig21_h30_sensor1_pressure_th_*.dat'
curl -fL https://mdpi-res.com/jmse/jmse-14-00863/article_deploy/html/images/jmse-14-00863-g013.png \
  -o "$root/reference/simone-figure13.png"
curl -fL https://web.stanford.edu/group/ahpcrc/workshop2013/Presentations/AHPCRC-Cruchaga.pdf \
  -o "$root/reference/cruchaga-slides.pdf"
curl -fL https://patrimonio.uff.br/wp-content/uploads/sites/205/2022/05/Comparative-Study-of-the-Material-Point-Method.pdf \
  -o "$root/reference/vargas.pdf"
pdftoppm -f 17 -l 17 -r 130 -png "$root/reference/cruchaga-slides.pdf" "$root/reference/cruchaga"
pdftoppm -f 9 -l 9 -r 180 -png "$root/reference/vargas.pdf" "$root/reference/vargas"

python "$scripts/run_dambreak.py" "$root/dp5mm" "$solver" --spacing .005
python "$scripts/run_dambreak.py" "$root/dp2p5mm" "$solver" --spacing .0025
python "$scripts/run_dambreak.py" "$root/martin-moyce" "$solver" --case martin-moyce --threads 3
python "$scripts/run_dambreak.py" "$root/cruchaga-open" "$solver" --case cruchaga --threads 5
for pair in dp5mm:.005 dp2p5mm:.0025; do
  python "$scripts/compare_dambreak.py" "$root/${pair%:*}" --spacing "${pair#*:}" \
    --figure13 "$root/reference/simone-figure13.png" --lobovsky-ascii "$root/reference/data_ASCII"
done
python "$scripts/compare_dambreak.py" "$root/martin-moyce" --case martin-moyce --spacing .015625
python "$scripts/compare_dambreak.py" "$root/cruchaga-open" --case cruchaga --spacing .002 \
  --cruchaga-slide17 "$root/reference/cruchaga-17.png" --vargas-figure4 "$root/reference/vargas-09.png"

marrone=results/dual-case-survey/marrone
mkdir -p "$marrone/reference"
pdftoppm -f 4 -l 4 -r 170 -png ../warpSPH/literature/marrone2011_delta-sph-violent-impact-flows.pdf \
  "$marrone/reference/marrone"
python "$scripts/run_dambreak.py" "$marrone/h40" "$solver" --case marrone --threads 3
python "$scripts/compare_marrone.py" "$marrone/h40" "$marrone/reference/marrone-04.png"
```
