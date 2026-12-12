# DualSPHysics validation on previously run published benchmarks

These are measurements from DualSPHysics 5.4.355. Each linked case report
gives the software inputs, reference data, sampling procedure and commands.
The cases reconstruct earlier experiments at the stated resolutions. Where a
paper omits a solver setting, the report records the local choice.

Coverage follows the [earlier physical-case inventory](../results/solver-case-audit/case-audit.md)
and the archived runs identified in the individual reports. Resolutions and
on/off controls are grouped under the same physical case. The inventory also
records which entries were wall-operator diagnostics, the GPUSPH program's
own three-dimensional still-water example, or proposed experiments such as
the steady dune.

## Free surfaces and impact pressure

| Case and observable | What DualSPHysics reproduced | Where it disagreed |
|---|---|---|
| SPHERIC 10, physically rolled tank, 2 mm | First three filtered peak times within 11 ms of the lab. | All four pressure impulses were 59–133% high. First filtered peak 5.14 vs 1.80 kPa. Two of 20,700 particles escaped and were excluded by position. [Lab and English Fig. 9 comparison](dualsphysics-sloshing-and-rest.md#spheric-test-case-10) |
| Lobovský 300 mm dam break, 2.5 mm | P1 impulse 658 Pa·s within the experimental 616–745 Pa·s range. All 28,800 particles retained. | P1 raw peak 35.84 vs 7.51–13.10 kPa. With identical 10 ms FWHM filtering, 10.22 vs 6.19–7.27 kPa. The first 1 kPa crossing was 7.9 ms after the lab median. [Lab and ISPH curves at all gauges](dualsphysics-dambreak.md#lobovský-h300-impact) |
| Dry-bed triangular hump, 5 mm | Crest wetting 0.842 vs 0.862 s measured. Three gauge-height MAEs were 1.34, 0.90 and 1.05 cm. | At the middle gauge the reflected bore crossed the comparison level 0.66 s early and peaked at 19.51 vs 17.25 cm. Errors at visible points of Dal et al.'s published 5 mm DualSPHysics curves were 1.01, 2.41 and 2.04 cm. [Laboratory and Dal comparisons](dualsphysics-weir-benchmarks.md#dry-bed-surge-over-a-triangular-hump) |
| Cantero-Chinchilla S1E2U submerged weir, 20 mm | Surface-profile MAE 0.92 cm at 1 s and 1.07 cm at 2 s. All 9,710 particles retained to 15 s. | Surface-profile MAE rose to 4.95 cm at 8 s and 5.23 cm at 10 s during reflection. [Measured flume profiles](dualsphysics-weir-benchmarks.md#cantero-chinchilla-s1e2u-submerged-weir) |
| Martin–Moyce rectangular dam break | Pre-impact front travel gave dimensionless station-time RMSE 0.118 and 0.070 against the two experimental column sizes. | The local closed-tank trajectory later crossed its lid by up to 71.9 mm and lost 21 particles by position. The experiment assesses the pre-impact phase. [Table 2 and front measurements](dualsphysics-dambreak.md#martin-and-moyce-rectangular-dry-bed-release) |
| Marrone–Buchner dam break, $H/\Delta p=40$ | Dimensionless pressure RMSE at P1/P2 was 0.283/0.057 against the lab and 0.250/0.040 against Marrone's same-resolution SPH curves. | The corner peak reached $4.74\rho gH$ versus roughly $2.7$–$3.0\rho gH$ in the published higher-resolution curves. [Probe traces and front](dualsphysics-dambreak.md#marrone-and-buchner-dry-bed-wall-impact) |
| Cruchaga square sill, 2 mm | No sampled sill penetration. At 1.20 s the jet height was 0.193 of tank height versus 0.190 in Vargas et al. | At 0.40 s the front was at 0.993 of tank length versus 0.678, and jet height was 0.935 of tank height versus 0.500. The earlier setup used instantaneous gate removal and a different reservoir length from Vargas. [Lab stages and published profiles](dualsphysics-dambreak.md#cruchaga-square-sill) |

## Channels, vortices and equilibrium

| Case | Physical result and reference |
|---|---|
| Chiron Re = 10 startup Poiseuille | DualSPHysics whole-channel streamwise RMS error against the exact startup profile was 8.914 mm/s at 10 s. Near-wall transverse RMS speed was 0.0660 mm/s against an exact zero. The warpSPH mode-1 comparison isolates density diffusion on this case. [Equation, controls and work](validation.md#first-operator-in-the-warpsph-dualsphysics-scheme) |
| Circular cylinder, Re = 20 | Mean drag was 1.514 versus 2.045 in Dennis and Chang. The friction deficit accounted for 77% of the gap. The reference is unconfined, while this run has a 12-diameter transverse period. [Steady force and wake length](dualsphysics-obstacle-wakes.md#re-20-circular-cylinder) |
| Circular cylinder, Re = 100, $D/\Delta p=16$ | Mean total drag coefficient was 0.945 with shifting off and 0.963 with full shifting, versus 1.315 in Qu et al. and 1.48 in the 5%-blockage study of Yu et al. In both runs the downstream probe lost fluid support. Full shifting reduced the deepest cylinder penetration from 40.1 to 6.43 mm. [Force decomposition, shedding and containment](dualsphysics-cylinder.md) |
| Sangani–Acrivos periodic cylinder array | Late mean resistance 26.593 vs the archive's adjusted reference 26.490. Four fluid centres entered the cylinder, with a deepest incursion of 1.51 mm. The achieved Reynolds number was 1.30. [Momentum balance and Stokes-limit comparison](dualsphysics-stokes-array.md) |
| Taylor–Couette spin-up | After 25 s, azimuthal velocity MAE was 4.64 mm/s against the exact transient solution. RMS radial speed was 1.98 mm/s against zero. All 1,660 particles stayed in the annulus. [Transient profiles](dualsphysics-rotating-benchmarks.md#circular-taylorcouette-spin-up) |
| Walled inviscid Taylor–Green | Retained all 4,096 particles inside the square. At 5 s, kinetic energy fell to 85.0% of the exact constant value. Wall-band and interior velocity MAE were 0.0806 and 0.0647 m/s. [Exact Euler comparison](dualsphysics-rotating-benchmarks.md#walled-taylorgreen) |
| Periodic viscous Taylor–Green | All 65,536 particles retained. Fitting energy decay gives effective viscosity 0.0203 m²/s with shifting and 0.0311 without it against the prescribed 0.0100. [Decay histories and analytic solution](dualsphysics-rotating-benchmarks.md#historical-periodic-viscous-taylorgreen) |
| English still-water wedge | At 10 mm and 4 s, pressure RMS error was 0.66% of hydrostatic head with mDBC and 2.78% with DBC. mDBC final kinetic energy was 0.000119 J/m vs about 0.00040 in Fig. 5 for unit span. Two fluid centres entered the wedge. [Fig. 5, pressure profiles and archived flat/wedge controls](dualsphysics-sloshing-and-rest.md#english-still-water-wedge) |
| Periodic hydrostatic floor | At 2 s, RMS pressure error was 0.02344 Pa, 0.239% of hydrostatic head. RMS speed was 0.1193 mm/s, with positive floor clearance. [EOS reference and earlier warpSPH results](dualsphysics-sloshing-and-rest.md#periodic-hydrostatic-floor) |
| Ferrand overpressurised pipe | At 0.25 s peak speed was 8.62 µm/s and RMS pressure departure from 25 Pa was 0.0000497 Pa. Ferrand Fig. 3 omits the pressure, smoothing length, sound speed and elapsed time needed for a numerical reproduction. [Published figure and matched local trajectory](dualsphysics-sloshing-and-rest.md#ferrand-overpressurised-periodic-pipe) |
