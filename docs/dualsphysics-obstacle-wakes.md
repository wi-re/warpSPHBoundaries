# Confined obstacle wakes in DualSPHysics 5.4

Run the controls with stock DualSPHysics 5.4.355. The historical circular cases use a 1 m diameter, a 1 m/s free stream and a reference density of 1 kg/m³. The Re 20 domain is 16D × 12D, with the centre 6D from the inlet and 12 cells across the diameter. The Re 40 domain is 30D × 15D, with the centre 10D from the inlet. The 10-cell case is the archived `morris_port` study. The historical study also ran 20 cells per diameter with both its alpha-form and Morris viscosity. Kinematic viscosity is 0.05 m²/s and 0.025 m²/s, respectively. Both archives started from a uniform flow and used an exact disc wall. Their prescribed-velocity frame covered both periodic seams. The stock control keeps the archived lattice and disc clearance, uses a rasterized mDBC disc with radial ghost normals, and uses a stock inlet and outlet in x with periodic z.

Use the built-in no-slip mDBC corrector, Wendland C2 with support radius $2h=4\Delta p$, symplectic stepping, Tait sound speed $c_0=10$ m/s, laminar viscosity and DDT1 coefficient 0.1. Penetration correction and shifting are off. GenCase lays out fixed particles inside the solid. For the square, the nearest planar face defines each normal, with x winning an exact tie at a corner diagonal. Stock ComputeForces gives the finite-resolution force on those fixed particles per metre of span. The two calls use `-viscoauto` and `-viscolam:0:1` for total and pressure, respectively. Viscous force is the difference. Normalize force by (
ho_0 U^2D/2) and time by $D/U$. The solver's own force gauge supplies an independent pressure-only cross-check.

## Re 20 circular cylinder

The stock CPU run completed 8,541 steps to 20.001 s using 27,524 initial fluid points and 112 fixed points before inlet/outlet setup. The measurement window matches the archive and spans 14–20 convective times.

| Quantity | DualSPHysics | Dennis and Chang (1970), table 2 |
| --- | ---: | ---: |
| Mean total drag coefficient | 1.514 | 2.045 |
| Mean pressure drag coefficient | 1.113 | 1.233 |
| Mean friction drag coefficient | 0.401 | 0.812 |
| Recirculation from rear face, $L_w/D$ | Unresolved | 0.940 |

The published study solves the steady unconfined incompressible problem. It reports wake length in radius units. The stock-control mean total drag is 26.0% low, with the friction deficit accounting for 77% of the gap. The earlier warpSPH time series at the archived confined settings average 2.523 (delta) and 2.521 (DFSPH) using the notebook's accepted-step sample mean. That reference has a driven transverse frame and would have an effective open width of 9D by the notebook's convention. The native control uses the full 12D periodic width and a stock open inlet and outlet. [Dennis and Chang (1970), table 2](https://doi.org/10.1017/S0022112070001428)

All 2,880 centreline kernel sums were zero over 24 saved late frames across the 120 probes from 0.12D to 2.50D behind the rear wall. A zero interpolated velocity in those frames carries no recirculation information. In the final export, the closest recorded fluid centre to any of the probes was 0.632 m away, compared with the 0.333 m kernel radius. The area represented by fluid particles within the 16D × 12D domain fell from 190.139 to 171.556 m², a decline of 9.77%. The recorded approach velocity, measured four diameters upstream of the centre, averaged 0.977 m/s. Six fluid centres were inside the ideal disc at the worst saved frame, with a minimum signed clearance of −0.0467 m over the run. The solver logged zero position, speed and density exclusions after initialisation. That counter excludes the normal stock inlet/outlet conversions and therefore does not measure conservation of the interior inventory. The stock pressure force and postprocessed pressure drag agree within $3.11\times 10^{-6}$ in coefficient over 80 aligned frames. Together, the particle distribution and force data show a failure to recover the published steady wake at this resolution and configuration.

[Re 20 measurements](../results/dual-case-survey/cylinder-re20/comparison.json) · [Re 20 trajectory diagnostics](../results/dual-case-survey/cylinder-re20/wake.png)

## Re 40 circular cylinder

The stock CPU run completed 56,363 steps to 150.002 s. GenCase placed 44,912 fluid points and 80 fixed points. The last 30% of the run, 105–150 s, is the averaging window for the 10-cell archive and stock runs.

| Quantity | DualSPHysics | Dennis and Chang (1970), table 2 |
| --- | ---: | ---: |
| Mean total drag coefficient | 1.124 | 1.522 |
| Mean pressure drag coefficient | 0.853 | 0.998 |
| Mean friction drag coefficient | 0.271 | 0.524 |
| Recirculation from rear face, $L_w/D$ | Unresolved | 2.345 |

The mean total drag is 26.1% below the unconfined value. Viscosity contributes 0.253 of the 0.398 coefficient deficit. The archived warpSPH 10-cell Morris series gives 1.737, and its two 20-cell series give 1.717 with alpha-form viscosity and 1.694 with Morris viscosity over their final 30%. The stock control reproduces the 10-cell domain and initial particle lattice, using the unpinned 15D transverse period. [Dennis and Chang (1970), table 2](https://doi.org/10.1017/S0022112070001428)

The late total lift RMS was 0.0841, against zero for the symmetric steady solution. All 10,800 sampled late centreline kernel sums were zero in the interval from 0.12D to 2.50D behind the rear face. The final snapshot has no fluid in support at any of those probes, with nearest distance 0.672 m in the exported region versus 0.400 m support. The interior fluid area fell from 447.620 to 406.592 m², and the approach speed averaged 0.959 m/s. In saved frames as many as four fluid centres entered the cylinder simultaneously. The deepest recorded position was 0.475 m inside the 0.5 m radius. No particles were excluded by position, speed or density after initialisation. The pressure gauge and postprocessed pressure drag differ by at most $2.77\times 10^{-6}$ over 300 aligned frames. The measured particle distribution and unsteady forces fail the steady-wake check.

[Re 40 measurements](../results/dual-case-survey/cylinder-re40/comparison.json) · [Re 40 trajectory diagnostics](../results/dual-case-survey/cylinder-re40/wake.png)

## Re 100 square cylinder at 5% blockage

The official stock GPU build completed 150,584 steps to 160.001 s, with 391,104 initial fluid points and 576 fixed points. The stock result below uses the same 120–160 convective-time window as the archived square run. The archived periodic run gave mean total drag 1.6443 and late lift-cycle frequencies from 0.1448 to 0.1516. Its planar wall integrals, shifting and streamwise driving differ from the stock DualSPHysics setup.

| Quantity | DualSPHysics | Sohankar et al. (1998), table III case 5 |
| --- | ---: | ---: |
| Mean total drag coefficient | 1.186 | 1.460 |
| Mean pressure drag coefficient | 1.130 | 1.414 |
| Mean friction drag coefficient | 0.0559 | 0.0460 |
| Lift coefficient RMS about its mean | 0.0293 | 0.139 |
| Strouhal number | Unresolved | 0.146 |

Mean drag fell 18.8% below the published result. The pressure deficit of 0.284 accounted for that shortfall despite a 0.0099 excess friction coefficient. The late pressure-lift peak spacings varied from 3.1 to 9.2 convective times. The inverse mean spacing gave 0.187 and the strongest spectral peak gave 0.066. All 81 late saved frames had zero fluid neighbours within one kernel radius of the wake probe, located 3D downstream of the square centre. The final nearest recorded centre was 0.660 m from the probe, with 0.167 m support. The force fluctuations do not establish the physical shedding frequency. [Sohankar, Norberg and Davidson (1998), table III](https://www.cfd-sweden.se/lada/postscript_files/Sohankar_num-fluids.pdf)

The approach probe averaged 0.939 m/s. Interior fluid area fell from 678.167 to 608.535 m² (10.27%). The maximum simultaneous count inside the square was 34 fluid centres, and the deepest recorded incursion was 55.7 mm. The runtime counters log zero position, speed and density exclusions. The pressure gauge agrees with postprocessed pressure drag within $9.50\times 10^{-6}$ in coefficient over 320 aligned frames.

[Square measurements](../results/dual-case-survey/square-re100/comparison.json) · [Square trajectory diagnostics](../results/dual-case-survey/square-re100/wake.png)

## Archive coverage

The Re 20 inputs and both reference time series are in revision `bc85c32` at `notebooks/examples/09_flow_past_cylinder.ipynb` and `results/examples/flow_past_cylinder_quick_{delta,dfsph}.npz`. The same notebook's Re 100 circle used 22D × 11D, $D/\Delta p=14$ and the old driven frame. DualSPHysics ran both the [notebook geometry](dualsphysics-cylinder.md#archived-22d--11d-channel) and the [later 34D × 20D domain](dualsphysics-cylinder.md) at $D/\Delta p=16$ in the wider case. The Re 40 files are `wake_disk_Re40_r{10_morris_port,20,20_morris}.npz` in `../warpSPHDevelopment/curvatureBoundaries/archives/tmp-20261128/loose`. The historical 34D × 20D square results are under `../warpSPHDevelopment/curvatureBoundaries/results/cylinder-wake-fluxbridge-20261126/square-wake-t160`.

## Reproduction

From the repository root, use the stock CPU solver for the circular cases and the official stock GPU solver for the full-resolution square. The latter uses the same 1 m side, 1 m/s speed and 0.01 m²/s viscosity as the archived Re 100 square, with 24 cells per side, 34D × 20D and the centre 11D from the inlet. The archived square runs through 160 convective times. The stock driver uses both open streamwise boundaries and the periodic transverse seam, and starts with the same uniform stream. Sohankar et al. use symmetry boundaries at the top and bottom and a mass-balanced convective outlet for their 5% blockage result. [Sohankar, Norberg and Davidson (1998), §2 and table III](https://www.cfd-sweden.se/lada/postscript_files/Sohankar_num-fluids.pdf)

```sh
python scripts/experiments/dualsphysics/run_obstacle_wakes.py \
    circle-re20 results/dual-case-survey/cylinder-re20 --solver "$solver" --threads 6
python scripts/experiments/dualsphysics/compare_obstacle_wakes.py \
    circle-re20 results/dual-case-survey/cylinder-re20 --computeforces "$computeforces"
```

Use case `circle-re40` for the 10-cell Re 40 case. The CPU binary was built from DualSPHysics revision `ef3721a861fda961f0e2f9ec4cd317b19de99086`. The square and force postprocessor use binaries from the official 5.4.3 distribution. GenCase and the other postprocessors default to `../DualSPHysics/bin/linux`.

```sh
LD_LIBRARY_PATH="$PWD/../DualSPHysics/bin/linux" \
    python scripts/experiments/dualsphysics/run_obstacle_wakes.py \
    square-re100 results/dual-case-survey/square-re100 --solver "$gpu_solver" --backend gpu
python scripts/experiments/dualsphysics/compare_obstacle_wakes.py \
    square-re100 results/dual-case-survey/square-re100 --computeforces "$computeforces"
```

Each comparison writes `comparison.json` and `wake.png` under its results directory.
