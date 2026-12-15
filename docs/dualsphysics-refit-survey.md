# DualSPHysics and the refit-plus-floor comparison

**Free-surface setup failure.** The documented rest driver disabled the
surface detector for the open tanks, including the free surface above the
periodic floor. The archived rolling-tank replica driver also disabled it.
These runs cannot qualify free-surface behavior. Verify the source of each
experimental driver copy before attributing the same setting to its run.
[Run inventory and evidence](../results/free-surface-correction/case-setup-audit.csv)

The [corrected open-tank runs](warpsph-sloshing-rest-comparison.md#corrected-open-tank-runs)
cover the two registered warpSPH schemes. The experimental wall-density
refit and floor used a modified solver and still lack a corrected comparison.

Each case compares the DualSPHysics executable, warpSPH's DualSPHysics scheme at `c3d84b0e`, and the FP64 alternative tested in the SPHERIC rolling tank. The two warpSPH runs use the same case inputs, kernel and density-diffusion operator. Ordinary particle shifting and no-penetration shifting are disabled. Native reference runs with identical settings can be reused. The [benchmark inventory](dualsphysics-benchmarks.md) lists the physical observables and independent references.

The subsequent free-slip comparison covers bounded Taylor–Green, the flat and wedge hydrostatic tanks, and the Marrone and Martin–Moyce dam breaks. The correction in warpSPH commit `b96b8408` uses wall motion for continuity and the projected ghost velocity for viscosity. For the flat and wedge cases, `python "$experiments/dualsphysics/score_free_slip_rest.py" results/free-slip-velocity` checks the releases and measures the velocity and pressure changes on the native timestep sequence. [Equations and same-state measurements](dualsphysics-wall-equation-audit.md#free-slip-wall-velocities) · [Results before and after the free-slip correction](../results/free-slip-velocity/comparison.md)

The replica is the named DualSPHysics implementation in warpSPH. Two numerical distinctions apply even with the same physical input. For 2D Wendland C2 the native executable uses $0.557$ and $-2.7852$ for the value and gradient coefficients before the powers of $h$. warpSPHCore uses $7/(4\pi)$ and $-35/(4\pi)$. Native particle density and velocity use single precision, whereas the two warpSPH simulations use double precision. Differences in wall closure, particle removal, and inlet and outlet conditions are reported with each comparison. [Kernel expressions and wall-motion measurements](warpsph-sloshing-rest-comparison.md#wall-position-during-the-force-evaluations-and-wendland-coefficients)

## What changes in the alternative

Write $R_m$ for the midpoint density rate, $\rho_m$ for the midpoint density and $q=\Delta t R_m/\rho_m$. For a fluid particle the replica accepts $\rho_{n+1}=\rho_n(1+q/2)/(1-q/2)$. The alternative accepts $\rho_{n+1}=\rho_n+\Delta t R_m$. This switch applies even in a periodic domain with no walls. Both use the same fluid predictor.

With original mDBC the replica fits the wall density from the ghost at the start of the step and advances that density by continuity to the midpoint, with a lower bound of $\rho_0$. The alternative repeats the ghost fit at the actual midpoint positions and supplies $\max(\rho^{\rm fit}_m,\rho_0)$ to the corrector force. It refits at the accepted positions as well. The midpoint floor does not impose a lower bound on the start or final ghost fit. Wall rows without a normal keep their continuity update. With ordinary DBC there is no ghost fit and the integrated wall update changes from rational to additive with a density floor. Cases that specify mDBC2 retain their existing no-slip or free-slip wall operator in both warpSPH runs. Only their fluid density update changes. The mDBC2 equations in warpSPH still differ from DualSPHysics. [Wall equation audit](dualsphysics-wall-equation-audit.md) · [Experimental source change for the fixed geometries](validation.md#historical-experiment-sources) (`refit_floor_survey.patch`)

In the rolling tank the replica holds the measured wall position through both force stages and carries the accepted wall displacement divided by the time step as the wall velocity. The alternative uses the measured angle at the stage time and the slope of the same measured-angle interpolant for wall velocity. Consequently the rolling-tank result measures the combined effect of those changes and the density updates. The earlier single-change replay distinguishes their effects near the right-wall impact. [Rolling-tank equations and replay](warpsph-sloshing-rest-comparison.md)

## Reproducing the stationary and rolling-tank runs

First [extract the historical experiment files](validation.md#historical-experiment-sources).
For stationary geometries, copy the replica's `src` directory into a fresh directory and apply `refit_floor_survey.patch` there with `patch -p1`. Pass the original source root or the patched source root as `--warp-source` to the same case driver. The static driver reads the native release, masses, Tait constants, wall offsets, wall mode and diffusion selection from the case. Use the FP64 environment and source paths in the [existing rest and sloshing instructions](warpsph-sloshing-rest-comparison.md). For example, from the checkout root:

```bash
driver="$experiments/dualsphysics"
study=results/dual-refit-survey
pair=english-wedge/mdbc-dp20
warpSPHCore_PRECISION=float64 python "$driver/run_warp_rest.py" \
    "$study/rest-trajectories/$pair/refit-floor" "results/dual-case-survey/$pair/run" \
    english-wedge DualSPHysics --precision float64 --warp-source "$alternative"
```

For the native fixed-step wedge controls, copy the archive's generated `Case.xml` and `Case.bi4`. Add `DtFixed` under `execution/parameters` with $\Delta t=0.2h/\sqrt{\gamma b/\rho_0}$, using the generated XML constants. Run the CPU executable with `-cpu -ompthreads:3 -sv:info,csv -svres:1 -tout:0.04`. The pipe and periodic floor already have the specified fixed steps. For additional original-mDBC comparisons, use `run_refit_rest_controls.py native --cpu PATH`, then run the same driver for `replica` and `refit-floor`, specifying each source root with `--warp-source`. It retains the native particle file and the generated wall normals, and selects original mDBC in the XML. The scorer checks the endpoint times, fixed steps, initial particle identities and common warpSPH release hashes.

For physical tank motion, use the [archived rolling-tank runner and patches](warpsph-sloshing-rest-comparison.md#reproducing-historical-wall-experiments) from `99885b3` including the right-wall ablation and wall-density floor patches. Launch `TC10_ABLATION=refit-floor` with the same 4 mm release and 80 µs steps from time zero to 7.2 s. For the replica, use the measured-held source with `ROLL_EXPERIMENT=measured-held`. Apply the same `tc10_escape_search_extent.patch` to its driver and run with `--no-graph` in both cases. This matches the particle-search box outside the physical tank as well as the execution mode. The native control is the fixed-step DualSPHysics CPU run in `results/dualsphysics-wall-alignment`.

```bash
python "$driver/compare_refit_rest.py" rest "$study"
python "$driver/compare_refit_rest.py" sloshing "$study"
```
