# Marrone–Buchner dam break with both warpSPH schemes

Use the native open-top tank, 15 mm spacing, a 0.60 m water column
and the three native free-slip wall faces. Both warpSPH arms import all
3,200 fluid and 2,325 fixed sites and the wall-to-ghost displacements.
The GenCase lattice recovers the release coordinates from the binary VTK
visualization. The binary time-zero export independently verifies all
particle IDs, positions at export precision and densities. Each particle
has mass 0.225 kg per metre of span. Both runs use 60 mm Wendland C2
support, Tait pressure with exponent 7, sound speed 97.0443 m/s,
density diffusion coefficient 0.1, artificial viscosity coefficient 0.01,
and disabled shifting and no-penetration.

The native timestep observer reproduced all 1,901 archived output times
to within $5\times10^{-16}$ s. Both warpSPH arms receive the 32,788
accepted timesteps. Base deltaSPH uses Fourtakas density diffusion.
The DualSPHysics path uses DDT1. Both use the same pressure-sum choice
and restrict artificial viscosity to approaching pairs as native does.
An additional base run enables its default viscosity on receding pairs.
The mDBC implementation and removal of escaped particles also differ
between implementations. The native solver excluded one particle by
position.

P1 and P2 are the downstream diaphragm averages at heights 0.160 and
0.584 m. Divide pressure by $\rho_0 g H=5,886$ Pa and use dimensionless
time $t\sqrt{g/H}$. Apply the native 0.10 kernel-coverage cutoff at
each sample before area-weighting the nine strips across each diaphragm.
On the 381 saved native particle frames, this gauge reconstruction agreed
with MeasureTool to within 0.000027 at P1 and 0.000035 at P2, in
dimensionless pressure. Compare the physical front using the foremost
fluid centre plus half the initial spacing in all solvers.
[Published reference, physical setup and native scores](dualsphysics-dambreak.md#marrone-and-buchner-dry-bed-wall-impact) ·
[Native probe reconstruction](../results/three-solver/marrone/native-probe-check.csv)

## Reproduction

[Extract the historical scripts](validation.md#historical-experiment-sources)
to set `$experiments` for the commands below.

Use separate warpSPH source directories at `9e286c2c`, or environments
installed from them. Apply the following four patches from
the [archived](validation.md#historical-experiment-sources) `$experiments/dualsphysics/` directory only to the DualSPHysics arm, in the
order shown. Select Warp and set `warpSPHCore_PRECISION=float64` before
starting Python. Ensure the intended source takes precedence over any
editable installation.

```text
lobovsky_low_volume.patch
lobovsky_fit_rejection.patch
lobovsky_viscosity_denominator.patch
lobovsky_viscosity_density_weight.patch
```

First prepare the native Marrone release and accepted-time record, using
the existing [timestep observer](validation.md#historical-experiment-sources) (`dualsphysics/observe_accepted_dt.patch`)
in a disposable native CPU binary. The observer only prints the steps.
The original native simulation and comparison supply the other inputs.
Run from the checkout root.

```sh
native=results/dual-case-survey/marrone/h40
out=results/three-solver/marrone
mkdir -p "$out"
"$dt_observer" "$native/DamBreak" "$out/timing" -cpu -ompthreads:4 -sv:none > "$out/timing.log"
../DualSPHysics/bin/linux/PartVTK_linux64 -dirdata "$native/run/data" -files:0 \
  -savevtk "$out/release" -vars:+idp,+vel,+rhop
```

Select the indicated warpSPH source for each registered dam-break run.

```sh
# Use the patched scheme source for the first run and stock for both base arms.
python "$experiments/run_marrone_scheme_comparison.py" \
  "$native" "$out/timing.log" "$out/DualSPHysics" DualSPHysics
python "$experiments/run_marrone_scheme_comparison.py" \
  "$native" "$out/timing.log" "$out/deltaSPH-matched" deltaSPH
python "$experiments/run_marrone_scheme_comparison.py" \
  "$native" "$out/timing.log" "$out/deltaSPH" deltaSPH --base-default-viscosity
```

After the runs, score them with the same observables.

```sh
python "$experiments/score_marrone_scheme_comparison.py" "$native" "$out"
```
