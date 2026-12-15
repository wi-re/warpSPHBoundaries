# Startup Poiseuille with both warpSPH schemes

The two warpSPH runs use FP64 and the registered
symplectic integrator. The base arm uses the deltaSPH configuration in
warpSPH commit `9e286c2c`. The DualSPHysics arm uses the named scheme at
that same revision with the four previously tested wall-fit and viscosity
substitutions. Those substitutions are experimental patches. The comparison
uses sampled walls throughout. The stock DualSPHysics 5.4.355 CPU reference
uses double positions and single-precision velocity and density.
[Earlier equation comparison and individual substitutions](lobovsky-equations.md)

## Re = 10 startup Poiseuille

Start the 1,250 fluid particles from rest in the 1 m gap. Both warpSPH
runs use the same fluid positions, masses, velocities, supports and initial
density. Both impose the 0.8 m/s² streamwise acceleration, 0.1 m²/s
kinematic viscosity, no-slip walls, 0.5 m streamwise period, Wendland C2
kernel and Tait pressure law. Shifting and no-penetration are off. Compare
the same accepted steps as the 21 native outputs, with the release excluded
from RMS statistics. Follow corresponding fluid particles by their initial
lattice sites and IDs. Evaluate the exact startup velocity at each
particle's own time and height. Its transverse component is zero.
[Analytic solution and native case](validation.md#startup-poiseuille-flow-against-dualsphysics) ·
[Paired and analytic scores](../results/three-solver/poiseuille/comparison.csv)

| RMS over 20 snapshots and 1,250 particles, mm/s | Native DualSPHysics | warpSPH DualSPHysics | Base warpSPH |
|---|---:|---:|---:|
| Streamwise difference from native | 0 | 0.017173 | 0.017173 |
| Transverse difference from native | 0 | 0.007658 | 0.007859 |
| Streamwise error against exact startup | 8.2104 | 8.2072 | 8.2072 |
| Transverse speed against exact zero | 0.03322 | 0.03221 | 0.03227 |

The largest of these errors is the streamwise departure from the analytic
profile, shared by all three solvers. At 10.00038 s it reaches 8.914 mm/s
in native DualSPHysics and 8.908 mm/s in each warpSPH arm.

## Reproduction

These commands apply to the historical comparison. Use curvatureBoundaries
at `92ee7b8` for the scripts, patches and measurements described below.
The [current channel study](../../warpSPHCases/reproductions/chiron2019/specialized/poiseuille/README.md)
uses the unmodified registered schemes.

```sh
git worktree add --detach ../channel-archive 92ee7b8
```

Run the following from the archived checkout with the recorded
DualSPHysics output available under its results directory.

Use separate warpSPH source directories at `9e286c2c`, or environments
installed from them. Apply the following four patches from
`scripts/experiments/dualsphysics/` only to the DualSPHysics arm, in the
order shown. Select Warp and set `warpSPHCore_PRECISION=float64` before
starting Python. Ensure the intended source takes precedence over any
editable installation.

```text
lobovsky_low_volume.patch
lobovsky_fit_rejection.patch
lobovsky_viscosity_denominator.patch
lobovsky_viscosity_density_weight.patch
```

With `scripts/experiments` and `scripts` on the Python path, select
each source in turn and run its registered scheme. Score the pair after
both have completed.

```sh
out=results/three-solver/poiseuille
prior=results/poiseuille-pressure-onset
python scripts/experiments/run_poiseuille_scheme_comparison.py "$out" "$prior" "$scheme"
python scripts/experiments/run_poiseuille_scheme_comparison.py "$out" "$prior" score
```
