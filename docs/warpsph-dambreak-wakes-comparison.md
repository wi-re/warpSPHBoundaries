# Three-way dam-break and obstacle-flow comparisons

The controls compare the stock DualSPHysics 5.4.355 executable, warpSPH’s DualSPHysics reference scheme in the isolated combined Lobovský replay tree, and base warpSPH deltaSPH at revision `983cf23d`. This comparison makes no solver changes. The isolated replay tree corresponds to `ba88a2b6` with the saved sparse-fit and fit-rejection changes in `lobovsky_low_volume.patch` and `lobovsky_fit_rejection.patch`, and the artificial-viscosity changes in `lobovsky_viscosity_denominator.patch` and `lobovsky_viscosity_density_weight.patch`. These are the conditions already used for the replay, including the case’s imported initial densities where stated below.

The native dam and obstacle inputs are documented in the [dam-break reference](dualsphysics-dambreak.md), [obstacle wakes](dualsphysics-obstacle-wakes.md) and [Stokes array](dualsphysics-stokes-array.md). Use the [published benchmark survey](dualsphysics-benchmarks.md) for the native resolution and reference sources.

The combined warpSPH control driver and analysis for Martin–Moyce,
Cruchaga and the driven wakes are historical. They replaced the case
initialization and timestep callbacks. To inspect the exact scripts and
their local imports, run the following from the boundary checkout.

```sh
mkdir -p results/historical-controls
git archive 9da5373 scripts/experiments | tar -x -C results/historical-controls
```

The files are `dualsphysics/run_warpsph_controls.py` and
`dualsphysics/compare_warpsph_controls.py` under the extracted
`scripts/experiments`. The [dam-break studies](dualsphysics-dambreak.md#reproduce)
contain the current DualSPHysics commands and laboratory comparisons.

## Inputs held in common

For Lobovský, use the 5 mm sampled-wall input and the native accepted timestep sequence. The two warpSPH FP64 runs have identical hashes over all 7,200 release positions, velocities, densities, masses and support radii. Both use the same water units, Tait parameters, sound speed, shifting and contact settings. The 4,520 matched wall sites use identical imported native ghost coordinates. Each warpSPH tank also contains its extra wall sites outside this matching set. The control uses the signed P1 impulse over 0.40–0.60 s, the first 1 kPa crossing and the peak after the same 10 ms Gaussian filter. Use a fluid-only, volume-weighted Wendland C2 reconstruction on the saved particle positions and densities. Evaluate on the native output schedule.

For Martin–Moyce and Cruchaga, import the native Part 0 positions, densities and velocities. For periodic control cases, use the same stock release lattice, nominal viscosity, Tait EOS, sound speed, support length and physical drive where the solver supports it. Use no shifting or contact correction. For mDBC cases, import the signed native wall-to-ghost offsets by particle ID and verify the placed coordinates after attaching the rigid-body roster. Strict three-way square-sill reproduction is unsupported. Cruchaga’s stock deck integrates dynamic boundary-particle densities under DBC, while the warpSPH schemes reconstruct their wall densities from sampled mDBC ghost fields. The square-sill comparison therefore combines differences in the fluid algorithm and wall closure. It retains the archived instantaneous gate release and shorter reservoir.

Strict three-way comparisons of the open Re 20, Re 40 and Re 100 circular wakes and the open Re 100 square wake are unsupported. Stock DualSPHysics uses an open streamwise boundary and a periodic transverse axis. warpSPH’s `regions/inlet.py` and `regions/outlet.py` are placeholders for particle injection and absorption. The two warpSPH controls recirculate streamwise and prescribe only the streamwise component through the existing periodic-seam Dirichlet condition. The transverse velocity evolves freely through the entire period. Stock DualSPHysics `fluidvelocity` sets initial values, its damping zones scale velocity components toward zero, and its `imposevelocity` acts on inlet/outlet particles with conversion and refilling. These mechanisms solve a different boundary-value problem from the periodic seam. The wake comparisons describe how each run behaves under its stated boundaries. They cannot isolate an equation difference across all three solvers.

The Stokes control has a fully periodic 1 m by 1 m cell, a sampled disc of radius 0.2 m, 48 cells per edge and a streamwise body acceleration of 0.03 m/s². It compares superficial speed and total wall reaction from the fluid momentum budget over 35–40 s. Its independent benchmark is the same Sangani–Acrivos resistance used by the stock study.

## Lobovský impact pressure

All three runs finished at 0.70007 s. Both warpSPH solvers took the 11,143 recorded native steps. Relative to the native Part 0 CSV, the matched warpSPH release coordinate difference is at most 0.039 µm and the release density RMS difference is 0.000028 kg/m³.

| H300 at 5 mm | P1 impulse (Pa·s) | First 1 kPa crossing (s) | P1 filtered peak (kPa) | Bed-front RMSE vs lab (mm) |
|---|---:|---:|---:|---:|
| Laboratory median | 650 | 0.42785 | 6.70 | — |
| Stock DualSPHysics | 644.0 | 0.441507 | 10.80 | 24.47 |
| warpSPH replay FP64 | 658.3 | 0.441507 | 10.96 | 24.47 |
| Base warpSPH deltaSPH FP64 | 554.7 | 0.437531 | 7.93 | 26.82 |

The replay impulse exceeded stock by 2.22%. Base deltaSPH was 13.87% below stock. The filtered pressure RMS difference from stock was 0.297 kPa for the replay and 1.918 kPa for base deltaSPH. The base peak was closest to the laboratory median, while its impulse fell below the laboratory central 95% interval of 616–745 Pa·s. Base deltaSPH first crossed the downstream wall by more than one particle spacing at 0.691 s, with a worst sampled incursion of 5.08 mm. The replay and native trajectories stayed within one particle spacing in their saved frames. [Lobovský et al. reference data](https://canal.etsin.upm.es/papers/lobovskyetaljfs2014/data_ASCII/)

[Common-time curves](../results/warpsph-three-way/lobovsky/impact.png) · [Measured quantities](../results/warpsph-three-way/lobovsky/comparison.csv) · [Initial-state check](../results/warpsph-three-way/lobovsky/initial-state.csv)

[Extract the historical scripts](validation.md#historical-experiment-sources)
to set `$experiments` for the commands below.

From the checkout root, use base warpSPH and FP64 to reproduce the extra control.

```sh
warpSPHCore_PRECISION=float64 python "$experiments/run_lobovsky_impact.py" \
    results/warpsph-three-way/lobovsky/base-fp64-matched sampled --base-delta --record \
    --stock-ghosts results/lobovsky-reference/wall-reconstruction/wall-fit.csv \
    --stock-timesteps results/lobovsky-reference/timestep-replay/accepted-dt.csv \
    --stock-initial-densities results/lobovsky-reference/equations/dual.log
python "$experiments/compare_lobovsky_reference.py" \
    results/warpsph-three-way/lobovsky results/dual-case-survey/dambreak/dp5mm \
    --stock-output-times \
    --run 'warpSPH replay FP64' results/lobovsky-reference/bed-ablation/all-three/fp64 \
    --run 'Base deltaSPH FP64' results/warpsph-three-way/lobovsky/base-fp64-matched
```
