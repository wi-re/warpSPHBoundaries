# Reproducing the refit comparison for cylinder wakes and the Stokes array

Use the FP64 warpSPH replica and alternative source trees documented in the [scheme comparison](dualsphysics-refit-survey.md). The wake driver imports the selected tree and checks its path. The inputs use an undriven transverse periodic seam. The circular and square wake inputs use open streamwise boundaries in DualSPHysics and a driven periodic streamwise seam in warpSPH. The Stokes array has matching doubly periodic boundaries and streamwise body acceleration.

For the current [periodic cylinder array](../../warpSPHCases/reproductions/sangani1982/specialized/stokes-array/README.md),
use the registered case and its sampled and analytic wall comparison.
The commands below reproduce the historical refit study. Its scoring
scripts and solver patch are preserved together at curvatureBoundaries
`9da5373`. The driver uses the earlier baseline specified below.

## Historical warpSPH runner

The patch applies to the local control driver used in the earlier comparison. Its baseline SHA-256 is `49a5f2074fc9258d377de5bc49307cd1b5da7c4909ca54a54deff1bd856be823`. Retrieve the exact baseline and its original XML reader from Git.

```bash
study="$PWD/results/dual-refit-survey/wakes"
archive="$PWD/results/dual-case-survey"
mkdir -p "$study/driver"
git archive 9da5373 scripts/experiments | tar -x -C "$study"
scripts="$study/scripts/experiments/dualsphysics"
git show 30df3b9:scripts/experiments/dualsphysics/run_warpsph_controls.py > "$study/driver/run_controls.py"
git show 30df3b9:scripts/experiments/dualsphysics/stock_options.py > "$study/driver/stock_options.py"
(
  cd "$study/driver"
  echo '49a5f2074fc9258d377de5bc49307cd1b5da7c4909ca54a54deff1bd856be823  run_controls.py' | sha256sum -c -
  patch -p1 < "$scripts/refit_wake_controls.patch"
  echo 'f30707cc15b74a62b2581cf5b726fe04103997fefb3fb63f9a31d52b44e788f3  run_controls.py' | sha256sum -c -
)
export PYTHONPATH="$scripts:$scripts/..:$PWD/../warpSPHCases/src"
export warpSPHCore_PRECISION=float64
```

The patch reads the support radius as twice the GenCase smoothing length, obtains separate fluid and fixed-particle masses from the generated XML, and uses its Tait exponent and bulk modulus to compute the sound speed. It imports the signed native ghost offsets, as in the baseline. The broad circular Re 100 input already has its coordinate origin at the channel centre. Other circular and square inputs start at the inlet and need a half-width translation. Both transformations place the obstacle at its native position relative to the channel. The printed progress interval and the appended `history.jsonl` samples do not feed back into stepping.

| Case identifier | Location under the native archive | Geometry and time horizon |
|---|---|---|
| `stokes-array` | `stokes-array/n48` | Unit square, radius 0.2 m, 40 s |
| `circle-re20` | `cylinder-re20` | 16D × 12D, 20 s |
| `circle-re40` | `cylinder-re40` | 30D × 15D, 150 s |
| `circle-re100` | `cylinder-re100-archive` | 22D × 11D, 120 s |
| `circle-wide-re100` | `cylinder` | 34D × 20D, 70 s |
| `square-re100` | `square-re100` | 34D × 20D, 160 s |

For example, the following command runs the native no-slip mDBC2 Re 20 geometry. Set `WARP_SOURCE` to the matching scheme source and use the output suffix `matched`. Repeat with the alternative source and suffix `refit`. The corresponding Stokes subdirectories have the extra suffix `-fp64`. All wake runs use the normal warpSPH weakly compressible adaptive step selection. The array uses the native fixed step of 0.5 ms. The broad circular native archive stores the generated `Cylinder.xml` and `Cylinder.bi4` under `lattice/`. For that case, give the runner a directory containing links to these two files and to the archive's `run/` directory.

```bash
python "$study/driver/run_controls.py" circle-re20 DualSPHysics \
  "$archive/cylinder-re20" "$study/circle-re20-matched" --cuda-graph
```

## Original-mDBC inputs

For each case, copy the generated XML into `$study/original-mdbc/<case>/`, link its original GenCase `.bi4`, and change only `SlipMode` from 2 to 1 in the XML. For the Stokes scoring script also copy `Stokes_Def.xml` with that same change. This selects the original mDBC wall with its prescribed solid velocity. The no-slip mDBC2 viscous velocity reconstruction is then inactive. Ordinary shifting and contact remain off.

```bash
python "$scripts/prepare_refit_wake_inputs.py" "$archive" "$study/original-mdbc"
```

In each new case directory, run the following native executable with the matching input name. The Stokes input is `Stokes`, the broad circle is `Cylinder` and the others are `Obstacle`. For Stokes use `-sv:binx,info,csv` to retain the fluid momentum series. Re 20 and Stokes used the CPU executable with four threads. Re 40 and the three Re 100 runs used the GPU executable. Set `LD_LIBRARY_PATH` to include the native library directory for a dynamically linked GPU executable.

```bash
DualSPHysics5.4CPU_linux64 Stokes run -cpu -ompthreads:4 -sv:binx,info,csv -svres:1
DualSPHysics5.4_linux64 Obstacle run -gpu:0 -sv:binx,info -svres:1
```

Run the warpSPH arms on the same original-mDBC input, with output directories `<case>/matched` and `<case>/refit`.

```bash
python "$study/driver/run_controls.py" circle-re20 DualSPHysics \
  "$study/original-mdbc/circle-re20" "$study/original-mdbc/circle-re20/matched" --cuda-graph
```

During this study the warpSPH runs could start before the native controls completed by reading the existing native release and normals through a separate input directory. The generated particle file and ghost coordinates are shared by the two slip modes. For the circular and square wake simulations the warpSPH runner reads the GenCase fluid lattice before native open-boundary insertion and removal. For Stokes it reads Part 0.

## Physical quantities

First process the native original-mDBC outputs. Set `COMPUTE_FORCES` to the native ComputeForces executable. The wake postprocessor retains gauge and aggregate data and exports only centres in the obstacle bounding box for the containment measurement.

```bash
for shape in circle-re20 circle-re40 circle-re100 circle-wide-re100 square-re100; do
  python "$scripts/measure_refit_wake.py" "$shape" "$study/original-mdbc/$shape" \
    --compute-forces "$COMPUTE_FORCES"
done
python ../warpSPHCases/reproductions/sangani1982/specialized/stokes-array/compare_stokes_array.py \
  "$study/original-mdbc/stokes-array"
python "$scripts/score_refit_wakes.py" "$study" "$archive"
```

The score writes one `comparison.json` per wall model. A late wake pressure-drag result requires both pressure-load availability and coverage of the averaging window. The common-time history samples both warpSPH pressures and the native runtime pressure gauge at 0.25 s intervals within their joint coverage. The native late pressure and total drag come from ComputeForces. warpSPH records the last force evaluation of the accepted step. Its sampled laminar viscosity channel does not return a direct obstacle load in these simulations.

For Stokes, `stokes-<wall>-balance.json` gives the same resistance statistic in all three solvers. Write $P_x(t)$ for the streamwise fluid momentum, $M$ for the fluid mass and $U$ for the superficial speed. Over $a=35$ s to $b=40$ s the mean wall reaction is $M f-[P_x(b)-P_x(a)]/(b-a)$. Divide by $\rho_0\nu$ times the time-mean $U$ over the same interval to obtain the resistance. The separate time series uses the local momentum derivative, with an instantaneous resistance at each sample. The [native array comparison](dualsphysics-stokes-array.md) documents the Sangani–Acrivos normalization and the finite-drive Reynolds number. The steady circular cases use the [Dennis and Chang reference](dualsphysics-obstacle-wakes.md), the Re 100 circular cases use [Qu et al.](dualsphysics-cylinder.md), and the square uses [Sohankar et al.](dualsphysics-obstacle-wakes.md#re-100-square-cylinder-at-5-blockage).
