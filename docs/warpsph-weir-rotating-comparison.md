# Stock DualSPHysics and warpSPH on weir and rotating-flow benchmarks

**Free-surface setup failure.** The historical `run_warp_matched.py` weir
comparisons disabled the particle surface detector in both warpSPH schemes.
Their gauge and profile measurements are historical diagnostics. The separate
weir runs labelled `core-free-surface` recorded detection enabled. This
finding concerns the warpSPH weir setup. The DualSPHysics executable and
the enclosed and fully periodic rotating flows have separate configurations.
[Run inventory and evidence](../results/free-surface-correction/case-setup-audit.csv)

## Corrected free-surface runs

Driver `9434a76` and warpSPH `eeeac6fc` replayed the DualSPHysics executable's
accepted steps from the same exported releases. Each scheme marked 200 of
200 sampled upstream waterline particles on the triangular weir and 100 of
100 on the submerged weir. The interior counts were 0 of 2,000 and 0 of
1,000. Matching by particle ID, all saved positions, velocities and densities
equalled the corresponding detector-off results at all 526 triangular and
301 submerged output times per scheme. Both configurations used the summed
pressure force and disabled shifting. The Antuono pressure switch uses the
surface mask and requires a separate comparison.

| Laboratory comparison | warpSPH `DualSPHysics` | warpSPH `deltaSPH` with Tait pressure |
|---|---:|---:|
| Triangular weir, 10 mm spacing, mean absolute stage error at P1–P6 (mm) | 19.55 / 19.54 / 16.49 / 19.24 / 14.74 / 5.24 | 11.77 / 11.87 / 11.56 / 12.78 / 9.62 / 6.29 |
| Submerged weir, 20 mm spacing, mean absolute profile error at 15 s (cm) | 2.47 | 2.45 |

At 8 s the mean downstream depth between 7.4 and 9.0 m was 6.14 cm in
the laboratory, 14.95 cm in the executable and 14.85 and 15.13 cm in
the two warpSPH runs. The profile error persists with detection enabled.

[Frame comparison](../results/free-surface-correction/snapshot-comparison.json) ·
[Surface samples](../results/free-surface-correction/classification.csv) ·
[Submerged profiles](../results/free-surface-correction/submerged-profiles.csv) ·
[Triangular gauges for DualSPHysics in warpSPH](../results/free-surface-correction/triangular-DualSPHysics-gauges.json) ·
[Triangular gauges for deltaSPH](../results/free-surface-correction/triangular-deltaSPH-gauges.json)

## Historical configurations

The comparisons run stock DualSPHysics 5.4, warpSPH `DualSPHysics`, and
base warpSPH `deltaSPH`. Both Warp runs use the fluid coordinates, velocities,
and densities exported at stock time zero, with equality checked before
stepping. The wall-particle coordinates also come from the stock run.
Both Warp branches use FP64, the stock Wendland C2 kernel and support, the
same initial particle masses, the same sound speed, and the Tait EOS with
exponent 7. The two Warp inputs select the standard pressure sum and
share the case's gravity, viscosity coefficient, and contact and shifting
switches. Base warpSPH retains its default Fourtakas density diffusion and
time-centred continuity. The warpSPH reference scheme uses DDT1 and the
symplectic density corrector described in the main scheme investigation.
No solver code changes are part of these benchmark measurements.

The reference Warp source is warpSPH revision
`ba88a2b612ed63275eb5e1f4a96af5103e67aeab` with the two wall-fit patches
and the two artificial-viscosity patches from
the Lobovský study. Base Warp uses revision
`983cf23d2034713fe277e1b566c91ac8d7524472`. The reference artificial-viscosity
patches change the approaching-pair denominator and density weight. They
apply to the weirs, where the deck requests artificial viscosity. The
rotating flows with physical viscosity use the existing Morris viscosity
path in Warp. The native input selects `ViscoTreatment=3`, which runs
laminar viscosity in 5.4.
[Lobovský equations and patch provenance](lobovsky-equations.md)

## Matched and differing inputs

| Benchmark | Spacing | Stock boundaries | Warp boundary and time controls |
|---|---:|---|---|
| Dry triangular hump | 5 mm | DBC, with a separate no-slip mDBC control | Sampled no-slip mDBC, contact and shifting off, native starting step and common Warp adaptive timestep logic |
| Cantero–Chinchilla S1E2U | 20 mm | DBC | Sampled no-slip mDBC, contact and shifting off, native starting step and common Warp adaptive timestep logic |
| Taylor–Couette spin-up | 20 mm | Moving and fixed no-slip mDBC | Sampled mDBC, prescribed inner rotation 1 rad/s, fixed 0.96 ms steps. Native has 904 valid offsets on 984 boundary sites. Warp uses its geometric ghost placement for the 80 sites without native normals. |
| Walled Taylor–Green | 15.625 mm | Free-slip mDBC | Sampled free-slip mDBC with all 1,088 stock ghost displacements, fixed 0.4 ms steps |
| Periodic Taylor–Green | $2pi/256$ m | Periodic, no wall particles | Same periodic extent and fixed 1 ms steps. Both shifting-off and shifting-on runs use their respective stock inputs. |

Where enabled, stock uses Lind shifting and both Warp runs use existing
δ-SPH shifting. The wall rotation is prescribed through the existing body
roster. For the two walled rotating flows, the stock contact switch is on
and Warp uses its existing finalization contact option. The formulas
and the volume response can still differ. The triangular-flume stock
outlet removes discharged particles below its computational cutoff.
Warp retains discharged particles in its extended search box. The weir
comparisons use free-surface gauges, profiles and the in-flume particle
distribution.

[Stock weir comparisons and literature](dualsphysics-weir-benchmarks.md) ·
[Stock rotating comparisons and analytic solutions](dualsphysics-rotating-benchmarks.md)

### Native control for the wall density diffusion

Let $B_{ij}=(\mathbf x_i-\mathbf x_j)\cdot\nabla_i W_{ij}$ and
$\eta^2=(0.1h)^2$, where $h$ is half the compact support. For native DDT1
at an eligible pair, the contribution to the density derivative is

$$
2\delta h c_0\,\frac{m_j}{\rho_j}\,
(\rho_i-\rho_j)\,\frac{B_{ij}}{r_{ij}^2+\eta^2}.
$$

In native DDT1 with DBC, a sampled boundary neighbour suppresses the
query's diffusion sum. With mDBC, the same DDT1 branch includes boundary
neighbours. Native DDT3 subtracts the hydrostatic density difference and
uses fluid neighbours. Thus at zero gravity the fluid–fluid contribution
agrees algebraically with DDT1, while the wall term still differs in a
walled case. The direct DDT1 control used the identical Green deck and
changed only its density diffusion mode.

| Stock walled Taylor–Green, $t=5.0004$ s | Wall velocity MAE (m/s) | Bulk velocity MAE (m/s) | Wall pressure MAE (Pa) | Bulk pressure MAE (Pa) | Kinetic energy (J/m) |
|---|---:|---:|---:|---:|---:|
| DDT3 | 0.08064 | 0.06472 | 0.1961 | 0.1154 | 0.21251 |
| DDT1 | 0.08159 | 0.06532 | 0.08690 | 0.05288 | 0.21236 |

Pressure error uses the exact spatial pressure field after removing the
mean pressure offset. Both controls retained all 4,096 fluid particles,
with zero exterior centres. The pressure MAE fell by 56% in the wall band
and 54% in the bulk, while the velocity MAE and integrated energy barely
changed. This control separates the density-diffusion choice from the
wall-reconstruction, integration and shifting differences.

The triangular-flume native mDBC control holds the DDT1 coefficient,
5 mm resolution, geometry and initial fluid release fixed. GenCase assigns
the same triangular-flume wall particles to their nearest physical floor,
slope, or closed left face and uses each face's supporting plane to place
the native ghost. The 1,178 unset offsets all belong to wall centres at
least 28.3 mm from the physical surface, beyond the 14.14 mm support.
The published-input DBC run remains the literature comparison.

## Measurements

The unshifted periodic test has no wall interactions. At 1 s the Warp
reference and stock agree within $2.3\times10^{-7}$ m/s in their velocity
MAE and $9\times10^{-6}$ J/m in kinetic energy. Between 1 and 2 s the
errors and energy loss separate. At 2 s the reference Warp run has
7.906 J/m, stock has 8.134 J/m and the exact decay gives 9.111 J/m.
Velocity MAE is 0.0680 m/s in reference Warp and 0.0482 m/s in stock.
The fitted effective viscosity is 0.0366 m²/s in reference Warp and
0.0311 m²/s in stock over 0.26–2 s, against the input 0.0100 m²/s.
This late-time discrepancy exists with shifting off and no walls.
At 0.96 s, the base Warp energy already available in the same interval
was 9.36754 J/m, versus 9.36760 in stock and 9.36760 in reference Warp.
[Energy and velocity histories](../results/warp-matched-survey/comparison-periodic/comparison.png)

The early spin-up at 0.60 s gives tangential-velocity MAEs of 1.33, 1.57
and 1.55 mm/s for stock, reference Warp and base Warp, respectively, using
the unsteady Couette solution. Their radial RMS velocities are 0.90,
1.02 and 1.03 mm/s. None has fluid centres outside the annulus at that
recorded time.
[Spin-up comparison](../results/warp-matched-survey/comparison-couette/comparison.png)

The submerged weir already differentiates the two Warp branches before
the laboratory profile times. At 0.3501 s the minimum bed clearances are
−1.0, +0.04 and −27.1 mm for stock, reference Warp and base Warp. Three
base Warp fluid centres are more than one 20 mm spacing below the
measured bed. The in-flume projected fluid areas are 3.8681, 3.8665 and
3.8663 m², respectively. This early containment difference does not
measure accuracy at the 2 s overtopping profile.
[Cantero comparison](../results/warp-matched-survey/comparison-cantero/comparison.png)

The stock CPU mDBC triangular run reaches 5 mm above the crest at
1.104 s. The stock GPU DBC run reaches it at 0.842 s and the digitized
laboratory trace at 0.862 s. The mDBC control also records one or more
centres more than a spacing below the bed before 1.6 s, with a minimum
clearance of −19.6 mm. The stock GPU DBC run's minimum is +1.09 mm.
The CPU DBC control isolates the wall-setting change on the same stock
backend. The 10.5 s published-input comparison remains separate from
these early windows.
[Triangular-flume stage overlay](../results/warp-matched-survey/comparison-triangular/comparison.png)

## Reproduction

Use the [triangular-hump study](../../warpSPHCases/reproductions/ozmencagatay2014/specialized/triangular-hump/README.md) with `--mdbc --dp .005` and
the [walled Taylor–Green study](../../warpSPHCases/reproductions/taylor1923-vortex/specialized/rotating-flows/README.md) with `--density-diffusion 1`.
The CPU DBC comparison uses the triangular hump with `--dp .005 --until 1.65`.

[Extract the historical scripts](validation.md#historical-experiment-sources)
to set `$experiments` for the commands below.

Export the source revisions above into separate directories. Apply
`lobovsky_low_volume.patch`, `lobovsky_fit_rejection.patch`,
`lobovsky_viscosity_denominator.patch` and `lobovsky_viscosity_density_weight.patch`
from [the archived experiment directory](validation.md#historical-experiment-sources) to
the reference source. The measured denominator patch expresses its
conditional coefficient inline. The versioned patch expresses the same
coefficient with a local variable.

Set `warpSPHCore_PRECISION=float64` and use the environment with Warp and
Torch installed. For example, with `reference_src` and `base_src`
pointing at the two `src` directories, run the periodic test as follows.

```sh
driver="$experiments/dualsphysics"
native=results/dual-case-survey/rotating/periodic-no-shift
out=results/warp-matched-survey
python "$driver/run_warp_matched.py" "$native" "$out/periodic-reference" DualSPHysics --source "$reference_src"
python "$driver/run_warp_matched.py" "$native" "$out/periodic-base" deltaSPH --source "$base_src"
python "$driver/compare_warp_matched.py" "$out/comparison-periodic" "$native" \
  "$out/periodic-reference" "$out/periodic-base"
```

Use the corresponding native directories for `periodic`, `green`,
`couette`, `weir/gpu-dx005`, and `weir/cantero-dx020` for the other
runs. The driver reads the time horizon and output interval from the
native input. `--execution graph` requests the existing self-checking
CUDA graph route. On the triangular case, the graph pilot ran 1,047
accepted steps to 0.10002 s. The largest graph versus eager differences
at that time were $5.33\times10^{-14}$ m in position,
$6.16\times10^{-12}$ m/s in velocity, and $4.68\times10^{-11}$ kg/m³
in density. Under the shared GPU load, the pilot took 73.9 wall seconds.
