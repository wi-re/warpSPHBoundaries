# DualSPHysics weir benchmarks

## Dry-bed surge over a triangular hump

The 8.90 m flume has an open downstream end. At release, a 0.25 m
reservoir occupies the first 4.65 m. The triangular hump rises 75 mm
over its 1 m base centred at 6.65 m. The wetting front overtops
the hump and the reflected bore travels upstream. The gauges reported
as P1, P2 and P3 by Dal et al. are P1, P3 and P5 in the laboratory
paper, at 4.50, 5.40 and 6.40 m from the inlet.
[Laboratory experiment](https://doi.org/10.1016/j.jher.2014.01.005) · [Published DualSPHysics benchmark](https://www.iahr.org/library/infor?pid=38409)

Dal et al. report Wendland, density diffusion 0.1, CFL 0.2, and
artificial viscosity 0.01 at 10, 5 and 2.5 mm. Their published setup
does not specify the step algorithm, smoothing length, wall treatment,
sound speed, shifting, or numerical gate motion. These runs use
DualSPHysics 5.4.355 with Wendland C2, DensityDT=1, Symplectic stepping,
DBC, no shifting, $h=sqrt{2}\,dp$ and $c_0=10\sqrt{g h_0}$.
GenCase initializes hydrostatic density. The 2D flume starts with the
gate already removed. The laboratory gate took 0.06–0.08 s to rise.
Discharged particles can fall below the numerical cut at −2 m. The
postprocessor records exclusions by position and density separately.

The gauge estimator takes the highest fluid centre within one spacing
of the station and adds half a spacing. A dry station returns the bed
elevation. Gauges are compared with the digitized laboratory curves
also used in the warpSPH comparison. Dal's curves are compared at
selected visible points in Fig. 3 at each matching spacing. Fig. 3 is
a raster, and the curves often overlap the plotted lab markers. The
digitized values characterize agreement at the selected points.
[Laboratory digitization](../scripts/experiments/triangular_bump_reference.py) · [Dal et al. full text and Fig. 3](https://www.academia.edu/43481383/Validation_of_the_dam_break_flow_over_triangular_bottom_obstacle_using_SPH)

The 10 mm CPU and 5 and 2.5 mm GPU runs overtop the crest at 0.90,
0.84 and 0.78 s, using crest elevation plus 5 mm as the detection
level. The digitized lab trace gives 0.86 s. The finer runs bring the
return bore closer to the laboratory at the 5.40 m gauge. The
13.75 cm stage level is crossed at 3.89, 4.25 and 4.66 s, compared
with 4.91 s in the lab. Peak levels are 20.05, 19.51 and 19.38 cm,
compared with 17.25 cm in the lab. Refinement reduces the initial
oscillations at the 6.40 m gauge seen in Dal's coarse result. At the
crest gauge the 2.5 mm run records four isolated high centres at
0.825 s, 79 mm above the next lower centre in the station window.
That excursion enters the highest-centre surface measurement.

| Spacing | Lab MAE at P1, P3, P5 (cm) | Same-spacing Dal MAE at P1, P3, P5 (cm) | Transect MAEs at 3.68 and 5.72 s (cm) |
| --- | --- | --- | --- |
| 10 mm | 2.04, 1.74, 1.47 | 1.45, 2.12, 2.58 | 1.73, 1.95 |
| 5 mm | 1.34, 0.90, 1.05 | 1.01, 2.41, 2.04 | 1.39, 1.02 |
| 2.5 mm | 0.70, 0.55, 0.77 | 1.11, 1.39, 1.30 | 1.51, 0.67 |

The three runs report 3,714, 16,142 and 69,660 position exclusions,
respectively. The stock PartVTKOut tool confirms every exclusion is
past the outlet and at or below the −2 m numerical cut. They have zero
density and invalid-motion exclusions. All saved fluid centres in the
flume lie above the bed, and none pass through the upstream wall.
[10 mm gauges](../results/dual-case-survey/weir/dx010/gauges.png) · [5 mm gauges](../results/dual-case-survey/weir/gpu-dx005/gauges.png) · [2.5 mm gauges](../results/dual-case-survey/weir/gpu-dx0025/gauges.png) · [2.5 mm transects](../results/dual-case-survey/weir/gpu-dx0025/profiles.png) · [2.5 mm particle accounting](../results/dual-case-survey/weir/gpu-dx0025/physics.json)

## Cantero-Chinchilla S1E2U submerged weir

Start from the published section and 0.44645 m initial reservoir
elevation upstream of the gate at 9.275 m in the closed 15 m flume.
This uses the same measured bed and surface extraction as the earlier
warpSPH run. The flume discharge goes down the lee slope and reflects
from the closed end gate. Its laboratory release uses a pneumatic
gate. The simulation removes the gate at the start. This dataset
provides the laboratory profiles used below.
[Data descriptor](https://www.nature.com/articles/s41597-025-05783-2) · [S1E2U data archive](https://zenodo.org/records/16210418)

The surface estimator for this table uses a 20 mm search half-width
at both resolutions. It adds half the run's particle spacing to the
highest centre in that window.

| Profile time (s) | 20 mm surface MAE (cm) | 5 mm surface MAE (cm) | 20 mm lee elevation bias (cm) | 5 mm lee elevation bias (cm) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.60 | 0.17 | −0.68 | −0.18 |
| 1 | 0.92 | 0.57 | +0.77 | +0.78 |
| 2 | 1.07 | 1.31 | +1.30 | +1.08 |
| 4 | 1.68 | 1.51 | +0.26 | +0.58 |
| 8 | 4.95 | 3.20 | +9.20 | +5.34 |
| 10 | 5.23 | 3.23 | +6.57 | +0.77 |
| 15 | 2.43 | — | −1.01 | — |

Both models track the main release through 2 s. The 20 mm run predicts
too much water in the lee region (7.4–9.0 m) during the reflected surge.
The 5 mm run reduces that excess, especially at 10 s, while the
whole-flume mean error remains 3.23 cm. The 20 mm run retains all
9,710 fluid particles through 15 s. The 5 mm run retains its 157,028
through 10 s. The deepest saved centres beneath the measured bed are
4.62 and 1.26 mm, respectively, with none below one spacing. The areas
from particle mass over density change from 3.878 to 3.872 m² and
from 3.908 to 3.914 m², respectively.
[20 mm profiles](../results/dual-case-survey/weir/cantero-dx020/profiles.png) · [5 mm profiles](../results/dual-case-survey/weir/cantero-gpu-dx005/profiles.png) · [5 mm section errors](../results/dual-case-survey/weir/cantero-gpu-dx005/profile-metrics.csv) · [5 mm particle accounting](../results/dual-case-survey/weir/cantero-gpu-dx005/physics.json)

## Reproduction

Set `solver` to the DualSPHysics 5.4.355 CPU executable and `gpu_solver`
to the 5.4.355 executable from the developers' distribution. The driver
uses the repository's GenCase by default. The analysis uses NumPy,
Matplotlib, h5py and OpenPyXL, and calls PartVTKOut if particles were
excluded. [Official executable index](https://dual.sphysics.org/sphcourse/DualSPHysics-bin/dualsphysics/bin/)

```bash
root=results/dual-case-survey/weir
mkdir -p "$root"
python scripts/experiments/dualsphysics/run_weir.py triangular "$root/dx010" --solver "$solver" --dp .01
python scripts/experiments/dualsphysics/run_weir.py triangular "$root/gpu-dx005" --solver "$gpu_solver" --dp .005 --gpu
python scripts/experiments/dualsphysics/run_weir.py triangular "$root/gpu-dx0025" --solver "$gpu_solver" \
    --dp .0025 --interval .025 --gpu
python scripts/experiments/dualsphysics/compare_weir.py "$root/dx010"
python scripts/experiments/dualsphysics/compare_weir.py "$root/gpu-dx005"
python scripts/experiments/dualsphysics/compare_weir.py "$root/gpu-dx0025"
python ../warpSPHCases/reproductions/cantero2025/specialized/s1e2u/reference.py "$workbook" "$root/cantero-reference.json"
python scripts/experiments/dualsphysics/run_weir.py cantero "$root/cantero-dx020" --solver "$solver" \
    --dp .02 --until 15 --interval .05 --reference "$root/cantero-reference.json"
python scripts/experiments/dualsphysics/compare_weir.py "$root/cantero-dx020" --reference "$root/cantero-reference.json"
python scripts/experiments/dualsphysics/run_weir.py cantero "$root/cantero-gpu-dx005" --solver "$gpu_solver" \
    --dp .005 --until 10 --interval .10 --reference "$root/cantero-reference.json" --gpu
python scripts/experiments/dualsphysics/compare_weir.py "$root/cantero-gpu-dx005" --reference "$root/cantero-reference.json"
```

Use `UnsteadyExperiments_Pan_Plots/Setup1/Exp2/data.xlsx` from the authors'
archive for `workbook`. The reference extractor reproduces the earlier
warpSPH comparison's reference JSON byte for byte.
