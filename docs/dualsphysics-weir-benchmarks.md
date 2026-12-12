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

The 10 mm CPU and 5 mm GPU runs overtop the crest at 0.90 and 0.84 s,
using crest elevation plus 5 mm as the detection level. The digitized
lab trace gives 0.86 s. The return bore still reaches the 5.40 m gauge
early. The 13.75 cm stage level is crossed at 3.89 and 4.25 s, compared
with 4.91 s in the lab. The peaks are 20.05 and 19.51 cm, compared with
17.25 cm. The 6.40 m gauge oscillates as the hump is first wetted,
a feature also visible in Dal's coarse result which is absent from the
laboratory trace.

| Lab gauge (location) | 10 mm MAE versus lab (cm) | 5 mm MAE versus lab (cm) | 10 mm MAE versus Dal (cm) | 5 mm MAE versus Dal (cm) |
| --- | ---: | ---: | ---: | ---: |
| P1 (4.50 m) | 2.04 | 1.34 | 1.45 | 1.01 |
| P3 (5.40 m) | 1.74 | 0.90 | 2.12 | 2.41 |
| P5 (6.40 m) | 1.47 | 1.05 | 2.58 | 2.04 |

At 5 mm, mean absolute errors in the transects at 3.68 and 5.72 s
are 1.39 and 1.02 cm, down from 1.73 and 1.95 cm at 10 mm. The two
runs report 3,714 and 16,142 position exclusions, respectively. The
stock PartVTKOut tool confirms every exclusion is past the outlet and
at or below the −2 m numerical cut. Both runs have zero density and
invalid-motion exclusions. All saved fluid centres in the flume lie
above the bed, and none pass through the upstream wall.
[10 mm gauges](../results/dual-case-survey/weir/dx010/gauges.png) · [5 mm gauges](../results/dual-case-survey/weir/gpu-dx005/gauges.png) · [5 mm published-point comparison](../results/dual-case-survey/weir/gpu-dx005/gauge-metrics.json) · [5 mm particle accounting](../results/dual-case-survey/weir/gpu-dx005/physics.json)

## Cantero-Chinchilla S1E2U submerged weir

Start from the published section and 0.44645 m initial reservoir
elevation upstream of the gate at 9.275 m in the closed 15 m flume.
This uses the same measured bed and surface extraction as the earlier
warpSPH run. The flume discharge goes down the lee slope and reflects
from the closed end gate. Its laboratory release uses a pneumatic
gate. The simulation removes the gate at the start. This dataset
provides the laboratory profiles used below.
[Data descriptor](https://www.nature.com/articles/s41597-025-05783-2) · [S1E2U data archive](https://zenodo.org/records/16210418)

| Profile time (s) | 20 mm surface MAE (cm) | 20 mm lee elevation bias (cm) |
| ---: | ---: | ---: |
| 0 | 0.60 | −0.68 |
| 1 | 0.92 | +0.77 |
| 2 | 1.07 | +1.30 |
| 4 | 1.68 | +0.26 |
| 8 | 4.95 | +9.20 |
| 10 | 5.23 | +6.57 |
| 15 | 2.43 | −1.01 |

The 20 mm model tracks the main release through 2 s. The reflected
flow at 8–10 s has too much water in the lee region (7.4–9.0 m)
and too little farther downstream. All 9,710 fluid particles remain
through 15 s. The deepest sampled centre beneath the extrapolated bed
is 4.62 mm, with none below one spacing. The area from particle mass
over density changes from 3.878 m² to 3.872 m² per 2D section.
[Profiles](../results/dual-case-survey/weir/cantero-dx020/profiles.png) · [Section errors](../results/dual-case-survey/weir/cantero-dx020/profile-metrics.csv) · [Particle accounting](../results/dual-case-survey/weir/cantero-dx020/physics.json)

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
python scripts/experiments/dualsphysics/compare_weir.py "$root/dx010"
python scripts/experiments/dualsphysics/compare_weir.py "$root/gpu-dx005"
python scripts/experiments/cantero_weir_reference.py "$workbook" "$root/cantero-reference.json"
python scripts/experiments/dualsphysics/run_weir.py cantero "$root/cantero-dx020" --solver "$solver" \
    --dp .02 --until 15 --interval .05 --reference "$root/cantero-reference.json"
python scripts/experiments/dualsphysics/compare_weir.py "$root/cantero-dx020" --reference "$root/cantero-reference.json"
```

Use `UnsteadyExperiments_Pan_Plots/Setup1/Exp2/data.xlsx` from the authors'
archive for `workbook`. The reference extractor reproduces the earlier
warpSPH comparison's reference JSON byte for byte.
