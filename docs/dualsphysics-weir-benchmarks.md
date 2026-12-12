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

The 10 mm CPU run overtops the crest at about 0.90 s, using the
crest elevation plus 5 mm as the detection level. It subsequently
reflects the bore upstream. At the 5.40 m gauge it crosses the
13.75 cm stage level at 3.89 s, compared with 4.91 s in the lab,
and reaches 20.05 cm compared with 17.25 cm. The 6.40 m gauge
oscillates as the hump is first wetted, a feature also visible in
Dal's coarse result. It is absent from the laboratory trace.

| Lab gauge (location) | Mean absolute error versus lab (cm) | Mean absolute error versus Dal's 10 mm run (cm) |
| --- | ---: | ---: |
| P1 (4.50 m) | 2.04 | 1.45 |
| P3 (5.40 m) | 1.74 | 2.12 |
| P5 (6.40 m) | 1.47 | 2.58 |

The two measured free-surface transects have MAEs of 1.73 cm at 3.68 s
and 1.95 cm at 5.72 s. At 10.5 s, 7,911 of the initial 11,625 particles
remain, of which 194 have passed the outlet. PartVTKOut confirms that
all 3,714 exclusions are downstream of the outlet and at or below
the numerical cut. DualSPHysics reports zero density exclusions. No saved fluid centre
inside the flume is below the bed or to the left of the upstream end.
[Gauges](../results/dual-case-survey/weir/dx010/gauges.png) · [Published-point comparisons](../results/dual-case-survey/weir/dx010/gauge-metrics.json) · [Particle accounting](../results/dual-case-survey/weir/dx010/physics.json)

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

Set `solver` to a DualSPHysics 5.4.355 CPU or GPU executable. The GPU path
requires `--gpu` on `run_weir.py`. The code uses the repository's GenCase
executable by default. Use an analysis environment with NumPy,
Matplotlib, h5py and OpenPyXL.

```bash
root=results/dual-case-survey/weir
mkdir -p "$root"
python scripts/experiments/dualsphysics/run_weir.py triangular "$root/dx010" --solver "$solver" --dp .01
python scripts/experiments/dualsphysics/run_weir.py triangular "$root/dx005" --solver "$solver" --dp .005
python scripts/experiments/dualsphysics/compare_weir.py "$root/dx010"
python scripts/experiments/dualsphysics/compare_weir.py "$root/dx005"
python scripts/experiments/cantero_weir_reference.py "$workbook" "$root/cantero-reference.json"
python scripts/experiments/dualsphysics/run_weir.py cantero "$root/cantero-dx020" --solver "$solver" \
    --dp .02 --until 15 --interval .05 --reference "$root/cantero-reference.json"
python scripts/experiments/dualsphysics/compare_weir.py "$root/cantero-dx020" --reference "$root/cantero-reference.json"
```

Use `UnsteadyExperiments_Pan_Plots/Setup1/Exp2/data.xlsx` from the authors'
archive for `workbook`. The reference extractor reproduces the earlier
warpSPH comparison's reference JSON byte for byte.
