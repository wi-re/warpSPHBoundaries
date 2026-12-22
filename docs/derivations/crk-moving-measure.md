# A uniform wall lattice on the moving gas

The [stationary comparison](crk-measure-transfer.md) depends on a
very specific spacing and phase. During reflection even the first
three gaps can differ by more than a factor of four. This comparison
tests how much of the *reflected gas statistics* a uniform lattice
can recover. The reflected gas is a geometric control. It supplies
no independent solution for the pressure or the shock location.

## What is held fixed

Use the incoming queries from the [adaptive replay](crk-adaptive-replay.md).
At clearance $d_i$ from a stationary face and support $H_i$ define
two functions of solid depth $t$,

$$
 f_i(t)=H_i W(d_i+t,H_i),\qquad
 h_i(t)=H_i^2 |\partial_x W(d_i+t,H_i)|.
$$

The target for either statistic is the sum over the reflected gas,
with depths $d_j$ sorted increasingly starting at $d_0$. The existing
Warp control evaluates these sums by reflecting the query. Let $M_i$
be this missing sum, $G_i$ the gas statistic and $A_i$ a comparison.
Report $\max_i |A_i-M_i|/(G_i+M_i)$ over incident queries with $d_i<H_i$
on each face, then take the maximum over the specified frames. Both
statistics are dimensionless. This normalization remains meaningful
for a query with zero missing contribution.

[Maple 99](../../maple/99_crk_moving_defect.mpl) recomputes the incident
face count $n_b$ from the incoming support and gas positions using
[Maple 92's face trace](../../maple/crk_face_state.mpl), rounding that
count once to the recorded precision. Put $\delta=1/n_b$. All four
comparisons reuse the same queries, incoming radii and gas sums.

| Column | Missing measure at this face |
|---|---|
| Continuous | Integrate with density $n_b$ over the solid. |
| Midpoint | Sum at depths $\delta/2+j\delta$ for integers $j\ge0$. |
| First position | Start at $d_0$ and retain spacing $\delta$. |
| First two | Start at $d_0$ and use spacing $d_1-d_0$. |

The last three columns use the [exact finite lattice identity](crk-lattice-defect.md).
Each donor has unit number weight. No density, support, pressure or
particle state is updated. The single rounding of the trace avoids
pretending to reproduce intermediate device arithmetic.

## Observations

The FP64 box has peak count discrepancy 1.074% with the continuum
and $3.69\times10^{-7}$ as a fraction with the midpoint lattice.
The corresponding gradient discrepancies are 1.858% and
$5.77\times10^{-7}$. This is consistent with the nominal box
geometry. It gives little indication of the error at impact.

The table gives **peak discrepancies in percent** on the sampled
shock trajectory. The FP32 series includes all 1,059 saved steps to
$t=0.3200524$. The FP64 series has 43 frames through $t=0.4200131$.
The maxima need not occur together. In particular, the sparse series
misses part of the impact transient.

| Series and face | Statistic | Continuous | Midpoint | First position | First two |
|---|---|---:|---:|---:|---:|
| FP32 receding | Count | 5.425 | 2.522 | 0.619 | 0.000043 |
| FP32 receding | Gradient | 10.541 | 4.151 | 2.857 | 0.000632 |
| FP32 reflecting | Count | 4.920 | 3.118 | 9.673 | 4.714 |
| FP32 reflecting | Gradient | 7.207 | 8.859 | 9.512 | 14.614 |
| FP64 receding | Count | 5.422 | 2.299 | 0.619 | 0.000048 |
| FP64 receding | Gradient | 10.526 | 3.244 | 2.857 | 0.000552 |
| FP64 reflecting | Count | 2.247 | 1.564 | 9.674 | 6.408 |
| FP64 reflecting | Gradient | 6.938 | 8.549 | 8.857 | 18.103 |

During recession only one or two reflected donors often contribute
appreciably. Their actual positions explain the very small errors in
the last column. At the FP64 reflecting face at $t=0.32005275$,
$d_0=0.00017284$ and the first three gaps are 0.00154634,
0.00033857 and 0.00104700. Repeating the first gap misplaces
the third and subsequent donors. On 12 of 43 FP64 reflecting frames
the midpoint discrepancy exceeds the continuous one for each statistic.

The separate live **interval** trajectories also depart from a
midpoint layout. In FP64, $d_0/(d_1-d_0)$ ranges from 0.490 to
1.159 on the receding side and 0.250 to 0.991 on the reflecting
side. These measurements use nominal face locations at archive
precision and one state per accepted step. The archive has no
stage face count. Its geometry cannot be substituted into the
sampled replay above.

## Reproduction

Use the CUDA support files and adjacent Maple 92 and 94 reports
from the [adaptive replay](crk-adaptive-replay.md), and the
[dense interval exports](crk-live.md). The spacing report joins
the recorded count branch and its separately evaluated unit-load
projection by frame, time and face. The projection is a diagnostic
on that frozen frame. It is not the actual instantaneous Riemann force.

```bash
set -eo pipefail
in=results/crk-continuation-20261221
out=results/crk-rest-20261222
mkdir -p "$out"
for file in "$in"/support-*-cuda.json "$in"/dense32.json; do
    name=$(basename "$file" .json)
    CRK_SUPPORT="$file" bash maple/verify_scripts.sh 99_crk_moving_defect > "$out/verified-$name-99.log"
    python scripts/report_crk_spacing.py "$file" > "$out/check-$name.csv"
done
for folder in results/crk-live-20261221/dense-*/; do
    python scripts/report_crk_spacing.py "$folder" > "$out/check-$(basename "$folder").csv"
done
```

The [spacing report](../../scripts/report_crk_spacing.py) shares the
live archive completeness check with the existing budget report.
Core and warpSPH supply the neighbour sums, face state and case
exports. No comparison of these clipped measures against the saved
mirror or joint spacing bound was found there or in warpSPHPlotting.

## Can another spacing and offset remove the impact discrepancy?

At the first recorded time at or beyond $t=0.32$ on these shock
exports, consider just the two gas queries closest to the reflecting
face. Allow **any** first depth $a\ge0$ and spacing $b>0$, common
to both queries, with one unit of number weight per site $a+jb$.
Minimize the largest of the four normalized errors (two counts and
two gradient norms). Its infimum is **above 1.25% and below 1.45%**
for both CUDA precisions. The lower bound also applies when all
incident queries must be matched. The upper bound concerns only
the first two.

[Maple 100](../../maple/100_crk_spacing_bound.mpl) recomputes both
the gas and reflected targets from the exact binary positions and
supports. This removes all Warp summation roundoff from the question.
Let $R=\max_{i=0,1}(H_i-d_i)$. For $a\ge R$ the first missing count
is zero and the first error already exceeds the bound. For $b\ge R$
only the first site can matter, which is included at $b=R$. Thus the
closed square $[0,R]^2$ covers every relevant positive spacing.
Both support caps fit inside the registered solid depth.

For each rectangle, bound $q=(d_i+a+jb)/H_i$ at its two extreme
corners, clipping at the rim. Monotonicity bounds the B7 count.
For the dimensionless gradient norm $h(q)=-C_1 b_7'(q)$ on $q\ge0$,
the Bernstein coefficients of $-C_1 b_7'''$ on each knot panel
bound $|h''|$ by $M=250.10416\ldots$ throughout the support.
The B7 derivatives agree through the knots. On $[l,r]$ the secant
interpolation error is at most $M(r-l)^2/8$. Enlarge the range
of the endpoint values by this amount and intersect with the
nonnegative axis. Sum these enclosures by donor. A partial sum can
exclude a rectangle by excess alone. A deficit can exclude it only
when the nearest possible next site is already outside support.
This also covers arbitrarily small positive spacing.

Bisect both parameter intervals whenever the enclosure still
overlaps all four target bands. The proof fails on any unresolved
rectangle. In each precision 100 excluded rectangles cover the
square at tolerance $1/80$. As a check on the bounds, direct sums
at $a=0.000225$, $b=0.001145$ give 1.4433% in FP64 and 1.4429%
in FP32. At that attained error the enclosure must retain the point.
These values bracket the best two-query error without fitting a wall
law. No result here bounds the pressure error or rules out nonuniform
measures.

```bash
for file in "$in"/support-shockReflection-*-cuda.json "$in"/dense32.json; do
    name=$(basename "$file" .json)
    CRK_SUPPORT="$file" bash maple/verify_scripts.sh 100_crk_spacing_bound > "$out/$name-100.log"
done
```
