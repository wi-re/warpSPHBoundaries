# Triangle first moments of the fifth-power kernels

The original FP32 matrix first failed on the exterior triangle at degree one.
For the positive y moment, the angular formulation produced
`4.544483189761195e-8` against `4.544275148606207e-8`, a relative error
of `4.57809e-5`. Running its isolated scalar on Warp CPU reproduces the
archived CUDA value. The published exterior relative budget is `1e-5`.
[Original weighted matrix](../../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-power5-terms-20261119/reports/fluxbridge-power5-final-fp32-cuda.json)

Write `y=(z-x)/h`, `r=|y|`, and `f(r)=(1-r)^20 (1+4r)^5` on the unit disk,
with zero extension outside. Its radial tail is

```
Q(r) = integral from r to 1 of u f(u) du
∂Q/∂y_j = −y_j f(r).
```

The last equality extends continuously to the origin. Integrating the
gradient over a triangle gives a vector first moment using one scalar trace
per edge,

```
(Mx, My) = −C^5 sum_edges n integral_edge Q(|y|) ds.
```

Here `n` is the exterior unit normal. The trace on the support circle is zero
because `Q(1)=0`. The identity works when the query is inside, outside or on
the boundary. A full support disk has zero vector first moment by symmetry.
A clockwise input reverses the edge normal and orientation together. The
private primitive returns this normalized pair. The public physical request
applies `h^-7` once in two dimensions.

The kernel reuses the exact Bernstein integral for `Q` and the analytic
positive line primitives used for the other fifth-power terms. The radial
polynomial supplied to the line primitive is `r Q(r)`, degree 28. Integrating
the degree-26 function `r f(r)` backwards in Bernstein form gives nonnegative
coefficients directly. The tail vanishes to order 21 at support. Both Cartesian
components multiply the same trace by the two components of the edge normal.
There is no tangential polynomial moment or angular lower-weight subtraction.

Each of three edges is clipped once. A prefix interval evaluates two endpoints.
A same-side support-tail interval evaluates two remaining tails. A crossing
interval can additionally use the complete half-chord. The Bernstein degree is
fixed at 28. An endpoint's Pearson seed uses the existing bounded recurrence
(256 / 640 maximum terms for the FP32 / FP64 regular series, or 36 / 64 for its
small-parameter continuation). The positive support-tail series has caps of
256 / 576. These are stopping guards, and an exhausted bound yields invalid
output. The recurrences run once per endpoint and are shared by both axes.
No runtime profile tables, per-interaction scratch, quadrature, paired
arithmetic or promotion are used.

The C2 y-moment result on the original exterior case is
`4.544281750895607e-8` on Warp CPU in FP32, relative error `1.45288e-6`.
Independent polar area references check both components on all 13 existing
geometries at supports 1 and 0.7, including both input windings. A horizontal
exterior wall has exactly zero x moment by symmetry. All other exterior
components use the original relative budget.

## Measured C2 first-moment pair

The public triangle action returns both components. On 1,048,576 live CUDA
pairs the caller received the two outputs per query in four launches. It
retained zero per-pair results or analytic workspace and made zero warmed
allocations. The C2/P1 scalar request also passes direct, mixed, reordered
and repeated output tests. The exterior relative error over both components
and all published exterior cases was at most `5.51e-6` CPU and `2.82e-6`
CUDA for FP32 and `3.79e-15` on each device for FP64.

| Device | Precision | Live pairs | Preparation ms | Action ms | Action M pairs/s | Complete M pairs/s |
|---|---|---:|---:|---:|---:|---:|
| CPU | FP32 | 32,768 | 6.305 | 36.438 | 0.899 | 0.763 |
| CPU | FP64 | 32,768 | 6.524 | 57.277 | 0.572 | 0.512 |
| CUDA | FP32 | 1,048,576 | 1.317 | 0.723 | 1450.969 | 519.472 |
| CUDA | FP64 | 1,048,576 | 1.470 | 33.961 | 30.875 | 31.094 |

The CPU action costs 1.11 µs/pair FP32 and 1.75 µs/pair FP64 on this workload.
Both rates are below one million/s. Each edge evaluates the positive line
recurrence on a single Warp CPU worker per query. CUDA uses 96 / 170 registers
per thread for FP32 / FP64, with zero compiler-reported local bytes. Achieved
occupancy and hardware spill traffic were unavailable. The complete and
action columns use separately measured medians.

Isolating the exterior geometry that originally failed, the CUDA tail trace
produced 1,264.1 M pairs/s FP32 and 17.12 M pairs/s FP64. The rejected angular
control used the same loads and outputs and gave 603.6 and 7.56 M pairs/s. Its
FP32 value fails the exterior accuracy budget. These results cover the two C2
linear scalar weights. Higher weights and weighted derivatives need their own
identities and qualification.
[Exact sources, per-component errors and scaling sweeps](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-c2-first-moments-20261123/README.md)

## Wendland C4

Substituting `f(r) = (1-r)^30 (1+6r+35r²/3)^5` gives the two C4 first
moments using the same edge identity and the same physical scale `h^-7`.
The tail now vanishes to order 31 at support, and `r Q(r)` has degree 43.
The exact profile coefficients are compiler constants. Neither the degree
change nor returning both axes adds a global work buffer.

The old angular FP32 exterior y moment had relative error `9.23e-5`.
Across 13 geometries and both support scales, the largest exterior relative
error with the new trace is `7.19e-6` on Warp CPU and `3.79e-6` on CUDA
for FP32, and `5.19e-15` on either device for FP64. Both triangle windings
pass. Public raw, field and coefficient-load actions retain zero analytic
workspace and zero pair weights. At 1,048,576 pairs their CUDA rates were
1,003 / 926 / 895 M pairs/s FP32 and 20.56 / 20.51 / 20.47 M pairs/s FP64.
Warp CPU at 16,384 pairs reached 0.530 / 0.527 / 0.527 M pairs/s FP32 and
0.366 / 0.365 / 0.365 M pairs/s FP64. The single-worker analytic edge
recurrence accounts for nearly all the warmed CPU action time.

CUDA reported zero thread-local bytes for FP32. In FP64 the three action
kernels reached 255 registers per thread and used 24 / 24 / 8 thread-local
bytes. Actual spill traffic and occupancy were unavailable. This extension
qualifies the C4 linear scalar weights on triangles. Higher weights and
weighted derivatives still reject before compilation.
[Exact sources, accuracy inventory, angular control and scale sweeps](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-c4-first-moments-20261123/README.md)

## Wendland C6

For `f(r)=(1−r)^40(1+8r+25r²+32r³)^5`, the tail vanishes to order 41
and `r Q(r)` has degree 58. The same scalar edge trace produces both axes.
The original exterior FP32 y weight had relative error `1.598e−4` at unit
support. Both CPU and CUDA now return `1.261993114e−11` against the independent
area reference `1.261989909e−11`, a relative error of `2.54e−6`.
Across both support scales the largest exterior relative error in FP32 is
`9.889e−6` on CPU (rotated exterior y at `h=0.7`) and `5.570e−6` on CUDA.
The FP64 maxima are `8.11e−15` and `7.97e−15`. Both input windings pass.

| Device and batch | Precision | Raw x/y | Field | Coefficient loads |
|---|---|---:|---:|---:|
| CPU, 16,384 pairs | FP32 | 0.333 | 0.331 | 0.332 |
| CPU, 16,384 pairs | FP64 | 0.240 | 0.239 | 0.236 |
| CUDA, 1,048,576 pairs | FP32 | 568.8 | 534.7 | 532.8 |
| CUDA, 1,048,576 pairs | FP64 | 16.71 | 16.61 | 16.62 |

Rates are millions of live query–triangle pairs per second. The actions take
4 / 6 / 8 launches, retain zero pair results and analytic workspace, and make
zero warmed allocations. The single-worker analytic edge recurrence dominates
the Warp CPU times. The measured CUDA actions use zero compiler-local
bytes in FP32 and in the pure FP64 first-moment driver-JIT PTX path.
The FP64 O2 modules use 218 / 218 / 216 registers per thread for raw,
field and load actions. Bound raw and caller-owned pair evaluation use
218 and 206 registers, respectively, and zero local bytes. The earlier
FP64 O3 modules used 24 local bytes in each of these five routes.
The caller-owned pair output occupies 16 bytes per interaction.
An explicit transpose request for the pure direct bundle does not create
a retained pair cache. Explicit compiler settings and mixed bundles
retain inherited options. Achieved occupancy and spill traffic were unavailable.
The public C6 first moments keep their physical `h^-7` scale in bundles with
the unweighted powered gradient, whose scale is `h^-9`. Higher weighted moments
and weighted derivatives remain outside this
triangle specialization.
[Measured source and per-component errors](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-c6-first-moments-20261123/README.md) · [C6 FP64 compiler and scaling replay](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-c6-p1-ptx-o2-20261124/README.md)

## Cubic spline

The physical normalization is unchanged. In unit-support coordinates the
unnormalized kernel is `B(r) = 1/2 − 3 r² + 3 r³` for `r < k=1/2` and
`B(r) = (1−r)³` from the knot to support. Write `Q(r) = ∫ᵣ¹ u B(u)⁵ du`.
The outer primitive with `d = 1−r` is

    Q_outer(r) = d¹⁶ (1/16 − d/17).

On the inner chart use `v=r/k` and the degree-15 positive Bernstein profile
`F(v)=B(k v)⁵`. The full remaining mass is

    Q_inner(r) = k² ∫ᵥ¹ t F(t) dt + Q_outer(k).

The second term supplies the outer-annulus mass on every inner interval. Both
pieces agree at the knot. The degree-18 Bernstein trace integrates the
appropriate radius times this mass on each chord interval. Only intervals on
the inner chart change length units, so their trace is multiplied by `k`.
When an outer endpoint is an authored vertex, the support deficit is formed
from its physical offset before dividing by support. In particular, for
`x=max(|y₀|,|y₁|)` and `b=min(|y₀|,|y₁|)`, the numerator is
`((h−x)/h)(1+x/h)−(b/h)²`. This keeps the support subtraction in physical
units while the products stay normalized. Its denominator is
`1+sqrt((x/h)²+(b/h)²)`. The knot supplies deficit
`1/2` and the support supplies zero. This avoids amplification of a rounded
tangent projection in the high power of the deficit on an exterior sliver.

The direct request shares each edge trace between x and y and applies
`h^-7` for the raw integral, live element-constant field action and
physical coefficient transpose. Mixed bundles use the same powered
primitive with the ordinary bundle's workspace. Both windings, support
scaling, a knot-crossing triangle, and a thin exterior sliver have independent
polar area controls with refined radial and angular clipping at the knot.
All 120 component checks per precision and device pass. The largest FP32
exterior relative error is `7.282e−6` on CPU and `5.308e−6` on CUDA.
The FP64 exterior maximum is `6.346e−15` on both devices.

| Device | Precision | Live pairs | Raw M pairs/s | Field M pairs/s | Coefficient-load M pairs/s |
|---|---|---:|---:|---:|---:|
| CPU | FP32 | 16,384 | 0.624 | 0.620 | 0.621 |
| CPU | FP64 | 16,384 | 0.296 | 0.303 | 0.304 |
| CUDA | FP32 | 1,048,576 | 1,056 | 953 | 928 |
| CUDA | FP64 | 1,048,576 | 17.85 | 17.57 | 17.53 |

The CPU rates are below one million pairs/s. The analytic edge recurrence
dominates the warmed single-worker CPU action. CUDA complete rates with Core
preparation and search are 458/460/425 M pairs/s in FP32 and 18.81/18.82/18.72
M pairs/s in FP64. Raw, field and coefficient loads take 4, 6 and 8 launches
respectively. All three direct actions retain zero pair results and zero
analytic workspace and perform zero warmed allocations. At one million pairs
the CUDA pool's used peak stayed at its pre-action footprint in each run.
The largest was 411,831,331 bytes for FP64 coefficient loads, including
adjacency, typed geometry, query and caller storage. The three integration
kernels use 113/110/96 FP32 registers and 190/200/176 FP64 registers per
thread with zero compiler-local bytes. Achieved occupancy and spill traffic
remain unavailable. The device's scalar FP64 peak is 1/64 of its FP32 peak.
[Source, independent errors and full scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-cubic-first-moments-20261123/README.md)
