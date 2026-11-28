# Disc occupancy for the Wendland C2 kernel

The first disc consumer requests `Request((0,0))`, the solid contribution to
summation density before multiplication by rest density or wall packing. For one
solid circular disc, write `R = physical_radius / h` and `D = |centre-query| / h`,
with finite positive physical radius and support. Both lengths are expressed in
support units below. The integral is dimensionless because the physical area
factor cancels the kernel's inverse-area normalization. This scalar is invariant
under common translation, rotation and scaling of both lengths and the geometry.

## Regular flux on the two arcs

Let `w(r) = (7/π)(1-r)^4(1+4r)` on the unit support and
`M(r) = ∫₀ʳ t w(t) dt`. Working only inside the intersection of the two discs,
the vector field `y M(|y|)/|y|²` has divergence `w` and tends to zero at the query.
Here `y` is measured from the query. The divergence theorem gives the requested
mass as its outward flux along the solid-circle arc and the support-circle arc.

| Domain | Result or integration range |
|---|---|
| `D >= R+1` | Zero, including external tangency. |
| `R >= D+1` | One, including internal tangency of the support. |
| `D = 0, R < 1` | `2π M(R)`, with no axis direction required. |
| `0 < D, D+R <= 1` | Entire solid boundary. Set `φ = π, θ = 0`. |
| Remaining clipped lens | Half angles `cos φ = (D²+R²−1)/(2DR)`, `cos θ = (1+D²−R²)/(2D)`. |

Measure the solid-circle angle `u` starting at its nearest point to the query.
Define `A=D²+R²`, `B=2DR` and `r²=A−B cos u`. The normal flux numerator
is `(r²+R²−D²)/2` per unit angle. The support-circle arc contributes `θ/π`
because `M(1)=1/(2π)`. Expanding `w = (7/π) Σ cₖ rᵏ` gives the finite identity

$$
 \lambda=\frac{\theta}{\pi}+\frac{7}{\pi}
 \sum_{k=0}^5\frac{c_k}{k+2}
 [J_{k+2}+(R^2-D^2)J_k],\qquad
 J_k=\int_0^\phi (A-B\cos u)^{k/2}\,du ,
$$

where `c=(1,0,−10,20,−15,4)`. At `D=R` the same curve passes through the
query, and the regular flux has a finite limit there. For example, a particle
on the surface of a disc of radius `h` sees occupancy **0.4464902482402655**.
Using one half here would give the flat-wall value and miss the curvature.

## Finite scalar reference and conditioning

Start with `J₀=φ`. For `g=|D−R|>0`, the substitutions `v=u/2` and
`m=−2B/g²` yield `J₁=2g E(φ/2 | m)` and `J₋₁=2F(φ/2 | m)/g`,
where F and E use the Legendre **parameter** m. Integrating the derivative of
`sin(u) r(u)^k` gives

$$
 (k+2)J_{k+2}=2(k+1)A J_k+k(B^2-A^2)J_{k-2}
               -2 B\sin\phi\,r(\phi)^k.
$$

Only six recurrence steps are needed. Omit the lower term for `k=0`. At
`D=R`, use `J₁=4R(1−cos(φ/2))` and omit the zero-coefficient lower term
for `k=1`. This evaluates the on-surface integral directly.

The test uses 100-decimal-digit arithmetic and compares against the independent
radial-shell integration in the existing frozen fixture. All 25 C2 cases pass
an absolute error threshold of `1e-55`. They include a centred disc, a disc
contained by the support, a partially clipped lens, exact surface and tangent
positions, full support and exterior positions. Run with
`python -m pytest -q tests/fluxbridge/test_disc_scalar_derivation.py`.
[CPU derivation check](../../tests/fluxbridge/test_disc_scalar_derivation.py)
and [frozen 70-digit controls](../../tests/fixtures/fluxbridge-diskbox-v1.json).

The recurrence subtracts terms proportional to `A Jₖ` and `B sin φ`
when the cap angle is small. At `R=2, D=2.2` replaying the formula with
mpmath's 24-bit significand gives scaled error `5.77e-4` against the
`1e-5` FP32 gate. This is an arithmetic conditioning diagnostic. mpmath
does its own special-function evaluation and the check does not measure Warp
hardware arithmetic. An implementation needs a well-conditioned expression
for the short arc and a measured selected-type evaluation for its special
functions. The known half-jump of the historical singular surface-flux reference
and its fitted profile tables are described in the [previous derivation](disk-element.md).

## Short-arc reformulation checked in ordinary machine precision

For a clipped lens set `s=4DR`, `g=|D−R|`,
`x=√s sin(u/2)`, `Z=√((1−g)(1+g))` and `η=Z²/s`. The endpoint has
`r=1`. The arc measure becomes
`du=(2/√s)(1−x²/s)^(−1/2) dx` and `r²=g²+x²`. The diagnostic uses this
form for η ≤ 3/8 and g² ≤ s. It expands only the analytic Jacobian, with
binomial coefficients starting at one and multiplier `(2j+1)/(2j+2)`.
Write `I(j,k)=∫₀ᶻ (x²/s)^j r^k dx`. Each coefficient then uses

    I(j,0)  = Z η^j / (2j+1)
    I(0,-1) = asinh(Z/g)
    I(j,-1) = [(Z/s) η^(j-1) − (2j−1)(g²/s) I(j−1,-1)] / (2j)
    I(j,k)  = [Z η^j + k g² I(j,k−2)] / (2j+k+1), k ≥ 1.

These follow by differentiating `x^(2j+1) r^k` and, for `k=−1`,
`x^(2j−1) r`. At `g=0` the lower seed for the odd chain has zero
multiplier and is omitted. The positive-order updates add terms. The
propagated coefficient in the `k=−1` recurrence has magnitude less than one
under the stated branch condition. For n retained terms the absolute
Jacobian-factor truncation error is at most `η^n/(1−η)` throughout the arc.
On this branch the corresponding mass error from truncation alone is bounded
by `(7/π)(√η+√2)η^n/(1−η)`, using `M(r)/r² ≤ 7/(2π)`,
`Z ≤ 1` and `(R+D)/√s ≤ √2`. Floating-point roundoff is assessed separately.

The diagnostic uses 22/46 maximum terms in FP32/FP64, with early termination
after the included geometric power falls below 1e−9/1e−18. It forms the two
lens angles with `atan2` on factored triangle lengths and computes
`R²−D²=(R−D)(R+D)`. Longer arcs use the first recurrence with F and E from
a shared Carlson RF/RD duplication using typed scalars and a quadratic terminal
expansion. On the frozen cases, the short branch took 3–22/5–44 terms and the
elliptic branch took 6–7/9–14 duplications respectively. These are CPU
diagnostic operation counts. Cases near the short-arc branch threshold
require the most geometric terms. Their Warp execution cost remains open.

| CPU scalar check | FP32 max scaled error | FP64 max scaled error |
|---|---:|---:|
| 25 frozen independent volume integrals | 2.79e−6 | 2.85e−15 |
| 83 additional centre/radius combinations against the high-precision arc identity | 1.78e−6 | 3.52e−15 |

The independent controls retain their original decimal coordinates. The 83
additional comparisons use the actual machine-rounded centre distances in the
reference and cover radii from 0.125 to 16 supports. This first diagnostic uses
NumPy FP32/FP64 on CPU outside the runtime.

## Earlier regular-flux tangent failure

The earlier regular-flux primitive passed the original 108 controls in FP32 and FP64 on CPU
and CUDA. A separate test of the physical range samples 193 centre/radius
pairs per precision and device. It integrates the nonnegative kernel on radial
shells clipped by the disc using independent quadrature at 128 and 256 nodes.

| Device | Precision | Max scaled error | Negative occupancies | Occupancies above one |
|---|---|---:|---:|---:|
| CPU | FP32 | 5.77e−6 | 14 | 8 |
| CUDA | FP32 | 3.05e−6 | 16 | 9 |
| CPU | FP64 | 7.83e−15 | 0 | 0 |
| CUDA | FP64 | 4.35e−15 | 0 | 0 |

For a disc of radius `R=0.25` at `D=1.2000000476837158`, the overlap is
about 5% of one support length. The independent mass is `6.97587012e−8`.
FP32 returned `−9.43894179e−7` on CPU and `−5.45466492e−7` on CUDA. Near
internal tangency the opposite failure also occurs, for example CUDA returns
`1.00000262` for a unit disc with `D=0.00999999` and reference
`0.9999999997645`. Both fail physical range despite meeting the scaled-error
budget. These results motivated the support-anchored formula below.

The regular flux combines the occupied support arc with signed terms from
the solid arc. As the lens shrinks, the mass is much smaller than these fluxes.
One candidate for exterior queries is a support-anchored flux
`−y Q(r)/r²` with `Q(r)=∫ᵣ¹ t w(t) dt`. This flux vanishes on the support
arc. The substitution `z=1−r` gives the exact tail
`Q=(7/π) z⁵ (1−3z/2+4z²/7)`. The support-anchored implementation below integrates this tail on the solid arc and checks both types of tangency.

The warmed primitive reads a radius and distance and writes one mass per
pair. Uniformly shuffled inputs use 76 nontrivial clipped configurations.
At 65,536 pairs Warp CPU reached 12.65 M pairs/s FP32 and 6.31 M pairs/s
FP64. At 1,048,576 pairs CUDA reached 9,607 M pairs/s FP32 and 142.7 M pairs/s
FP64. Each action uses one launch and zero global analytic workspace. CUDA
reported 53 / 80 registers and 32 / 40 local bytes per thread for FP32 / FP64.
Actual spill traffic and occupancy were unavailable. Timing excludes finding
candidate discs, computing centre distances, and field or material assembly.
[Reproducible driver](../../scripts/bench/fluxbridge_disc_scalar.py) and
[sources, per-case errors and scaling sweeps](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-c2-private-20261123/README.md).

## Connection to A3

The public scalar uses typed centre/radius data, Core overlap search and
the input row as the disc identity. Polynomial
coefficients live in body-local Cartesian coordinates. Per-disc sums preserve
separate material identities where discs overlap. The generic weighted moments,
higher kernel derivatives, cubic-knot splits and specialized viscosity/tensile terms
still need analytic feasibility and cost checks, including the circular frames
consumed by no-slip models. The public scalar and search are described in the [frontend contract](../fluxbridge-frontend.md). [A3 requirements](../../parked/plan-fluxbridge-analytic.md#a3-2d-discs).

## Support-anchored flux for grazing discs

The support circle contributes zero to the flux of `−y Q(r)/r²`. If the query
lies in the solid disc, the field's singularity contributes one unit of mass.
With `g=|D−R|`, `T=(1−g)(1+g)`, `v=1−r²` and `κ=R²−D²`, the occupancy is

    1[D<R] − (7/π) ∫₀^φ (r²+κ) C(v) du,
    C(v) = (π/7) Q(sqrt(1−v))/(1−v).

The angular origin is the closest point on the solid circle. Write
`z=v/T=1−k sin²(u/2)` with `k=4DR/T`. For each monomial of the Taylor series
of C, use `Iₙ=∫₀^φ zⁿ du` and integrate the flux factor as

    ∫ (r²+κ) zⁿ du = (±2Rg) Iₙ + T(Iₙ−Iₙ₊₁).

The plus sign is for an interior query. This evaluates the small flux directly
and preserves the small curvature numerator without subtracting squared radii.
The first nonzero coefficient of C is at degree five. The analytic coefficients
are generated once with exact rational arithmetic as compiler constants. There
is no quadrature, retained profile array, or per-interaction workspace.

The three-term recurrence follows by differentiating
`zⁿ sqrt((1−z)(z+k−1))`. For `k<2` use the forward form

    (n+1) Iₙ₊₁ = (n+1/2)(2−k) Iₙ + n(k−1) Iₙ₋₁.

A whole solid arc starts with `I₀=π, I₁=(1−k/2)π`. A clipped arc starts
with `I₀=2 atan2(1,sqrt(k−1)), I₁=(1−k/2)I₀+sqrt(k−1)`. For `k≥2` the
backward form has nonnegative multipliers. Let `η=1/k`. The two top seeds are

    Iₙ/√η = Beta(n+1,1/2) ₂F₁(1/2,1/2; n+3/2; η).

Only those two seeds need a series. The term ratio is
`η(j+1/2)²/((j+1)(j+n+3/2))`, bounded by 1/2. Subsequent angular integrals
use one recurrence step per coefficient. FP32 uses 8 seed updates and 56
polynomial degrees for g ≥ 0.5. FP64 uses 18 and 40 for g ≥ 0.75. Coefficients
of C lie between zero and 1/14. This follows from positivity of the series of
`d[(1−r)⁴(1+4r)]/dv=10(1−sqrt(1−v))³` and `(π/7)Q(0)=1/14`.
The omitted series after degree N is bounded pointwise by
`v^(N+1)/(14(1−v))`. That bound covers truncation before angular contraction.
Finite precision, including signed contraction, is checked separately.

A concentric disc has an elementary tail, `1−2π Q(R)`, with no angular
recurrence. A thin missing mass below half a unit in the last place can round
to occupancy one in the selected type.

## Current accuracy and cost

The 193 radius/distance controls per device and precision all give occupancies
in [0,1]. At R/h=0.25 and D/h=1.2000000476837158 the earlier CUDA FP32 value
was −5.45e−7. The new CUDA FP32 result is +6.97588334e−8. The independent overlap mass is +6.97587012e−8.

A separate exterior sweep used 201 offsets at each of ten radii (2,010 inputs
per precision and device). The references integrate nonnegative radial shells,
independently of both flux formulas. The errors below use the selected input
coordinates. The scaled denominator is 1+|reference|. Relative errors divide
by the nonzero reference mass and exclude exact tangency.

| Device | Precision | Maximum scaled error | Maximum relative error inside the support-anchored branch | Maximum relative error across both branches | Mixed primitive M pairs/s |
|---|---|---:|---:|---:|---:|
| CPU | FP32 | 6.01e−6 | 3.21e−6 | 1.97e−4 | 9.03 |
| CPU | FP64 | 1.35e−14 | 9.49e−14 | 1.09e−11 | 6.37 |
| CUDA | FP32 | 4.29e−6 | 3.07e−6 | 9.24e−5 | 8,281 |
| CUDA | FP64 | 1.53e−14 | 9.49e−14 | 9.48e−12 | 125.5 |

The regular-flux branch accounts for the largest FP32 relative errors. At radius
0.5h and distance 0.995000005h CPU returned 0.019555286; the reference is
0.019559125. All exterior scan results are in [0,1]. Timing uses the same 76
mixed clipped configurations and batch sizes as the preceding baseline and
excludes search and assembly. When all pairs have |D−R| between 0.90 and
0.995, CUDA reaches 28,694/882 M pairs/s and CPU reaches 6.75/8.07 M pairs/s
in FP32/FP64. These runs time only nontrivial clipped arcs. CUDA used 53/80 registers and 32/40 compiler-local
bytes per FP32/FP64 thread; all analytic state is interaction-local.
[Exact sources, per-case errors and matched timings](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-c2-support-tail-20261123/README.md)

## Moderate exterior overlap

For exterior FP32 distances with `0.37 ≤ g < 0.5`, evaluate the same
support-anchored identity to degree 88. The grazing and FP64 charts keep
their original degrees and thresholds. In the new band `v ≤ 0.8631`, so the
pointwise omitted-series bound on `C(v)` is `1.064e−6` before angular
contraction. The two upper recurrence seeds still share eight series updates.
The recurrence uses interaction-local scalar state.

The regular chart now derives sine and cosine of the half angle directly
from the two clipped chord lengths, `Z/√(4DR)` and
`√((D+R−1)(D+R+1))/√(4DR)`, with limits 1 and 0 on a full arc. The flux
factor is twice the product of the chord lengths. This eliminates the
device trigonometric range reduction for these sines and cosines. Typed
fused multiply-add contracts the signed flux recurrence and final sum.
CUDA reports zero physical precision conversions and zero local bytes,
with 50 and 80 registers per FP32 and FP64 thread. Achieved occupancy and
executed traffic remain unavailable.

The independent scan used 193 range controls and 2,010 exterior offsets per
device and precision. Every value is in [0,1] and passes the original scaled
budget. The FP32 scan results are:

| Device | Max scaled error | Max relative error in new band | Max exterior relative error |
|---|---:|---:|---:|
| CPU | 8.13e−6 | 5.10e−6 | 3.70e−5 |
| CUDA | 8.15e−6 | 6.20e−6 | 5.20e−5 |

The frozen CPU lens `R=0.5, D=0.995000005` now has relative error
`2.22e−6`. The frozen CUDA lens `R=0.5, D=0.904999971` has relative error
`2.43e−6`. The remaining FP32 relative exceedances all occur with
`g<0.37` on the regular chart. The largest occurs at `R=.75, D=.86` on
CPU and `R=.5, D=.775` on CUDA. The subsequent continuation below closes
these witnesses. The FP64 exterior relative maxima are `7.80e−12` on CPU and
`9.41e−12` on CUDA.

| Device | Precision | Live pairs | Mixed M pairs/s | All-grazing M pairs/s |
|---|---|---:|---:|---:|
| CPU | FP32 | 65,536 | 8.93 | 6.63 |
| CPU | FP64 | 65,536 | 6.55 | 7.93 |
| CUDA | FP32 | 1,048,576 | 7,633 | 25,481 |
| CUDA | FP64 | 1,048,576 | 115.1 | 801.0 |

These are private scalar costs on a matched clipped workload. Compared with
the preceding CUDA version the mixed rate fell from 8,342/125.6 M pairs/s
FP32/FP64 while compiler-local bytes fell from 32/40 to zero. The disc
geometry frontend and typed search remain at the A3 gate.
[Sources, scans and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-c2-moderate-overlap-20261123/README.md)

## Exterior pole continuation

Let `a_n` be the coefficients of `C(v)`, which increase to `p=1/14`.
Integrating their limiting pole exactly leaves the following analytic
series with faster-decaying coefficients.

    C(v) = p/(1−v) − Σ(n=0…N) (p−a_n) v^n − R_N(v)
    0 ≤ R_N(v) ≤ (p−a_N) v^(N+1)/(1−v).

The FP32 continuation uses `N=192`, with `p−a_N < 3.34e−6`, and
forms the residual coefficients in exact rational compiler arithmetic. It
shares the two highest arc seeds with the support expansion. For a full
exterior arc the pole contribution vanishes. On a clipped arc, write
`Z²=T`, `F²=(D+R−1)(D+R+1)` and `E=D+R`. The contribution before the
coefficient and mass-normalization factors is

    ∫₀^φ (r²+κ)/r² du = −2 atan2(2R Z F, g F² + E Z²).

This form retains the difference of the two angles directly. At `g=0`
it uses the continuous exterior limit. The forward recurrence evaluates
the moment difference `J_n=I_n−I_(n+1)` directly.

    (n+1) J_n = (k/2) I_n + n(1−k) J_(n−1).

Both factors are nonnegative on the full arc. The support expansion also
uses this formula on full exterior arcs. It extends down to `g=0.31`
with 160 degrees in the new band. Below that band the pole continuation
covers arcs with `T/(4DR)>0.4` where `g≥0.11` or `D+R≥0.9`. The other
regular exterior short arcs use the existing common angular series through
`η≤0.82` and up to 96 terms. All state is interaction-local. The finite
series bounds address truncation, and the probes below measure roundoff.

The shipped private scalar passed 193 range controls and 2,010 original
exterior offsets per type and device. FP32 also passed 18,045 dense and
12,288 seeded held-out exterior cases per device. All additional control
radii lie in `0.125 ≤ R/h ≤ 16`. The FP32 maxima across these exterior
checks were `8.964e−6` on CPU and `9.075e−6` on CUDA. The generated FP32
CUDA kernel uses 48 registers, zero local bytes and zero physical precision
conversions. The table reports the mixed-clipped scalar rates.

| Device | Live pairs | FP32 M pairs/s | FP64 M pairs/s |
|---|---:|---:|---:|
| CPU | 16,384 | 2.60 | 4.43 |
| CPU | 65,536 | 5.04 | 4.42 |
| CUDA | 65,536 | 1,208 | 81.86 |
| CUDA | 262,144 | 2,306 | 111.73 |
| CUDA | 1,048,576 | 3,299 | 125.26 |

The longer recurrence lowers the largest-batch mixed FP32 CUDA rate from
7,633 to 3,299 M pairs/s and meets the broader exterior accuracy gate.
The largest all-grazing CPU rates are 4.75/5.47 M pairs/s in FP32/FP64.
On CUDA they are 25,110/854.87 M pairs/s, with zero local bytes.
These rates time the internal primitive with radius and centre distance already supplied.
[Source-pinned exact-pole evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-c2-exact-pole-20261123/README.md)

## Public Cartesian input and the exterior cap

The public input is a centre, query, radius `r` and support `h` in physical
coordinates. Rounding the centre distance `d` first can erase part of a thin
overlap. For a translated, oblique FP32 case with `h=.75` and `r=12`, the
normalized-distance route produced 4.96238e−13 against the independent shell
integral 4.96704e−13, a relative error of 9.38e−4.

For the outer half of the exterior FP32 support, compute the normalized depth
directly as `((r+h)² − |q−c|²) / (h (r+h+d))`. The denominator is
well-conditioned. For the numerator use the quadratic circle equation in a
local Cartesian cell. In binary cell units let `L, X, Y` be the nearest
lattice coordinates to the reach `r+h` and displacement `q−c`.
Their squared integer values are exactly representable in FP32.
Evaluate the circle power at the vertex, `L²−X²−Y²`, then add the linear
and quadratic contributions of the physical offsets from that vertex with
FP32 fused multiply-adds. The cell width is a power of two near 1/256 of
the larger input length. This scaling keeps both the lattice coordinates
and the local polynomial small. The calculation uses scalar registers and
the same analytic support-anchored tail. The public result sums masses in
disc-row order. Search includes the enclosing-disc case and excludes exact
external tangency. All 120 translated oblique cases passed on CPU and CUDA
in both precisions. Worst FP32 relative errors were 7.02e−6 and 7.10e−6.
[Public regressions](../../tests/fluxbridge/test_disc_frontend.py) · [Cartesian overlap checks](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-physical-overlap-20261124/README.md)

### Public occupancy throughput

Rates are millions of **live query–disc interactions per second**, FP32/FP64.
Mass reuses adjacency. The middle timing refreshes query adjacency before
evaluating mass. The final timing also rebuilds the Core particle hash.
The CUDA runs are the largest of three sizes on an RTX PRO 6000 Blackwell.

| Device and layout | Queries | Live interactions | Mass | Adjacency and mass | Core, adjacency and mass |
|---|---:|---:|---:|---:|---:|
| CPU sparse | 65,536 | 4,096 | 3.02 / 2.70 | 0.91 / 0.89 | 0.35 / 0.34 |
| CPU many discs | 65,536 | 65,536 | 5.57 / 4.40 | 3.01 / 2.64 | 2.29 / 2.05 |
| CUDA sparse | 1,048,576 | 65,536 | 351.40 / 46.16 | 135.55 / 35.24 | 61.37 / 26.89 |
| CUDA many discs | 1,048,576 | 1,048,576 | 3,481.49 / 200.06 | 608.45 / 127.84 | 455.14 / 119.43 |

On the sparse layouts only one interaction is live per 16 queries on average.
The Core rebuild and adjacency update process the whole particle population,
which accounts for the sub-million sparse CPU rates. The analytic action
retains zero per-pair results or workspace. The complete warmed paths
recorded zero allocations. [Per-stage times, scaling, storage and frozen sources](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-frontend-20261124/README.md)

## Unweighted area inside the support

`Request((0,0), profile='support')` returns the physical area shared by each
disc and a particle's circular support, in L². warpSPH's Barecasco count
uses this area for its omnidirectional count. Its directional count uses
[cone gradient and sector area](#barecasco-cone-gradient-and-sector-area).
Support area can be requested alone for any kernel name, or
in the same C2 query reduction as weighted occupancy. Rows sum per disc.

Let r be the disc radius, h the support radius and d the distance between
their centres. The contained area is π times the smaller radius squared.
For a partial lens, the common chord divides the area into two segments.
If α and β are the respective half angles at the disc and support centres,
the area is r² S(α) + h² S(β), with S(t) = t − sin(t) cos(t). Half angles
come from `atan2` of the factored triangle lengths. For example,

    tan²(α/2) = ((r+h−d)(d+h−r)) / ((d+h+r)(d+r−h)).

The same half-angle factors give sin(t) and cos(t) algebraically for the
segment area. The small-angle branch evaluates S using its Taylor polynomial starting at
2t³/3 to preserve the shallow segment. For t < 0.5 the omitted absolute term
is bounded by (2t)¹¹/(2·11!) in FP32 and (2t)¹⁹/(2·19!) in FP64.
The FP32 exterior branch shares the physical circle depth described above
with weighted mass. The mixed action computes that depth once per pair,
accumulates area and occupancy locally, and retains zero analytic pair buffers.
[Public area and lifecycle checks](../../tests/fluxbridge/test_disc_frontend.py)

The independent circular-shell checks cover 2,130 typed inputs per precision
and device, including translated oblique exterior lenses. Mesh checks at two
queries compare against nested 16-, 64- and 256-edge inscribed polygons.
The polygon error decreases with each refinement and is bounded by the area
lost to tessellation.

The many-disc fixture has 65,536 live interactions on CPU and 1,048,576 on CUDA.
Rates are millions of live pairs/s, FP32 / FP64. The complete column includes
rebuilding the Core hash, refreshing adjacency and evaluating the requested outputs.

| Request | CPU prepared | CPU complete | CUDA prepared | CUDA complete |
|---|---:|---:|---:|---:|
| C2 occupancy | 5.53 / 4.41 | 2.34 / 2.08 | 3,515.84 / 200.16 | 354.71 / 119.28 |
| Physical area | 27.08 / 26.68 | 3.45 / 3.50 | 15,647.81 / 3,138.80 | 502.19 / 270.11 |
| Occupancy and area | 4.74 / 4.09 | 2.20 / 1.99 | 3,355.16 / 190.82 | 448.87 / 116.01 |

[Accuracy, sparse and dense scaling, resources and source](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-support-area-20261124/README.md)

## C2 pressure gradient on a resolved disc

Use unweighted `Request((0,0),(0,))` and `Request((0,0),(1,))` to request
query-coordinate gradient components. Their dimension is L⁻¹. Denote the
unit vector from the disc centre to the query by \(\hat e\). As above, \(R\) and
\(D\) are measured in supports. The gradient along \(\hat e\) is

$$
\hat e\cdot\nabla_q\lambda
= -\frac{2R}{h}\int_0^\phi w(r)\cos u\,du
= -\frac{280}{\pi h}D R^2\int_0^\phi(1-r)^3\sin^2 u\,du.
$$

The first expression is the outward boundary flux of \(-W\). Integration
by parts gives the second expression because the endpoint term vanishes at
the support edge and \(w'(r)/r=-140(1-r)^3/\pi\). This writes the result as a
nonnegative magnitude directed toward the centre. A positive mirror-pressure
factor multiplying the negative gradient gives outward acceleration. A
centred query, disjoint support and a support wholly enclosed by a disc give
exact zero gradient. Separate intersecting discs contribute additively.

Let \(g=|D-R|\), \(T=(1-g)(1+g)\) and \(\eta=T/(4DR)\). Every noncentric
partial lens with \(R\ge1\) has \(\eta\le1/2\), since
\(4DR-2T=2(D^2+R^2-1)\). Setting \(x=\sin(u/2)/\sqrt\eta\) gives

$$
\nabla_q\lambda=-\hat e\,\frac{280}{\pi h}T\sqrt{TR/D}
\int_0^1 x^2(1-\sqrt{g^2+Tx^2})^3\sqrt{1-\eta x^2}\,dx.
$$

For \(g\le.6\), expand only the angular square root. For each exponent
\(m=2(j+1)\), compute \(S_m=g^2\int_0^1x^m/r\,dx\) from
`S_m = (g²/T) (1 − (m−1) S_(m−2)) / m` with
`S_0 = g² asinh(sqrt(T)/g) / sqrt(T)`. Set \(S_0=0\) at \(g=0\).
Collecting the radial cubic before rounding gives the moment

$$
\int_0^1x^m(1-r)^3\,dx =
\frac{6+3g^2(m^2+8m+13)}{(m+1)(m+2)(m+3)(m+4)}
-\frac{3(m+4+g^2)}{(m+2)(m+4)}S_m.
$$

This shares one logarithmic seed and uses at most 22/52 angular terms in FP32/FP64.
The first omitted coefficient bounds the remaining analytic angular tail
by its magnitude divided by \(1-\eta\).

For \(g>.6\), factor \((1-r)^3=4-3v-(4-v)\sqrt{1-v}\) with
\(v=T(1-x^2)\). Its series coefficients \(c_n\) start at \(c_3=1/8\),
are nonnegative and decrease with degree. Define
\(J_n=\int_0^1x^2(1-x^2)^n\sqrt{1-\eta x^2}\,dx\).
The substitution \(y=1-x^2\) and differentiation of
\(y^n[(1-y)(1-\eta+\eta y)]^{3/2}\) give

$$
n(1-\eta)J_{n-1}=(n+3/2)(1-2\eta)J_n+(n+3)\eta J_{n+1}.
$$

Two top seeds evaluate \(\tfrac12 B(3/2,n+1)
{}_2F_1(-1/2,3/2;n+5/2;\eta)\) with shared hypergeometric coefficients.
The descending recurrence has nonnegative multipliers. With \(T\le.64\),
the series truncation relative to the leading positive term is bounded by
\(8c_{N+1}T^{N-2}/(1-T)\). Degrees 38/81 give bounds of 8.11e−9 and
1.24e−17 for FP32/FP64. FP32 reuses the physical Cartesian depth for the
grazing exterior chart from mass and area. The public query action retains
zero analytic pair storage and computes only the requested channels.
The resolved chart covers \(1\le R\le16\). The smaller noncentric
gradient uses the continuation below. The existing mass and area
domains apply to those terms in a mixed bundle.

### Physical stencil and polygon comparison

The stencil uses the circle option of `movingObstacle` in warpSPH with
`obstacleSize=.25`, `L=2`, `nx=128`, `n_h=4` and Wendland C2. This gives
`dx=1/64`, `h=1/16`, `R/h=4` and 16 spacings across a radius. The oblique
point `(15,8) dx` is one particle spacing outside the circle. Its physical
reference gradient is `(-13.22977906844454, -7.055882169837088)` and a
constant positive pressure coefficient `-2(.75)/1.25` gives outward
acceleration `(15.87573488213345, 8.467058603804505)`. The independent
oracle integrates the original query gradient over circular shells. The
polygon comparison separately integrates support-clipped straight edges of
the typed inscribed polygon. Its relative mesh error falls from 1.10e−2 at
64 sides to 6.91e−4, 4.32e−5 and 2.70e−6 at 256, 1,024 and 4,096 sides.
The canonical polygon gradient agrees with the independent edge result
within the selected precision budgets. The FP32 canonical mesh comparison
ends at 1,024 sides under the existing minimum edge span of `.01 h`.
The independent 4,096-side result supplies the finer mesh error. The public
circular result has 5.35e−8 FP32 and 3.21e−15 FP64 relative vector error at
the oblique point on both devices. Across 1,799 oblique positions from one
support inside to one support outside resolved discs, the largest scaled
errors were 1.63e−6 and 7.24e−15. At the largest batch the complete gradient
action including Core hash refresh reached 3.01/2.45 M interactions/s
FP32/FP64 on CPU and 600.11/193.26 M interactions/s on CUDA. The corresponding
mixed mass-and-gradient rates were 2.10/1.77 and 522.30/111.42 M/s. These
rates use translated copies of the resolved stencil before pressure assembly.
[Pressure regression](../../tests/fluxbridge/test_disc_gradient.py) ·
[Benchmark driver](../../scripts/bench/fluxbridge_disc_gradient.py) ·
[CPU/CUDA readings and meshes](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-pressure-gradient-20261124/README.md)

### Hydrostatic pressure at a waterline

For a circle crossing the free surface, warpSPH consumes the two gradient
columns and the four components of the first-weighted gradient tensor.
On a 68-particle patch at `R/h=4`, the maximum acceleration discrepancy
against independent circular integrals was 4.57e−6 of gravity in FP32 and
2.90e−14 in FP64 across CPU and CUDA. The existing pressure clamp activated
at eight sites, changing acceleration by up to 2.43 m/s². Replacing the
circle with 32, 128, 512 and 2,048 inscribed edges reduced the FP64 mesh
error from 0.1483 to 0.00926, 0.000579 and 0.0000362 of gravity.
[Pressure action, mesh refinement and source](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-hydrostatic-consumer-20261124/README.md)

## C2 Hessian and the mirror Laplacian

`Request((0,0),(i,j))` returns the symmetric query Hessian in L⁻². The
anisotropic orientation follows the normalized centre-to-query direction
\(e\). Put \(F=(1-r)^3\) and \(A=\sqrt{RT/D}\), with \(T,\eta,x\) from
the gradient derivation. Define the three shared moments

$$
M_j = \int_0^1 \frac{x^j F}{\sqrt{1-\eta x^2}}\,dx \quad(j=0,2),
\qquad J=\int_0^1x^2F\sqrt{1-\eta x^2}\,dx .
$$

The Hessian is the boundary integral of the physical kernel gradient times
outward normal. Along the contributing arc, the radial component of the
normal is \(\cos u\) and the projected chord is \(R-D\cos u\). The trace
\(L\), tangential eigenvalue \(H_t\), and positive gradient magnitude \(G\)
share the same arc geometry and radial cubic.

$$
L=-\frac{280 A}{\pi h^2}\left[(R-D)M_0+\frac{T}{2R}M_2\right],\qquad
H_t=-\frac{280 A}{\pi h^2}\frac{T}{D}J,\qquad
G=\frac{280 A}{\pi h}T J .
$$

The Cartesian Hessian is \(H_t I+(L-2H_t) e e^\intercal\). Axis cross terms
are exact zeros. Disjoint and enclosing supports give zero, and a centred
\(R<1\) disc has Hessian \(-140 R^2(1-R)^3 I/h^2\) even though its gradient
is zero. The resolved noncentric Hessian chart uses \(1\le R\le16\).
Smaller discs use the continuation below.

The near-wall chart shares one logarithmic seed and the collected radial
cubic at consecutive even powers. The two angular binomial sequences
produce \(M_0,M_2\) and \(J\). The grazing chart shares consecutive upper
seeds and walks all three recurrences together. The two inverse-square-root
weights have the scaled depth moments
\(A_{n,j}=\int_0^1 x^{2j}(1-x^2)^n(1-\eta x^2)^{-1/2}\,dx\).
Integration of an endpoint derivative gives

$$
n(1-\eta)A_{n-1,j}=
\left[(n+\tfrac12)(1-2\eta)+j(1-\eta)\right]A_{n,j}
+(n+j+1)\eta A_{n+1,j}.
$$

The gathered gradient/Hessian action shares these moments and the mass,
gradient and Hessian bundle traverses the same query adjacency once. The
local integration state and reduced values do not require pair buffers.

The resolved oblique `movingObstacle` site is the same one used for
pressure. The trace contracts with the actual mirror-viscosity function as
`−2 viscosity packing (Hxx+Hyy) (u−u_wall)/density`. The free-slip form first
projects the relative velocity onto the supplied normal. This supplies the
mirror integral and its physical sign, scaling and damping check. The
turning-normal projected and Morris viscosity laws use their own profiles.
The numerical reference integrates the original radial kernel Hessian on
full and partial circular shells. Independent fluxes on typed inscribed
polygons track mesh error separately from their canonical operator error.
At the oblique point the reference trace is 766.836362583 L⁻², with
relative errors 1.22e−7 FP32 and 3.56e−15 FP64. Across 1,799 oblique sites,
the largest scaled trace errors were 2.41e−6 and 3.59e−14 on both devices.
Near the wall the FP32 Hessian computes the signed depth with the
Cartesian circle residual factored as \((d^2-r^2)/(h(d+r))\) in physical
lengths. This preserves signed depth at large resolved radius/support.
At 4,096 polygon sides the independent mesh error in the Laplacian was
3.88e−7 FP64 and 3.95e−7 for the typed FP32 mesh.
[Disc Hessian regression](../../tests/fluxbridge/test_disc_hessian.py) ·
[CPU/CUDA mirror and scaling evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-mirror-laplacian-20261124/README.md)

## Wide-arc continuation for smaller C2 gradients

The unweighted gradient also covers \(0.125\le R<1\), including discs
wholly inside the support and noncentric clipped arcs. The integration
by parts form remains valid on a complete circle because its endpoint term
vanishes at \(u=\pi\). There is still a zero at the centre.

Set \(A=D^2+R^2\), \(B=2DR\), \(b=B/A\), and let \(U\) be the
largest contributing radius. Narrow arcs reuse the resolved chart. The
FP32 inner radial chart also uses the angular expansion up to \(\eta=.75\)
with its bounded convergence.

For low variation, \(b\le .85\) FP32 or \(b\le .5\) FP64, expand
\((1-\sqrt A\sqrt{1-b\cos u})^3\) about \(b=0\). The support and arc
conditions give \(A\le1\) here. For
\(C_n=\int_0^\phi \cos^n(u)\sin^2(u)\,du\),

$$
C_0=(\phi-\sin\phi\cos\phi)/2,\quad C_1=\sin^3\phi/3,\quad
(n+2)C_n=(n-1)C_{n-2}+\sin^3\phi\cos^{n-1}\phi.
$$

A single loop shares the powers, coefficients and two previous moments.
The analytic sum retains at most degree 86 FP32 or 56 FP64 and stops
when the next variation power is below the selected cutoff.

The broad clipped exterior-depth chart uses moments of
\(y=1-k\sin^2(u/2)\), \(k=4DR/T\), with weight \(\sin^2u\).
The recurrence from the derivative of
\(y^n[(1-y)(y+k-1)]^{3/2}\) is

$$
(n+3)J_{n+1}=(n+3/2)(2-k)J_n+n(k-1)J_{n-1}.
$$

The two seeds come from \(C_0,C_1\). For the remaining broad arcs,
normalize the contributing radii by \(U\) and use
\(\sin^2 u=1-(A-r^2)^2/B^2\). Here \(A,B,r\) in this identity are
normalized by \(U^2,U^2,U\), respectively. The odd terms access the same
coupled Carlson RF/RD duplication used for mass. Substitution of the
finite odd-power recurrence into the radial cubic collects the coefficient
of each seed before rounding. The result covers both complete and clipped
shapes using a finite contraction in the selected scalar type.

For each precision and device, the 4,411-point oblique sweep and 2,048
randomized typed-disc controls gave maximum scaled errors of 7.99e−6 FP32
and 3.67e−14 FP64. The mixed occupancy and gradient action passes the
independent controls alongside the gradient-only action. At ratio .625,
the complete gradient action including Core reaches 3.30/2.31 M pairs/s
on CPU and 645.91/119.40 M pairs/s on CUDA in FP32/FP64. The corresponding
mixed rates are 1.93/1.59 and 452.25/55.99 M pairs/s. The replay of the same
resolved FP32 CUDA workload reports 16–17% lower complete-action rates
than the original resolved-only binary. Both workloads retain zero analytic
pair buffers and zero compiler-reported local bytes.
[Small-disc controls, resolved replay and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-small-gradient-20261124/README.md)

## Wide-arc continuation for smaller C2 Hessians

For \(0.125\le R<1\), recover the trace by integrating
\(F(R-D\cos u)\) with the factor \(-280R/(\pi h^2)\). The tangential
entry uses the same \(\sin^2 u\) moment as the gradient. The low-variation
chart shares the angular recurrence with pressure and adds normal moments
of \(\cos^n u\). FP64 contracts the wide inner arc against two shared
Carlson seeds and the endpoint terms of the odd radial recurrence. The
same arc weights contract the exterior-depth profile in the wide FP64
outer arc.

The direct wide-arc elliptic normal contraction loses precision in FP32
at ordinary small-disc positions. At \(R=.625,D=.69875\), the normalized
reference trace is about .31045 and the direct contraction has scaled
error \(4.64\times10^{-5}\). For these high-variation wide arcs, split at
\(u=\pi/2\) and let \(A=D^2+R^2\), \(B=2DR\), and \(U=r(\phi)\).
The first arc has \(x=\sqrt2\sin(u/2)\), \(x\in[0,1]\), and endpoint
\(E=\sqrt A\le U\le1\). With \(t=r/E\), expand the depth as
\((1-E+E(1-t))^3\). Its four radial moments use the same even-power
logarithmic seed and linear recurrence as the near-wall chart. The
collected linear, quadratic and cubic expressions keep these depth
powers well scaled. The trace contracts the moments of \(1\) and \(x^2\)
with \(R-D+D x^2\).

For the second arc, expand \(F=(1-U\sqrt{1-z})^3\) in
\(z=k(\cos u-\cos\phi)\), where \(k=B/U^2\). Throughout this arc
\(0\le z\le1/2\) because \(r^2\ge A\ge B\) and \(U^2\le A+B\).
The powers use two angular sequences
\(N_n=\int_{\pi/2}^\phi z^n\,du\) and
\(S_n=\int_{\pi/2}^\phi z^n\sin^2u\,du\). With \(c=\cos\phi\)
and \(z_a=-kc\), endpoint derivatives give, for \(n\ge2\),

$$
\begin{aligned}
 n N_n &=
 -k z_a^{n-1} -(2n-1)kc N_{n-1} +(n-1)k^2(1-c^2)N_{n-2},\\
 (n+2) S_n &=
 -k z_a^{n-1} -(2n+1)kc S_{n-1} +(n-1)k^2(1-c^2)S_{n-2}.
\end{aligned}
$$

The upper endpoint has \(z=0\) and the lower endpoint has \(\sin u=1\).
The four initial moments are elementary. The trace weight is
\((R-Dc)N_n-(D/k)N_{n+1}\). Each arc contracts its trace, tangent and
gradient using interaction-local scalars. The centre is isotropic and the
whole-support and disjoint limits retain their exact derivative values.
Across 4,700 typed sites per precision and device, including 688 wide,
high-variation sites, the maximum scaled trace errors are 3.51e−6 FP32
and 1.12e−13 FP64.
[Small-disc Hessian verification and costs](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-small-hessian-and-directional-20261124/README.md#c2-hessian)

## Barecasco cone gradient and sector area

The normalized two-dimensional cone is
\(w_c(r)=3(1-r)/(\pi h^2)\) inside support. Its integrated query gradient
points toward the disc centre and has physical units L⁻¹. On the solid
arc, integrate the normal flux by parts to obtain magnitude

$$
G_c=\frac{6DR^2}{\pi h}\int_0^\phi\frac{\sin^2u}{r}\,du .
$$

For broad arcs, put \(J_j=\int_0^\phi r^j\,du\). The derivative of
\(r\sin u\) gives the exact reduction

$$
\int_0^\phi\frac{\sin^2u}{r}\,du
=\frac{2}{3B^2}\Big[A J_1 -(A^2-B^2)J_{-1}
+B r(\phi)\sin\phi\Big].
$$

Normalize the endpoint before contracting the two Carlson seeds. The
\(D=R\) limit takes its elementary \(J_1\) and drops the zero-coefficient
inverse moment. A low-variation arc expands the inverse square root
against the pressure angular moments. For short grazing arcs, the
expansion in support depth \(T(1-x^2)\) has positive coefficients.
Consecutive angular seeds are shared in a backward recurrence. The cone
gradient vanishes for a centred, fully enclosing or disjoint disc.

For directional area, put the query at the origin and the disc centre at
\((D,0)\). On a ray of angle \(u\), the physical lens in support units has
radial endpoints bounded by zero and one, with disc roots

$$
r_\pm = D\cos u\;\pm\sqrt{R^2-D^2\sin^2u}.
$$

For an exterior query the smaller positive root is computed as
\((D-R)(D+R)/r_+\). Fold the sector into angular panels on \([0,\pi]\).
Split each panel only at ray tangency or a support-circle crossing so
its two radial boundaries are fixed branches. The area swept by a circle
root from \(u=a\) to \(u=b\) is

$$
\frac12\left[r(a)r(b)\sin(b-a)
\;\pm\;R^2(\delta-\sin\delta)\right],
$$

where \(\delta\) is the central angle between the two endpoints on the
disc. The positive sign is for the far root. Subtract the near sweep from
the far sweep, using \((b-a)/2\) for a unit-support boundary. The swept
chord and circular segment preserve short rays and avoid subtracting
large inverse-trigonometric terms. A fully enclosing disc contributes
\(h^2\) times the half-angle, and a centred disc contributes the half-angle
times the smaller physical radius squared.

FP32 sector angles are bounded by π. Quadrant reduction brings the sine
and cosine arguments within π/4, where the first omitted Taylor terms
are smaller than 2e−10. The coefficient evaluation stays in FP32 and
shares the range reduction between sine and cosine.

The independent cone and sector references integrate the original
expressions on query-centred shells. The independent polygon controls
integrate straight-edge cone fluxes and clip typed inscribed polygons by
the two wedge rays and the support circle. The public inputs use the same
resolved moving-obstacle circle as pressure, with an added planar
free surface \(x\ge13.75\,dx\). This gives both near-wall interior-fluid
sites and a free-surface/wall intersection. Core Verlet search and the two directional Barecasco particle passes
include neighbours at the support boundary. warpSPH’s omnidirectional
count uses positive kernel weight and excludes neighbours exactly at the
support radius. All five sites use the directional branch. At five typed sites, the
existing warpSPH cover and detection kernels give solid wedge counts
of approximately \([.74995,0,0,.33395,.35761]\). The fluid counts are
\([7,8,7,0,1]\). With the configured half-angle \(\pi/6\), the
fourth combined count is below the existing .5 surface threshold.
The circular operator comparison uses the independent gradient and
sector area. The solver-specific cover scaling and classification stay
with warpSPH. Evaluating π/3 in the selected precision brings the largest
FP64 effective-count error to 2.64e−13 on CPU and 2.61e−13 on CUDA.
[Downstream cover and count comparison](../../../warpSPHDevelopment/curvatureBoundaries/results/barecasco-cover-selected-precision-20261124/README.md) ·
[Directional regression](../../tests/fluxbridge/test_disc_barecasco.py) ·
[Benchmark driver](../../scripts/bench/fluxbridge_disc_barecasco.py) ·
[Directional accuracy, consumer replay and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-small-hessian-and-directional-20261124/README.md#directional-count)

## Disc contact and pose

The contact action scans every authored circle, including circles outside a
query's integral support. For one circle with centre \(c\), radius \(r\)
and query \(q\), let \(d=|q-c|\). The signed distance is \(d-r\).
The outward unit normal is \((q-c)/d\), and the local hit is \(c+r n\).
At \(q=c\) the positive local x axis selects a hit. The near-wall distance
uses the factored circle residual \((a-r)(a+r)+b^2\) divided by \(d+r\),
where \(a,b\) are the larger and smaller absolute Cartesian displacements.
The support flag shares the search comparison \(|q-c|<r+h\), so an
externally tangent query does not have positive overlap.

The lowest absolute distance wins and the lowest authored row wins a tie.
Intersecting discs contribute separately to the integral action. Their
contact result refers to the nearest authored arc, even when that arc lies
inside another disc. Nonperiodic rigid contact converts the local hit to a
world lever and evaluates translation and spin at that hit. For distinct
bodies the existing external body label precedes the local feature in the
tie rule. [World contact contract](../fluxbridge-frontend.md#entry-point-body-sets-and-named-terms)
and [validation and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-contact-20261124/README.md).


### Compact periodic images

The authored local circle with centre \(c\) and radius \(R\) is compact
when every periodic world-axis component of its rotated centre satisfies
\(\left|(\mathcal{R}c)_j\right|+R<L_j/2\). This checks the actual circle
extent. Image discovery reuses the Core grid, its existing per-pair shift
and the narrow circular overlap predicate. Each overlap contribution is
evaluated about the corresponding translated centre in the body frame.
The same translation moves the origin of its authored physical polynomial.
The coefficient transpose returns the image contributions to their authored
rows. The compact periodic field jet and coefficient loads use the same
ordinary moments through cubic polynomial degree for all four kernels. With
constant resistance and skeleton velocity, all four kernels use the zeroth
moment of each intersecting image for force, work and compact A/b. For torque,
let \(s\) be the image shift in local coordinates, \(c_b\) the supplied body
centre transformed to the local frame, and \((M_0,M_1)\) the scalar and
query-relative first moments over that image. The lever integral about the
authored source tile is \(M_1+(q-s-c_b)M_0\). The world rotation maps the
resultant force to the world frame and preserves the scalar planar torque.
Resident and streamed material actions use the same formula, including
when one support overlaps two images of its source disc.

The framed rigid action selects the closest authored image independently of
the integral support. The primary frame image wins an exact image tie.
The per-image search preserves the authored disc row tie rule. The original
particle image determines the world hit, while the unshifted body-frame
lever determines the wall velocity. Thus an image contributes the same
rigid surface velocity as its source circle. The periodic Stokes-array
control uses a radius-.2 circle in the unit cell and adds translated and
rotated poses through one or both seams.

[Compact periodic disc verification](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-periodic-compact-parity-20261125/README.md)
[Compact periodic cubic field and load verification and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-compact-periodic-cubic-fields-20261125/README.md)
[Compact periodic constant point material checks and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-periodic-constant-material-parity-20261126/README.md)

## First C2 moments and hydrostatic continuation

Let \(y=s-q\) in physical coordinates and write
\(m_1=\int_\Omega y W(s-q)\,ds\). Introduce a radial primitive whose radial
derivative in support units is \(-rW(r)\). Its query gradient gives \(m_1\)
after scaling, and the boundary flux integrated by parts gives the
positive inward magnitude \(2h D R^2\int_0^\phi w(r)\sin^2u\,du\).
The tensor \(C_{aj}=\int_\Omega y_a\partial_{q_j}W\,ds\) is

$$
C=\lambda I-\int_{\partial\Omega}y\otimes n\,W\,ds .
$$

Only the solid arc inside support contributes to the boundary correction.
Its trace is \(-2R\int(R-D\cos u)w(r)\,du\) and its tangential entry is
\(-2R^2\int w(r)\sin^2u\,du\). The same moments give the first weight
and the hydrostatic tensor together. The tensor is symmetric because the
original radial derivative gives a scalar times \(y\otimes y\). It is
the identity under full support and zero at disjoint support. A centred
disc has zero first moment and isotropic tensor
\((\lambda-\pi R^2 w(R))I\).

Here the near-wall and split-arc recurrences use the W2 quintic in place
of the Hessian's radial cubic. The near-wall recurrence collects powers
before rounding. With \(v=1-r^2\), the grazing polynomial is
\(-24+40v-15v^2+(24-4v)(1-v)^{3/2}\), in units of \(7/\pi\).
Its coefficients start at degree four and are nonnegative. In the wide
chart, expanding about a radial endpoint \(U\) uses
\(\frac{d}{dz}w(U\sqrt{1-z})=(70U^2/\pi)(1-U\sqrt{1-z})^3\).
This computes the quintic coefficients from the shared cubic depth
coefficients and the exact constant term. The first section of a split
arc uses the collected fourth and fifth depth moments. The layouts
retain no numeric pair arrays.

At the oblique movingObstacle point \((15,8)\,dx\), the shell oracle gives
\(m_1=(-.00365905,-.00195149)\) L and
\(C_{xx}=.35331814,\ C_{xy}=C_{yx}=.10699230,\ C_{yy}=.20977014\).
The actual warpSPH pressure kernel consumes mass, gradient and the four
tensor entries for hydrostatic continuation. Its CPU/CUDA replay covers
68 fluid sites and both pressure-clamp settings, with polygon mesh
convergence checked separately.
[Hydrostatic consumer replay](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-hydrostatic-consumer-20261124/README.md)
· [First moments and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-weighted-c2-20261124/README.md)

## Constant disc fields and point materials

Each authored circle owns one coefficient per field component. A field
value or derivative multiplies the appropriate circular weight before
the query sum. The volume-weighted physical transpose recomputes that
same weight in reverse adjacency. The differential action shares
the six C2 value and jet terms for interpolation, gradient, Hessian,
Laplacian and the vector divergence and curl. Resident loading and the
bounded streamed form read the same physical coefficient layout. Device
products combine constant controls componentwise or through the existing
matrix/vector, outer and dot contractions.

A point material with resistance \(D\) and skeleton velocity \(u_s\)
uses \(m\lambda D(u-u_s)\) for the solid reaction, the opposite fluid
force and \(m\lambda(u-u_s)^TD(u-u_s)\) for dissipation. The compact
integrals separately reduce \(A=\int D W\) and \(b=\int D u_s W\). For a
body centre \(c_b\), the torque lever integral is the first moment plus
\((q-c_b)\lambda\). The body centre is transformed to the same source
frame before this contraction. Resident and streamed torque use current
velocities and masses. Degree-zero control products need no numerical
pair workspace. The affine skeleton uses the second-moment action below.
[Constant field and material checks and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-constant-field-material-20261124/README.md)

## C2 fifth-power tensile gradient

The Sun and Michel shifting formulas request the unweighted query gradient
of \(W^5\), then apply the scheme's factor of \(1/5\) and its kernel-scale
coefficient. The raw output has units L⁻⁹. It points toward the disc
centre and vanishes at the centre, on disjoint supports and on a support
fully enclosed by the disc.

For partial overlap put \(g=|D-R|\), \(s=1-g\), \(U=D+R\),
\(S=4DR\), \(k=s/(1+g)\), and \(\delta=2g/(1+g)\). When \(U\ge1\),
use \(r=g+s y\), \(0\le y\le1\). The angular half-width of a shell
gives a factored chord \(\sqrt{(r^2-g^2)(U^2-r^2)}\).
The inward gradient magnitude is then

$$
\frac{1400}{\pi h^9}\left(\frac7\pi\right)^4
s^{20}\sqrt{\frac{R s(1+g)}{D}}
\int_0^1 y^{1/2}(1-y)^{19}\sqrt{\delta+k y}
\;r(1+4r)^4
\sqrt{1-\frac{2gsy+s^2y^2}{S}}\,dy .
$$

The smooth right factor uses a finite Taylor polynomial. Its omitted
coefficients are nonpositive and its nearest positive root is at or
beyond \(y=1\). Weighted by the support depth, the first omitted beta
moment bounds the contracted tail even at the internal tangency
\(U=1\). The remaining polynomial factor \(r(1+4r)^4\) is exact.
For \(J_m=\int_0^1 y^{m+1/2}(1-y)^{19}\sqrt{\delta+k y}\,dy\),
integrating the derivative of the endpoint polynomial gives

$$
(m+23)kJ_{m+2}
=(m+\tfrac32)\delta J_m+
\big[(m+3)k-(m+\tfrac{43}2)\delta\big]J_{m+1}.
$$

For large \(k\), a backward Clenshaw contraction expresses the output in
the two lowest moments. Their hypergeometric seed parameters are
\((-1/2,20;m+21.5)\). Near \(k=1\), the integer endpoint exponents
give a finite part and a convergent logarithmic continuation in
\(\delta\); at \(g=0\) the two seeds are exact beta moments. For lower
\(k\), one shared binomial expansion evaluates two upper seeds before
descending the moment recurrence. The interaction-local polynomial and
moments do not require global scratch.

The same chart covers clipped discs smaller than one support. A
noncentric disc strictly inside support has upper radius \(U<1\);
its kernel depth at the upper endpoint is positive and requires a
different continuation. That domain has an explicit request guard.
[Tensile regression](../../tests/fluxbridge/test_disc_tensile.py)
· [CPU/CUDA shift replay and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-tensile-gradient-20261124/README.md)

### Wholly contained fifth-power gradient

When \(S=D+R<1\), let \(t=2\min(R,D)\), \(\rho=S-tx\),
and \(g=|D-R|\). The second endpoint no longer has zero support
depth. The positive beta weights use \(k=t/(S+g)\), \(\mu=t/(2S)\)
and \(s=1-g\). Expand
\(((1-S)/s+(t/s)x)^{19}\sqrt{1-\mu x}\) in \(x\).
The binomial is anchored at its larger positive endpoint coefficient.
The reciprocal nearest root of the final square root is at most \(1/2\).
The profile \(\rho(1+4\rho)^4\) expands with positive coefficients
in \(1-x\).

For each of those six profile coefficients the remaining moment has the form
\[
J_{n,l}=\int_0^1 x^{n+1/2}(1-x)^{l+1/2}\sqrt{1-kx}\,dx.
\]
Seven neighbouring upper seeds supply the two highest angular moments
through \(J_{n+1,l}=J_{n,l}-J_{n,l+1}\). Near \(k=1\), the same
integer-branch beta continuation as the clipped chart gives the first
two rows and a contiguous recurrence supplies the rest. Away from
that endpoint, all rows share the binomial numerator.

The descending contraction stores \(M_n=J_{n,l}/B(n+3/2,l+3/2)\)
and \(b_n=M_n-M_{n+1}\). With \(A=n+3/2\) and \(B=l+3/2\),
\[
b_n=\frac{k\left[(A+B+3/2)(A+1)b_{n+1}
 + (B/2)M_{n+1}\right]}{(A+B)(A+B+1)}.
\]
The update has nonnegative terms and avoids subtraction in the
descending moment recurrence. The physical prefactor is
\(N t^2\sqrt{(S+g)(2S)}s^{19}/(2Dh^9)\), with \(N\) as in the
clipped chart. Centred discs retain exact zero gradient, and internal
tangency uses the clipped endpoint. The independent oblique validation
uses a six-spacing radius and sixteen-spacing support, and separates
circle-kernel error from polygon refinement.

### Resolved C4, C6 and cubic fifth-power gradients

For each kernel, the derivative of the fifth power is
\(5W(\rho)^4 W'(\rho)\). The C4 and C6 radial contractions preserve
support-deficit factors \((1-\rho)^{29}\) and \((1-\rho)^{39}\),
respectively. The remaining radial polynomials are \(\rho\)
times the ordinary slope factor and the fourth power of the kernel
polynomial. Shift these polynomials once to the endpoint coordinate and
contract them with the same analytic beta moments as the C2 profile.
The physical query gradient points inward and scales as \(h^{-9}\).
The Sun/Michel factor of one fifth remains a consumer coefficient.

The cubic outer piece contributes \((1-\rho)^{14}\). Below the knot
set \(z=1-2\rho\). The difference between the outer continuation
and the inner slope times the fourth power of its kernel value is
\(z^2/4096\) times a degree-twelve polynomial in \(z\), with the common
kernel normalization factored out. The correction uses \(2R,2D\) and
the half-support area factor \(1/4\). It vanishes at the knot. FP32
contracts three groups with different leading powers of \(z\) to keep
the shifted polynomial coefficients small. FP64 contracts the single
correction polynomial.

Noncentric contributions use \(1\le R\le16\), including both signed
sides of the solid. Centred, enclosed and external tangent contributions
are exactly zero. Standalone and bundled actions keep their requested
columns in the same query traversal. The checks use the authored
oblique obstacle, an independent shell oracle and inscribed mesh
convergence. Noncentric small discs have a named domain guard.
[Public tensile regression](../../tests/fluxbridge/test_disc_tensile.py)
· [C4/C6 fifth-power source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-higher-tensile-20261125/README.md)
· [Cubic fifth-power source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-cubic-tensile-20261125/README.md)

## C4 and C6 pressure gradients

The unweighted disc pressure gradients also use the radial chord
contraction for C4 and C6. The positive radial factors are
\(\rho(1-\rho)^5(1+5\rho)\) with coefficient \(168/\pi\) for C4
and \(\rho(1-\rho)^7(1+7\rho+16\rho^2)\) with coefficient
\(1716/(7\pi)\) for C6. The physical query gradient has units L⁻¹.
In the same beta recurrence, replace the depth exponent 19 by 5 or 7,
and replace the fifth-power profile polynomial by these lower-degree
positive polynomials.

The weaker depth powers give a weaker bound on the right radical's
omitted terms at internal tangency. If
\(\zeta=(1-g)/(2\min(R,D))\), its closest right root is
\(1/\zeta\). Scaling to that root gives a tail factor
\(\zeta^{N+1}\) multiplying the first omitted beta moment.
The direct FP64 C4 chart uses \(\zeta\le.70\) and C6 uses \(\zeta\le.75\).
At \(R=.46276596,\ D=.53733404\), the direct 42-degree FP64 C4
contraction reaches 1.86e−8 scaled error. Longer clipped arcs outside
that chart use the angular recurrence below. Resolved \(R\ge1\) discs
satisfy \(\zeta\le1/2\).
The FP32 support-clipped chart uses 32 degrees and covers the clipped
domain through internal tangency, including small discs. Noncentric
discs wholly inside support use the same positive beta difference chart
as the C2 fifth-power gradient. The C4 and C6 charts replace the support
deficit degree by five or seven and contract three or four radial
moments, respectively. The exact internal tangency limit uses this
chart as well. Full contained Hessians and occupancy have separate
requirements.
[Pressure gradient regression](../../tests/fluxbridge/test_disc_wendland_gradient.py)
· [Pressure scaling and tail control](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-wendland-gradients-20261124/README.md)
· [Contained pressure gradient and short-arc qualification](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-short-and-contained-20261125/README.md)

### C4/C6 occupancy

On resolved discs, the scalar flux splits the radial arc at
\(\rho_c=5/8\) in FP32 and \(3/4\) in FP64. Below the split, retain
the exact radial polynomial with short arc powers anchored at
\(\rho_c\). Above it, let \(v=1-\rho^2\), \(v_c=1-\rho_c^2\),
\(E=1-g^2\), \(B=4DR\), \(\eta=E/B\), and
\(\alpha=v_c/E,\ \beta=v_c/(B-E)\). The regular flux coefficients
are \(f_n=1/(2N)-q_n\), where \(N/\pi\) is the kernel normalization
and \(q_n\) are the support-tail coefficients of \(Q/(1-v)\)
without that normalization. The split keeps the upper powers at
\(v\le v_c\) and the lower radial powers at \(\rho\le\rho_c\).

The scaled upper moments
\[
U_n=\int_0^1 w^n(1-\alpha w)^{-1/2}(1+\beta w)^{-1/2}\,dw
\]
use two analytic high seeds with a shared Taylor numerator. With
\(l=\sqrt{(\rho_c^2-g^2)/E}\), integration by parts gives
\[
n(1-\eta)U_{n-1}=(1-2\eta)(n+1/2)\alpha U_n+
\eta(n+1)\alpha^2U_{n+1}+(1-\eta)l\sqrt{1+\beta}.
\]
The boundary term is essential for the incomplete arc. Horner contraction
uses \((1+\kappa)U_n-v_cU_{n+1}\) and shares the regular flux angle
with the lower arc. For \(g\ge 11/32\) in FP32 or \(g\ge9/16\) in FP64,
the support-anchored full arc directly supplies the exterior mass or
interior complement. The Cartesian grazing depth stays in the selected
precision.

Both charts cover \(1\le R\le16\) for noncentric overlaps. For smaller
discs the same descending recurrence stays in its short-arc range
\(\eta\le1/2\) exactly when \(D^2+R^2\ge1\). The angular recurrence
below covers the remaining clipped arcs and discs wholly inside
support. Centred discs use the exact radial primitive, and wholly
enclosed support has unit mass. The split addresses the unanchored C6 FP32 failure at
\(R=1\) and signed gap \(-.2664\), which persists even if the
original expanded-power arc moments are evaluated independently.
[Occupancy regression](../../tests/fluxbridge/test_disc_wendland_mass.py)
· [Occupancy source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-wendland-occupancy-20261125/README.md)

### C4/C6 symmetric Hessian and mirror trace

For a noncentric resolved disc, let `e` be the radial axis and let
\(G\) be the positive inward gradient magnitude in unit support.
The tangential eigenvalue is \(-G/D\), from angular differentiation
of the radial gradient. The trace is the analytic boundary flux
\(\mathcal T=\int_0^\phi W'(\rho)(\kappa+\rho^2)/\rho\,du\), where
\(\kappa=R^2-D^2\), \(u\) is the angle at the solid centre from the near
point, and \(\phi\) is the support intersection angle. The normal
eigenvalue is \(\mathcal T+G/D\). Dividing the reconstructed tensor
by \(h^2\) gives the physical Hessian and mirror Laplacian.

Using \(\rho=g+sy\), \(p=5\) or \(7\), and the same \(\delta,k\)
as the pressure gradient, the flux contraction is

\[
\mathcal T=-C\frac{s^{p+1/2}}{\sqrt{DR(1+g)}}\left(
  2R(R-D)\sum_m a_m K_m + s(1+g)\sum_m a_m J_m\right).
\]

Here the polynomial \(\sum a_m y^m\) collects the positive profile
\(\rho P(\rho)\) and the reciprocal of the pressure gradient's right
radical. It reuses the \(J_m\) contraction and adds
\(K_m=\int_0^1 y^{m-1/2}(1-y)^p/\sqrt{\delta+ky}\,dy\).
The low \(K\) seeds use \(y=z^2\) and
\(V_j=\int_0^1(1-z^2)^j/\sqrt{\delta+kz^2}\,dz\).
The elementary seed is \(V_0=\operatorname{asinh}(\sqrt{k/\delta})/\sqrt{k}\).
Integration by parts advances adjacent differences
\(b_j=V_j-V_{j+1}\) by
\(b_j=(2j b_{j-1}-\delta V_j)/((2j+2)k)\), starting at
\(b_0=(1-\delta V_0)/(2k)\).
The signed gap multiplies the entire inverse-left-root contribution,
which vanishes at exact zero gap. The finite contraction evaluates
the other term directly there. Centred discs use the isotropic boundary
limit \(\pi R W'(R)I/h^2\).

For \(R\ge1\) the reciprocal right root has \(\zeta\le1/2\).
The reciprocal root's Taylor coefficients are bounded by \(\zeta^n\).
Their contractions with the beta weights permit degree 21 in FP32 and
33 in FP64 for resolved Hessian, bundled gradient and cubic derivatives.
Small short-arc Hessians use the 32/42-degree contraction. The reciprocal
series tail is bounded by \(\zeta^{n}/(1-\zeta)\) times the omitted
beta moment after accounting for the radial polynomial degree. Long
clipped arcs and wholly contained discs use the angular recurrence below.
Independent query-centred shell integration checks the signed tensor
and the nonzero mirror acceleration at the resolved oblique site.
Straight-edge flux on a polygon refinement sequence measures the
approximation error of the mesh separately.
[Mirror trace regression](../../tests/fluxbridge/test_disc_wendland_hessian.py)
· [Mirror trace source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-wendland-mirror-20261124/README.md)
· [Small-disc mirror trace source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-wendland-small-hessian-20261125/README.md)

### Cubic occupancy, pressure gradient and mirror trace

The normalized cubic radial slope is
\(-240\big[(1-\rho)^2-4(1/2-\rho)_+^2\big]/(7\pi)\) on the support.
Both pieces reduce to the same analytic contraction with depth power
two and a constant radial polynomial. The half-support piece uses
\((2R,2D,2g)\). Its gradient and trace enter with factors \(-1/4\)
and \(-1/2\), respectively, from the length rescaling. At
\(g\ge1/2\) that correction is exactly zero. For the weaker support
power, the recursion changes chart at \(k=1/2\), preserving its
low moments on both sides of the half-support knot.

Noncentric cubic gradients and Hessians use the short arc contraction for
resolved discs. Small short arcs use a longer contraction when the
reciprocal right root exceeds \(1/2\). Centred discs have zero gradient and the diagonal
Hessian equals the exact radial boundary value. The independent shell
integral separates the knot before integration and the straight-edge
control measures polygon refinement.

The normalized cubic occupancy uses the same half-support scaling.
If \(M_0\) is the circular mass of \(10(1-\rho)^3/\pi\), the cubic
mass is \((8M_0(R,D)-M_0(2R,2D))/7\). The regular flux uses arc
powers through order five. For grazing arcs, a support-anchored flux
retains the positive mass. It starts at order
four in \(1-\rho^2\) and uses the same descending arc moments as C2.
The grazing exterior action supplies the physical Cartesian overlap
depth in the selected precision.
The exact centred limit covers \(.125\le R<1\). The angular recurrence
also supplies occupancy and derivatives for long or wholly contained
noncentric small arcs.
[Cubic and Wendland derivative regression](../../tests/fluxbridge/test_disc_wendland_hessian.py)
· [Cubic occupancy regression](../../tests/fluxbridge/test_disc_cubic_mass.py)
· [Cubic source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-cubic-derivatives-20261124/README.md)

### Long and wholly contained small-disc arcs

Write \(\rho^2=R^2+D^2-\ell\cos u\), \(\ell=2RD\), and set
\(v=1-\rho^2=m+\ell\cos u\), \(m=1-R^2-D^2\).
For \(D^2+R^2<1\), \(m\) is nonnegative. Split the arc by radius
at \(23/64\) in FP32 or \(1/2\) in FP64 for C4 and C6, and at
the spline knot \(1/2\) for cubic. Below the split, evaluate the
regular polynomial in \(\rho\) against exact angular powers. The
odd powers use the incomplete elliptic seeds. Above the split,
the kernel primitive and the radial slope are analytic in \(v\).

On the upper interval let \(J_n=\int v^n\,du\) and
\(I_n=\int v^n\sin^2 u\,du\). Integrating two endpoint
derivatives gives

\[
\begin{aligned}
(n+1)J_{n+1}&=(2n+1)mJ_n+n(\ell^2-m^2)J_{n-1}
 +\ell[v^n\sin u]_{\rm start}^{\rm end},\\
(n+3)I_{n+1}&=(2n+3)mI_n+n(\ell^2-m^2)I_{n-1}
 +\ell[v^n\sin^3 u]_{\rm start}^{\rm end}.
\end{aligned}
\]

The normal flux is \((2R^2+m)J_n-J_{n+1}\). Its contraction gives
occupancy and the Hessian trace. The tangential eigenvalue uses
\(I_n\) on clipped arcs. Wholly contained Wendland arcs can reuse
the positive contained gradient, divided by \(-D\).
Small angular variation uses a series centred on
\(\sqrt{R^2+D^2}\) and exact cosine moments. The cubic inner
tangential contraction also uses its centred square-root expansion
when the radial range straddles the knot with low variation.
At outer grazing the support-anchored primitive cancels the pole flux
analytically and preserves relative accuracy for positive exterior mass.
No interaction-sized moments are saved.

The typed-input shell checks cover small arcs from the ratio floor
through the resolved handoff and include nonzero pressure and mirror
trace on oblique stencils with sixteen samples per support. Inscribed
polygon refinement measures geometric discretization independently.
[Long and contained arc regression](../../tests/fluxbridge/test_disc_wendland_mass.py)
· [Wide arc source and CPU/CUDA scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-wide-polynomial-arcs-20261125/README.md)

## Linear C2 disc fields

Each element holds physical coefficients about its centre \(c\) in
the order \((1,x-c_x,y-c_y)\). Let \(\lambda,G,m,C\) be the occupancy,
query gradient, first query-centred moment and gradient moment tensor
defined above. With \(\Delta=q-c\), the field-basis weights are
\((\lambda,m+\Delta\lambda)\), and the matching query-derivative
weights are \((G,C+\Delta\otimes G)\). Both use the actual affine basis
in the kernel integral. There is no differentiation of a moving
coefficient origin.

For the Hessian let \(y=(s-q)/h\), \(\rho=|y|\), and let \(H\)
be the ordinary physical Hessian. The first spatial Hessian moment is
\[
 Z_{ijk}=\frac{140}{\pi h}\int
 \left[3(1-\rho)^2\frac{y_i y_j y_k}{\rho}
        -\delta_{jk}(1-\rho)^3y_i\right] d^2y .
\]
The fully symmetric part has an inward trace and one inward-tangential
component. With \(N=(\rho^2-g^2)((R+D)^2-\rho^2)\), they contract
\(\rho^2\sqrt N\) and \(N^{3/2}\) against \((1-\rho)^2\).
The isotropic-index term uses the first moment of the normalized basis
\(10(1-\rho)^3/\pi\). The field Hessian uses \((H,Z+\Delta\otimes H)\)
and the Laplacian contracts its derivative axes. The noncentric C2 range is
\(1/8\le R\le16\). The small-disc angular contraction splits at
\(\rho=1/2\). The inner endpoint terms share the circle's elliptic radial
powers. The outer terms combine the angular moments with even sine powers
zero, two and four. Their recurrence follows by integrating
\(\partial_u[v^n\sin^{2p+1}u]\), where \(v=1-\rho^2\).
A short cap uses the same positive cubic-slope moments as the quadratic
weighted Hessian. A near-centre cosine expansion avoids division by
the vanishing centre offset. Centred and enclosing supports have zero
query-centred first Hessian moment. A typed oblique mesh check uses straight
edges and integration by parts with the fixed physical linear coefficient.
For wide small C2 supports, the FP32 diagonal covariance uses the positive
split occupancy. The first Hessian uses the short analytic powers when
the lower split ends at half support and its left root is well separated.
The dense affine coefficient-load regression exercises both changes on the
same typed long-arc stencil.
[Dense affine-load checks](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-c2-small-affine-hessian-20261125/README.md)

The field action contracts the three local weights against the authors'
coefficients. Its physical transpose traverses explicit reverse adjacency
and multiplies the same weights by the supplied query volume and loads.
This supports interpolation, first derivatives, vector divergence and curl,
and the symmetric Hessian and Laplacian in a shared pass. The resident and
streamed paths retain no numerical pair workspace.
[Linear field regression](../../tests/fluxbridge/test_disc_linear_fields.py)
· [Linear field source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-linear-field-20261124/README.md)
· [Linear Hessian source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-c2-linear-hessian-20261125/README.md)

### Resolved C4, C6 and cubic affine Hessians

Write \(S(\rho)=W'(\rho)/\rho\) using the unit-support kernel. The first
Hessian moment contracts
\[
 h^{-1}\left(\delta_{jk}\int y_i S(\rho)\,d^2y
           +\int y_i y_j y_k S'(\rho)/\rho\,d^2y\right).
\]
Taking the first moment of \(S\) gives the ordinary gradient with the
opposite sign. The symmetric third tensor uses its axial trace and one
axial–transverse term. With \(N=(\rho^2-g^2)((R+D)^2-\rho^2)\), the two
radial contractions are
\[
 D^{-1}\int \rho^2\sqrt N\,S'(\rho)\,d\rho,\qquad
 (12D^3)^{-1}\int N^{3/2} S'(\rho)\,d\rho .
\]
They follow by integrating the corresponding cubic Cartesian monomials
over each radial shell.

Wendland C4 and C6 use finite positive radial factors in the same
endpoint contraction. The cubic outer slope \(S\) has an inverse-radius
factor. Its two tensor contractions use elementary near-wall seeds and
a regular positive cap recurrence. The inner slope changes to the doubled
radius and distance at the half-support knot and subtracts one quarter
of those contractions. Noncentric rows use \(1\le R\le 16\). Centred and
enclosing first Hessian moments are zero by radial symmetry. The affine
contraction adds \((q-c)_i H_{jk}\) in physical units and uses the same
coefficient-load rule as C2.

[Resolved affine Hessian verification and costs](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-resolved-affine-hessian-parity-20261125/README.md)

## C2 second moments and quadratic fields

Write the physical query-centred second moment as \(M=\int yy^T W\,dA\).
The trace in unit support is the scalar circular flux of \(\rho^2 W\).
It uses the split occupancy chart with its own full-support normalization
\(5/36\). In the radial frame the difference between normal and transverse
moments uses \(\int \rho^3 W(\rho)\sin(2\theta)\,d\rho\).
The shell chord gives
\[
\Delta=\frac1{2D^2}\int_g^1 \rho W(\rho)
(\rho^2-\kappa)\sqrt{(\rho^2-g^2)((D+R)^2-\rho^2)}\,d\rho,
\quad \kappa=R^2-D^2 .
\]
This is the same support-anchored positive-root contraction as the
pressure gradient, with the C2 polynomial multiplied by
\(\rho^2-\kappa\). Split the trace equally and add the radial correction
\(\Delta(ee^T-I/2)\). Multiplication by \(h^2\) restores physical units.
Centred discs use the scalar trace and an isotropic tensor. Noncentric
second moments use resolved radii between one and sixteen supports.

Quadratic fields translate the tensor to the authored centre by adding
\(m_1\delta^T+\delta m_1^T+\lambda\delta\delta^T\) with
\(\delta=q-c\). The same six translated values serve resident or
streamed interpolation and the volume-weighted coefficient transpose.
[Second-moment regression](../../tests/fluxbridge/test_disc_second_weights.py)
· [Quadratic field regression](../../tests/fluxbridge/test_disc_quadratic_fields.py)
· [Quadratic field source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-quadratic-field-20261125/README.md)

The quadratic weighted gradient \(Q_{ijk}=\int y_i y_j\partial_{q_k}W\)
has full index symmetry in support units. Set \(e=(c-q)/\lVert c-q\rVert\) and
\(N=(\rho^2-g^2)((D+R)^2-\rho^2)\). The inward trace and the
normal-tangent-tangent entry are
\[
 T=\frac{140}{\pi D}\int_g^1 \rho^3(1-\rho)^3\sqrt N\,d\rho,qquad
 C=\frac{140}{12\pi D^3}\int_g^1 \rho(1-\rho)^3N^{3/2}\,d\rho .
\]
Both use the positive left-root pressure contraction with exact radial
polynomials. The second absorbs one copy of \(N\) into the polynomial.
The tensor is \((T-4C)e_ie_je_k+C(e_i\delta_{jk}+e_j\delta_{ik}+e_k\delta_{ij})\).
Multiply by \(h\) for the physical kernel-gradient moment. Translation
to the disc-centred field basis adds the lower weighted-gradient
rows and unweighted gradient. The same translated weights supply the
physical coefficient loads. The separate polygon check applies
integration by parts to its straight edges and compares mesh convergence
with the typed circle-shell reference.
[Quadratic derivative source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-quadratic-derivatives-20261125/README.md)

For physical \(z=s-q\), integrate the second query derivative by parts once
to obtain
\[
 \int z_a z_b\,\partial_{q_jq_k}W\,dA
 =\oint z_a z_b\,\partial_{s_j}W\,n_k\,d\ell
   +\delta_{ak} C_{bj}+\delta_{bk} C_{aj},
 \qquad C_{aj}=\int z_a\,\partial_{q_j}W\,dA .
\]
The support-circle boundary has zero kernel gradient. In the radial frame,
reflection leaves four independent boundary entries. With
\(x=\sqrt{(\rho^2-g^2)/(1-g^2)}\) and
\(\eta=(1-g^2)/(4RD)\), their angular contraction uses five moments
\[
 M_j=\int_0^1 x^{2j}(1-\rho)^3(1-\eta x^2)^{-1/2}\,dx,\qquad 0\le j\le4 .
\]
On resolved arcs \(\eta\le 1/2\). One lower radial ladder with an inverse
hyperbolic sine supplies the near chart. The grazing chart descends
from beta moments after factoring the cubic support deficit. Both charts
share their five moments among the four boundary coefficients.
Translate the two spatial axes by \(q-c\) using the first and zero-order
weighted Hessians. The result has units \(L^0\) for the monomial
\((s-c)_a(s-c)_b\). Its symmetric derivative axes yield the field Hessian
and Laplacian, and the same weights are used by the coefficient transpose.
[Quadratic Hessian source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-c2-quadratic-hessian-20261125/README.md)

### Resolved Wendland fifth-power Hessian

Write \(F(\rho)=W(\rho)^5\), \(g=D-R\), \(L=D+R\), and
\(N=(\rho^2-g^2)(L^2-\rho^2)\). The physical query Hessian has
tangential entry \(-G/D\) in support units, with \(G\) the inward
fifth-power gradient magnitude. Its trace is the outward authored-
circle flux
\[
 T=2\int_{|g|}^1 F'(\rho)\frac{\rho^2-gL}{\sqrt{N}}\,d\rho .
\]
The support rim has zero \(F'\). The radial entry is \(T+G/D\).
The trace reuses the fifth-power slope polynomial with the inverse-root
contraction. For the steep Wendland profiles the inverse-root seeds use
the direct positive beta series at intermediate gaps. FP32 evaluates
the signed Cartesian wall gap about a nearby dyadic cell to retain
the shape sensitivity on the surface. Centred small discs use
\(\pi R F'(R)\) on each diagonal. The conversion back to physical
units multiplies by \(h^{-10}\).

The disc boundary supplies the independent typed oracle. The inscribed
polygon controls verify the change in geometry separately.
[Wendland fifth-power Hessian verification](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-wendland-powered-hessian-20261125/README.md)

### Resolved cubic fifth-power Hessian

For the cubic spline, the derivative divided by radius is proportional
to \((1-\rho)^{14}/\rho\) on the outer half and to
\((2-3\rho)(1/2-3\rho^2+3\rho^3)^4\) on the inner half, with the
same normalization and sign. The two projections of the physical circle
flux are contracted separately. Put \(A=1-g^2\), \(s=A/D\),
\(a=s/2\) and \(\eta=s/(4R)\). With boundary moments \(J_m\) in
\((\rho^2-g^2)/A\), the axial component uses
\(-gJ_0+(2\eta g-a)J_1+2\eta aJ_2\), and the transverse component uses
\(s(J_1-\eta J_2)\). Both have the common signed scale
\(-30(80/(7\pi))^5\sqrt{Rs}\). The Cartesian components rotate these
two directly and multiply by \(h^{-10}\).

An arc through the cubic knot uses the inner polynomial and outer
continuation on their own panels. For a short interval below the knot,
the correction is evaluated in the deficit basis. From the occupancy
identity \(O^5-I^5=(1-u)^3B(u)\), \(u=2\rho\), the correction to the
scaled derivative profile is proportional to
\((1-u)^2[3B(u)-(1-u)B'(u)]\). The centred diagonal uses
\(\pi R F'(R)\) and the support enclosure gives zero Hessian.
[Cubic fifth-power Hessian verification and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-cubic-powered-hessian-parity-20261125/README.md)

### Resolved fifth-power occupancy

Let \(F(\rho)=W(\rho)^5\) in support units. The radial Green primitive
\(P(\rho)=\int_\rho^1 vF(v)\,dv\) vanishes at the support rim.
For the Wendland kernels write \(F(\rho)=(1-\rho)^n\sum_i b_i\rho^i\),
including the kernel normalization in \(b_i\). Substituting
\(v=\rho+(1-\rho)t\), each primitive term expands into a positive
binomial sum weighted by beta integrals. The result is
\((1-\rho)^{n+1}\) times a polynomial with nonnegative coefficients.
The authored circle flux integrates this primitive using the same
inverse-root charts as the ordinary occupancy. Near the query-centred
radial pole, subtracting \(P(0)\) leaves a regular integrand, and
the removed constant contributes through the exact circle angle.
In the Wendland interior panels the differential recurrence carries the
high power of the normalized rim distance directly and keeps the local
polynomial short.

For the cubic kernel the outer continuation \(O=(1-u/2)^3\) and
inner profile \(I=O-(1-u)^3/2\), with \(u=2\rho\), give
\(O^5-I^5=(1-u)^3\sum_{j=0}^4O^{4-j}I^j/2\). Subtract its
half-support primitive with the corresponding quarter-area factor.
Physical occupancy multiplies the result by \(h^{-8}\). A disc enclosing
the support returns the full fifth-power kernel integral, and a centred
small disc uses the primitive evaluated at its authored radius.
[Fifth-power occupancy verification and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-four-kernel-powered-mass-parity-20261125/README.md)

### Resolved first fifth-power moments

For the fixed particle-centred monomial \(y_i=(s-q)_i\), use a radial
primitive with derivative \(\rho F(\rho)\) to obtain the first moment
from authored-circle flux. In support units the transverse first
moment vanishes by reflection and the axial moment shares the positive
\(F\) profile and inverse-root charts with the lower orders. Applying
the query derivative to the kernel factor gives
\[
 \int y_i\,\partial_{q_j}F\,dA
 = \delta_{ij}\int F\,dA-\oint y_iF n_j\,ds.
\]
The first term reuses the fifth-power occupancy. The boundary term
reduces to two axial components. The cubic half correction from the
occupancy derivation uses the deficit basis, with factors \(1/8\) for
the first moment and \(1/4\) for the first weighted gradient. Returning
to physical coordinates gives \(h^{-7}\) and \(h^{-8}\), respectively.
[First fifth-power moment verification and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-powered-first-parity-20261125/README.md)

### Resolved first weighted fifth-power Hessians

With \(y=s-q\) and the polynomial weight held fixed, integration by
parts gives
\[
 \int y_a\,\partial_{q_jq_k}F\,dA
 = \oint y_a y_j\frac{F'(\rho)}{\rho}\,n_k\,ds
   + \delta_{ak}\int \partial_{q_j}F\,dA.
\]
Reflection through the inward axis leaves three independent projections.
The authored circle flux uses four inverse-root moments in
\((\rho^2-g^2)/(1-g^2)\). Its tangential unweighted Hessian projection,
multiplied by \(-D\), supplies the gradient in the volume term. These
projections form the symmetric Cartesian derivative axes directly and
multiply by \(h^{-9}\) in physical units. The circle centre and complete
support have zero first weighted Hessian by odd symmetry.

The same signed shell controls qualify both precisions for all four
kernels. The C6 FP32 action uses differentiated radial profiles. Write
\(S=F'/\rho\) and let \(\theta\) be the radial intersection half angle.
The transverse mixed component uses the positive contraction
\(C=\frac23\int \rho^3 S'\sin^3\theta\,d\rho\). The axial component
combines \(2\int\rho^3 S'\sin\theta\,d\rho-C-G\) in one radial
profile, where \(G\) is the inward powered gradient. The remaining
transverse projection uses its direct authored-circle slope flux.
This formulation covers the resolved wall-lattice sites that exceeded
the FP32 budget in the earlier contour implementation.
[C6 FP32 fifth-power first Hessian repair and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-c6-fp32-powered-first-hessian-20261125/README.md)
[First weighted fifth-power Hessian verification and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-powered-first-hessian-parity-20261125/README.md)

### Resolved fifth-power Cartesian cross moment

In the axial frame of the circle, the off-diagonal second moment
vanishes. On a radial shell the difference of its two entries is
\(\rho^3 F(\rho)\sin(2\theta)\,d\rho\), where \(\theta\) is the
intersection half angle. By the cosine rule, the total difference is
\[
 \frac{1}{2D^2}\int_{|D-R|}^1
   \rho F(\rho)\bigl(\rho^2+D^2-R^2\bigr)\sqrt{N(\rho)}\,d\rho.
\]
The ordinary quadratic angular factor shares the positive radial
coefficients from the fifth-power first moments. The cubic half
correction scales with \(1/16\) for the weighted area. Rotate the
result with the product of the two Cartesian components of the
inward axis, then apply \(h^{-6}\). Centred discs, axis-aligned wall
stencils and support enclosure have zero cross moment by reflection.
[Fifth-power cross-moment verification and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-powered-cross-parity-20261125/README.md)


### Resolved C4 and C6 quadratic values and gradients

For either Wendland kernel, the dimensionless second-moment trace is
the radial occupancy of \(\rho^2W(\rho)\). With \(g=D-R\), \(L=D+R\)
and \(N=(\rho^2-g^2)(L^2-\rho^2)\), the difference of its radial and
transverse entries is
\[
 (2D^2)^{-1}\int \rho(\rho^2+gL)W(\rho)\sqrt{N}\,d\rho .
\]
The second spatial gradient moment is a symmetric rank-three tensor
with scalar slope \(S=-W'(\rho)/\rho\). Its axial trace and transverse
entry use \(D^{-1}\int \rho^3 S\sqrt{N}\,d\rho\) and
\((12D^3)^{-1}\int \rho S N^{3/2}\,d\rho\).
Each finite kernel polynomial contracts against the same analytic
root moments. The second moment has units L² and the second spatial
gradient moment has units L.

The physical field and coefficient load use their authored disc-centred
translation. Positive noncentric rows require \(1\le R\le16\). The
volume transpose consumes the same physical weights as the forward
field action.

[Resolved quadratic Wendland values, gradients and costs](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-wendland-quadratic-field-parity-20261125/README.md)

For cubic, the unit-support profile is proportional to
\((1-\rho)^3-\tfrac12(1-2\rho)_+^3\). The inner correction uses
twice the normalized radius and distance. The degree-two moment
receives its \(1/32\) weight from the volume and polynomial factors.
The second spatial gradient moment has an inner weight of \(1/16\).
The outer profile and scaled correction use the same finite endpoint
contractions as the Wendland jets.

[Resolved quadratic cubic values, gradients and costs](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-cubic-quadratic-field-parity-20261125/README.md)

### Resolved C4, C6 and cubic quadratic Hessians

The quadratic integration-by-parts identity above applies to all four
kernels. For C4, C6 and cubic, take \(S(\rho)=W'(\rho)/\rho\).
The boundary contraction needs five \(J_m\) values, with \(m=0,\ldots,4\),
from the same scalar slope. In the resolved arc write \(g=|D-R|\),
\(L=D+R\), \(A=1-g^2\), \(t^2=(\rho^2-g^2)/A\) and
\(\eta=A/(4RD)\). The angular moments are proportional to
\[
 J_m=\int_0^1 \frac{t^{2m}S(\sqrt{g^2+At^2})}{\sqrt{1-\eta t^2}}\,dt .
\]
The affine radial panels integrate the same five polynomial factors
against the inverse square root of
\(N=(\rho^2-g^2)(L^2-\rho^2)\). The endpoint chart extracts the
inverse square root of the entry root. If \(P\) is the remaining
polynomial of roots, the coefficients of \(P^{-1/2}\) follow
\(PF'=-P'F/2\). The analytic beta moments contract the coefficients
in one rolling state. At the authored wall, the proximal coordinate
\(t\) removes the entry root and gives elementary radial seeds.

The cubic slope uses \(2-3\rho\) inside the half-support knot and
\((1-\rho)^2/\rho\) outside, with the common negative normalization.
Multiplication by the radial Jacobian makes the exterior panel's
polynomial \((1-\rho)^2\). At the internal knot the correction in that
polynomial is \(-(1-2\rho)^2\). This preserves the piecewise slope
on both signed surface arcs. The physical field holds the authored
polynomial fixed and the volume transpose reuses its Hessian weights.

[Four-kernel quadratic Hessian verification and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-four-kernel-quadratic-hessian-parity-20261125/README.md)

### Resolved cubic polynomial values and coefficient loads

For the third raw spatial moment, reflection about the circle's axial
line leaves the axial trace and the component with two transverse
indices. On a radial shell, their angular integrals are
\(2\sin\theta\) and \(2\sin^3\theta/3\), respectively. The cosine rule
reduces these to the same boundary-root kernels as the quadratic
moments, with radial profiles \(\rho^3 W\) and \(\rho W\).
The cubic kernel adds the half-support correction with weighted area
factor \(2^{-5}\) and spline coefficient \(1/2\). Rotating the odd tensor
gives raw Cartesian moments in \(L^3\). Translating all degrees to the
disc centre gives the physical cubic field weights and their volume
coefficient loads.
[Cubic polynomial value and load verification and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-cubic-polynomial-values-parity-20261125/README.md)

### Resolved cubic polynomial gradients

Let \(Q_{ab}=\int y_a y_b W\,dA\) for \(y=s-q\). With the cubic
weight held fixed the query derivative is
\[
 \int y_a y_b y_c\,\partial_{q_j}W\,dA
 = -\oint y_a y_b y_c W n_j\,ds
   + \delta_{aj}Q_{bc}+\delta_{bj}Q_{ac}+\delta_{cj}Q_{ab}.
\]
The same quadratic moments serve raw requests and this volume
correction. Reusing the radial boundary recurrence with \(W\) supplies
the four even circle projections. Its cubic spline chart evaluates the
physical polynomial on each side of the half-support knot. The centred
disc uses the isotropic fourth angular identity, including the finite
boundary value of \(W\). Physical cubic gradient weights have units
\(L^2\). Translate each gradient channel to the authored centre before
evaluating or transposing the field.
[Cubic polynomial gradient and load verification and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-cubic-polynomial-gradient-parity-20261125/README.md)

### Resolved cubic polynomial Hessians

For a fixed cubic weight the second query derivative combines the
authored-circle flux
\(\oint y_a y_b y_c y_j[W'(\rho)/\rho] n_k\,ds\) with three volume
corrections. A correction applies when a Cartesian weight index equals
\(k\), and uses the second spatial moment of \(\partial_{q_j}W\) on the
other two indices. These volume terms reuse the lower-order gradient
contraction. The circle flux needs six inverse-root moments and has
five nonzero axial and transverse projections. The shared inverse-root
recurrence uses the spline slope on each side of its knot. Physical
cubic Hessian moments have units \(L\). Their symmetric field action
supplies the Laplacian and both physical coefficient loads.
[Cubic polynomial Hessian and load verification and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-cubic-polynomial-hessian-parity-20261125/README.md)

### Quadratic skeleton resistance and work

With constant authored PSD resistance \(D\), translate the physical
skeleton to the query and subtract it from the supplied point or affine
fluid reconstruction. For the resulting polynomial slip coefficients
\(v_a\), the traction moments are \(T_a=\sum_b M_{a+b}Dv_b\), with
\(M_a=\int y^a W\,dA\). The force uses \(-mT_0\), the affine velocity
gradient load uses \(-mT_{e_j}\), and the work is
\(m\sum_a v_a\cdot T_a\). Translate the six traction weights to the
disc centre for the reaction. The constant and first reaction weights
also determine net force and physical torque.

For the degree-four weights use the radial trace of \(\rho^4W\) and
two angular harmonics. The angular divergence identity gives each
nonconstant harmonic of \(\rho^4W\) as an authored-circle flux. If
\(Z,Y\) are the axial and transverse coordinates of \(y\) and \(n\)
is the outward circle normal, \(-Yn_e+Zn_t=Y D_q/R\), where \(D_q\)
is the centre–query distance. The harmonics therefore share one contour
contraction with integrands proportional to \(ZY^2(Z^2+Y^2)W\) and
\(ZY^2(Z^2-Y^2)W\). Rotate those harmonics and the trace to the five
Cartesian weights. Compact resistance and forcing only need the
degree-zero through degree-two moments.
[Quadratic skeleton material verification and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-quadratic-skeleton-material-parity-20261125/README.md)

### Cubic skeleton resistance and work

The same slip and traction contractions apply to the ten cubic skeleton
coefficients. They add fifth and sixth spatial moments for work and
reaction loads. For degree \(n\), the angular harmonics have the same
parity as \(n\). For each nonzero frequency \(m\), integrate the angular
derivative of \(\rho^nW\sin(m\theta)/m\). Its authored-circle flux uses
\(\operatorname{Im}(Z+iY)^m(\rho^2)^{(n-m)/2}Y\). The even degree has
an additional radial trace. The fourth through sixth harmonics share
one set of circle moments in the complete material action. Convert the
harmonics to the even transverse moments and rotate to the Cartesian
basis. Compact resistance and forcing use moments through degree three.
[Cubic skeleton material verification and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-cubic-skeleton-material-parity-20261125/README.md)



## Affine disc skeleton

A C2 point material with constant PSD \(D\) accepts the skeleton
\(u_s(x)=u_0+U(x-c)\) as three physical coefficient vectors per disc.
Let \(s_0=u_i-u_s(q)\), \(m_1=\int yW\) and \(M=\int yy^TW\).
For positive \(\lambda\), evaluate the weighted centroid slip
\(\bar s=s_0-U m_1/\lambda\). The solid reaction is
\(m_i\lambda D\bar s\), and dissipation is
\[
m_i\left[\lambda\bar s^TD\bar s+
\operatorname{tr}\left(U^TDU(M-m_1m_1^T/\lambda)\right)\right].
\]
The centroid form keeps the energy from spatial variation when the mean
slip vanishes. The physical dual reaction stores the net force \(F\)
and the two traction moments \(R_x,R_y\) about the disc centre in the
same order as the skeleton coefficients. About a supplied body centre
\(o\), the torque is \((c-o)\times F+R_x[1]-R_y[0]\). Frame rotation
and body reduction use those existing device outputs. Apply the material
first, then reduce its body loads on the same snapshot.

The point action uses the resolved second moment domain for power and dual
reactions. Compact \(A,b\) uses only occupancy and the first moment.
The independent rotating-disc check gives zero force, torque
\(-0.00152587890625\) and dissipation \(0.003814697265625\) in the
fixture's physical units, satisfying \(P=-\omega\tau\).
[Affine material regression](../../tests/fluxbridge/test_disc_affine_skeleton.py)
· [Affine material source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-affine-material-20261125/README.md)

### C2 projected-viscosity tensor

Use \(y=(x-q)/h\) and \(\rho=\lVert y\rVert\). The three raw
`viscosity_alpha` entries integrate
\[
 -\frac{140}{\pi h^2}\int_{S/h}(1-\rho)^3\frac{yy^T}{\rho^2}\,dA_y.
\]
The trace is \(-14/h^2\) times the mass of the normalized cubic basis
\(10(1-\rho)^3/\pi\). In the disc-centred frame, the normal-minus-tangent
eigenvalue comes only from partially covered shells. Put
\(s_g=D-R\), \(g=|s_g|\) and \(L=D+R\). The eigenvalue difference in
unit support is
\[
 -\frac{35}{\pi D^2}\int_g^{\min(1,L)}
 (1-\rho)^3\frac{\rho^2+s_gL}{\rho}
 \sqrt{(\rho^2-g^2)(L^2-\rho^2)}\,d\rho .
\]
The near chart reduces the square root using the authored boundary arc.
If \(I_j=\int_0^\phi \rho^j\,du\) and
\(J_j=I_{j+2}-g^2 I_j\), the residual polynomial is
\(2RL\,J_j-J_{j+2}+s_gL^3 J_{j-2}\). \(J_{-1}\) uses the shared
elliptic seed. \(J_{-2}\) has the elementary correction
\((2g/L)\arctan((L/g)\tan(\phi/2))\) to \(I_0\). The signed coefficient
keeps the geometric sign when the query crosses the circle.

For the remaining arc set \(\rho=1-(1-g)z\) and \(x=2z-1\). Factoring
the three shifted roots at the midpoint leaves
\(Q=(1-px)^{-1}\sqrt{(1-kx)(1+ax)(1-bx)}\).
Write \(C=(1-kx)(1+ax)(1-bx)\) and \(D_4=(1-px)C\). The identity
\(D_4 Q'=(D_4'/2+3pC/2)Q\) requires only four adjacent coefficients.
Their integrals use the moments of \(z^3\sqrt{1-z}\) on \([0,1]\).
For \(B_n=\int_0^1 z^3\sqrt{1-z}(2z-1)^n\,dz\), integration by parts gives
\[
 (n+11/2)B_{n+1}=\tfrac52 B_n+nB_{n-1},\qquad B_0=32/315 .
\]
The midpoint bounds keep the normalized factors below 0.563 in FP32
and 0.380 in FP64. The contractions use 26 and 38 coefficients,
respectively. No interaction workspace is retained.

For a small disc with nearly constant arc radius, an integration by
parts in the circle angle gives the same anisotropy as
\[
 \frac{280R^2 D}{\pi}\int_0^{u_c}
 \frac{(1-\rho)^3}{\rho^2}(R\cos u-D)\sin^2u\,du .
\]
Use \(\rho^2=R^2+D^2-2RD\cos u\). Expanding about the mean square
radius leaves elementary cosine moments and avoids division by \(D^2\)
in the centred limit. Wider arcs use the shared elliptic powers. The
trace uses the corresponding long-arc mass of the cubic basis.

The physical output is \(h^{-2}\) times the reconstructed tensor. An
enclosed support has tensor \(-7I/h^2\), and a centred sub-support disc
has its exact isotropic radial integral. The overlap range is
\(.125\le R\le16\) on both sides of the circle. The oblique exterior
fixture independently tests the tensor's action on a reflected wall
velocity difference, including its damping sign. This raw tensor
contraction uses a given velocity difference. A continuation whose normal
turns over the disc also needs the spatially varying wall velocity law.
[Projected tensor and mesh regression](../../tests/fluxbridge/test_disc_projected_viscosity.py)
· [Projected tensor source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-projected-viscosity-20261125/README.md)
· [Small-disc projected and Morris source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-small-viscosity-20261125/README.md)

#### Projected Cartesian moments

Let \(e\) be the inward axis, \(g=D-R\), \(L=D+R\),
\(N=(\rho^2-g^2)(L^2-\rho^2)\) and \(f=(1-\rho)^3\). The third-rank
trace and the \(ett\) entry use \(\int\rho f\sqrt N\,d\rho\) and
\(\int fN^{3/2}/\rho\,d\rho\). Their prefactors are
\(-140/(\pi D)\) and \(-140/(12\pi D^3)\). In the fourth-rank row,
the same two integrands multiply by \(\rho^2+gL\) for the second and
fourth angular harmonics. Its isotropic trace is the radial
occupancy of \(-140\rho^2 f/\pi\). All four harmonic integrands share
the expansion of \(\sqrt{N}/\rho\) against finite polynomial weights.
At either circle endpoint the analytic panel extracts one square root.
For the proximal interval, \(t=\sqrt{\rho^2-g^2}\) gives the elementary
arctangent and inverse hyperbolic sine seeds multiplied by the powers
that vanish at the origin.

The third-rank row scales as \(h^{-1}\), and the fourth-rank row is
dimensionless. Together with the base tensor they contract the
constant, linear and quadratic powers of a supplied fixed wall-distance
coordinate, using the curve as the integration domain. The
movingObstacle oblique site uses an independent circle integral of
that coordinate and a separate inscribed-mesh refinement.
[Weighted projected checks](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-viscosity-parity-all-radii-20261125/README.md)

For C4 and C6 replace \(f\) by \((1-\rho)^5(1+5\rho)\) and
\((1-\rho)^7(1+7\rho+16\rho^2)\), with their respective slope
normalizations. The base tensor trace uses radial occupancy and its
anisotropy uses the radial factor
\(f(\rho^2+gL)\sqrt{N}/\rho\). The third- and fourth-order moments
contract the enlarged finite polynomial against the same root moments.

The cubic outer slope adds \(1/\rho\) to the profile. Its base trace uses
the exact circular flux of \(\rho^{-2}\int_0^\rho(1-t)^2\,dt\).
After \(t=\sqrt{\rho^2-g^2}\), the weighted proximal moments are
\(M_n=\int_0^{t_{\rm end}}(t^2+a^2)^{n/2}\,dt\) in the locally
scaled radial coordinates. Their only negative orders have elementary
seeds \(M_{-1}=\operatorname{asinh}(t_{\rm end}/a)\),
\(M_{-2}=a^{-1}\arctan(t_{\rm end}/a)\) and
\(M_{-3}=t_{\rm end}/(a^2\sqrt{t_{\rm end}^2+a^2})\).
The contraction uses the products with \(a^2\), \(a^3\) or \(a^4\)
so these terms approach zero at the authored wall. The inner profile
uses doubled radius and distance and factors \(1/2\), \(1/4\) and
\(1/8\) for tensor ranks two, three and four. The weighted trace at
rank four is the radial occupancy of \(\rho W'(\rho)\).

[Four-kernel projected correctness and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-projected-four-kernel-parity-20261125/README.md)
· [Weighted viscosity verification and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-weighted-viscosity-parity-20261125/README.md)

### Regularized C2 Morris scalar

For the unweighted Morris request set \(e=1/20\),
\(g=D-R\), \(L=D+R\), \(\kappa=gL\), and
\[
 P(\rho)=\int_\rho^1\frac{t^3(1-t)^3}{t^2+e^2}\,dt .
\]
The selected primitive follows from exact polynomial division, a logarithm
and an arctangent. For \(1-\rho\le1/8\), expand
\((1-z)-e^2(1-z)/((1-z)^2+e^2)\) in the support deficit \(z\).
Integrating the coefficient recurrence against \(z^3\) preserves the
fourth-order gauge at support.

On a resolved partial support, use \(a=|g|\) in the arc roots. The shell angle satisfies
\[
 \phi'(\rho)=\frac{\kappa-\rho^2}
 {\rho\sqrt{(\rho-a)(\rho+a)(L-\rho)(L+\rho)}} .
\]
Integration by parts gives the Morris scalar
\(-280/(\pi h^2)\int_a^1 P(\rho)\phi'(\rho)\,d\rho\). An interior
query adds the full-support radial integral since the shell at \(a\)
has angle \(\pi\). Use one affine radial interval for \(a\ge 1/2\), split at
\(\sqrt{a}\) for \(1/8\le a<1/2\), or split at \(a^{2/3}\) and
\(a^{1/3}\) for smaller admitted gaps. These geometric cuts balance the
expansion distances from the radial pole. At the lower end include
\((1+x)^{-1/2}\) in the integration weight,
where \(x\) is the interval's centred coordinate in \([-1,1]\).

Let \(F\) be the analytic inverse root factor of \(\phi'\), leaving
\(\kappa-\rho^2\) as a degree-two polynomial. With \(DF'=NF\)
and \(Q=\rho^2+e^2\), \(U=F/Q\) and \(V=FP\) satisfy
\[
 DQ U'=(NQ-DQ')U,\qquad
 D V'=N V-\rho' D\rho^3(1-\rho)^3 U .
\]
Here derivatives use \(x\). Normalize the leading coefficients of the
denominators, then advance both Taylor rows together with recent coefficients
only. Each term is contracted into an elementary analytic moment. For the
lower interval, \(B_0=2\sqrt2\) and
\((n+1/2)B_n=\sqrt2-nB_{n-1}\). The upper moments are zero for odd degree
and \(2/(n+1)\) for even degree. The regularized profile uses no numerical
integration, nested special-function calls or numerical pair workspace.

For \(|g|<1/32\), separate a proximal interval ending at \(b=.04\).
Let \(G(\rho)=P(0)-P(\rho)\). Combining the lower radial piece with
the remainder gives

\[
 F=P(0)\phi(b)-\int_{|g|}^{b}G(\rho)\phi'(\rho)\,d\rho
       +\int_b^1 P(\rho)\phi'(\rho)\,d\rho .
\]

This identity includes the full inner shells for interior queries. The
substitution \(t=\sqrt{\rho^2-g^2}\) removes both lower roots. The
remaining \(G(\rho)/\rho^2\) is regular at zero and expands in
\(\rho/\eta\), with \(\rho\le b<\eta=1/20\). In coordinates scaled
by \(b\), write \(a=|g|/b\), \(t_b=\sqrt{1-a^2}\), and
\(K_n=\int_0^{t_b}(a^2+t^2)^{n/2}\,dt\). Then
\((n+2)K_{n+1}=t_b+(n+1)a^2K_{n-1}\). The remaining four fixed
outer panels use the same analytic recurrence as the resolved chart.
The equal-radius and exact on-wall limits therefore use the same
physical regularization and finite damping.

For smaller discs the active radial arc ends at \(\min(1,L)\).
When the far-circle root approaches that endpoint, reverse the last
panel so that \(L-\rho\) supplies the same analytic root weight as
the near-circle root. The truncated panel on \([x_0,1]\) has moments
\[
 (n+\tfrac12)B_n=\sqrt2-x_0^n\sqrt{1+x_0}-nB_{n-1},
 \qquad B_0=2(\sqrt2-\sqrt{1+x_0}).
\]
Nearly centred contained discs take the exact circle flux of
\(G(\rho)/\rho^2\) against \(R-D\cos u\). An expansion about
\(\rho^2=R^2+D^2\) contracts its coefficients into ordinary cosine
moments and avoids the subtraction of two close radial endpoints.

The range is \(.125\le R\le16\), including \(g=0\).
At the actual oblique moving-obstacle site the standalone scalar integrates
the physical regularized kernel and a supplied reflected velocity difference
gives the expected damping. Centred, enclosing and empty supports have exact
radial/zero limits. An authored direction varying over the solid requires
its own physical weighting.
[Morris scalar and mesh regression](../../tests/fluxbridge/test_disc_morris_viscosity.py)
· [Morris scalar source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-morris-viscosity-20261125/README.md)
· [Small-disc projected and Morris source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-small-viscosity-20261125/README.md)
· [Signed near-wall and matched controls](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-short-and-contained-20261125/README.md)
· [Authored-wall continuation source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-morris-authored-wall-20261125/README.md)

#### Cartesian Morris moments

The first two spatial degrees use the same regularized C2 profile. In support
coordinates let \(f=(1-\rho)^3/(\rho^2+e^2)\), \(e=1/20\),
\(g=D-R\), \(L=D+R\), and
\(N=(\rho^2-g^2)(L^2-\rho^2)\). In the frame whose first axis points toward
the authored centre, the first moment and second-moment anisotropy are
\[
 M_e=-\frac{140}{\pi D}\int_{|g|}^{\min(1,L)}\rho^3 f\sqrt{N}\,d\rho,
 \qquad
 Q_{ee}-Q_{tt}=-\frac{140}{2\pi D^2}
 \int_{|g|}^{\min(1,L)}\rho^3 f(\rho^2+gL)\sqrt{N}\,d\rho .
\]
The first moment has physical units \(L^{-1}\), and the second moment has
units \(L^0\). The trace of \(Q\) uses
\(\rho^2 K=-(140/\pi)\rho^2(1-\rho)^3-e^2K\).
The second trace shares the scalar Morris calculation and an ordinary
radial occupancy. A centred or enclosing support has zero first moment
and an isotropic second moment.

C4 and C6 replace the numerator \(f\) by the corresponding slope
polynomial. The cubic outer profile replaces \(\rho^3\) by \(\rho^2\)
in the weighted integrands. Its inner correction doubles the radial
coordinates and the regularization \(e\), then subtracts \(1/4\) and
\(1/8\) for the first and second moments. For every kernel the second
trace uses \(\rho^2 K=\rho W'(\rho)-e^2 K\), with the same ordinary
radial moment as the rank-four projected tensor.

The weighted harmonics share the regularized positive-root expansion.
On an affine radial panel the normalized function \(F=\sqrt{P}/Q\) satisfies
\(P Q F'=(P'Q/2-PQ')F\), where \(P\) is the product of the active linear
circle factors and \(Q=\rho^2+e^2\). Analytic root moments contract the
requested polynomial coefficients. The endpoint panels extract one
square root and reverse the far endpoint when a disc is contained.
The proximal chart uses \(t=\sqrt{\rho^2-g^2}\) and the bounded expansion
of a regularized rational factor on \(\rho\le1/32\). Each interaction
uses one rolling coefficient state and the requested harmonics.

These are query-centred Cartesian moments on the actual curved solid.
An authored affine wall velocity may contract the first moment directly.
The fixed wall-distance polynomial contracts the same six requests.
A turning normal defines a different variable tensor over the solid.

For the C4 and C6 scalar use their power-five and power-seven
support deficits with the respective kernel slope polynomials. Polynomial
division by the shared regularization gives one anchored logarithm and
arctangent in each primitive. The cubic scalar uses a power-two outer
profile and subtracts a half-support correction proportional to
\(\rho^2(1-2\rho)^2/(\rho^2+e^2)\). Under \(\tilde\rho=2\rho\)
the correction has radius and distance doubled, regularization \(2e\),
and half the outer profile's amplitude. The wholly contained near-centre
case uses the regularized primitive about the origin and an expansion in
squared-radius variation. The public tests use the same
six C2 requests on a disc, directed polygons and triangle fans, with
inscription error measured separately.
[Public Morris correctness and scoped execution](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-morris-operational-parity-20261125/README.md)
· [Morris scalar across all radius regimes](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-viscosity-parity-all-radii-20261125/README.md)

### Cubic, C4 and C6 first spatial moments and physical loads

For each kernel use the radial primitive
\(P(\rho)=\int_\rho^1 \sigma W(\sigma)\,d\sigma\). With the unit support
coordinate \(y=(x-q)/h\), \(\nabla_yP=-y W(\rho)\).
The disc boundary therefore supplies the first moment along the axis
from the query to the disc centre. Integrating the radial projection by
parts on the authored arc gives the dimensionless inward magnitude
\[
 M_1=\frac{1}{D}\int_g^1 \rho W(\rho)
           \sqrt{(\rho^2-g^2)((D+R)^2-\rho^2)}\,d\rho .
\]
The two square roots and the powers of the support deficit share the
resolved or short-arc gradient contraction. The remaining polynomials are the actual
kernel factors multiplied by \(\rho\). For the cubic kernel evaluate the
normalized \((1-\rho)^3\) basis on both support scales. If those two
first moments are named \(F_1,F_2\), the cubic moment is
\((8F_1-F_2/2)/7\). The factor of one half in the inner moment accounts
for the spatial coordinate after changing variables.

Use \(h M_1\) to restore physical length and add \((q-c) M_0\) for a
disc-centred field coefficient. The same first moment is the contribution
to the torque lever for constant point resistance with constant skeleton
velocity. The force, compact coefficients and work use the matching kernel
occupancy. These operations use \(.125\le R\le16\) for noncentric partial
supports and wholly contained small discs. Centred, enclosed and
disjoint contributions have their exact limits. The independent
oblique circle test measures first moments, polygon convergence, linear
field values and their physical coefficient transpose. Material regressions
measure the force, work, compact coefficients and torque for all four
kernels against separate integrals of their respective profiles.
For the corresponding first weighted gradient, define
\(Q_{ij}=\int y_i\partial_{q_j}W\) in support units. Integration by
parts gives the trace
\(\operatorname{tr}Q=2M_0-\int_{\partial S} (y\cdot n)W\).
The same inverse-root contraction as the Hessian trace uses the kernel
value coefficients in this flux. The tangential entry is
\(M_0-M_1/D\) from differentiating the inward moment direction. Thus its
normal-minus-tangent entry is \(2M_1/D-\int_{\partial S} (y\cdot n)W\).
At exact centre, both diagonal entries are \(M_0-\pi R^2 W(R)\); an
enclosed support gives the identity. The two cubic pieces reuse the same
flux with their properly scaled radii and their area coefficients. The
dimensionless tensor contracts with the kernel gradient and the field
coefficient in the same disc-centred coordinate translation.

For long or wholly contained small arcs, evaluate the kernel profile
against the same endpoint moments as the unweighted jet. Set
\(T=-2R^2\int W(\rho)\sin^2u\,du\) and
\(B=-2R\int (R-D\cos u)W(\rho)\,du\).
An integration by parts in the circle angle gives \(M_1=-DT\).
The endpoint term vanishes at support or around the complete circle.
The weighted gradient is
\[
 Q=(M_0+T)I+(B-2T)ee^T .
\]
The lower elliptic seeds and upper angular recurrences are shared
with occupancy and the ordinary derivatives when requested in the same
bundle. The field derivative and constant-resistance body torque retain
only the contracted rows, with no numerical pair cache.

[Linear field and mesh regression](../../tests/fluxbridge/test_disc_higher_fields.py)
· [Constant point material regression](../../tests/fluxbridge/test_disc_constant_material.py)
· [Higher-kernel field and material qualification](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-higher-kernel-fields-material-20261125/README.md)
· [Small-disc first moments, fields and material source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-small-higher-kernel-consumers-20261125/README.md)

### Fluid affine reconstruction

For the affine material, supply the local fluid gradient \(L\) so
\(u_f(x)=u_i+L(x-q)\). Given the disc-centred skeleton
\(u_s(x)=u_0+U(x-c)\), the relative coefficients in the query chart are
\(v_0=u_i-u_0-U(q-c)\) and \(V=L-U\).
Contract those coefficients against the same occupancy, first moment and
second moment as the point material. For stress \(D(v_0+Vy)\) with
physical \(y=x-q\), the base force is its negative mass-weighted
integral. The gradient load is the negative mass-weighted first stress
moment about \(q\), and the skeleton reaction uses the positive stress
moments about \(c\). The body torque shifts those reaction moments only
once, after integration.

The device action evaluates the mean slip and the centred covariance for
dissipation. The forcing row follows the existing affine contract
\(b_{\mathrm{affine}}=A u_i-\int D(u_f-u_s)W\).
The caller's reconstruction transpose completes the physical particle
force, using a gradient load that already includes mass. The oblique
fixture checks that skeleton work plus the transposed fluid work equals
minus dissipation, with the signs, units and resolved geometry held fixed.
[Affine reconstruction and physical transpose regression](../../tests/fluxbridge/test_disc_affine_reconstruction.py)
· [Affine reconstruction source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-affine-reconstruction-20261125/README.md)

### C2 third spatial moments and physical degree-three fields

The fully symmetric third moment has the same two angular contractions
as the quadratic kernel-gradient moment. Its unit-support trace and
normal-tangent-tangent entry are
\[
 T_3=D^{-1}\int_g^1 \rho^3 W(\rho)\sqrt N\,d\rho,\qquad
 C_3=(12D^3)^{-1}\int_g^1 \rho W(\rho)N^{3/2}\,d\rho ,
 \qquad N=(\rho^2-g^2)((D+R)^2-\rho^2).
\]
The two support profiles use the actual C2 value factor
\((1-\rho)^4(1+4\rho)\). Multiplication by \(h^3\) restores the physical
third moment. The zero odd moments at centre or complete support
enclosure follow from radius symmetry.

The disc-centred degree-three field shifts all lower moments by the
componentwise binomial theorem. Descending by total degree keeps the
source moments live through their final use, then replaces them in the
same local state. Resident and streamed values and physical coefficient
loads contract the same ten weights. Noncentric partial supports are
resolved. The typed oblique mesh check integrates the zero-mean cubic
angular primitives on the independently refined straight edges.
[Cubic field and mesh regression](../../tests/fluxbridge/test_disc_cubic_fields.py)
· [Cubic field source and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-cubic-field-20261125/README.md)

The same constant resistance and affine velocity laws apply to C2, C4,
C6 and cubic. Compact A/b uses only the mass and first spatial moment.
It covers contained and clipped small discs. Work, force and the dual
traction moments use the resolved second-moment domain. The cubic
second moment includes the exact half-support correction.

[Four-kernel affine material verification and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/disc-higher-affine-material-parity-20261125/README.md)
