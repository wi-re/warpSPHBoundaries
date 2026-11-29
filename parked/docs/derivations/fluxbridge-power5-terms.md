# Fifth-power triangle moments and kernel derivatives

The canonical `Evaluator` provides triangle P0 scalars, gradients and Hessians for
C2/C4/C6/cubic in FP32/FP64, including mixed ordinary/powered bundles. The [two linear scalar weights for all four kernels](fluxbridge-power5-first-moments.md)
use a separate first-moment identity. Raw scalar bundles through ninth-degree weights
and derivatives through degree nine use bounded query reduction.
Complete scalar degree families reach nine for all four kernels in
FP32 and FP64.
The separate weighted/angular construction derived
below is a rejected candidate in its failed exterior cells, not supported
numerical coverage. Its implementation/sources are preserved for diagnosis;
no public flag bypasses the canonical rejection.

Repeated/reordered supported requests retain their output order. All execution
uses ordinary selected precision, with no numerical/method fallback. Complete
cost/storage acceptance is still open; see the [numerical inventory](../fluxbridge-cost-stability.md#fifth-power-term-extension).
A raw weighted bundle can include direct ordinary requests for C2, C4 or C6.
The powered and ordinary query producers use the same adjacency and write
their own final output columns. This keeps their weight contractions and
physical scales independent and retains zero pair weights or analytic workspace.
[Ordinary and powered mixed-bundle evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-ordinary-mixed-20261123/README.md)

The cubic path reads the authored ordinary plan and contracts each shared
edge primitive into its distinct ordinary output. Duplicate ordinary
requests share the same interaction-local state. The same adjacency drives
the powered and ordinary stages, with zero pair results or analytic
workspace. The original lower-order comparison covers 15 ordinary components
together with advanced powered weights, repeated columns and empty rows.
[Cubic mixed-bundle evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-cubic-ordinary-mixed-20261123/README.md)

Ordinary polynomial weights through degree two use the same local
contraction for values, gradients and symmetric Hessians with all four
kernels. The mixed comparison includes all 39 eligible ordinary
components, duplicate jets, weighted fifth-power terms and empty rows.
The maximum scaled errors are `8.58e−7` FP32 and `8.05e−15` FP64.
[Quadratic ordinary mixed-bundle evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-ordinary-quadratic-mixed-20261123/README.md)

Extending the same contraction to cubic weights passes all 63 ordinary
components in the mixed comparison. The FP32 and FP64 maxima are unchanged
on CPU and CUDA.
[Cubic ordinary mixed-weight evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-ordinary-cubic-mixed-20261123/README.md)

Mixed bundles of these ordinary terms with the unweighted fifth-power jet
and the two linear scalar weights also use bounded query reduction. They
retain no pair results or analytic workspace.
[Mixed unweighted jets and first moments](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-p0-p1-ordinary-mixed-20261123/README.md)

The [original scalar derivation](fluxbridge-power5-scalar.md) describes the
positive line and support-tail primitives reused here.

## Physical profile and units

Let `y=(z-x)/h`, `r=|y|`, and `W_h(z-x)=C h^-2 w(r)` in two dimensions.
`Request(alpha, derivative, profile="kernel_power5")` returns

```
int_solid (z-x)^alpha * d_x^derivative [W_h(z-x)^5] dz.
```

The derivatives act on the kernel, not on the polynomial weight. Consequently
the support scaling exponent is `|alpha|-8-|derivative|`. The tensile consumer
uses the two P0 gradient components divided by five:
`T = (1/5) int grad_x(W_h^5) = int W_h^4 grad_x W_h`, with units `L^-9`.
A weighted derivative must not be mistaken for the total query derivative of a
weighted integral. No VJP/JVP or native backend is introduced.

At support one, the fifth-power shapes are positive factorizations:

| Kernel | Shape without C^5 | Polynomial degree |
|---|---|---:|
| Wendland C2 | `(1-r)^20 (1+4r)^5` | 25 |
| Wendland C4 | `(1-r)^30 (1+6r+35r^2/3)^5` | 40 |
| Wendland C6 | `(1-r)^40 (1+8r+25r^2+32r^3)^5` | 55 |
| Cubic, `r<=1/2` | `(1/2-3r^2+3r^3)^5` | 15 |
| Cubic, `r>=1/2` | `(1-r)^15` | 15 |

Exact rational compiler algebra builds Bernstein coefficients. The cubic inner
and outer pieces are integrated separately; subtracting expanded powered
profiles would reintroduce large cancellation. Neither profile preparation nor
runtime evaluation uses quadrature, sampled/fitted profiles or host numerical
libraries. The normalizer is the existing physical `C^5`.

## Analytic moment union and rejected weighted construction

Write `f=w^5` and `a=-f'/r`. On an oriented edge, use unit tangent `t`, outward
normal `n=(t_y,-t_x)`, signed height `b`, and coordinate `s`:

```
y = b*n + s*t,       r^2=b^2+s^2.
```

The producer supplies only requested orders of `int s^j f ds` and
`int s^j a ds`. A degree-d Hessian needs tangential order at most d+1 (ten at
degree nine). This is a short interaction-local vector, not a global Cartesian
moment pack. The polynomial restriction and two shared Bernstein/Pearson seeds
are reused across these orders. Odd tangential orders are finite beta
contractions; even orders consume the same positive finite recurrence.
Distant endpoint intervals use a support-anchored primitive so common prefixes
are never formed and then subtracted.

For raw polynomial moments, define `D_theta=-y_y*d_yx+y_x*d_yy`. Exact compiler
algebra solves

```
D_theta A_alpha = y^alpha - mu_alpha*r^d,
mu_alpha = 0 if either exponent is odd,
mu_alpha = (alpha_x-1)!!*(alpha_y-1)!!/d!! otherwise.
```

Green's identity then gives

```
M_alpha = int y^alpha*f dy
        = mu_alpha*S_d - sum_edges int s*A_alpha(y)*f ds,
S_d = int r^d*f dy.
```

Only requested even radial degrees survive: at most 0,2,4,6,8. They reuse the
scalar regular/tail Green construction with `Q_d(r)=int_r^1 u^(d+1) f(u) du`.
The tail field is used only where its pole is outside the solid; the existing
near-query regular field and analytic circle/angle contribution remain.
The generalized shared seed uses degrees through 66. Its small-kappa
continuation has 36/64 terms in FP32/FP64; an exact static certificate bounds
the omitted tail below 2^-28/2^-58 over that compiled degree/seed domain. This
truncation certificate does not bound selected-type rounding. Lower moments
are cheap scalar expressions in the same live traces; no vector
of all 55 Cartesian moments is retained.

For kernel derivatives, integration by parts yields

```
G_alpha,i = -sum_edges n_i * int y^alpha*f ds
            + alpha_i*M_(alpha-e_i),
H_alpha,ij = -sum_edges n_i * int y^(alpha+e_j)*a ds
             - alpha_i*sum_edges n_j * int y^(alpha-e_i)*f ds
             + alpha_i*(alpha_j-delta_ij)*M_(alpha-e_i-e_j).
```

Terms with zero prefactors are absent. Both the sign and the lower-weight
contributions matter. The support-circle trace vanishes for f and a. The cubic
knot is an internal split of one continuous physical profile, not another
boundary force. These formulas produce kernel Hessians, not differentiation of
the evaluation program. C6 FP32 Hessians are checked directly with their
slope-only producer; the gradient in both precisions shares the tensile boundary primitive.

## Complete-support endpoint factorization

On a complete closest-point-to-support segment, write
`g(r)=(1-r)^B P_L(r)` for either `g=r*f` or `g=-f'`. With
`r=c+(1-c)u`, the restricted coefficients are exactly

```
v_i = (1-c)^B * P_i|[c,1] * choose(L,i)/choose(B+L,i),  i<=L,
v_i = 0,                                                    i>L.
```

Only the smaller factor P is interpolated. In particular C6 does not accumulate
forty rounded interpolation steps for its vanishing factor. Ordinary scalar
`exp(B*log1p(-c))` evaluates that common factor; the CPU implementation uses the
standard corrected-log expression because Warp's restricted CPU math header
does not declare log1p. There is no wider or paired accumulator.

A crossing interval with distant endpoints is the complete even primitive
minus its two support tails. Its odd orders are the difference of those tails.
This avoids subtracting saturated closest-point prefixes. For other intervals,
the existing closest-point and support charts retain their analytic guards.

## Execution, storage and limits

Static compilation prunes profiles, orders and radial degrees from the actual
request union. Integration passes are grouped by requested weight degree and derivative
order. They recompute local endpoints when keeping unrelated consumers live
would spill. A tensile vector needs one integration launch. A complete P0 bundle uses
two groups for C2/C4/cubic and three for C6, where the gradient uses the shared
tensile primitive. The archived 330-column candidate used 29
integration launches, before the existing reduction/gate launches. This cost
is not qualified throughput or a claim that the whole union is evaluated once. They write disjoint requested
columns into the same existing interaction-result array. For radial-dependent
weighted Hessians, the field/lower-weight and slope contributions have separate
local lifetimes and accumulate a raw sum into those same result columns; the
normalizer is applied once after that sum. The measured odd-degree path stays
unsplit because splitting it increased spills. Eligible low-order ordinary columns in a mixed batch use their direct local
weights. Staged ordinary columns retain their planned workspace. Both preserve
the requested order. Query reduction and
existing invalid/stale/capacity gates remain canonical.

For a powered-only batch, analytic workspace and device profile tables are
**zero bytes**. A raw bundle of the available scalar and derivative weights
reduces directly into query outputs by default. The requested interaction
results for explicit transpose preparation of unweighted jets or linear
scalars, and the query outputs, each occupy
`scalar_bytes * capacity * number_of_requested_outputs` for their respective
capacities. Those output bytes are reported separately. Mixed batches allocate
the same analytic workspace as their ordinary-request control. There are no new
retained/transient analytic buffers, caches, channels, shared arrays or larger
worker pools. Compiler registers, stack and spills are separate gates.
The C6 FP64 unweighted scalar uses the same analytic formula at Warp CUDA
optimization level 2 on driver-JIT PTX when the optimization level is automatic.
The measured bounded, collected, field and coefficient-load actions then
use zero local bytes. The O3 direct CUBIN control uses 96, 72, 120 and
112 local bytes in those actions. The bounded path retains zero pair results.
Mixed contexts have their own resource qualification.
[Matched C6 FP64 P0 measurements](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-c6-p0-ptx-o2-20261124/README.md)

Known limitations are specific:

- The angular primitive can contain large Cartesian terms while a positive
  exterior moment is tiny. The degree-nine y-weight witness loses substantial
  relative accuracy in FP32. Its small absolute error is not acceptance. The
  inventory requires relative error for every positive exterior scalar weight.
- The rotated thin weighted C6 Hessian `alpha=(0,1), derivative=(1,1)` exceeds
  the FP32 budget (1.432e-5). The unweighted C6 gradient uses a different
  identity in production. Its boundary flux is `−Σ n ∫ W^5 ds`. On one side
  of an edge’s perpendicular foot, subtracting two antiderivatives cancels
  their common complete-chord constant. Subtract the two remaining tails
  directly in that chart. This preserves the sign of both small exterior
  components. Apply the raw normalization `(78/(7π))^5 h^-9` once per result.
- Dense high-degree generated bundles spill despite zero explicit scratch
  (cached-code peak stacks: 72/88/72/224 bytes for C2/C4/C6/cubic).
  Static resource checks must qualify the final grouping; no storage-free claim
  follows from source-local arrays.
- Complete throughput, preparation/search/stage costs, allocator peaks, and
  executed traffic/occupancy are not inferred from small correctness fixtures.
  CPU and CUDA and both precisions are separate qualifications.

## Unweighted C6 FP32 scalar seed

The degree-56 endpoint seed switches to a positive continuation at
`κ = .045` in the unweighted C6 FP32 scalar stage. Here `κ = 2c/(R+c)`
for the clipped line distance `c` and endpoint radius `R`. The integer
finite-part formula loses digits near the previous `.08` crossover
on translated thin cells. The ratio of successive positive terms is
bounded by `1−κ`. Stopping at `term ≤ 2⁻²⁴ κ sum` therefore bounds
the omitted tail by `2⁻²⁴ sum`. At the crossover the two seed indices
require 240 and 213 terms to meet the bound. Increasing `κ` reduces the
term ratios, and the seed indices are nondecreasing, so the existing
256-term cap suffices over the positive branch.

This specialization applies to raw, bound-field and physical
coefficient-load evaluation, including mixed triangle requests whose
unweighted scalar weights form their own stage. The independent clipped
control covers both windings and two supports over 13 geometries.

## Raw linear-weighted gradients

For a linear weight `yₐ`, the fixed-weight first derivative is
`−∫∂T yₐ f nᵢ ds + δₐᵢ ∫T f dA` in unit-support coordinates.
The public result applies `h^-8`. The bounded raw action computes the needed
traces and the lower scalar moment in the selected precision and reduces
directly over the query's resident adjacency. Repeated requests share one
local result. It retains neither an analytic workspace nor pair results.
FP64 C6 keeps its four outputs together. Splitting its diagonal and
cross components was slower and increased driver-reported local storage.
The remaining FP64 C6 local-storage gate stays open. The bounded constant-field
and coefficient-load actions use the same local weights. Mixed ordinary and
weighted derivative bundles remain open.

## Raw linear-weighted Hessians

For the unit-support Wendland fifth power `f`, define
`g=f'/r` and `k=g'/r`. The physical kernel Hessian before scaling is
`δᵢⱼ g + yᵢ yⱼ k`. With the linear weight held fixed, this yields
two volume moments of degrees one and three. Both radial profiles are
ordinary polynomials with their smooth limits at the origin.

For a homogeneous monomial `p_d` and a radial profile `F`, use the
regular field `y p_d(y) H_d(r)`, where
`H_d(r)=r^(-d-2) ∫₀ʳ u^(d+1) F(u) du`. Its divergence is
`p_d(y)F(r)`. The boundary flux has the signed perpendicular height as
a factor. This reduces the large cancelling edge traces on thin triangles.
The degree-`N` positive Bernstein coefficients obey
`(i+d+2) H[d,i] = F[i] + i H[d,i-1]`, with `H[d,-1]=0`.
For C4/C6 the two profiles use the same endpoint seed degree for the required
tangential moments. The regular chart requires the entire triangle within
support and applies when it contains the query. In FP32 it also applies to an
exterior query within `h/8` of a triangle edge or vertex, where separate
boundary terms can cancel. The same FP32 chart uses the degree-two density
`−yₐ yᵢ g` for first derivatives. Other cells use the kernel boundary
expression. The raw Hessian action applies `h^-9` and uses the same bounded
adjacency reduction as the gradients. C6 FP64 separates the components that
consume the lower-order boundary trace into their own stage.

The independent test covers both windings, 13 geometries and two supports.
The combined linear gradient and Hessian comparison checks 2,080 components
per precision and device. Its maximum scaled errors are 3.02e−6 FP32 and
4.95e−14 FP64 before the near-edge extension. Constant-field and coefficient-load
consumers use the local weights below.
[Linear Hessian evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-linear-hessians-20261123/README.md)
· [Near-edge control and current FP32 timings](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-linear-derivatives-near-edge-20261123/README.md)

## Raw quadratic-weighted derivatives

The fixed-weight integration-by-parts formula gives the six quadratic gradient
components and nine symmetric Hessian components. The slope trace has degree
three in the tangential coordinate. The final lower-volume term is unweighted
and contributes only when the two derivative axes can both be removed from
the monomial. The raw action applies `h^-7` for gradients and `h^-8` for
Hessians. It reduces the requested components directly over resident adjacency.
The FP64 C4, C6 and cubic Hessian actions accumulate the lower-order part into
the query outputs after the slope pass, reducing the live compiler state.

The independent comparison checks 3,120 components per precision and device,
including both windings and both supports. The maximum scaled errors are
3.55e−6 FP32 and 1.10e−14 FP64. Constant fields and coefficient loads use the
local weights below. The C6 FP32 near-edge regular chart also applies to
quadratic weights when the entire triangle lies within support.
[Quadratic derivative evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-quadratic-derivatives-20261123/README.md)
· [Quadratic near-edge evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-quadratic-regular-near-edge-20261123/README.md)

## Raw cubic-weighted derivatives

The fixed-weight boundary formula also applies to the four cubic monomials.
The gradient requires moments through degree two in its lower-volume term.
The Hessian uses one slope trace through tangential degree four and a
lower-order field trace. The remaining area moment, when present, is linear.
The raw action applies `h^-6` for gradients and `h^-7` for Hessians.

The independent comparison checks 4,160 components per precision and device
on both windings and supports. Its maximum scaled errors are 1.79e−6 FP32
and 7.58e−15 FP64. The bounded constant-field and coefficient-load actions
also use these weights.
[Cubic derivative evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-cubic-derivatives-20261123/README.md)

## Raw quartic-weighted derivatives

The quartic gradients use a lower cubic moment. For the Hessians the slope
trace has tangential degree five and the lower area moment, when present, is
quadratic. The raw action applies `h^-5` to gradients and `h^-6` to Hessians.
The independent 5,200-component check per device and precision gives maximum
scaled errors of 2.18e−7 FP32 and 4.25e−16 FP64. The bounded constant-field
and coefficient-load actions also use these weights.
[Quartic derivative evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-quartic-derivatives-20261123/README.md)

## Raw quintic-weighted derivatives

The six degree-five weights use the fixed-weight boundary formulas. The
gradient's lower moment is quartic. The Hessian uses a slope trace up to
tangential degree six and a cubic lower area term when required. The raw
action applies `h^-4` to gradients and `h^-5` to Hessians. The independent
comparison covers 6,240 components per precision and device. Maximum scaled
errors are 1.65e−7 FP32 and 4.47e−16 FP64. The FP64 Hessian stages write the
slope and lower-weight contribution to the same requested outputs, ending each
producer's lifetime before it launches the next. The higher-weight FP64
compiler-local frames remain open.
[Quintic derivative evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-quintic-derivatives-20261123/README.md)

## Raw sextic and septic weighted derivatives

The sextic weights apply `h^-3` to gradients and `h^-4` to Hessians. The
septic weights use `h^-2` and `h^-3`. Both use the same fixed-weight
boundary identities. Their FP64 Hessians stage slope and lower-weight
traces directly into the requested output. The independent comparisons
check 7,280 sextic and 8,320 septic components per type and device. The
worst scaled errors are `2.46e−8` and `1.48e−8` in FP32, and `8.95e−17`
and `3.75e−17` in FP64. [Sextic derivative evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-sextic-derivatives-20261123/README.md)
· [Septic derivative evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-septic-derivatives-20261123/README.md)

## Raw octic-weighted derivatives

The degree-eight fixed-weight kernel gradients and Hessians use `h^-1`
and `h^-2`, respectively. The FP64 Hessians put the slope and the
lower-weight contribution in separate launches and accumulate directly
into the requested results. The clipped comparison checks 9,360
components per device and precision, with maximum scaled errors
`2.61e−9` FP32 and `1.02e−17` FP64.
[Octic derivative evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-octic-derivatives-20261123/README.md)

## Raw ninth-degree weighted derivatives

The degree-nine gradient is independent of support units after normalization.
The Hessian applies `h^-1`. The clipped comparison checks 10,400
components per device and precision. The FP32 cubic Hessian separates the
edge slope from its lower trace without retaining a pair result.
The maximum scaled errors are
`2.05e−9` FP32 and `5.41e−18` FP64.
[Ninth-degree derivative evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-ninth-derivatives-20261123/README.md)

## Raw quadratic scalars

For each radial profile `F`, let `Q(r)=∫ᵣ¹ u F(u) du`. Holding the weight
fixed and integrating `∂ⱼ Q = −yⱼ F` by parts gives

    I[α,F] = −∫∂T nⱼ y^(α−eⱼ) Q ds + (αⱼ−1) I[α−2eⱼ,Q].

The lower moment disappears when `αⱼ=1`. Thus the xy moment uses one
linear trace. For the y² moment the additional area term is `∫T Q dA`.
Both terms have the original support and the same closed positive radial
profiles. Cubic's iterated inner masses include the corresponding outer
mass evaluated at the knot. The radial polynomial degree increases by two
at each iteration and the tangential order decreases by two, so the line
primitives can share their endpoint seed degree.

The boundary chart forms signed projections in physical coordinates before
support scaling. It forms deficits for authored endpoints from the physical
offset, avoiding a radius reconstructed from rounded projections. The raw
action applies `h^-6` and retains no pair results. The independent test checks
624 components per precision and device, with maximum exterior relative
errors of 6.98e−6 FP32 and 1.98e−14 FP64. The FP32 maximum is the rotated
C6 y² control at support 0.7.
[Quadratic scalar evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-quadratic-scalars-20261123/README.md)

## Constant fields and coefficient loads

The caller-owned bound action accepts pure fifth-power scalar, gradient and
Hessian bundles through degree nine for C2/cubic, eight for C4 FP32,
seven for C4 FP64 and six for C6,
including mixed weight and derivative degrees. The raw precision-specific
scalar limits also apply to bound scalar requests. For each pair it applies the same physical support exponent as
the raw action. The field result contracts these weights with constant element
coefficients. The transpose multiplies the load by the query volume and the
same local weights before adding the coefficient reaction for that element.
Reverse adjacency is explicit. Neither operation retains pair weights or
analytic workspace.
[Bound field and coefficient-load evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-weighted-fields-20261123/README.md)
· [Unweighted jets and low-weight mixed bundles](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-low-mixed-20261123/README.md)
· [Bound quadratic derivative evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-quadratic-derivatives-20261123/README.md)
· [Bound cubic weight evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-cubic-weights-20261123/README.md)
· [Bound quartic weight evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-quartic-weights-20261123/README.md)
· [Bound quintic weight evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-quintic-weights-20261123/README.md)
· [Bound sextic weight evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-sextic-weights-20261123/README.md)
· [Bound septic weight evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-septic-weights-20261123/README.md)
· [Bound octic weight evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-octic-weights-20261123/README.md)
· [Bound ninth-degree weight evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-ninth-weights-20261123/README.md)

## Raw cubic scalars

For x²y and xy², choose the axis where the exponent is one. The lower area
term vanishes and the boundary trace uses a quadratic polynomial times the
first tail. For x³ and y³ the lower area term is a linear moment with the first
tail as its radial profile. Applying the same identity adds twice a constant
trace of the second tail. It shares the endpoint seed because its radial
degree rises by two as the tangential order falls by two.

The action applies `h^-5`. The independent comparison covers 832 components
per precision and device with worst exterior relative errors of 9.74e−6 FP32
and 3.29e−14 FP64. Both maxima occur on the rotated C6 y³ control at support
0.7.
[Cubic scalar evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-cubic-scalars-20261123/README.md)

## Raw quartic scalars

The x³y and xy³ components use a single cubic trace of the first radial tail.
For the remaining three weights, a second integration by parts adds a linear
trace of the second tail and its unweighted area moment. The pure fourth powers
multiply both of those contributions by three. The shared endpoint seed
serves both traces and the radial area term.

The exterior chart evaluates the deficit of an authored endpoint as
`(h²−|z−x|²)/(h(h+|z−x|))`, recovering the square-product roundoff with
ordinary selected-type FMA. The rotated C6 y⁴ at support 0.7 now has relative
error 6.22e−6 FP32. The independent check covers 1,040 components per precision
and device, with worst exterior errors of 6.22e−6 FP32 and 3.55e−14 FP64.
The action applies `h^-4`.
[Quartic scalar evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-quartic-scalars-20261123/README.md)
· [Higher-degree scalar probes](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-higher-scalar-probes-20261123/README.md)

## Raw quintic scalars

Choose the odd exponent axis in each degree-five weight. The first boundary
trace carries a Cartesian degree-four polynomial, the second carries degree
two when the chosen exponent is at least three, and the pure fifth powers
add eight times the constant third-tail trace. This uses the same endpoint
seed degree for all three tails and folds each trace at the cubic knot.
The action applies `h^-3`. In C6 FP32, let `c` be the absolute unit edge
height and `d = 1-r` the radial deficit of an endpoint. The bounded
support-anchored primitive applies on one side of the foot when both
deficits satisfy `d/(1-c) <= 0.9`. This limit controls the positive
recurrence remainder. The cubic knot at radius one half does not
constrain the single Wendland chart.

When two interior endpoints on the same side straddle the transition,
split the interval at `d_m = 0.9 (1-c)`. Its tangential coordinate has
magnitude `sqrt((1-c-d_m)(1+c-d_m))`. Compute the part toward the foot
with the existing prefix difference and the part toward support with
the existing tail difference. All three traces share the split's
endpoint seed. The tail contraction precedes multiplication by its
vanishing powers. A fixed binary factor in the compiler coefficients
and its inverse in the final normalizer keep resolved physical terms
above the FP32 subnormal range while the weights are combined.

The C6 quintic scalar addition covers both pure fifth powers. On the
resolved clipped square, the relative error of `x^5` is `1.10e-6`,
and the former rotated `y^5` witness is within `5.70e-6`. See the
[public gates and matched costs](../fluxbridge-cost-stability.md#fifth-power-term-extension).

## Raw sextic scalars

The odd-odd weights choose an odd exponent axis and use up to two boundary
traces. The even-even weights use three traces of tangential degree five,
three and one and the unweighted area integral of the third radial tail.
The pure powers multiply that area term by 15 and the mixed even powers
by three. The cubic spline evaluates each tail with the appropriate knot
factor. The action applies `h^-2`. C6 FP32 uses the same conditioned trace
as quintic. On an exterior triangle the signed winding around the query
is zero, so the area residual can use the support-anchored Green field
without adding the regular field's large completed mass. C6 sextic uses
this representation when the closest supporting overlap is at radius
at least `sqrt(1/8)`, compared with `1/2` for the original chart.
The residual uses the same postponed support scaling as the traces.

A radial prefix is needed only where a radius at least `r_min` can
lie outside the positive tail chart. The inequality
`1-r > 0.9 (1-c)` gives `c > (r_min-0.1)/0.9`, the condition for
preparing its complete-chord seed. The full C6 FP32 sextic scalar family
passes the original fixtures and the connected-square exterior controls.
[Sextic scalar evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-sextic-scalars-20261123/README.md)
· [C6 FP32 addition](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-scalar-guards-20261124/README.md)

## Raw septic scalars

Each degree-seven weight has one odd exponent. Reducing that exponent
terminates at a boundary trace and shares the same endpoint seed across
four radial tails. The pure seventh powers use tangential degrees six, four,
two and zero with multipliers 1, 6, 24 and 48. The action applies `h^-1`.
For C6 FP32, a bundle with a pure seventh power uses the same chart split
as quintic and sextic. For a pure trace of degree `m`, factor the larger
Cartesian projection out of `(o+t s)^m` before contracting the line
moments. Fused Horner steps use either `o/t` or `t/o`, with magnitude at
most one and opposite coefficient order. Project both endpoints with the
same dominant-product order under coordinate exchange. This also fixes the
absolute edge height and tangent length across the two axis orders. The
full C6 family passes the original and swapped-axis exterior controls.
The C2 pure seventh powers use a radial flux for exterior triangles
whose clipped edges lie beyond the normalized half-radius. For a
homogeneous Cartesian weight `P` of degree `d`, define
`Q_d(r) = ∫_r^1 s^(d+1) W(s)^5 ds`. The divergence of
`-x P(x) Q_d(r) / r^(d+2)` is `P(x) W(r)^5` away from the origin.
The circular support boundary contributes zero because `Q_d(1)=0`.
The regular Cartesian trace handles the other triangles.

The radial edge change of variable `t=(r+s)/(r_0+s_0)` gives
`ds=r dt/t`. The remaining reciprocal radius for degree seven is
`r^-8`. Expand it about the right endpoint radius using
`u=(r_1-r)/r_1`. Each piece has `t_1/t_0≤1.126` and
`u≤.126/1.126`. The ratio of successive inverse-power terms beyond the
twelfth order is bounded by `21u/14`. The resulting geometric remainder
is below `5e−8` relative. The kernel contracts this polynomial, the
factored support powers and the signed Cartesian polynomial with positive
Bernstein moments. One stage emits the regular contribution and the
radial stage adds both Cartesian axes to the requested outputs.

On the positive square element at `q=(1.96875,.875)` and `h=3/16`,
the two contributing radial edge terms are `1.85527e−14` and
`4.45644e−15` in inverse length. The adopted relative error is
`2.09e−7`. The former Cartesian trial reached `9.71e−5` on this
element because its edge sums oppose each other.
[C2 radial derivation checks and matched costs](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)
[Septic scalar evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-septic-scalars-20261123/README.md)
· [C6 FP32 addition](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-scalar-guards-20261124/README.md)

## Raw octic scalars

Even-even weights use the first four radial tails on the boundary and the
unweighted area integral of the fourth tail. The odd-odd weights terminate
at a boundary trace. The tangential order falls by two for each new tail,
so all traces share the same endpoint seed degree. The degree-eight physical
bulk integral is independent of support units after normalization. The four
FP64 kernels pass the independent exterior comparison with maximum relative
error `1.62e−13`. The original C4 FP32 y⁸ witness missed the relative budget at
`1.029e−5`. The conditioned C4 and C6 FP32 producers now cover the
complete degree-eight families, including both pure powers.

For an edge at positive normalized height `c ≥ 1/2`, set `τ = (1−c)/(1+c)`
and `v = (r−c)/(τ(r+c))`. Then `r = c(1+τv)/(1−τv)` and the tangential
coordinate is `s = 2c√(τv)/(1−τv)`. For a factored radial tail
`(1−r)^B sum_l b_l r^l`, the transformed tangential moment of order `j`
is an integral on `[v,1]` with weight `x^((j−1)/2)(1−x)^B` and a rational
factor proportional to `(1+τx)^l/(1−τx)^(N+l)`, where `N=B+j+1`.
The coefficients of each rational factor are positive. The exact radial
coefficient conversion takes place at generation time. In each finite
line-moment recurrence the runtime advances the rational coefficients
and one positive weighted moment. It applies the physical vanishing
scale after contraction. When `τ≤1/3`
and `N+2l≤90`, the consecutive-term bound
`τ(N+2l+k)/(k+1)` bounds the omitted fraction beyond the fixed 160-term
cap by `4.60e−22`. The FP32 arithmetic and the runtime resource limit
are qualified by independent controls.

The higher FP32 mixed weights use the same radial tails. The independent
clipped comparison includes axis exchange, both input windings and both
supports. It checks 2,912 components per device, with maximum exterior
relative error `9.40e−6`. For the new C2 and cubic degree-eight weights
with one unit exponent, integrating that coordinate first leaves one
boundary trace `−∫ n_i y_j^(degree−1) Q₁(r) ds`, where
`Q₁(r)=∫_r^1 u W(u)^5 du`. This specialization applies conditioned intervals
to the one trace and keeps the previously admitted mixed group on its
original producer. The same trace admits C2 and C6 degree-nine unit-exponent
weights. Subsequent positive radial contractions completed the raw pure powers
through degree nine for each kernel. Bound fields and loads have separate limits.
[Pure-power release and degree limits](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)
[Higher mixed FP32 scalar evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-fp32-mixed-scalars-20261123/README.md)

## Raw ninth-degree scalars

Reducing the odd exponent ends in boundary traces with tangential degrees
eight, six, four, two and zero. For a pure ninth power, their multipliers
are 1, 8, 48, 192 and 384. Each higher radial tail raises the radial
polynomial degree by two, so the traces share one endpoint seed. The bulk
scaling is `h`. The FP64 clipped comparison covers all ten weights and
four kernels on both devices, with exterior relative error at most
`5.22e−13`. The FP32 subsets are specified by the smaller coordinate exponent.
For C2 `(7,2)/(2,7)`, contract the squared Cartesian factor separately on
each trace. Expand `(o+t s)^2` as three terms and use the factored pure
contraction at tangential shifts zero, one and two. This reduces
cancellation from expanding both coordinate factors at once. The
degree-nine unit-exponent and squared-exponent C2 weights share the
conditioned line stage when requested together. The earlier mixed weights
retain their own stage.
[Octic and ninth-degree scalar evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-octic-ninth-scalars-20261123/README.md)

## FP32 scalar request limits

For an odd degree-eight pair, the regular divergence gauge reduces
the smaller odd exponent first. The pair `(5,3)` then needs only the
first two radial tails, as does `(3,5)`. On the two-element clipped
square at `q=(1.96875,.9375)` and `h=3/16`, the earlier isolated C4
action omitted the third tail of its larger-exponent gauge and gave
`1.44962e−8` against the dimensionless reference `2.13581e−8`. The
corrected isolated weight passes both axis orders within `2.99e−6`
relative error on CPU and CUDA.
[Isolated odd-octic evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The C4 pure eighth powers use the positive radial flux on clipped
exterior triangles beyond normalized radius `.25`. For the even
Cartesian powers, the axis factor contracts into the Bernstein line
weights before contraction with the radial tail. The endpoint ratio
cap `1.032` bounds the sixth-order reciprocal-radius remainder below
`1.9e−7`. Both axes have separate radial stages. The regular stage
still shares the Cartesian traces with other eighth-degree weights.

On the swapped square element at `q=(.875,1.96875)` and `h=3/16`,
the positive dimensionless reference is `1.84196e−18`. The
Cartesian terms have sum-absolute-to-net ratio `46.07`. The two
radial edges contribute `1.45619e−18` and `3.85777e−19`. The
relative error at this point falls from `1.194e−3` to `2.52e−6`.
The expanded elemental controls pass for both axes and triangle
windings on CPU and CUDA.
Splitting the positive Bernstein numerator into disjoint lower and
upper halves also qualifies bound interpolation and volume-weighted
coefficient loads for both pure powers. The original regular
stage retains its support-clipping mask, so the four radial stages
only run where the positive clipped chart is selected.
[C4 pure-octic accuracy and conditioning](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The degree is the sum of both exponents. All 220 FP32 scalar
requests through degree nine are public on the triangle raw action.
The previously selected mixed degree-eight and degree-nine weights
pass 2,704 clipped comparisons per device, including both axis orders,
with maximum exterior relative error `7.99e−6`. Later pure-power
families have separate elemental, storage and scaling checks below.
[FP32 raw scalar guard replay](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-scalar-guards-20261124/README.md)
· [Selected higher FP32 weights](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-fp32-selected-scalars-20261123/README.md)

The cubic pure seventh powers use the radial flux on both sides of
the cubic knot. At an inner radius `r≤k`, with `k=.5`, the
tail is `Q_d(k) + k^(d+2)∫_(r/k)^1 u^(d+1)W_inner(u)^5 du`,
where the inner profile uses the rescaled radius. Each line splits
at the knot chord and the zero of its selected Cartesian coordinate.
The two radial axes run in separate stages. The independent square
reaches `3.19e−6` over both windings and axes on CPU and CUDA.
Both weights support raw evaluation, bound constant fields and
volume-weighted coefficient loads.
[Cubic pure-septic evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The cubic pure eighth powers use the same knot split. At
`q=(1.96875,.875)` and `h=3/16`, the positive dimensionless elemental
reference is `7.17933e−15`. The Cartesian sum-absolute-to-net ratio is
`95.42`; the radial edges contribute `6.04280e−15` and `1.13654e−15`.
The earlier Cartesian result misses by `2.644e−3` relative. The
corrected result on this element misses by `2.10e−7`. The earlier
independent elemental square reaches `3.22e−6` across both devices.
Transposing the inner Cartesian factors into the Bernstein line
weights also qualifies bound interpolation and volume-weighted
coefficient loads. Both pure weights use all three actions.
[Cubic pure-octic evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The C2 pure eighth powers share one radial stage. The same reciprocal
expansion with a `1.126` endpoint-ratio cap has a remainder below
`1.1e−7` for degree eight. The independent elemental square reaches
`2.49e−6` relative error on CPU and CUDA, and the two exterior-axis
controls reach `3.15e−6` and `2.34e−6`. Both weights support raw
evaluation, bound constant fields and volume-weighted coefficient loads.
[C2 pure-octic evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The C2 pure ninth powers share the same two-stage structure. The
`1.126` endpoint-ratio cap bounds the degree-twelve reciprocal
remainder below `2.7e−7`. The CPU and CUDA elemental checks reach
`2.77e−6` relative error. Both pure ninth weights support raw
evaluation, bound constant fields and volume-weighted coefficient loads.
This completes the C2 degree-nine scalar family on all three actions
in both precisions.
[C2 pure-ninth evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The C4 pure ninth powers use the positive radial chart. The complete
Bernstein numerator has degree 144 after the reciprocal-radius factor,
Cartesian power and radial tail have been multiplied. Only the first
half of its product coefficients is formed in each stage. Reversing
every input Bernstein vector maps the upper half to a second lower
half, so neither stage needs the full coefficient vector. Each stage
consumes the corresponding rational line moments directly from a
two-seed recurrence. On intervals with endpoint ratio at most 1.126,
the degree-twelve positive reciprocal expansion bounds the omitted
relative tail by `2.7e−7`. The regular and four radial stages store
and add only the requested query columns.

At `q=(.9375,1.96875)` and `h=3/16`, the `(0,9)` reference on
the second square element is `1.96848e−11 L`. The Cartesian flux
has sum-absolute-to-net ratio 52.76. Its earlier relative error was
`1.089e−4`. The radial terms are `1.34395e−11 L` and
`6.24524e−12 L`, both positive. CPU and CUDA elemental checks
reach `3.29e−6`, and the standard exterior axis controls reach
`3.38e−6` and `3.28e−6`. Both ninth powers use the raw action.
[C4 pure-ninth evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The C6 pure ninth powers use the same two disjoint halves of a
degree-174 positive Bernstein numerator. The Cartesian flux for the
second square element at `q=(.9375,1.96875)` and `h=3/16` had
absolute-to-net ratio 37.48 and missed the `(0,9)` reference
`5.82503e−12 L` by `1.059e−4`. The two radial terms
`3.67315e−12 L` and `2.15188e−12 L` are positive. The selected
CPU and CUDA square controls reach `3.94e−6` and both exterior
axis controls reach `4.99e−6`. The raw additive store preserves
the eight subnormal FP32 results in the same fixture, including
`2.89676e−39 L` and `8.52321e−39 L`. Their maximum relative
error is `2.05e−6`. Each raw query column has one writer across
sequential stages. The coefficient-load contract retains its
degree-six ceiling.
[C6 pure-ninth evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The cubic pure ninth powers use the same radial knot split. The inner
line contracts the Cartesian factor into the positive Bernstein line
weights before applying the radial profile. This transposed finite sum
keeps fewer polynomial states live across both subintervals. At
`q=(.875,1.96875)` and `h=3/16`, the `(0,9)` weight on the second
square element is `2.59201e−16 L`, with radial terms
`2.22604e−16 L` and `3.65972e−17 L`. The earlier Cartesian sum had a
sum-absolute-to-net ratio of `175.54` and a relative error of
`9.524e−3`. The radial result on this element misses by `1.32e−7`, and
the independent elemental square reaches `3.48e−6` across CPU/CUDA.
Both weights support raw evaluation, bound constant fields and
volume-weighted coefficient loads.
[Cubic pure-ninth evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The cubic ninth-degree `(7,2)` and `(2,7)` raw weights use the
radial flux above on exterior edges beyond the cubic knot at `r=.5`.
The signed odd power and the nonnegative squared coordinate contract
against the same positive Bernstein line moments. A cap of `1.063`
on the endpoint ratio bounds the degree-twelve reciprocal-radius
remainder below `7e−11`. The regular split-knot trace uses the exact
divergence gauge that integrates the even exponent first. Each radial
axis runs in its own stage to keep the contractions register-local.
The independent two-element physical square, including both windings
and axis orders, reaches `5.51e−6` relative error on CPU and CUDA.
[Cubic ninth-degree positive radial evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The cubic `(8,1)` and `(1,8)` weights each have one boundary trace. For
a same-side tangential interval let `t=(r+s)/(r_0+s_0)`. The expressions
for `r`, `1-r` and each Cartesian coordinate have quadratic Bernstein
numerators over `t`. Splitting at the Cartesian zeros and bounding the
endpoint ratio keeps the coefficients in the eighth power nonnegative.
Two positive seeds with a bounded remainder generate the rational
Bernstein moments. The boundary trace is evaluated on exterior triangles
whose clipped edges stay outside the cubic knot. The existing split-knot
trace handles the other triangles. In mixed ninth-degree requests, one
producer completes the shared line work and replaces only the selected
exterior terms.

The physical endpoint deficit uses the factored gap
`(h-x)(h+x)-y²` with `x=max(|p_x|,|p_y|)`. Within a clipped interval the
squared deficit at affine parameter `a` is its linear endpoint
interpolation plus `a(1-a)(s_1-s_0)²`. This retains the small physical
signal before applying the vanishing support powers. Both triangle
pieces of the clipped square pass the independent check, along with
the bound field and volume-weighted coefficient load.
[Cubic unit-exponent accuracy and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-scalar-guards-20261124/README.md)

The exterior C2 and cubic pure seventh-degree area integrals have
same-sign integrands and only moderate cancellation between edges on
the instrumented fixture. The C2 diagonal Cartesian trace then has a
cancellation factor near 211 when reconstructed from tangential moments.
The earlier Cartesian trials missed the exterior relative budget on
these same-sign integrals. The C2 positive radial interval resolves the
expanded elemental check described above. The former cubic pure
seventh-power Cartesian trial reached `1.28e−5` in the clipped
square's independent elemental check. The knot-aware radial chart
resolves both triangle pieces.
[Rejected controls and conditioning measurements](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-scalar-guards-20261124/README.md)

The 13 C6 FP32 mixed seventh- and eighth-degree weights pass
1,352 independent clipped components per device. The largest relative
exterior error is `9.20e−6`. Another 624 components per device qualify the
six C6 ninth-degree weights with both exponents at least two. Their maximum
exterior relative error is `6.98e−6`.
[C6 higher mixed scalar evidence](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-fp32-c6-higher-scalars-20261123/README.md)

Reproduce the accuracy inventory with `scripts/bench/fluxbridge_triangle_terms.py
--degree 9 --jets all --device cpu --output <external.json>` or `--device cuda:0`. The driver groups
requests by degree and derivative order and records every rejected component
alongside measurements for the supported families. At the quintic-scalar and
sextic-derivative checkpoint, each device passed 3,190 FP32 and 3,220 FP64
evaluated cells with 3,410 and 3,380 guarded cells, respectively.
[Expanded inventory](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-inventory-quintic-sextic-20261123/README.md)
The 23 November degree-nine replay passed 6,400 available FP32 cells and all 6,600
FP64 cells on CPU and CUDA. It recorded 200 FP32 guards per
device. The largest scaled FP32 errors are 6.315e−6 on CPU and 4.943e−6
on CUDA. The largest FP64 scaled error is 2.103e−13 on both devices.
The supplemental regular-chart C6 FP32 quintic replay passes 620
available cells on each device, with ten guards.
[Degree-nine inventory](../../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-inventory-degree-nine-20261123/README.md)
Select `--jets scalar`,
`gradient` or `hessian` to restrict the replay.
The external `final-source` snapshot reproduces the rejected weighted inventory;
`--compiler-only` emits selected-type PTX and ptxas resources for every generated
integration stage. The independent oracle and explicit diagnostics may use
NumPy/extended precision; production does neither. Detailed sources, receipts
and failed cells belong in the external validation archive.
