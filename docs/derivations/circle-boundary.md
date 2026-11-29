# Circle boundary: the kernel-gradient integral of a disc

This note collects the mathematics behind the disc term in
[`discs/terms.py`](../../src/warpSPHBoundaries/fluxbridge/discs/terms.py). It
covers why the tested elliptic recurrence loses accuracy, the tube-map expansion
that replaced it, its error bounds, and what limits the supported disc radius.
For the existing order-five model, the absolute truncation error anywhere at
`ρ ≥ 1` is below `3.83e-7` times the exact gradient magnitude on the circle
at the same radius, support and kernel. Section 5 proves this over the
continuous domain. Section 7 derives an alternative for every disc radius with
a bound relative to each individual query. It is a proposed model.

The runtime domain is recorded in the
[interface contract](../discretization-interface.md#disc-term-approved-tube-map-model).
The sampled measurements come from the diagnostics archived in
[circle-derivation-20261129](../../../warpSPHDevelopment/curvatureBoundaries/results/circle-derivation-20261129/README.md).
Their mpmath references use numerical integration, so they are diagnostics,
not acceptance references.

## 1. Problem

A query `x` with support `h` interacts with a solid disc of radius `R_d` and
centre `c`. Core's 2D kernel is `W(r) = C/h² · k(r/h)`. The term is

    G(x) = ∫_{disc ∩ support} ∇_x W(x − y) dy.

All lengths below are in units of `h`: `A = |x − c|/h` and `ρ = R_d/h`. The
simulation kernels (Wendland2/4/6 and the cubic, quartic, quintic and B7
splines) are sums of truncated powers `Σ c_{m,j} (R_m − q)^j_+` with knot
radii `R_m ≤ 1`. They are continuous, nonnegative and vanish at `q = 1`.

## 2. Reduction to the boundary arc

Because `∇_x W(x − y) = −∇_y W(x − y)` and `W = 0` on the support boundary,
the divergence theorem leaves only the disc's own boundary inside the
support:

    G = −∫_{∂disc ∩ support} W(|x − y|) n dl.

By symmetry `G = g ê` with `ê = (x − c)/|x − c|`. Measure the angle `φ` from
`ê`. Then `y = c + R_d(cos φ, sin φ)` and

    g = −(C ρ / h) ∫_{−φ*}^{φ*} k(r(φ)) cos φ dφ,    r² = A² + ρ² − 2Aρ cos φ.

## 3. Half-angle variables: the arc as a weighted straight edge

With `χ = φ/2`, `a = (A − ρ)²` and `b = 4Aρ`, the distance becomes
`r² = a + b sin²χ`. Substitute `w = √b sin χ`. Then

    r² = a + w²,   dφ = 2 dw / √(b − w²),   cos φ = 1 − 2 w²/b,

and the arc integral becomes exactly a straight-edge integral at distance
`d = √a = |A − ρ|`, times a weight:

    g = −(C/h) √(ρ/A) ∫_{−w*}^{w*} k(√(a + w²)) f(w²/b) dw,
    f(z) = (1 − 2z)(1 − z)^(−1/2).

The flat limit `ρ → ∞` gives `f → 1` and `√(ρ/A) → 1`, which is the
straight-edge term at fixed signed gap. Curvature affects both the prefactor
and `f`. The latter has a branch point at `z = 1`, the diametrically opposite point `w = √b`.

**Range of z.** The support limits `w² ≤ 1 − a`, so
`z ≤ z(A) = (1 − (A − ρ)²)/(4Aρ)`. For `ρ > 1` this is largest at
`A = √(ρ² − 1)`, which gives

    z_max(ρ) = (ρ − √(ρ² − 1)) / (2ρ) = 1 / (2ρ(ρ + √(ρ² − 1))).

At `ρ = 1` the value `1/2` is a supremum as `A ↓ 0`. At `A = 0`
the vector gradient is zero by symmetry. For exterior queries (`A ≥ ρ`)
the largest value is `1/(4ρ²)`.

| ρ | z_max | exterior only |
| --- | --- | --- |
| 1 | 1/2 | 1/4 |
| 1.25 | 0.2 | 0.16 |
| 1.5 | 0.127 | 0.111 |
| 2 | 0.067 | 0.0625 |
| 4 | 0.0159 | 0.0156 |

**ρ = 1 is a structural limit.** For `ρ ≥ 1` every support that reaches the
circle sees an arc with `z ≤ 1/2`. For `ρ < 1` the support can contain the
whole circle (`A + ρ < 1`). Then `w` reaches `√b`, `z` reaches 1 and the
weight is evaluated at its branch point.

## 4. The exact closed form and why it fails numerically

Odd kernel powers make the arc integral elliptic. With `s = sin χ*` and
`c = cos χ*`:

    ∫₀^{χ*} dχ / √(a + b sin²χ)        = s R_F(a c², a + b s², a)
    ∫₀^{χ*} sin²χ dχ / √(a + b sin²χ)  = (s³/3) a R_D(a c², a + b s², a).

Higher moments `B_k = ∫ r^k dφ` follow from differentiating `r^k sin φ`,
with `P = A² + ρ²` and `Q = 2Aρ` (the displayed Carlson bases assume `a > 0`):

    (k + 2) B_{k+2} = 2(k + 1) P B_k + k (Q² − P²) B_{k−2} − 2Q [r^k sin φ],

and `∫ r^k cos φ dφ = (P B_k − B_{k+2})/Q`. This is exact. Its error
relative to the largest |g|, for queries within one support of the circle,
is:

| case | Wendland4 FP32 | Wendland4 FP64 | Wendland6 FP32 | Wendland6 FP64 |
| --- | --- | --- | --- | --- |
| whole disc inside the support (ρ < 0.5) | 3e-5 | 1.5e-13 | 2e-3 | 4.5e-12 |
| clipped, ρ in 0.05–0.5 | 2e-4 | 4e-13 | 6e-3 | 1e-11 |
| clipped, ρ in 0.5–1 | 2e-3 | 8e-12 | 0.2 | 9e-10 |
| clipped, ρ = 1 | 6e-3 | 2e-11 | 0.7 | 1.5e-9 |
| clipped, ρ = 2 | 0.3 | 6e-10 | 1e2 | 2e-7 |
| clipped, ρ = 4 | 80 | 2e-7 | 2e5 | 5e-4 |
| clipped, ρ = 16 | 6e6 | 7e-3 | 3e12 | 7e3 |

Two separate losses show up here:

1. **The recurrence's coefficients grow like ρ².** `P` and `Q` are
   `O(ρ²)`, but for `ρ ≫ 1` the result is close to the `O(1)` straight-edge
   value. The analogous recurrence on moments of `u` under the weight
   `(b − w²)^(−1/2)` shows the mechanism. Its `O(b)` part reproduces the
   straight-edge recurrence exactly, so the next moment is fixed only by the
   `O(1/b)` remainder, and each step amplifies rounding by `O(b)`. Even FP64 fails by
   ρ = 16. The parked implementation recorded the same diagnosis: scaled FP32
   error 5.8e-4 at `R = 2, D = 2.2`
   ([fluxbridge-disc-scalar.md](../../parked/docs/derivations/fluxbridge-disc-scalar.md)).
   It then used geometry-dependent series charts, which AGENTS.md now
   excludes.
2. **The binomial contraction of truncated powers.** Expanding `(R − r)^n`
   in moments of `r` alternates in sign. At a single radius the sum of
   absolute summands is `(R + r)^n`, so the relative condition number is
   `((R + r)/(R − r))^n`. Cancellation can be arbitrarily severe near a knot. This can also affect discs wholly inside the support.
   The straight edges had the same loss: Wendland6 lost 1e-3 in FP32. It is
   avoided by recurring directly on moments of `u = R − r` (section 6).

## 5. The tube-map expansion

The approved model keeps `f` through order `N`:

    f(z) = Σ_{n≥0} f_n zⁿ,   f₀ = 1,   f_n = −c_{n−1} (2n + 1)/(2n)   (n ≥ 1),
    c_n = C(2n, n)/4ⁿ  (the coefficients of (1 − z)^(−1/2)),

giving `f = 1 − 3/2 z − 5/8 z² − 7/16 z³ − 45/128 z⁴ − 77/256 z⁵ − 273/1024 z⁶ − …`.
For `n ≥ 1`,

    |f_{n+1}| / |f_n| = (2n − 1)(2n + 3) / ((2n + 1)(2n + 2)) < 1,

so the magnitudes decrease and, for `z ≤ z_max < 1`,

    |f(z) − f_N(z)| ≤ |f_{N+1}| z^{N+1} / (1 − z_max).

**Coefficient bound.** Use `z ≤ z_max` everywhere. Relative to the
unweighted chord magnitude `(C/h) √(ρ/A) ∫ k dw`, the truncation is at most
`|f_{N+1}| z_max^{N+1}/(1 − z_max)`.

**Kernel-aware moment bound.** `k ≥ 0` for every simulation kernel, so the
pointwise bound integrates exactly against the next moment:

    |g − g_N| ≤ (C/h) √(ρ/A) · |f_{N+1}|/(1 − z_max) · b^{−(N+1)} ∫ k(√(a + w²)) w^{2N+2} dw.

This uses the same weighted moments as the term itself, one order higher.
It is far tighter than the coefficient bound because `z` is largest at the
chord ends, where `k` already vanishes to high order.

The Wendland4 diagnostic samples 24 midpoint offsets across the support.
“Actual” divides the largest sampled error by the largest sampled |g|. The
coefficient column uses the unweighted chord scale defined above.

| ρ | N = 5 actual | N = 5 coefficient bound | N = 8 actual | N = 12 actual |
| --- | --- | --- | --- | --- |
| 1 | 2.2e-8 | 8.3e-3 | 9.4e-11 | 2.0e-13 |
| 1.25 | 8.6e-10 | 2.1e-5 | 5.7e-13 | 8.0e-17 |
| 1.5 | 7.5e-11 | 1.3e-6 | 1.4e-14 | 3.4e-19 |
| 2 | 1.9e-12 | 2.6e-8 | 5.3e-17 | 1.1e-22 |
| 4 | 3.9e-16 | 4.3e-12 | 1.5e-22 | 2.8e-30 |

The all-kernel diagnostic uses 20 midpoint offsets at each radius. Both
columns use the largest sampled |g| as their scale.

| kernel | ρ = 1 actual | ρ = 1 bound | ρ = 1.5 actual | ρ = 1.5 bound |
| --- | --- | --- | --- | --- |
| Wendland2 | 1.3e-7 | 2.1e-7 | 3.3e-10 | 3.6e-10 |
| Wendland4 | 2.2e-8 | 3.8e-8 | 7.5e-11 | 8.2e-11 |
| Wendland6 | 5.6e-9 | 1.0e-8 | 2.3e-11 | 2.5e-11 |
| CubicSpline | 3.2e-7 | 5.0e-7 | 6.9e-10 | 7.3e-10 |
| QuarticSpline | 8.3e-8 | 1.4e-7 | 2.2e-10 | 2.4e-10 |
| QuinticSpline | 2.7e-8 | 4.6e-8 | 8.7e-11 | 9.4e-11 |
| B7 | 1.0e-8 | 1.8e-8 | 3.9e-11 | 4.2e-11 |

There is also a lower bound. All omitted coefficients are negative, so
`g_N ≤ g` and the first omitted moment alone bounds `g − g_N` from below.
The upper and lower bounds differ by the factor `1/(1 − z_max) ≤ 2` for
all `ρ ≥ 1`. This proves the factor of two wherever the error is nonzero.

### A uniform bound using the kernel's vanishing order

Let `d = |A − ρ| < 1`, `c = √(1 − d²)`, and set `w = cv` on the positive
half chord. Define the dimensionless moments

    J_n = 2 √(ρ/A) c ∫₀¹ k(r) zⁿ dv,    r² = d² + (1 − d²)v²,    z = c²v²/b.

For `ρ ≥ 1`, `A ≥ ρ − d` gives `√(ρ/A)c ≤ √(1+d)` and
`z ≤ (1+d)v²/4`. Furthermore `r ≥ v`, hence

    1 − r = (1 − d²)(1 − v²)/(1 + r) ≤ (1 − d²)(1 − v).

Take a profile envelope `0 ≤ k(r) ≤ K(1 − r)^p` from the table below.
The remaining integral of `v^(2n)(1−v)^p` is a beta function.

    J_n ≤ M_n = (2K/4ⁿ) B(2n+1,p+1) (1+D)^(n+1/2) (1−D²)^p,
    D = (2n+1)/(2n+1+4p).

Here `D` maximizes `(1+d)^(n+1/2)(1−d²)^p` over `0 ≤ d ≤ 1`, by logarithmic
differentiation. Keep two terms of the *error bound* and bound the rest
geometrically at `z ≤ 1/2`. This yields the following inequality for the
existing order-five polynomial.

    0 ≤ (h/C)(g − g₅) ≤ |f₆| M₆ + |f₇| M₇ + 2 |f₈| M₈.

Use the exact **on-circle magnitude** `S = |g(A=ρ,ρ)|`, in inverse length,
as the common scale for that kernel, support and radius. On the circle
`r = w`, `z ≤ w²/4`, and `f(z) ≥ 1−2z ≥ 1−w²/2`. Thus
`hS/C ≥ L = 2 ∫₀¹ k(w)(1−w²/2) dw > 0`. Dividing the last bound by `L`
proves the following ceilings on `|g − g₅|/S`, rounded upward.

| Kernel | p | K | All queries, ρ ≥ 1 | Exterior, ρ ≥ 1 |
| --- | ---: | ---: | ---: | ---: |
| Wendland2 | 4 | 5 | 1.85e-7 | 2.92e-8 |
| Wendland4 | 6 | 56/3 | 4.52e-8 | 7.15e-9 |
| Wendland6 | 8 | 66 | 1.83e-8 | 2.28e-9 |
| CubicSpline | 3 | 1 | 3.83e-7 | 5.78e-8 |
| QuarticSpline | 4 | 1 | 1.00e-7 | 2.03e-8 |
| QuinticSpline | 5 | 1 | 3.29e-8 | 8.20e-9 |
| B7 | 6 | 1 | 1.28e-8 | 3.72e-9 |

For exterior queries `A ≥ ρ`, the unscaled positive half chord has
`√(ρ/A) ≤ 1`, `r ≥ w` and `z ≤ w²/4`. Monotonicity of each profile
therefore bounds `J_n` by `2·4^(−n) ∫₀¹ k(w)w^(2n) dw`, attained at
`A = ρ = 1`. Use those polynomial integrals and the tail factor `4/3`
in the exterior column. At tangency or a centred query the absolute
error is zero for the model on this domain.

Maple checks the envelopes and monotonicity on each *entire* knot interval
using polynomial coefficient signs. It evaluates the scale and the moments
analytically. Run `bash maple/verify_scripts.sh 28_disc_truncation` from the
checkout root. [Maple derivation](../../maple/28_disc_truncation.mpl)

## 6. Evaluating the weighted moments

On the full chord `|w| ≤ c = √(R² − a)` of a layer of radius `R`, the depth
`u = R − r` vanishes at both ends, so integration by parts has no endpoint
terms. Define `T(n, k) = ∫ w^{2n} u^k dw` and `aV(n, k) = a ∫ w^{2n} u^k / r dw`.
Differentiating `w^{2n+1} u^k`, with `w² = r² − a` and `r = R − u`, gives

    (2n + 1 + k) T(n, k) = k (R T(n, k−1) − aV(n, k−1)),
    aV(n, k)             = R aV(n, k−1) − a T(n, k−1),
    T(n, 0)              = 2 c^{2n+1} / (2n + 1),
    aV(n, 0)             = (2 a c^{2n−1} R − (2n − 1) a · aV(n−1, 0)) / (2n),
    aV(0, 0)             = 2 a asinh(c/√a).

For `n = 0` this is the straight-edge recurrence. Its products with `a`
vanish smoothly as the query approaches the circle. There is one logarithm
per layer and no elliptic functions.

**FP32 behaviour.** The recurrence subtracts at each step, and the loss
grows with the power `k` and the weight `n`. Errors are relative to the
profile scale:

| n | k = 5 | k = 8 | k = 11 |
| --- | --- | --- | --- |
| 0 | 1.7e-6 | 1.4e-5 | 1.1e-4 |
| 1 | 6.2e-6 | 7.3e-5 | 7.7e-4 |
| 2 | 1.5e-5 | 3.0e-4 | 4.1e-3 |
| 5 | 8.2e-5 | 4.4e-3 | 1.4e-1 |

The weight `b^{−n}`, at most `z_maxⁿ` relative, damps the higher `n`. The
assembled Warp term against the mpmath tube model:

| kernel | ρ = 1 FP64 / FP32 | ρ = 1.5 FP64 / FP32 | ρ = 2 FP64 / FP32 | ρ = 4 FP64 / FP32 |
| --- | --- | --- | --- | --- |
| Wendland2 | 5e-15 / 1.7e-6 | 3e-15 / 5e-7 | 9e-16 / 8e-7 | 2e-15 / 8e-7 |
| CubicSpline | 7e-15 / 1.6e-6 | 1.5e-14 / 7e-7 | — | — |
| Wendland6 | 1.2e-14 / 1.3e-5 | 9e-15 / 9e-6 | 1e-13 / 4.6e-5 | 2e-13 / 6e-5 |
| B7 | 3e-14 / 6e-6 | 9e-15 / 1.2e-5 | 1e-14 / 5e-6 | 8e-15 / 6e-6 |

The ρ = 1 and 1.5 runs lowered the domain limit in-process and sampled
12 offsets per kernel on CPU. They used the pre-cast positions for the
mpmath comparisons. Degree affects the measured FP32 error. Radius can
also affect conditioning. At `ρ = 1` and `A ↓ 0`, `b = 4A ↓ 0`. Although
the scaled moments stay bounded, the code forms `b^(−n)` separately and
multiplies it by a moment obtained by subtraction. The truncation proof
bounds exact-arithmetic moments and leaves this roundoff question open.

## 7. What happens below one support

For a full circle set `e = A + ρ`, so the chord ends at `w = √b` and
`r = e`. The primitive of the exact arc weight is `w √(1 − w²/b)`.
To examine the order-five extrapolation, its weight has primitive `w S₅(w²/b)`, where `S₅` is
the Taylor polynomial of `√(1−z)` through degree five. At `z = 1`,
`S₅(1) = 63/256`. For fixed `0 < ρ < 1`, as `A ↓ 0` the entire circle
lies in the support and `k(r) → k(ρ)` uniformly. Integrating the constant
limit over the scaled chord gives

    lim g₅ = −(4Cρ/h) k(ρ) S₅(1),          lim g = 0.

In fact, `r(φ) = ρ − A cos φ + O(A²)` in the original angular integral
gives `g = (πCρ/h) k′(ρ) A + o(A)`. The extrapolation leaves a finite
spurious radial magnitude, with direction depending on the approach to
the centre. It explains why extending the current
polynomial to the full circle fails even in exact arithmetic.

### An exact radial integral for every disc

On the positive half arc integrate `k(r) cos φ` by parts. The lower boundary
term vanishes at `φ = 0`. At the upper end, either `k(1) = 0` or `φ = π`,
so `k(r) sin φ` vanishes there as well. With `d = |A − ρ|`, `e = A + ρ`, `u = min(1,e)`,
the distance formula gives `2Aρ sin φ = √((r²−d²)(e²−r²))`. Hence

    g = (C/(Ah)) ∫_d^u k′(r) √((r−d)(r+d)(e−r)(e+r)) dr.

An empty interval contributes zero, as does the centred query by symmetry.
Every profile is decreasing, so the nonzero radial contributions have a
single sign. The two tangencies are zeros of the integrand. The same
factored chord occurs in the earlier [fifth-power tensile gradient](../../parked/docs/derivations/fluxbridge-disc-scalar.md#c2-fifth-power-tensile-gradient).
The Maple script above also integrates the full Wendland2 arc at
`A = ρ = 1/4` exactly in both variables and checks the sign and equality.

### One bounded-degree approximation across all radii

This construction keeps the radical that can vanish on each half of the
radial interval. Split every nonempty interval once at `m = (d+u)/2`,
then integrate each kernel polynomial over its intersection with each half.

| Range | Radical kept exactly | Other radical written as a scale times √x |
| --- | --- | --- |
| d ≤ r ≤ m | √(r²−d²) | √(e²−d²) · √x, with x = (e²−r²)/(e²−d²) |
| m ≤ r ≤ u | √(e²−r²) | √(u²−d²) · √x, with x = (r²−d²)/(u²−d²) |

On the left, `m² ≤ (d²+u²)/2 ≤ (d²+e²)/2`, so `1/2 ≤ x ≤ 1`.
On the right the minimum of `x` is `(u+3d)/(4(u+d)) ≥ 1/4`. Thus a
single rational function on `[1/4,1]` suffices at all radii, including
a whole circle inside the support and a query on the circle.

Set `s = 1/√2` and take odd `j`. An approximant to `√x` is

    R_j(x) = [Σ_i binom(j,2i) s^(j−2i) x^i] /
             [Σ_i binom(j,2i+1) s^(j−2i−1) x^i],   i = 0,…,(j−1)/2.

Both polynomials have positive coefficients. With `y = √x` and
`t = (s−y)/(s+y)`, the binomial theorem gives
`R_j(x)/y = (1+t^j)/(1−t^j)`. On the stated interval,
`|t| ≤ η = (√2−1)/(√2+1)`. Since `−k′ ≥ 0`, the same relative bound
holds after integration and summation over kernel pieces.

    |g_approx − g| ≤ [2η^j/(1−η^j)] |g|.

Degree (4,4), `j = 9`, gives a bound below **2.58e-7**. Degree (5,5),
`j = 11`, gives **7.59e-9**. Here the scale is the **individual exact
query magnitude**, even for a small contained disc. After substitution
each piece is a rational function of `r` times a single quadratic radical
and has an elementary antiderivative. For example, `t = r + √(r²−d²)`
rationalizes the left radical, and `t = r/(e + √(e²−r²))` the right.
These are model-error bounds. Stable evaluation of endpoint differences,
the cost of the primitives, and FP32/FP64 physical outputs have yet to be
established.

### Consequence for openFlow

The existing order-five model meets the section 5 truncation bound at the
case's one-support radius. Wendland2 gives **1.85e-7** on the on-circle
scale for all queries and **2.92e-8** for exterior queries. The registered
continuity probe currently omits that obstacle. Extending the approved
domain still requires a decision on the model and a comparison of the
assembled density rate on the case's representable inputs.

## 8. Scope in 3D

For an infinite cylinder one may integrate the lateral surface in axial
slices. At dimensionless axial offset `s`, the arc uses the profile
`k₃(√(d²+w²+s²))` and the chord satisfies `w² ≤ 1−d²−s²`. The angular
weight and its coefficient inequality apply on each slice. A numerical
bound normalized to a 3D physical gradient requires integrating those
moments over the axial coordinate with the 3D normalization. Finite
cylinders also have end-cap contributions.
