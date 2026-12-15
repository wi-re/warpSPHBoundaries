# Circle boundary: the kernel-gradient integral of a disc

This note collects the mathematics behind the disc term in
[`discs/terms.py`](../../src/warpSPHBoundaries/fluxbridge/discs/terms.py). It
covers why the tested elliptic recurrence loses accuracy, the tube-map expansion
that replaced it, its error bounds, and what limits the supported disc radius.
For the existing order-five model, the absolute truncation error anywhere at
`ρ ≥ 1` is below `3.83e-7` times the exact gradient magnitude on the circle
at the same radius, support and kernel. Section 5 proves this over the
continuous domain. That bound is for exact arithmetic: the current
evaluation fails near the centre at `ρ = 1` (section 6). Section 7 derives
an alternative for every disc radius, with a bound relative to each
individual query. It is a proposed model. Section 8 sets out its precision,
cost and the options for a decision.

**Withdrawn model.** The tube-map expansion of order `N = 5` (section 5)
replaces the circle's Jacobian by a truncated polynomial. It was installed
on 29 November 2026 as a placeholder for discs of radius at least two
supports. The user withdrew it on 15 December 2026. It is removed with its
radius restriction in
[cleanup stage 6](../../PLAN.md#cleanup-before-further-solver-or-boundary-development)
and is not an approved exception. Maple's derivation of the same expansion
(`tubeGradient` in
[`maple/27_continuity_wall.mpl`](../../maple/27_continuity_wall.mpl)) checks
the implementation of the model, not the disc term, and is not an acceptance
reference. The exact reduction in [disc-moments.md](disc-moments.md)
replaces it behind the [disc swap point](../discretization-interface.md#disc-terms).
Sections 5–8 remain as the record of the model and its error analysis.
The sampled measurements come from the diagnostics archived in
[circle-derivation-20261129](../../../warpSPHDevelopment/curvatureBoundaries/results/circle-derivation-20261129/README.md).
Their mpmath references use numerical integration, so they are diagnostics,
not acceptance references.

The [exact disc moment inventory](disc-moments.md) covers occupancy, gradients, viscosity, loads and clipped fields, including their shared elliptic integrals.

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
   (fluxbridge-disc-scalar.md (`5092c76:parked/docs/derivations/fluxbridge-disc-scalar.md`)).
   It then used geometry-dependent series charts, which AGENTS.md now
   excludes.
2. **The binomial contraction of truncated powers.** Expanding `(R − r)^n`
   in moments of `r` alternates in sign. At a single radius the sum of
   absolute summands is `(R + r)^n`, so the relative condition number is
   `((R + r)/(R − r))^n`. Cancellation can be arbitrarily severe near a knot. This can also affect discs wholly inside the support.
   The straight edges had the same loss: Wendland6 lost 1e-3 in FP32. It is
   avoided by recurring directly on moments of `u = R − r` (section 6).

## 5. The tube-map expansion

The withdrawn model keeps `f` through order `N`:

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
bounds exact-arithmetic moments, so it says nothing about this roundoff.

**Measured: the current code fails near the centre at ρ = 1.** With the
domain limit lowered in-process, the error relative to the on-circle scale
`S` is:

| A (ρ = 1) | Wendland2 FP32 | Wendland2 FP64 | Wendland6 FP32 | Wendland6 FP64 |
| --- | --- | --- | --- | --- |
| 0.1 | 3e-6 | 1e-15 | 1e-4 | 4e-14 |
| 0.01 | 0.14 | 1.5e-10 | 1.3 | 1.4e-9 |
| 0.001 | 1e5 | 1.8e-4 | 1e6 | 1.7e-3 |

The likely cause is the upward recurrence for `aV(n, 0)`. Near `A → 0` at
`ρ = 1` the chord is short (`c² ≈ 2A`) and `a ≈ 1`. Each step in `n`
cancels terms that are larger than the result by about `1/c²`, and the
result is then multiplied by `b^(−n)`. The error therefore grows roughly like
`(a/b)ⁿ`. For the approved domain `ρ ≥ 2`, `a/b ≤ 1/(4ρ(ρ − 1)) ≤ 1/8` and
the recurrence is stable. Exterior queries at `ρ = 1` have `b ≥ 4` and stay
accurate. Only queries inside a disc of about one support, whose support
just reaches the boundary, fail.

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
factored chord occurs in the earlier fifth-power tensile gradient (`5092c76:parked/docs/derivations/fluxbridge-disc-scalar.md`).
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
scale for all queries and **2.92e-8** for exterior queries. That bound is
for exact arithmetic. The current evaluation fails for penetrating queries
near the centre at that radius (section 6). Extending the domain to the
obstacle therefore needs one of the options in section 8, a decision on the
model, and a comparison of the assembled density rate on the case's
representable inputs. The registered continuity probe currently omits the
obstacle.

## 8. Choosing the model and its precision

### Exact model versus exact evaluation

Two different things are being called "exact" here.

- **The model is exact** when the quantity it integrates equals the true
  integrand. The Carlson elliptic forms (section 4) and the radial integral
  (section 7) are exact models. The tube expansion of order 5 and the
  rational model are not. They integrate a slightly different function
  exactly, with proven bounds (2.58e-7 for `j = 9`, 7.59e-9 for `j = 11`).
- **The evaluation is exact to working precision** when its error is at or
  below the rounding of the arithmetic. Library `sqrt`, `log` and `erf`, and
  Carlson's duplication, are themselves rational approximations or
  iterations. They count as exact evaluations because their error is below
  machine epsilon.

The rational model joins the second category once its bound falls below
the working precision. FP32 has `ε ≈ 6e-8` and FP64 has `ε ≈ 1.1e-16`.

| j | numerator/denominator degree | poles | bound `2ηʲ/(1 − ηʲ)` | FP32 | FP64 |
| --- | --- | --- | --- | --- | --- |
| 9 | 4/4 | 4 | 2.6e-7 | about 4 ε, an approximation | an approximation |
| 11 | 5/5 | 5 | 7.6e-9 | below ε | an approximation |
| 21 | 10/10 | 10 | 1.7e-16 | below ε | about 1.5 ulp |
| 23 | 11/11 | 11 | 5e-18 | below ε | below ε |

FP32, FP64 and an mpmath reference genuinely need different degrees, for
mathematical reasons. This is not a convenience fallback like quadrature or
a fitted table. The approximant, its interval `[1/4, 1]` and its bound are
fixed and independent of the geometry.

### Cost structure

Per disc interaction, the radial interval `[d, u]` is split once at `m`.
Each half is cut further at the kernel knots inside it. The work then
consists of:

- **Pole terms.** `R_j` has `(j − 1)/2` poles, at fixed
  `x_k = −½ tan²(πk/j)`; only their images in `r` depend on the geometry.
  Each pole needs one log or arctan primitive at every boundary point of its
  half. The kept radical needs one more inverse function per point
  (arcosh on the left, arcsin on the right). These primitives are shared by
  all kernel layers in the half.
- **Residues.** One short polynomial evaluation per pole and kernel piece.
- **Polynomial part.** A polynomial in `r` of degree up to about 10 (from
  `k′` and the numerator), integrated against the kept radical by a
  moment recurrence.

Counting the boundary points (endpoints, the split point and interior
knots), the transcendental evaluations per interaction are:

| kernel | boundary points | j = 9 | j = 11 | j = 23 | current tube model |
| --- | --- | --- | --- | --- | --- |
| Wendland2/4/6 | 4 | 20 | 24 | 48 | 1 log |
| cubic spline | up to 5 | 25 | 30 | 60 | 2 logs |
| quartic/quintic splines | up to 6 | 30 | 36 | 72 | 3 logs |
| B7 | up to 7 | 35 | 42 | 84 | 4 logs |

**Rough throughput estimates (not measured).** The current disc term runs
at about 337 M/s in CUDA FP32, 70–140 M/s in CUDA FP64 and 1.3–1.6 M/s on
CPU.

- **CUDA FP32, j = 9:** about 10–20× the current transcendental work. FP32
  transcendentals are cheap, so perhaps a 3–5× slowdown, well above 1 M/s.
- **CUDA FP64, j = 23:** 48–84 FP64 log/atan evaluations, roughly 5–10k
  FP64 operations per interaction. On this GPU's FP64 rate, perhaps
  5–20 M/s.
- **CPU FP64, j = 23:** perhaps 0.1–0.3 M/s, below the 1 M/s line that
  AGENTS.md asks to flag.

### Open questions for the evaluation

- **Endpoint cancellation near the centre.** As `A → 0` the endpoints `d`
  and `u` are only `2A` apart. Differences of primitives may then cancel
  like the recurrence in section 6. Local variables about the interval
  midpoint may be needed.
- **FP32 in the polynomial part.** A monomial recurrence of degree about 10
  can lose FP32 accuracy, as the binomial truncated-power contraction did
  (section 4). A moment-of-`u` form may be needed here too, at extra cost.
- **Collapsing the pole sum (speculative).** Since
  `R_j(x)/√x = (1 + tʲ)/(1 − tʲ)`, the poles are the j-th roots of unity in
  disguise. The sum of the arctan terms over all poles may reduce to a few
  functions of a single "j-fold angle". That would make the cost nearly
  independent of `j`.

### Options

These options predate the withdrawal of the tube model on 15 December
2026. Options 1 and 2 are closed, and options 3 and 4 are superseded by
the exact Carlson reduction of [disc-moments.md](disc-moments.md).

1. **Keep the tube model at ρ ≥ 2.** Closed: the model is withdrawn.
2. **Lower the tube model to ρ ≥ 1.** Closed: the model is withdrawn. The
   truncation bound already holds (section 5). The `aV(n, 0)` recurrence needs a stable reformulation for
   penetrating queries near the centre, or the domain is limited to queries
   whose support does not reach past the centre region. Discs below one
   support stay unsupported, because the expansion cannot cover a full
   circle (section 7).
3. **Rational radial model with one j for both precisions.**
   - With `j = 23` it is exact to working precision in both precisions,
     so no model exception is needed, only a stable evaluation. FP32 pays
     for FP64's degree.
   - With `j = 11` it is exact to working precision in FP32 and a
     documented approximation in FP64.

   Either choice covers every radius with one formulation and no chart,
   and complies with the current precision rule.
4. **Rational radial model with j chosen per precision** (`j = 9` in FP32,
   `j = 23` in FP64). This is the cheapest choice that is exact or near
   working precision in each precision. It needs an explicit amendment to
   AGENTS.md's rule against precision-keyed compilation, written in its own
   commit. `j = 9` is about 4 ε in FP32, so `j = 11` is the FP32 choice
   that stays below ε.

### Proposed measurement before deciding

Superseded with options 3 and 4. The record of the original proposal
follows. Build a Warp prototype of the rational radial model for Wendland2 and B7
(the cheapest and most expensive cases), at `j = 9, 11, 23`, in FP32 and
FP64 on CPU and CUDA, on the existing disc benchmark. Compare against
mpmath for contained, penetrating, near-centre and exterior queries. This
measures throughput and endpoint stability, and checks whether the pole sum
collapses. Production code is unchanged until a decision.

## 9. Scope in 3D

For an infinite cylinder one may integrate the lateral surface in axial
slices. At dimensionless axial offset `s`, the arc uses the profile
`k₃(√(d²+w²+s²))` and the chord satisfies `w² ≤ 1−d²−s²`. The angular
weight and its coefficient inequality apply on each slice. A numerical
bound normalized to a 3D physical gradient requires integrating those
moments over the axial coordinate with the 3D normalization. Finite
cylinders also have end-cap contributions.

## Fifth-power wall shift for the two-dimensional cylinder wake

Let the solid disc have centre $c$ and physical radius $R$. Hold the query support radius
$H$ fixed when differentiating. Write $W=Cw(q)/H^2$, $q=|x-y|/H$, with $w(0)=1$ and
$w(q)=0$ for $q\ge1$. Define $\rho=R/H$, $D=|x-c|/H$, and
$e=(x-c)/|x-c|$ when $D>0$. The inverse-length quantity in the
[shared tensile-gradient contract](../discretization-interface.md)
is
$$
T=\int_{\Omega_b}\left(\frac{W}{W(0,H)}\right)^4\nabla_xW\,dA
=-\frac{C}{5H^2}\int_{\partial\Omega_b}w(q)^5 n_b\,ds .
$$
The minus sign follows from $\nabla_xW=-\nabla_yW$. The support circle has zero flux.
This converts the archived raw gradient $\int\nabla_x(W^5)\,dA$ to the current
term by dividing by $5W(0,H)^4$.
Archived C2 and C4 disc reductions (`5092c76:parked/docs/derivations/fluxbridge-disc-scalar.md`)

Measure the polar angle $\phi$ at the disc centre from the outward query axis $e$.
Put $a=|D-\rho|$, $b=D+\rho$, and $u=\min(1,b)$. The answer is zero at the centre
by rotational symmetry, for zero disc radius, and for $a\ge1$ since the support sees
no disc boundary of positive length. Otherwise set
$q^2=D^2+\rho^2-2D\rho\cos\phi$ and let $\phi_*$ be the angle at $q=u$.
The two halves of the arc have equal radial projections and opposite transverse
projections, giving
$$
T=T_r e,\qquad T_r=-\frac{2C\rho}{5H}
\int_0^{\phi_*} w(q)^5\cos\phi\,d\phi .
$$
For a whole disc boundary inside the support, $u=b$ and $\phi_*=\pi$.
The radial component need not vanish in this case.

### Exact sign-definite reduction

Integrating by parts against $d(\sin\phi)$ eliminates the signed cosine.
The endpoint product $w(q)^5\sin\phi$ vanishes at both ends, also for an
unclipped circle. Since $2D\rho\sin\phi=\sqrt{(q^2-a^2)(b^2-q^2)}$ on this half-arc,
$$
\boxed{T_r=\frac{C}{HD}\int_a^u w(q)^4 w'(q)
\sqrt{(q-a)(q+a)(b-q)(b+q)}\,dq .}
$$
Each factor under the root is nonnegative in the integration interval. A decreasing
profile therefore points the geometric vector into the solid on both sides of its
surface. The sign of the displacement also includes the solver's negative shift scale.

For C4 use $C=9/\pi$ and $w=(1-q)^6P(q)$ with $P=1+6q+35q^2/3$.
Differentiation gives
$$
-w^4w'=\tfrac{56}{3}\,q(1+5q)(1-q)^{29}P(q)^4 .
$$
For C2, $C=7/\pi$, $w=(1-q)^4(1+4q)$, and
$-w^4w'=20q(1-q)^{19}(1+4q)^4$.
These forms retain the support deficit explicitly.

### Finite elliptic evaluation and checks

For an exact reference let $w^5=\sum c_jq^j$, $P_0=D^2+\rho^2$,
and $B_j=\int_0^{\phi_*}q^j\,d\phi$. Replacing $\cos\phi$ in the arc formula gives
$$
T_r=-\frac{C}{5HD}\sum_j c_j(P_0 B_j-B_{j+2}).
$$
C4 reaches $B_{42}$ and C2 reaches $B_{27}$. The Legendre endpoint primitives and
finite degree recurrence in section 4 apply directly. At $a=0$,
$q=2\rho\sin(\phi/2)$, so ordinary sine-power primitives suffice.
The monomial contraction is a high-precision reference. Its large cancelling
coefficients and the recurrence conditioning discussed in section 4 require a
separate accuracy study for an FP32/FP64 evaluator.

A separate volume check uses $D=\rho=1/2$. The chord becomes
$q\sqrt{1-q^2}$. After expanding $q w^4w'$, each monomial integrates to
$B((j+1)/2,3/2)/2$, where $B$ here is the beta function. This checks the
normalization and orientation directly against the arc calculation. In the
flat-wall limit at fixed signed gap $g=(|x-c|-R)/H$, the boundary formula tends to
$-C/(5H)\int_{-\sqrt{1-g^2}}^{\sqrt{1-g^2}} w(\sqrt{g^2+t^2})^5\,dt$
along the outward normal, for $|g|<1$.

To assemble the geometric part of the raw shift, use
$G+R_{\rm tens} T/w(q_{\rm ref})^4$ with the particle kernel's own reference
distance. For the wake's legacy C4 shift $q_{\rm ref}=\Delta x/(2.171239H)$
and $R_{\rm tens}=1/4$. The density weight and the final displacement scale
are common to both terms. The [Maple reference](../../maple/73_disc_tensile_shift.mpl)
prints the ordinary and tensile radial components and their weighted ratio for
the registered $R=1/4$ m, $H=1/16$ m and $\Delta x=1/64$ m.

### C4 evaluation in the withdrawn disc gradient model

This records the current Warp term until
[cleanup stage 6.4](../../PLAN.md#cleanup-before-further-solver-or-boundary-development)
replaces it with the exact reduction. For $R\ge 2H$ it uses the same fifth-order curvature polynomial
$f_5$ as the ordinary gradient in section 5. In the half-chord integral set
$d=|D-\rho|$, $v=(q-d)/(1-d)$ and $z=(q^2-d^2)/(4D\rho)$.
The degree of $q w(q)^5 f_5(z)$ in $v$ is 51. Its measure is
$\sqrt{(1-d)/(1+d)}\,dv/\sqrt{v(\kappa+(1-\kappa)v)}$,
where $\kappa=2d/(1+d)$. The straight-edge Bernstein moment recurrence
therefore applies with degree 51. Factoring $(1-d)^{30}(1-v)^{30}$ first
leaves only 22 coefficients to contract. At $d=0$ the radial Jacobian $q$
cancels the singular zeroth moment. Reflection supplies the other half-chord.
Only the geometric factor $f$ is truncated. Its pointwise error bound in
section 5 applies under the positive $w^5$ integral, relative to the same
chord integral with $f=1$.
