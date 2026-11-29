# Circle boundary: the kernel-gradient integral of a disc

This note collects the mathematics behind the disc term in
[`discs/terms.py`](../../src/warpSPHBoundaries/fluxbridge/discs/terms.py). It
covers why the exact closed form fails numerically, the tube-map expansion
that replaced it, its error bounds, and what limits the supported disc radius.
The contract and the user's approval are in the
[interface contract](../discretization-interface.md#disc-term-approved-tube-map-model).
Measurements come from the diagnostics archived in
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
straight-edge term. Curvature enters only through `f`, which has a branch
point at `z = 1`, the diametrically opposite point `w = √b`.

**Range of z.** The support limits `w² ≤ 1 − a`, so
`z ≤ z(A) = (1 − (A − ρ)²)/(4Aρ)`. For `ρ ≥ 1` this is largest at
`A = √(ρ² − 1)`, which gives

    z_max(ρ) = (ρ − √(ρ² − 1)) / (2ρ) = 1 / (2ρ(ρ + √(ρ² − 1))).

For exterior queries (`A ≥ ρ`) the largest value is `1/(4ρ²)`.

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
with `P = A² + ρ²` and `Q = 2Aρ`:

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
   in moments of `r` alternates in sign and amplifies rounding by up to
   `2^n`. This is why FP32 fails even for discs wholly inside the support.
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

**Coefficient bound.** Use `z ≤ z_max` everywhere. The truncation relative
to the straight-edge magnitude is then at most
`|f_{N+1}| z_max^{N+1}/(1 − z_max)`.

**Kernel-aware moment bound.** `k ≥ 0` for every simulation kernel, so the
pointwise bound integrates exactly against the next moment:

    |g − g_N| ≤ (C/h) √(ρ/A) · |f_{N+1}|/(1 − z_max) · b^{−(N+1)} ∫ k(√(a + w²)) w^{2N+2} dw.

This uses the same weighted moments as the term itself, one order higher.
It is far tighter than the coefficient bound because `z` is largest at the
chord ends, where `k` already vanishes to high order.

For Wendland4, relative to the largest |g|:

| ρ | N = 5 actual | N = 5 coefficient bound | N = 8 actual | N = 12 actual |
| --- | --- | --- | --- | --- |
| 1 | 2.2e-8 | 8.3e-3 | 9.4e-11 | 2.0e-13 |
| 1.25 | 8.6e-10 | 2.1e-5 | 5.7e-13 | 8.0e-17 |
| 1.5 | 7.5e-11 | 1.3e-6 | 1.4e-14 | 3.4e-19 |
| 2 | 1.9e-12 | 2.6e-8 | 5.3e-17 | 1.1e-22 |
| 4 | 3.9e-16 | 4.3e-12 | 1.5e-22 | 2.8e-30 |

All simulation kernels at N = 5, actual truncation and moment bound,
relative to the largest |g|:

| kernel | ρ = 1 actual | ρ = 1 bound | ρ = 1.5 actual | ρ = 1.5 bound |
| --- | --- | --- | --- | --- |
| Wendland2 | 1.3e-7 | 2.1e-7 | 3.3e-10 | 3.6e-10 |
| Wendland4 | 2.2e-8 | 3.8e-8 | 7.5e-11 | 8.2e-11 |
| Wendland6 | 5.6e-9 | 1.0e-8 | 2.3e-11 | 2.5e-11 |
| CubicSpline | 3.2e-7 | 5.0e-7 | 6.9e-10 | 7.3e-10 |
| QuarticSpline | 8.3e-8 | 1.4e-7 | 2.2e-10 | 2.4e-10 |
| QuinticSpline | 2.7e-8 | 4.6e-8 | 8.7e-11 | 9.4e-11 |
| B7 | 1.0e-8 | 1.8e-8 | 3.9e-11 | 4.2e-11 |

The moment bound tracks the actual truncation within a factor of 2. The
smoother the kernel near `q = 1`, the smaller the truncation: the cubic
spline is the worst case.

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

The ρ = 1 and 1.5 runs lowered the domain limit in-process for measurement
only. The implementation's accuracy does not degrade at ρ = 1. The FP32
limit is the recurrence's degree, not the radius.

## 7. Consequences for the supported radii

- **ρ ≥ 1 is within reach of the current model.** At N = 5 the kernel-aware
  bound is at most 5e-7 for every simulation kernel at ρ = 1 (cubic spline),
  and the implementation is unchanged there. The approved domain (ρ ≥ 2)
  rested on the coefficient bound, which is pessimistic by four to five
  orders of magnitude at ρ = 1. `openFlow`'s obstacle is ρ = 1, which is
  exactly this limit. Lowering the domain would change the approved model
  and is the user's decision.
- **ρ < 1 needs a different formulation.** The support can contain the
  whole circle, the weight reaches its branch point, and no fixed-order
  expansion of `f` converges uniformly. Here the exact closed form of
  section 4 is well conditioned in FP64 (1e-13 to 1e-9), and its FP32 loss
  is mostly the binomial contraction. Recurring on `u`-moments, as for the
  edges, should recover FP32. Using it below ρ = 1 and the tube model above
  would be two formulations chosen by geometry. That is a chart, and it
  needs a decision against AGENTS.md's rule on charts.
- **An exact, well-conditioned form for all ρ is still open.** It would need
  a recurrence that keeps the straight-edge recurrence at leading order and
  carries `(b − w²)^(−1/2)` exactly, without series. Pairing the weight
  families `(b − w²)^(±1/2)` gives
  `(k + 2) G_k − k R G_{k−1} + k a H_{k−1} − b Z_k = [w u^k √(b − w²)]`,
  with `G` and `Z` the moments under the `+` and `−` weights. Every further
  relation tried so far raises the power through `w² = r² − a`. Closing the
  system that way needs a backward (Miller-type) recurrence, which is
  iterative.

## 8. Notes for 3D

A cylinder of radius `R` is a tube around its axis, with the same
structure: a straight-element integral times a curvature Jacobian in the
tube coordinates. The radius limit (support containing the cross-section)
and the moment bound carry over with the 3D kernel profiles.
