# Circle boundary: the kernel-gradient integral of a disc

This note collects exact mathematics of the disc term in
[`discs/terms.py`](../../src/warpSPHBoundaries/fluxbridge/discs/terms.py).
Warp evaluates the gradient with the factored Carlson arc reduction of
[`discs/factored.py`](../../src/warpSPHBoundaries/fluxbridge/discs/factored.py)
for every radius ([exact disc moments](disc-moments.md)). Section 3 records why
the direct monomial recurrence on the elliptic closed form is not used.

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

## 3. The exact closed form and why it fails numerically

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
   avoided by recurring directly on moments of `u = R − r`, as the factored
   Carlson reduction does.

## 4. An exact radial integral for every disc

On the positive half arc integrate `k(r) cos φ` by parts. The lower boundary
term vanishes at `φ = 0`. At the upper end, either `k(1) = 0` or `φ = π`,
so `k(r) sin φ` vanishes there as well. With `d = |A − ρ|`, `e = A + ρ`, `u = min(1,e)`,
the distance formula gives `2Aρ sin φ = √((r²−d²)(e²−r²))`. Hence

    g = (C/(Ah)) ∫_d^u k′(r) √((r−d)(r+d)(e−r)(e+r)) dr.

An empty interval contributes zero, as does the centred query by symmetry.
Every profile is decreasing, so the nonzero radial contributions have a
single sign. The two tangencies are zeros of the integrand. The same
factored chord occurs in the earlier fifth-power tensile gradient (`5092c76:parked/docs/derivations/fluxbridge-disc-scalar.md`).
Maple integrates the full Wendland2 arc at
`A = ρ = 1/4` exactly in both variables and checks the sign and equality.

## 5. Scope in 3D

For an infinite cylinder one may integrate the lateral surface in axial
slices. At dimensionless axial offset `s`, the arc uses the profile
`k₃(√(d²+w²+s²))` and the chord satisfies `w² ≤ 1−d²−s²`. The exact
3D reduction is in [infinite-cylinder endpoints](infinite-cylinder-endpoints.md).
Finite cylinders also have end-cap contributions.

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
finite degree recurrence in section 3 apply directly. At $a=0$,
$q=2\rho\sin(\phi/2)$, so ordinary sine-power primitives suffice.
The monomial contraction is a high-precision reference only. Its large
cancelling coefficients and the recurrence conditioning discussed in section 3
rule it out in FP32 and FP64.

The Warp evaluator, `disc_tensile_flux`, uses the sign-definite form instead.
On the occupied arc every factor of $-w^4w'$ is positive: $(1-q)^{29}$,
$1+5q$ and $P(q)^4$ for C4, and $(1-q)^{19}$ and $(1+4q)^4$ for C2. Each
factor is formed in the scaled Bernstein basis $v^i(1-v)^{n-i}$ of the
interval's affine coordinate $v$, so no coefficient cancels. The Bernstein
moments follow from the Chebyshev moments $\langle v\,T_k(2v-1)\rangle$ of the
Carlson arc series that also serves the gradient, by a finite recurrence.
Power moments of the angular variable would cancel by up to $2\times10^3$ near
contact, where the tail factor concentrates the integrand at the near end of
the arc. [Carlson series and tails](disc-wendland6.md#a-single-generating-integral-for-the-polynomial-weights) ·
[Evaluator](../../src/warpSPHBoundaries/fluxbridge/discs/factored.py)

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
the registered $R=1/4$ m, $H=1/16$ m and $\Delta x=1/64$ m. It also checks the
$p=1$ projection against MomentReference's exact disc gradient and supplies
the vector reference for the
[registered-disc test](../../tests/test_disc_tensile_gradient.py).
