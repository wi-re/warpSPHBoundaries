# Wendland2 capped-cylinder side flux

Use support units with the cylinder axis through $(d,0)$. Set
$a=(d-R)^2$, $x=u-a$, $s=4Rd$ and $D=x(s-x)$. The two reflected
half-rims account for the factor $2R$ in the side measure
$2R\,dx\,dz/\sqrt D$. The query-gradient flux has angular weight
$2R-x/d$ after including that factor. The flux of a radial vector
field has weight $x-2R(d-R)$. The three profiles, before applying
the kernel normalization, are

$$
\begin{aligned}
P_G(r)&=1-10r^2+20r^3-15r^4+4r^5,\\
P_O(r)&=13/42-2r^2+(10/3)r^3-(15/7)r^4+r^5/2,\\
P_L(r)&=-20+60r-60r^2+20r^3 .
\end{aligned}
$$

The occupancy profile subtracts the constant $1/42$ from the regular
radial divergence coefficient. Its flux on the support sphere vanishes
and the bulk occupancy restores $1/14$ times the clipped volume.

## Axial primitive and conic reduction

On the positive side prefix of height $c$, the axial upper endpoint is
$z=\min(c,\sqrt{1-u})$ and $r=\sqrt{u+z^2}$. The primitives of the radial
powers split into $zE(u)+zrA(u)+L(u)\ell_c(u)$, where $\ell_c$ is the
[bare logarithmic period's integrand](capped-cylinder-bulk.md#normalized-input-and-endpoint-charts).
Writing $p_j=[r^j]P$ gives

$$
\begin{aligned}
E&=p_0+p_2(u+z^2/3)+p_4(u^2+2uz^2/3+z^4/5),\\
A&=p_1/2+p_3(r^2/4+3u/8)+p_5(r^4/6+5ur^2/24+5u^2/16),\\
L&=p_1u/2+3p_3u^2/8+5p_5u^3/16.
\end{aligned}
$$

Multiplying $L$ by the angular weight gives a polynomial of degree at
most four in $x$. Reduce its highest nonconstant degree first using

$$
\sqrt D\,\frac{d}{dx}(x^j\sqrt D)
  =(j+\tfrac12)sx^j-(j+1)x^{j+1}.
$$

This writes the weighted log coefficient as a constant mean plus
$\sqrt D\,d(B\sqrt D)/dx$ for a cubic $B$. The mean multiplies the
single signed logarithmic period. Integrating the derivative by parts
has no endpoint terms. At a conic root $\sqrt D$ vanishes, including
against the logarithm at $a=0$. At the support endpoint $\ell_c$ vanishes.
The cap and spherical expressions agree at their interior junction.
The remaining rational numerator is $BD/(2u)$, since

$$
 -\ell'_c(u)=
 \begin{cases}
 c/(2u\sqrt{u+c^2}) & \text{fixed cap},\\
 1/(2u\sqrt{1-u}) & \text{sphere}.
 \end{cases}
$$

The numerator vanishes at $x=0$, which makes the remainder upon dividing
by $x+a$ equal to $-a$ times the polynomial quotient's constant coefficient.
The third-kind term therefore drops out identically on the wall.

## Algebraic moments

On the fixed cap, the even part has the ordinary conic measure and the
odd part and the log correction have a third root at $u=-c^2$. On the
spherical part all terms use a third root at $u=1$. Measure from the
near conic root on the fixed cap and from $U=\min(1,(R+d)^2)$ on the
sphere. In either direction the normalized measure has the two affine
factors $1-kt^2$ and $1+lt^2$, plus any simple rational pole. The
[Carlson coefficient evaluation](../../scripts/disc_moments/power_coefficients.py)
provides the first five polynomial moments in one pass. An existing
Carlson third-kind evaluator supplies the remaining pole. At
$R+d=1$ the spherical and far conic roots coincide. Every numerator
then has the common $1-u$ factor. Cancel it before integrating the
remaining polynomial over $\sqrt{u-a}$ and the pole by an arctangent.
This avoids divergent separate moments at coalescence.

The reduction is exact, but complete conic means can grow as powers of
$s$ even when the physical interval is short. In that regime the
bare log and elliptic contributions can lose accuracy on subtraction.
The internal path also inherits unresolved inputs from the bare log
evaluator.

## Log moments on the intersecting arc

For a positive side prefix take $s=4Rd>0$, $a=(d-R)^2<1$ and
$w=\min(s,1-a)$. Measure position by $T=(u-a)/w$, so $0\le T\le1$,
and put $\eta=\sqrt{w/s}$. With $u=a+wT$ and
$z=\min(|c|,\sqrt{1-u})$, define the four dimensionless moments

$$
J_k=\int_0^1\frac{T^k u\,\operatorname{asinh}(z/\sqrt u)}
                         {\sqrt{T(1-\eta^2 T)}}\,dT,
\qquad k=0,1,2,3.
$$

They share one nonnegative weight. At $u=0$ the product with the log has limit zero.
On the sphere write $v=\sqrt{1-u}$. Since
$\operatorname{atanh}v=\int_0^v (1-t^2)^{-1}\,dt\le v/(1-v^2)$,
the numerator without $T^k$ is at most one on either piece.
The measure is bounded above by the arcsine measure, giving
$0\le J_3\le J_2\le J_1\le J_0\le\pi$ for every intersecting radius and cap height.

Let $H(u)=p_1/2+3p_3u/8+5p_5u^2/16$ and $D=2R\eta$. The exact logarithmic
side contribution before applying the kernel normalization is

$$
\sum_{k=0}^{3}[T^k]\bigl(V(T)H(a+wT)\bigr)\,J_k,\qquad
V_G=D(1-2\eta^2 T),\qquad V_{O,L}=-(d-R)D+\eta w T .
$$

$D$ is the straight-line distance on the transverse disk between the
nearest rim point and the end of the intersecting arc. Both points lie
in the unit support footprint, so $D\le2$. The sum of absolute
coefficients of $V$ is therefore at most 6 for the gradient and 3 for
the other operators. All coefficients of $H(a+wT)$ are nonnegative and
$a+w\le1$. Its coefficient sum is at most $45/32$ for occupancy, $35/4$
for the gradient and $75/2$ for the Laplacian. For $C=21/(2\pi)$,
errors bounded by $\epsilon$ in each $J_k$ thus change the full
normalized operators, including both signed cap prefixes, by at most

| Operator | Absolute change due to the four moment errors per prefix |
| --- | ---: |
| $\lambda$ | $2C\,(3)(45/32)\,\epsilon$ |
| $hG_x$ | $2C\,(6)(35/4)\,\epsilon$ |
| $h^2L_0$ | $2C\,(3)(75/2)\,\epsilon$ |

These are radius-independent absolute conditioning bounds for the log
contraction. The remaining algebraic terms and the cap and volume
arithmetic have their own roundoff. Empty arcs, zero-height prefixes
and the coaxial limit retain their existing geometric evaluations.

### One non-elementary value per positive cap prefix

Put $U=a+w$, $\kappa=\eta^2$, $d\nu=dT/\sqrt{T(1-\kappa T)}$ and
$\ell=\operatorname{asinh}(z/\sqrt u)$. Define
$K_j=U\int_0^1 T^j\ell\,d\nu$. Only **$K_4$** needs a logarithmic
integral. For $j=3,2,1,0$ integrate the derivative of
$T^j\sqrt{T(1-\kappa T)}$ by parts to obtain

$$
\begin{aligned}
D_j &= \tfrac{Uw}{2}\int_0^1
         T^{j+1}(1-\kappa T)\frac{f(u)}{u}\,d\nu,\\
K_j &= \frac{\kappa(j+1)K_{j+1}+D_j}{j+1/2},\qquad
J_j=\frac{a}{U}K_j+\frac{w}{U}K_{j+1}.
\end{aligned}
$$

Here $f=|c|/\sqrt{u+c^2}$ on the cap and $f=1/\sqrt{1-u}$ on the
sphere. The endpoint product vanishes at the near root and at the
far root or support sphere. The log is continuous across the cap
junction. Each $D_j$ is a nonnegative algebraic integral over a
cubic root with at most a simple pole, an ordinary elliptic reduction.
Endpoint factors that coincide must be cancelled before evaluation.

The four reverse steps use additions of nonnegative terms.
An absolute error in $K_4$ propagates to any $K_j$ by at most
$\prod_{i=0}^3(i+1)/(i+1/2)=128/35$, independently of radius.
The final $J_j$ is a convex combination. The seed itself is bounded:
$u\ge UT$ and $\ell\le\log(2/\sqrt u)$ imply
$U\ell\le\log2-\tfrac12\log T$. Integration against the arcsine
measure gives $0\le K_4\le2\pi\log2$ even as both $R$ and $d$ vanish.

On the radius sweep the cap is beyond the side and the support cuts the
rim. Then $U=1$, $w=1-a$ and the seed is a single shifted Appell value
in the same convention as the [infinite-cylinder gradient](cylinder-gradient-appell.md):

$$
K_4=\sqrt{w}\,\mathrm B(9/2,3/2)\,
 F_3(1/2,1/2;9/2,1;6;\kappa,w).
$$

Indeed $\ell=\sqrt{w(1-T)}\,{}_2F_1(1/2,1;3/2;w(1-T))$.
Expanding both factors and taking beta moments with weight
$T^{7/2}(1-T)^{1/2}$ yields the stated parameters. Continuity gives
the integrable endpoint limits. A cap inside the side uses the original
$K_4$ with its cap and sphere pieces.

### What was evaluated

Maple exports the four moments after $t=\sqrt{u+c^2}$ on a cap and
$t=\sqrt{1-u}$ on the sphere. Each piece is a polynomial times
$t\log|(t+p)/(t-p)|$ over a quartic root, with $p=|c|$ or $p=1$.
One Euler evaluation per piece supplies the powers for all four moments.
A separate Maple construction integrates the physical volume for each
of the three comparison values. Both exports are evaluated at 32 and
48 decimal digits. The Warp diagnostic receives the four moments per
prefix rounded to Core precision and computes the other terms from geometry.
A separate high-precision check recovers them from $K_4$ and the four
algebraic $D_j$, evaluated on the original $u$ interval. The [geometry-only implementation](#physical-operators-from-the-seed) computes both the seed and the corrections in Warp.

Across 24 controls the largest CUDA FP32 absolute errors, as percentages
of each term's largest sampled absolute Maple value, were 0.000062% for
occupancy, 0.000991% for the transverse gradient and 0.000328% for the
Laplacian. The CPU FP32 maxima were 0.000282%, 0.001729% and 0.000239%.
The controls include a fixed-gap sweep through $R/h=128$, shortened
arcs, a near-axis query, a query on the side, tangency and a thin slab
between caps on the same side of the query.

[Maple export](../../maple/capped_weighted_side.mpl) · [Reproduce the comparison](../../scripts/check_capped_weighted_side.py) · [Radius sweep plot](../../results/capped-weighted-side/occupancy-by-radius.png) · [CUDA FP32 results](../../results/capped-weighted-side/cuda-0-float32.csv)

## Orders for the other kernels

For occupancy, transverse query gradient and direct Laplacian, every
polynomial layer uses the same $K_j$ family in units of its knot radius.
The table gives the highest order in the exact side contraction on a
generic intersecting arc. Each column can be read independently when
only one operator is requested.

| Kernel | Knot radii in support units | Occupancy or transverse gradient | Direct Laplacian |
| --- | --- | --- | --- |
| Wendland2 | 1 | $K_4$ | $K_3$ |
| Wendland4 | 1 | $K_5$ | $K_4$ |
| Wendland6 | 1 | $K_7$ | $K_6$ |
| Cubic spline | 1/2, 1 | $K_3$ | $K_2$ |
| Quartic spline | 1/5, 3/5, 1 | $K_3$ | $K_2$ |
| Quintic spline | 1/3, 2/3, 1 | $K_4$ | $K_3$ |
| B7 | 1/7, 3/7, 5/7, 1 | $K_4$ | $K_3$ |

An odd radial power $r^{2m-1}$ gives a log coefficient proportional to
$u^m$ in the axial primitive. Even nonnegative powers have polynomial
axial primitives. The linear side weight raises the highest log degree
by one. The occupancy flux preserves the odd powers of $W$, and the
Laplacian flux uses $W'/r$, lowering each odd power by two. A linear
term in an individual spline layer gives $r^{-1}$ in that last profile,
whose axial primitive is the bare log. Its coefficient need not carry
the factor $u$ used in the Wendland2 contraction.

One $K_7$ per distinct active knot and positive cap prefix suffices to
recover every order in the table by backward recurrence. The maximum
gain from seed error alone through seven steps is
$4^7/\binom{14}{7}<4.78$. Spline knots generally have different
intersecting arcs and cap heights in knot units. They require separate
values, and their signed layer sum has its own conditioning.
Maple verifies the degrees at all 15 knots across the seven kernels.
The CPU/CUDA contraction measurements above cover Wendland2.
[Symbolic degree check](../../maple/capped_kernel_log_orders.mpl)

## Standalone Warp seed

The [K₇ domain and call examples](capped-cylinder-k7-domain.md) specify the
full input range for the special-function implementation, including whole
rims, cap equalities and the caller-owned limits. The examples run the same
inputs through Warp and the independent Maple reference.

`capped_cylinder_k7(g,q,c)` evaluates the positive prefix at Core
precision. It takes $g=(d-R)/H$, $q=H/(H+d+R)$ and the nonnegative
cap height $c$ in knot units. The original clipped chart uses
$U=1$ and $0\le\kappa\le5/8$, including all intersecting
queries with $R\ge H$. Wider arcs, shallow caps at far tangency,
and whole rims share a far-end reduction. The
[call guide](capped-cylinder-k7-domain.md) gives the physical
domain, including the cap transitions and the caller's axis case.

At saturation the seed is the shifted Appell value

$$
K_7=\sqrt w\,\mathrm B(15/2,3/2)
     F_3(1/2,1/2;15/2,1;9;\kappa,w).
$$

The evaluator uses the existing cylinder polynomials for
$P(u)=\log((1+\sqrt{1-u})/2)$,
$B(v)=\operatorname{atanh}(\sqrt v)/\sqrt v$ and
$D(t)=(1-t)^{-1/2}$. It splits once at $u=1/2$ when that point
is interior. Below the split, $T$ is at most $1/2$, even at far
tangency, so $D(\kappa T)$ uses the short-argument polynomial.
With $u=a+\Delta x$ and $p=j+15/2$, the affine log moment is

$$
\int_0^1x^{p-1}\log\frac{2}{\sqrt{a+\Delta x}}\,dx
=\frac{\log(2/\sqrt{a+\Delta})+F_p(a/\Delta)/2}{p},
\qquad
F_p(r)=\int_0^1\frac{x^p}{r+x}\,dx.
$$

For $r\le1$, the recurrence $F_p=1/p-rF_{p-1}$ starts from
$F_{1/2}=2[1-\sqrt r\arctan(1/\sqrt r)]$. For $r>1$, use a
single unit-numerator Gauss fraction at $1/(1+r)$ for the highest
order and reverse the recurrence. Polynomial terms in $P$ use
elementary moments of $(a+\Delta x)^j$.

Above the split, put $s=1-T$ and
$I_{p,d}(v)=\int_0^v(1-s)^{p-1}s^{d-1}ds$.
The weight starts at $p=15/2$, $d=3/2$. The $D$ polynomial
raises $p$ and the $B$ polynomial raises $d$. An elementary
half-integer seed and the two beta identities

$$
\begin{aligned}
(p+d)I_{p+1,d}&=pI_{p,d}+v^d(1-v)^p,\\
(p+d)I_{p,d+1}&=dI_{p,d}-v^d(1-v)^p
\end{aligned}
$$

give the finite contraction. Scale the first recurrence by
$\kappa^j$ and compensate its sum for the wide $D$ coefficients.
At exact far tangency the square roots of $1-T$ cancel. Start
with $d=1$ and omit the $D$ contraction altogether. The
[independent Maple controls](../../maple/capped_log_k7.mpl)
compare the Euler integral with the exact dilogarithm and
elementary corrections at that tangency.

The wide FP64 $D$ polynomial keeps its first five Taylor
coefficients and fits the smooth remainder after division by
$t^5$. This reduces cancellation in both the cap and sphere
moment contractions. The shared polynomial generator includes the
residual bound on $[0,5/8]$.

For the high-cap chart the replaced part has $u\le1-c^2\le1/3$.
The difference of the two logarithms on this part is
$-\log c+P(u)-P_+(u/c^2)$, where
$P_+(x)=\log((1+\sqrt{1+x})/2)$.
The shared singularity has canceled. The fixed polynomial for
$P_+$ is generated and bounded on $[0,1/2]$ by the
[same coefficient driver](../../scripts/generate_cylinder_appell_coefficients.py).
The correction contracts the same elementary lower moments.

For smaller active caps, let $\Delta=w-c^2$, $T_c=\Delta/w$ and
$A=a+c^2$. The cap part uses $T=T_c x$ and $u=a+\Delta x$.
For each power $p=j+15/2$ in the polynomial for $D(\kappa T_c x)$,
integration by parts gives

$$
\begin{aligned}
\int_0^1 x^{p-1}\operatorname{asinh}
  \left(\frac{c}{\sqrt{a+\Delta x}}\right)dx
 &= \frac{\operatorname{atanh}(c)+c F_p/2}{p},\\
G_p &= \int_0^1\frac{x^{p-1}}{\sqrt{A+\Delta x}}\,dx,\\
F_p &= \Delta\int_0^1\frac{x^p}{(a+\Delta x)\sqrt{A+\Delta x}}\,dx,\\
(p+1/2)\Delta G_{p+1} &= 1-p A G_p,\qquad
F_p=G_p-\frac{a}{\Delta}F_{p-1}.
\end{aligned}
$$

When $a\le\Delta$, use the elementary $F_{1/2}$ and start
$G_p$ from $G_{1/2}$ for $A\le\Delta$ or from the Gauss value
$G_{15/2}$ for $A>\Delta$. Scale the forward contraction by powers
of $\kappa T_c$ so the propagated multipliers are bounded.
For $a>\Delta$, seed the highest $G_p$ with the Gauss value and
$F_p$ with a product-beta moment about $x=1$, then run both
recurrences backward. Its coefficients satisfy
$h_0=1$, $h_n=\rho h_{n-1}+\binom{2n}{n}(\Delta/4)^n$ for
$\rho=\Delta/(a+\Delta)<1/2$. The seed is
$\rho\sum_n h_n\mathrm B(p+1,n+1)$. The bound
$h_n\le(n+1)2^{-n}$ gives relative tails below $1.1\times10^{-8}$
and $1.5\times10^{-15}$ at the fixed FP32 and FP64 degrees.

The sphere contribution starts at $T_c$. For $v=c^2/w\le1/16$,
scale $1-T=vx$ so the contribution retains its small factor $v^{3/2}$,
or $v$ at exact tangency. The smooth product on $x\in[0,1]$ is
$(1-vx)^{13/2}(1+r x)^{-1/2}B(c^2 x)$ with
$r=v\kappa/(1-\kappa)\le5/48$, and $r=0$ at tangency.
Its fixed polynomial differential recurrence gives the coefficients
to integrate directly. This avoids cancellation in the beta seed.

### Far-end reduction

The conic factor $D(\kappa T)$ is smooth for $T\le3/8$.
On this interval, use the same affine-root cap moments normalized
by the radius at the end of the cap piece. On the sphere piece
differentiate the spherical logarithm and apply integration by
parts. With $u=a+\Delta x$, this produces the same pole ladder
with a root proportional to $\sqrt{1-\lambda x}$, where
$\lambda=\Delta/(1-a)\le3/8$. The root moment ladder runs backward.

For $T$ above $3/8$, take $T=T_h-\Delta_T y$ on a regular
cap or sphere interval, where $T_h$ is its right endpoint.
The smooth factor is
$F(y)=(1-hy)^{13/2}L(y)$ with $h=\Delta_T/T_h$.
The logarithmic derivative has the form
$L'=C/[(1-r y)\sqrt{1-\ell y}]$. The coefficients of $F$
follow from

$$
(1-hy)F'(y)=-\tfrac{13}{2} h F(y)+C
  \frac{(1-hy)^{15/2}}{(1-r y)\sqrt{1-\ell y}}.
$$

Fixed interval endpoints bound $h$ and $r$ by $1/7$ and
$|\ell|$ by $1/6$. Integrate the resulting polynomial against
the conic factor using affine-root moments

$$
I_p=\int_0^1\frac{y^{p-1}}{\sqrt{\alpha+\beta y}}\,dy,\qquad
(p+\tfrac12)\beta I_{p+1}=1-p\alpha I_p,\qquad \alpha+\beta=1 .
$$

For $\alpha\le\beta$ the elementary seeds start a forward
recurrence. For $\alpha>\beta$, one Gauss value at $\beta<1/2$
starts the reverse recurrence.

The final sphere interval ends at $T=1$. Factor
$L=\sqrt{1-u}\,B(1-u)$ and integrate the root factors in the
moments. For a clipped rim the numerator supplies $\sqrt y$.
For a whole rim the conic denominator supplies $\sqrt y$, and the
numerator is an affine root. Its weighted moment is
$\alpha I_p+\beta I_{p+1}=(1+\alpha I_p/2)/(p+1/2)$.
When both roots vanish at tangency they cancel. Only the smooth
angular power and $B$ use polynomials on this final interval.
The whole-rim result retains the prefactor $U$.

The [checker](../../scripts/check_capped_cylinder_k7.py) uses
independent Maple Euler panels at the exact binary inputs. It
keeps the seventh-power weight factored when the transformed
endpoints approach each other. The grid requires an answer for
every point and includes the whole-rim slice, the call-guide
cases, and representable neighbors of the geometry and cap
transitions. CUDA timing separates the matched cohort from the
newly covered wide, tangent and whole-rim inputs. The standalone measurements isolate the seed. The physical comparison below includes all seven corrections and the cap and volume terms.

```sh
for precision in float32 float64; do
    warpSPHCore_PRECISION="$precision" python scripts/check_capped_cylinder_k7.py \
        --device cpu --maple ~/maple2026/bin/maple
    warpSPHCore_PRECISION="$precision" python scripts/check_capped_cylinder_k7.py \
        --device cuda:0 --ptxas "$(command -v ptxas)"
    warpSPHCore_PRECISION="$precision" python scripts/check_capped_cylinder_k7.py \
        --device cuda:0 --ptxas "$(command -v ptxas)" --new-only
done
python scripts/special_function_report.py --input results/capped-cylinder-k7 \
    --output results/capped-cylinder-k7/index.html
```

[Coverage, accuracy and CUDA scaling](../../results/capped-cylinder-k7/index.html)


## Physical operators from the seed

The [solid evaluator](../../scripts/cylinder_moments/capped_solid.py) assembles one of $\lambda$, $hG_x$ and $h^2L_0$ from geometry. For a layer of radius $H$ in support units it evaluates the profile at $r/H$ and restores $H^3$, $H^2$ and $H$, respectively. A signed difference of two axial prefixes covers both end caps. Symmetric caps share one evaluation. For a whole rim the caller passes $4Rd$ directly to the existing K₇ whole-rim chart. Forming $q$ first can round a near-axis query outside its represented domain.

The [side moments](../../scripts/cylinder_moments/side_log_moments.py) recover $K_0$ through $K_6$ from one $K_7$ per knot and positive prefix using the reverse recurrence above. Each algebraic interval uses $T=T_0+sv$, $0\le v\le1$. In Carlson coordinates $v=y/(t+y)$. The coefficients through degree seven of $R_F(x,1,y(1-z))$ insert $v^j\binom{2j}{j}/4^j$ in its measure. The corresponding $R_J(x,1,y(1-z),p)/3$ coefficients insert the same powers with the additional factor $1/(t+p)$. Here $p=y u(1)/u(0)$, with the endpoints expressed in $v$. This finite differentiation of the Carlson duplication supplies the ordinary powers and their pole-weighted integrals together. At far tangency the conic and sphere roots cancel before integration.

For a cap starting at $T=0$ put $u=a+\Delta v$ and $n=\Delta/a$. When $n\ge1$, polynomial division generates $M_j=\int v^j n v/(1+nv)\,d\mu$ as $M_j=\int v^j d\mu-M_{j-1}/n$. Its error multiplier is at most one. To obtain $M_0$ without a large Carlson pole, write $d\mu\propto dv/\sqrt{v(1-lv)(1+mv)}$ and use

$$
Y^2=\frac{v(1-lv)}{1+mv},\qquad
b^2=\frac{n-m}{1+l/n},\qquad
n'=-\frac{l(n-m)}{n+l}.
$$

Differentiating $\arctan(bY)$ gives the reciprocal characteristic $n'$ and an elementary endpoint angle. The Carlson pole $y(1+n')$ then lies between $x=y(1-l)$ and $y$. At $a=0$ the weight $nv/(1+nv)$ has the exact limiting value one almost everywhere. [Maple differential and physical controls](../../maple/capped_solid_controls.mpl)

The [capability report](../../results/capped-cylinder/capped-cylinder-capabilities.html) shows the measured error and CUDA throughput for each operator and kernel. The dense fields use Warp, with independent Maple references at the marked controls. [Reproduce the measurements](../validation.md#solid-capped-cylinder-capability-report)
