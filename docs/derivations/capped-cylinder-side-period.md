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
[Carlson coefficient evaluation](../../experimental/disc_moments/power_coefficients.py)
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

## Physical operators from the seed

The divergence theorem gives one of $\lambda$, $hG_x$ and $h^2L_0$ from geometry. For a layer of radius $H$ in support units, evaluate the profile at $r/H$ and restore $H^3$, $H^2$ and $H$, respectively. A signed difference of two axial prefixes covers both end caps. Symmetric caps share one evaluation. The whole-rim span is $4Rd$. Forming $q$ first can round a near-axis query outside its represented domain.

One can recover $K_0$ through $K_6$ from one $K_7$ per knot and positive prefix using the reverse recurrence above. Each algebraic interval uses $T=T_0+sv$, $0\le v\le1$. In Carlson coordinates $v=y/(t+y)$. The coefficients through degree seven of $R_F(x,1,y(1-z))$ insert $v^j\binom{2j}{j}/4^j$ in its measure. The corresponding $R_J(x,1,y(1-z),p)/3$ coefficients insert the same powers with the additional factor $1/(t+p)$. Here $p=y u(1)/u(0)$, with the endpoints expressed in $v$. This finite differentiation of the Carlson duplication supplies the ordinary powers and their pole-weighted integrals together. At far tangency the conic and sphere roots cancel before integration.

For a cap starting at $T=0$ put $u=a+\Delta v$ and $n=\Delta/a$. When $n\ge1$, polynomial division generates $M_j=\int v^j n v/(1+nv)\,d\mu$ as $M_j=\int v^j d\mu-M_{j-1}/n$. Its error multiplier is at most one. To obtain $M_0$ without a large Carlson pole, write $d\mu\propto dv/\sqrt{v(1-lv)(1+mv)}$ and use

$$
Y^2=\frac{v(1-lv)}{1+mv},\qquad
b^2=\frac{n-m}{1+l/n},\qquad
n'=-\frac{l(n-m)}{n+l}.
$$

Differentiating $\arctan(bY)$ gives the reciprocal characteristic $n'$ and an elementary endpoint angle. The Carlson pole $y(1+n')$ then lies between $x=y(1-l)$ and $y$. At $a=0$ the weight $nv/(1+nv)$ has the exact limiting value one almost everywhere. [Maple differential and physical controls](../../maple/capped_solid_controls.mpl)
