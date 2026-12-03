# Radial flux for an ungated offset cylinder

Use query-centred support units. The cylinder has transverse centre
$(d,0)$, radius $R$, and signed caps $c_-<c_+$. Write
$q=(x,y,z)$, $r=|q|$, $m=|\alpha|$, and extend the radial profile
$P(r)$ by zero outside the support. Define the continuous radial prefix

$$
B(r)=\int_0^r s^{m+2}P(s)\,ds,\qquad
J(r)=r^{-m-3}B(r).
$$

Euler's identity for the Cartesian monomial gives
$\nabla\cdot(q\,q^\alpha J)=q^\alpha[(m+3)J+rJ']=q^\alpha P$.
Thus the integral over the solid equals the flux over its whole side
and both whole caps. A knot changes the formula for $B$, which stays
continuous. The exterior uses exactly $B(1)r^{-m-3}$ and introduces no
support-sphere term. Equivalently, a split into spherical shells cancels
opposing knot fluxes.

On each kernel interval, a radial power $c_p r^p$ contributes
$c_p r^p/(m+p+3)$ to $J$ plus its continuity term proportional to
$r^{-m-3}$. These formulas cover the unweighted volume and linear
cone, $W$, $K_1$, $W_{rr}$, the direct Laplacian, and the angular
and projected split. The smallest kernel power is $p=-3$ from an
$n=1$ kernel term in $W_r/r^3$ on an outer spline interval. Its spatial
index already contains two Cartesian component factors. The separate
angular term $W_{rr}/r^2$ can reach $p=-2$ from $n=2$. The combined
angular Hessian has coefficient $n(n-2)$ and cancels that contribution.
For the cone gradient the coordinate factor accompanies $p=-1$.
All these powers satisfy $m+p+3>0$. The flux through an excision sphere
of radius $\epsilon$ is $O(\epsilon^{m+p+3})$, so removing the excision
gives no contribution even when the query lies on the side or rim.
For the actual central kernel pieces, $W_r(0)=0$ and $m+p\ge0$,
so the flux vector is $O(r)$ at the origin. A cap at $c=0$ has
$q\cdot n=0$. Evaluate the original weighted flux there before forming
any separately singular primitive.

## Side residuals

On the upper reflected half of the physical rim set
$u=x^2+y^2=d^2+R^2-2dR\cos\phi$,
$a=(d-R)^2$, $b=(d+R)^2$, and $D=(u-a)(b-u)$.
Then $du/d\phi=\sqrt D$,
$x=(u+d^2-R^2)/(2d)$,
$y^2=D/(4d^2)$, and
$R(q\cdot n)=(u+R^2-d^2)/2$.
Odd powers of $y$ cancel on the reflected side. At fixed $u$, each
remaining term uses the signed primitive of
$z^k(u+z^2)^{p/2}$. Split the axial interval at the cap and knot
intersections and carry both signs of the physical endpoints.

For even $k$, expand the powers of $z^2=r^2-u$ and apply the axial
recurrence. Each monomial keeps its radial parity, so the primitive is
algebraic plus an algebraic coefficient times at most one of
$\operatorname{asinh}(z/\sqrt u)$ or
$\arctan(z/\sqrt u)$. For odd $k$, use $z\,dz=r\,dr$. The only
possible logarithm is $\log r$ when an integrated radial power is
$-1$. These are mutually exclusive for one monomial's primitive,
including the exterior powers through $p=-7$ for degree up to four.

At a fixed signed cap $z=c$, put $t=\sqrt{u+c^2}$. Then
$\operatorname{asinh}(c/\sqrt u)=\frac12\log[(t+c)/(t-c)]$.
For the inverse tangent, $t=\sqrt u$ gives
$\arctan(c/t)=\log[(t+ic)/(t-ic)]/(2i)$.
The odd-axial logarithm is $\log t$ with the first chart. At a signed
sphere endpoint $r=K$, use $t=z/(K+\sqrt u)$, with $|t|<1$ in the
interior. Then $z=2Kt/(1+t^2)$, $\sqrt u=K(1-t^2)/(1+t^2)$,
$\operatorname{asinh}(z/\sqrt u)=\log[(1+t)/(1-t)]$, and
$\arctan(z/\sqrt u)=2\arctan t$. The last angle is again one
complex logarithm. Take continuous endpoint limits in the combined
expression.

The remaining one-dimensional differential is algebraic, or algebraic
times one logarithm of an algebraic argument **per summand**. A profile
can contain several such summands. The identity supplies neither a
common logarithm for their sum nor a uniform bound on the number of
independent special-function values.

## Cap residuals

At $z=c$ with outward sign $\sigma$, the cap flux has prefactor
$\sigma c^{k+1}/2$ and uses the angular interval $[-\Theta(u),\Theta(u)]$.
On a partial arc let

$$
v=\frac{u+d^2-R^2}{2d\sqrt u},\qquad
\cos\Theta=v,\qquad
\Theta'=-\frac{u-d^2+R^2}{2u\sqrt{D}}.
$$

The full and empty azimuth intervals give $\Theta=\pi$ and $0$.
For the surviving even $y$ powers, the cap angular moment is an
algebraic expression in $\sin\Theta,\cos\Theta$ plus its angular
mean times $\Theta$. The mean is zero for odd transverse total degree.

For even degree $i+j=2l$, absorb $u^lJ(\sqrt{u+c^2})$ into the radial
primitive $H(u)$ anchored at $u=0$. Substituting $r=\sqrt{u+c^2}$ makes
each integrand a sum of powers $2r^{2j+p+1}$ times constants, for
$0\le j\le l$. The primitive can contain a single $\log r$ if
$2j+p+2=0$, which in the stated profiles only occurs at $p=-2$, $j=0$.
The exterior power cannot resonate since
$2j+(-m-3)+2\le -1$.

Integrate the $\Theta$ term by parts over the **whole cap**. The
boundary product $\Theta H$ vanishes at the first endpoint by the
anchor and at $u=b$ since $\Theta(b)=0$. Internal products cancel
across knots and full-to-partial transitions by continuity. Therefore
the remaining mean term is $-\int H\Theta'\,du$. It has only
algebraic and single-log summands, with no product of angle and radial
logarithms left. For $d=R$, the $u=0$ endpoint uses the one-sided
partial-arc limit. The side has $q\cdot n=u/(2R)$ there. For $d=0$
use the coaxial full-circle intervals directly.

The [Maple checker](../../maple/capped_ungated_radial_flux.mpl) verifies
the radial profile powers and origin conditions, the axial recurrence
and its linear log classification, the cap angular derivative and
moment, the endpoint transformations, and translated-cylinder flux
identities against direct Cartesian polynomial integration.
The result is a symbolic reduction for ungated moments. A stable
bounded-cost general endpoint evaluator is a separate requirement.
[Exact Maple constructor](capped-flux-reference.md)
