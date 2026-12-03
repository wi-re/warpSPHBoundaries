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
