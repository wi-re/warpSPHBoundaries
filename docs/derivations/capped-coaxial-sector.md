# Angular sectors on a capped coaxial cylinder

At unit support, the cylindrical coordinates about the query are
$(\rho,\phi,z)$. For a fixed azimuth interval $[\phi_0,\phi_1]$, the
coaxial moment with spatial index $(i,j,k)$ is the radial and axial
integral of $\rho^{i+j}z^kP(r)$ per unit azimuth, times

$$A_{ij}=\int_{\phi_0}^{\phi_1}\cos^i\phi\sin^j\phi\,d\phi.$$

The angular integral is elementary through the checked total degree
four. If either exponent is odd, substituting the other trigonometric
factor gives a finite polynomial. Otherwise the second and fourth
harmonics give the even formulas. The transverse rigid approach gate
$b_xX+b_yY>0$ selects the half circle centred on $(b_x,b_y)$. For even
transverse total degree, antipodal symmetry gives exactly half of the
full angular integral, independent of the gate orientation. For odd
degree the endpoints are the two normalized perpendicular vectors.
A zero approach vector gives the empty selection. An axial approach
selects a cap interval. A mixed transverse and axial approach is outside
this evaluator.

## Odd transverse shell degrees

Put $D=i+j$, $\mu=z/r$ and $s=\sqrt{1-\mu^2}$. The shell integrand
is $r^{D+k+2}P(r)$ times the difference of angular primitives for
$\mu^k(1-\mu^2)^{D/2}$. Split positive axial shells at the cap and
side intersections. The positive hemisphere pole has $\mu=1$, an
axial cap has $\mu=c/r$, and a cylindrical side has
$\mu=\sqrt{1-R^2/r^2}$. Reflect the negative half with $(-1)^k$.

For odd axial $k$, substituting $1-\mu^2$ leaves a finite sum of
powers of $s$. For even $k$, a primitive uses the recurrence

$$
(2m+1) I_m=\mu(1-\mu^2)^m+2m I_{m-1},
\qquad I_{-1/2}=\arcsin\mu,
$$

where $I_m$ differentiates to $(1-\mu^2)^m$. The cap and side derivatives
of $\arcsin\mu$ are, respectively,
$-c/[r\sqrt{r^2-c^2}]$ and $R/[r\sqrt{r^2-R^2}]$. Integration by parts
therefore leaves axial line integrals after the substitution
$z=\sqrt{r^2-d^2}$ with $d=c$ or $R$. Each endpoint uses only its own
radical. The angular shell powers in the checked profile inventory have
a regular radial antiderivative $r^{p+1} B(b-r)$ at knot $b$. For
profile polynomial coefficients $P_j$ in $u=b-r$, its coefficients are

$$B_j=\frac{P_j+b(j+1)B_{j+1}}{p+j+1}.$$

This follows by differentiating $r^{p+1} B(b-r)$. The remaining axial
polynomial integrals use the [weighted line recurrence](capped-coaxial-moments.md#radial-endpoints-and-axial-traces).
For extra even radial factors, expand the positive polynomial
$(d^2+z^2)^m$. Division by $r$ leaves up to three elementary inverse
powers, evaluated by the existing line monomial primitive.
Pure radial products on a finite interval use a degree-bounded
Bernstein polynomial and integrate its coefficients by their mean.
All operations use the same Core scalar type.

The [Maple reference](../../maple/capped_coaxial_sector.mpl) checks the
odd shell moments against direct cylindrical product integrals and
half-ball beta values before assembling the profiles. Its even sector
controls use the independent angular-band reference. The diagnostic
[requests](../../experimental/check_capped_coaxial_sector.py) include
arbitrary sectors, transverse approach along both coordinate axes and
a rotated approach, sign reversal of axial moments across reflected
caps, small sectors and narrow support. The prototype returns individual
normalized moments and has no solver capability registration.

[Warp evaluator](../../experimental/cylinder_moments/coaxial_sector.py) ·
[Signed results](../../results/capped-coaxial-sector/README.md)
