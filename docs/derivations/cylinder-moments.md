# Wall moments on an infinite circular cylinder in 3D

**An uncapped cylinder reduces exactly to a disc with an axially integrated 3D kernel.** The projected kernel contains square roots and, for odd radial powers, logarithms. Thus the two Legendre endpoint values that suffice for a 2D polynomial disc have not been shown sufficient here. Below is a finite list of remaining one-dimensional integrals for the ungated inventory. It is an upper bound on the number of families, with further simplification open. The formulas apply for every positive cylinder radius. [Finite cylinder, cap traces and one-sided moments](capped-cylinder-and-one-sided-moments.md) · [2D disc comparison](disc-moments.md) · [3D moment definitions and planar solids](polyhedral-moments.md)

For the ungated infinite cylinder the actual endpoint limits reduce all three weighted values below to the standard Appell $F_3$ function, and the ordinary elliptic integrals are complete. On the cylinder side both angle weights disappear from the physical moments. [Closed endpoint formulas, special cases and Maple reference](infinite-cylinder-endpoints.md)

## Status by term

| Request | Exact reduction and open work |
| --- | --- |
| Occupancy, polynomial fields, porous force and distributed load | Integrate axial monomials first. Kernel value moments reduce to ordinary elliptic integrals and at most one shared logarithm-weighted angular integral per radial endpoint. |
| Pressure, continuity, projection and cone gradient | Same reduction. The unweighted gradient is perpendicular to the axis and radial about it. A linear field can have nonzero axial gradient moments. |
| Direct Laplacian, unregularized Morris and combined Hessian | Ordinary elliptic and logarithm-weighted integrals suffice using the degree-lowering identity below. $L_\alpha=I_\alpha[W_{rr}]-2I_\alpha[K_1]$. |
| Separate projected viscosity and angular $W_{rr}$ | A sufficient basis adds two angle-weighted integrals. The general minimal basis and its stable evaluation remain open. |
| Unweighted support volume | Ordinary elliptic integrals suffice, with elementary limits. A planar angular wedge about the query parallel to the cylinder axis clips the transverse disc. A general 3D sector needs its specified axis and aperture. |
| Positive affine pressure, moving interface and approach-only viscosity | Exact side, plane and quadric cuts are described below. General oblique cuts have additional endpoint functions. The ungated basis has not been established for them. |
| Prescribed surface traction, torque and membrane flux | On a rectangular patch in azimuth and axial coordinate, polynomial Cartesian traces are elementary. On a support-ball-clipped side even constant traction can require elliptic integrals. The load requires a patch or integrable trace and a specified torque origin. |

The parked coverage matrix reports projected 3D profiles and a fixed-order circle baseline. Its sampled or truncated routes do not qualify these exact targets. The [numerical inventory](../validation.md#infinite-cylinder-inventory) measures the unweighted support volume and two side integrals at general offsets. Kernel-weighted occupancy and direct Laplacian have a separate on-axis evaluator. The [off-axis Wendland2 gradient](cylinder-wendland2-gradient.md) is still open in finite precision. [Historical cylinder coverage](../../parked/docs/fluxbridge-coverage.md#weighted-diskcylinder-cross-section-checkpoint) · [Planar runtime contract](../discretization-interface.md)

## 1. Eliminate the infinite coordinate

The side reduction can use $R/h$, $d/h$ and $H/h$ throughout, with squared transverse distances in units of $h^2$. Restore the requested bulk or surface moment with the [unit-support scaling rule](boundary-coupling-integrals.md#evaluate-the-moments-at-unit-support).

Place the query at the origin, use axial coordinate $z$ and transverse vector $q$, and put the cylinder axis through $(d,0)$ in the transverse plane. The solid is $|q-(d,0)|\le R$ for every $z$. Expand a world-coordinate polynomial in this orthonormal frame. For a radial monomial $r^p$ supported on $r<H$ set $u=|q|^2$, $Z_H=\sqrt{H^2-u}$ for $u<H^2$, and define

$$
U_n(u,Z)=\int_0^Z(u+z^2)^{n/2}\,dz,\qquad
\Psi_{2k,p}(u;H)=2\sum_{j=0}^k{ k\choose j}(-u)^{k-j}U_{p+2j}(u,Z_H).
$$

Set $\Psi=0$ outside the transverse support. It is the exact projected profile for $z^{2k}r^p$, from $z^2=r^2-u$. Odd axial moments vanish on symmetric intervals. A layer $l<r<H$ uses the difference of its two ball endpoints on the occupied axial intervals. Combine integrable factors before evaluating at $u=0$. The 3D value moment is now $\int_{|q-(d,0)|\le R} q_1^i q_2^j\Psi(u)\,d^2q$. Physical 3D normalization is already in its coefficients. The projection has the appropriate dimension because it includes $dz$.

For $u>0$ all axial integrations are elementary. With $r_Z=\sqrt{u+Z^2}$,

$$
U_0=Z,\quad U_{-1}=\operatorname{asinh}(Z/\sqrt u),\quad
U_{-2}=\arctan(Z/\sqrt u)/\sqrt u,\quad
(n+1)U_n=Zr_Z^n+n u U_{n-2}.
$$

For example, a single $r^1$ kernel piece projects to $2U_1=H Z_H+u\operatorname{acosh}(H/\sqrt u)$. In the radial gradient trace the coefficient of this logarithm contains $u\cos\phi$. Since $u=d^2+R^2-2dR\cos\phi$, its mean over a half-circle is $-dR$. Even a constant-contact gradient can therefore reach the logarithmic family below.

A cut that breaks axial symmetry also needs odd monomials. Substitution $r\,dr=z\,dz$ gives

$$
\int z^{2k+1}(u+z^2)^{p/2}\,dz
=\sum_{j=0}^k {k\choose j}(-u)^{k-j}
\begin{cases}
r^{p+2j+2}/(p+2j+2), & p+2j+2\ne0,\\
\log r,&p+2j+2=0 .
\end{cases}
$$

For negative odd $n\le-3$ descend from the identity at $n=-1$, which gives $U_{-3}=Z/(u r_Z)$. Negative even orders descend from $U_{-2}$. There are no physical cap integrals. The axial endpoints above come from kernel support or knots.

## 2. Reduce the remaining integral to the physical side

For any of the bulk moments use the compact 3D flux from the polyhedral derivation. Set $M=B_m(h)$, $f=(B_m-M)/r^{m+3}$ inside support and zero outside. For a homogeneous weight $P$ the exact result is

$$
I[P,K]=M\int_{D_x}P(e)\,d\Omega+
 R\int_{\rm side}\!\int P(q,z)f(r)(R-d\cos\phi)\,dz\,d\phi,
\qquad q=(d-R\cos\phi,R\sin\phi).
$$

The side integral uses only occupied support intervals. The small-sphere term uses full, empty or inward hemispherical directions according as the query is inside, outside or on the side. It is elementary for polynomials. On a complementary exterior use the full-support moment minus the interior result, on the same restricted domain. A useful shorter route for constant contact is $G=-R\int n(\phi)\int W\,dz\,d\phi$ with $n=(-\cos\phi,\sin\phi,0)$. The axial component vanishes. For $L_0$ use the same side with $(y\cdot n)W_r/r$ in place of $-Wn$.

There is a further simplification for ordinary weighted moments. For $P=y^\gamma$, define the compact primitive $\Phi(r)=-\int_r^h tK(t)\,dt$ inside support. Then

$$
I_{\gamma+e_i}[K]=\int_{\rm side} y^\gamma\Phi\,n_i\,dA
  -\int_S (\partial_i y^\gamma)\Phi\,dV .
$$

For $W,K_1,W_{rr}$ the exponents are $p\ge-1$, and $\Phi$ contains only polynomial pieces. Use this identity recursively until only an unweighted volume integral remains. Its compact flux can additionally contain $r^{-3}$, whose axial primitive is algebraic. This avoids introducing $U_{-2}$ simply because the field degree increased. In the combined Hessian the $n=2$ kernel coefficient cancels and the lowest remaining power can be $r^{-3}$ times two coordinates. Lower one coordinate by the same identity to obtain a piece proportional to $r^{-1}$ and constants. Thus the angle-weighted terms below are optional for these ordinary and combined requests.

## 3. What remains after axial integration

Take $dR>0$, $a=(d-R)^2$, $b=(d+R)^2$, $D(u)=(u-a)(b-u)$. On each monotone half of the side $d\phi=|du|/\sqrt D$. The longitudinal transverse coordinate is affine in $u$, and the other is $\pm\sqrt D/(2d)$. For ungated moments add the reflected halves: odd transverse powers cancel, even powers supply polynomials. For a layer endpoint $H$ retain $a\le u\le\min(b,H^2)$. After finite axial recurrence all surviving integrands are sums of three forms,

$$
\frac{R_1(u)\sqrt{H^2-u}}{\sqrt D},\qquad
\frac{P_2(u)L_H(u)}{\sqrt D},\qquad
\frac{R_3(u)T_H(u)}{\sqrt{uD}},
$$

$$
L_H=\operatorname{acosh}(H/\sqrt u)
=\log\frac{H+\sqrt{H^2-u}}{\sqrt u},\qquad
T_H=\arccos(\sqrt u/H).
$$

$R_1,R_3$ are finite Laurent polynomials with possible poles only at $u=0$. $P_2$ is polynomial: a logarithm enters through $U_{-1}$ and upward odd recurrence only. These facts give a degree-independent upper bound for each interval.

1. **Algebraic part.** Put $Y_H^2=D(u)(H^2-u)$. Rational differentials on this cubic with possible poles at zero and infinity reduce to algebraic terms and ordinary elliptic integrals of the first, second and potentially third kinds. For generic $a>0$, zero is **not** a branch point of this cubic. The two-integral proof for the 2D disc used a different cubic. [NIST reduction of elliptic integrals](https://dlmf.nist.gov/19.14#ii)
2. **Logarithm.** Reduce $P_2\,du/\sqrt D$ to a constant times $du/\sqrt D$ plus $d(S\sqrt D)$ with polynomial $S$, by differentiating $u^j\sqrt D$. Integrate by parts using $L_H'=-H/(2u\sqrt{H^2-u})$. The residual algebraic differential is on $Y_H$. Only one weighted integral remains, $\mathcal L_H=\int L_H\,du/\sqrt D$.
3. **Angle.** On $Y_0^2=uD$ the [disc recurrence](disc-moments.md#3-two-non-elementary-endpoint-values) reduces $R_3\,du/Y_0$ to $(c_0+c_1u)du/Y_0+d(SY_0)$ with Laurent $S$. Integrate by parts using $T_H'=-1/(2\sqrt u\sqrt{H^2-u})$. The remainder is again algebraic on $Y_H$. The only additional weighted integrals are $\mathcal T_{H,j}=\int u^j T_H\,du/Y_0$, $j=0,1$.

In particular, the algebraic part itself needs at most **three ordinary elliptic values**. Write $Q(u)=Y_H^2=\sum_{i=0}^3 q_i u^i$ and $C_j=\int u^j du/Y_H$. The finite identity

$$
[u^nY_H]=\sum_{i=0}^3 q_i(n+i/2) C_{n+i-1}
$$

eliminates $C_j$ for $j\ge2$ using its leading coefficient and for $j\le-2$ using $n q_0$, where $q_0=-abH^2\ne0$. This leaves $C_0,C_1,C_{-1}$, the last from a simple pole at zero. Thus the general ungated tensor bound is **three ordinary plus three weighted values per endpoint pair**. Many requests use a strict subset. For instance a uniform lateral patch cut only by the support ball integrates $2R\sqrt{H^2-u}\,d\phi$ and has no pole at zero or weighted term.

All integrals above use the same retained endpoint pair for that layer. As an independent way to characterize the three weights, hold the limits fixed in $u$. Then

$$
\partial_H\mathcal L_H=\int\frac{du}{Y_H},\qquad
\partial_H\mathcal T_{H,j}=\frac{1}{H}\int\frac{u^j\,du}{Y_H}.
$$

Both weights vanish at $u=H^2$. For the whole physical half-arc these derivative identities and the zero-length initial condition give the [Appell reduction](infinite-cylinder-endpoints.md#2-all-three-weighted-values-in-terms-of-appell-f3). Minimality and bounded-cost numerical evaluation remain open.

For $d=0$, $u=R^2$ on the side and the azimuthal integration is elementary. If the support misses the side, the compact formula gives the full or empty support moment. At $a=0$ assemble the original weighted axial integral and take its one-sided limit at the axis before splitting singular terms. At repeated roots ($H^2=a$ or $b$) use the original interval or its limit. Grazing and narrow intervals remain numerical conditioning problems.

## 4. Cuts, loads and what is genuinely open

- **Affine positive pressure.** On the side solve $p_0+g_\perp\cdot q+g_z z>0$ on each axial interval. If $g_z\ne0$, one endpoint is $-(p_0+g_\perp\cdot q)/g_z$; otherwise retain or reject the whole interval. The new plane contributes compact flux. Its surface moment divided by $\lVert g\rVert$ gives the moving derivative at regular offsets. Intersect that plane with the cylinder and the support sphere. Cylinder intersections are ellipses or parallel lines (with tangent and empty limits); support intersections are circles. The planar face flux reduces these arcs to one-dimensional integrals, parameterizing the ellipse by the cylinder azimuth. The common off-axis basis for an oblique cut is open.
- **Approach-only viscosity.** For $b_v+B y$ relative velocity, solve $b_v\cdot y+y^T B y>0$. On the cylinder side this is at most quadratic in $z$ for each azimuth: split at the real roots and integrate between retained endpoints with the same axial primitives, including odd axial powers on asymmetric intervals. For rigid motion the extra plane passes through the query and has zero radial flux. For a general affine gate the nonradial cutoff itself is $r_*=-b_v\cdot e/(e^T B e)>0$. Its oriented compact flux is $\pm P(e)(B_m(r_*)-M)d\Omega$ on its admitted directions. This follows from $(y\cdot n)dA=\pm r_*^3d\Omega$. In stereographic coordinates this is rational on algebraically bounded angular cells; partial fractions in one coordinate leave a one-dimensional residual. Include the local occupied directions in the small-sphere term. Classifying and stably evaluating these additional residuals remains open.
- **Coverage and loads.** For a specified normalized 3D linear cone use $3y/(\pi h^4 r)$. Clip counts to the actual solid angle in the consumer's law. A conical side through the query has zero radial flux but changes which axial intervals are occupied. For a lateral traction use $R\int\tau\,dz\,d\phi$ and $R\int(s-c_b)\times\tau\,dz\,d\phi$. A prescribed membrane uses $R\int N_A j_n\,dz\,d\phi$. The patch or support must give a finite load; a uniform load on an entire infinite cylinder generally needs a per-unit-length convention. A finite support interaction already supplies a finite patch. Projection-based shifting adds no kernel moment.

**Verification.** Maple checks the axial recurrences and both weight derivatives, a 3D kernel gradient sign on a flat-wall control, the volume and axial second moment of a support ball clipped by a coaxial cylinder, and an off-axis cylinder/sphere intersection from two independent exact parameterizations. These are analytic checks, not runtime qualification. [Maple checks](../../maple/33_spatial_wall_moments.mpl)

## Unweighted support volume

Let the unit ball be centered at the query. Its projection onto the
transverse plane has column thickness $2\sqrt{(1-u)_+}$, where $u$ is
the squared transverse radius. The radial planar vector field
$2x(1-(1-u)_+^{3/2})/(3u)$ has that divergence. The flux across the
cylinder's projected circle can therefore be split into the constant
winding contribution and a correction supported on its clipped arc.
With $a=(d-R)^2$, $b=(d+R)^2$, $c=1-a$, and $g=d^2-R^2$, the normalized
volume for a non-coaxial overlap is
\[
V=\frac43\left[B-\int_0^{\phi_{\max}/2}
                 (1-g/u)(1-u)^{3/2}\,dt\right],
\qquad u=a+(b-a)\sin^2t.
\]
Here $B=\pi$ inside the cylinder, $B=0$ outside, and $B=\pi/2$ on the
side, with the pole absent on the side. Multiply by $h^3$ to recover
physical volume.

Set $L=\min(c,b-a)$, $m=L/\max(c,b-a)$, $e=L/c$, and
$\chi=1$ for $b\le1$ or $\sqrt m$ for $b>1$. Change variables by
$\sin t=\sqrt{L/(b-a)}\sin\theta$. In the complete elliptic chart
$0\le\theta\le\pi/2$, let $S_j$ be the integral of
$\sin^{2j}\theta/\sqrt{1-m\sin^2\theta}$, and let $K=S_0$. The regular
and pole contributions before the outer factor of $4/3$ are
\[
\begin{aligned}
A&=\chi c^{3/2}(K-2e S_1+e^2 S_2),\\
G&=\frac{g\chi}{\sqrt c}
 \left[\frac{\Pi(-L/a\mid m)}{a}-(2-a)K+L S_1\right],\\
V&=\tfrac43(B-A+G).
\end{aligned}
\]
The evaluator forms $A$ from the cosine moments shared with the lateral
surface. In the bracket for $G$, the direct characteristic is used
for $a\ge L$. Its form
$(c^2/a)K+L\{S_1-R_J(0,1-m,1,1+L/a)/(3a^2)\}$
keeps the factor $L$ when an exterior overlap approaches tangency.

For $0<a<L$, the reciprocal characteristic $-ma/L$ avoids the
subtraction of two almost equal complete integrals in the large negative
characteristic. With $n=-L/a$, the complete third-kind identity is
\[
\Pi(n\mid m)+\Pi(m/n\mid m)-K
=\frac\pi2\sqrt{\frac{n}{(n-1)(m-n)}}.
\]
In $G$ its right-hand side reduces to $\operatorname{sgn}(d-R)\pi/2$.
The remaining Carlson evaluation combines with $B$ to give exactly
$\pi/2$ plus the regular and third-kind corrections. At $b=1$ the
substitution $v=\sin\theta$ gives an elementary correction with
$\arctan(\sqrt{c/a})$. At $d=0$, the coaxial volume is
$4\pi[1-(1-R^2)^{3/2}]/3$ for $R\le 1$. Zero and full overlaps have
their exact geometric values.

The [independent Maple expression](../../maple/cylinder_volume_reference.mpl)
starts from the circular overlap $A_z$ in a horizontal plane at height
$z$. If $u=1-z^2$, the derivative of $A_z$ with respect to $u$ is the
half-angle $\gamma=\arccos((u+g)/(2d\sqrt u))$ of the ball circle's
covered arc; the full and empty sections give $\pi$ and zero. Integrating
$2\int_0^1 A_z\,dz$ by parts gives $4\int_0^1 z^2\gamma\,dz$. On a
partial section
$d\gamma/dz=z(u-g)/(u\sqrt{(u-a)(b-u)})$.
A second integration by parts gives the winding term and a single
explicit elliptic contraction. Maple uses $S_1=(K-E)/m$ and
$3m S_2=(2+2m)S_1-K$ in that contraction.

The compact volume is a difference of signed fluxes. Thin off-axis
cylinders can give a volume much smaller than either flux, and exterior
grazing can lose the sign in the pole correction. On the CPU FP32
diagnostic with $R=2^{-24}$ and $d=1/4$ the output is
$4.77\times10^{-7}$ against the Maple volume $2.16\times10^{-14}$.
The two precisions also lose the sign in exterior overlaps close to
tangency. The [exact-input residuals](../../results/cylinder-support-volume/)
are in units of $h^3$. The unweighted volume evaluator remains
unqualified.

## Support-clipped side area and integrated outward normal

Let $R$ and $d$ be in support units. The azimuth $\phi$ starts at the
side nearest the query. Write $s=1-(d-R)^2$, $b=4dR$. The half-height
at azimuth $\phi$ is $Z=(s-b\sin^2(\phi/2))^{1/2}$ wherever the
radicand is positive. The two independent geometric requests are

$$
 A=4R\int_0^{\phi_*} Z\,d\phi,\qquad
 N=4R\int_0^{\phi_*} \cos\phi\, Z\,d\phi.
$$

$N$ is the component of the integrated outward normal along the
direction from the cylinder axis to the query. Reflection cancels its
other components. A constant vector traction gives $h^2 A\,\mathbf t$.
An inward pressure gives $-h^2 p N\,\mathbf e$, with $\mathbf e$ in the
stated radial direction. On the axis the resultant is zero.

Define $Q=1-m\sin^2\theta$, and the two complete periods
$J=\int_0^{\pi/2}\cos^2\theta/\sqrt Q\,d\theta$ and
$B=\int_0^{\pi/2}\sin^2\theta\cos^2\theta/\sqrt Q\,d\theta$.
If $s\le0$ the side misses the support up to a set of zero area.
Otherwise $C=8R\sqrt{s}$ and the following evaluations apply.

| Side inside support | Parameter | $A$ | $N$ |
| --- | --- | --- | --- |
| Complete azimuth, $b<s$ | $m=b/s$ | $C E(m)$ | $C m B$ |
| Far side tangent, $b=s$ | $m=1$ | $C$ | $C/3$ |
| Partial azimuth, $b>s$ | $m=s/b$ | $C\sqrt m J$ | $C\sqrt m(J-2mB)$ |

The partial arc uses $\sin(\phi/2)=\sqrt m\sin\theta$. On the complete
ring, integrating $\cos\phi\,Z$ by parts gives the explicit factor $m$
in the normal and preserves its axis limit. For $q=1-m>0$,
$J=qR_D(0,1,q)/3$. The existing centred Carlson moments with scale
$q$ and roots $(0,q,1)$ supply $J$ and $J-2B$ as their first two
coefficients. Only the normal requests both. The side-area entry uses
the lower-cost scalar elliptic integral. [Warp evaluations](../../scripts/cylinder_moments/surface.py) · [Independent Maple beta integrals](../../maple/cylinder_side_reference.mpl)
