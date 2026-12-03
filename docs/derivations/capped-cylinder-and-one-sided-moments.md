# Finite circular cylinders and one-sided wall moments

A finite right circular cylinder adds two signed axial coordinates to the infinite-cylinder geometry. Its bulk terms still use the same radial profiles and spatial indices as a tetrahedron or a disc. The ends also carry physical surface terms. This note gives the unit-support integrals for both measures and for an affine velocity restricted to approaching points. The geometry and velocity restrictions can be used independently. [General moment inventory](boundary-coupling-integrals.md#summary-of-the-core-moment-integrals) · [Uncapped cylinder reduction](cylinder-moments.md) · [Planar-faced solids](polyhedral-moments.md)

The [capped-cylinder capability report](../../results/capped-cylinder/capped-cylinder-capabilities.html) separates measured Warp terms from arbitrary-precision reference values. The [general ungated constructor](capped-flux-reference.md) covers all spatial moments through degree four. Its [Euler export](capped-flux-euler-export.md) supplies the mixed off-axis reference. The [cut inventory](capped-cylinder-cuts.md) distinguishes complete pressure-plane and aligned material cuts from open outer integrals.

| Request | Reduction available |
| --- | --- |
| Occupancy, WCSPH and projection gradients, field interpolation, porous force and work | Equation (1) below integrates each polynomial weight on a cylinder with either or both ends in support. Coaxial queries have an elementary reference for every weight. |
| Morris viscosity, direct Laplacian, projected viscosity and Hessian | Use the same integral with the radial powers in the table below. Sum the Hessian or Laplacian coefficients before integration where the contraction cancels a power. |
| Pressure, reaction, torque, traction and membrane flux | The two caps and the side have separate oriented traces. A lever or a polynomial test increases only the degree. |
| Positive affine pressure, approach-only viscosity and directional coverage | Intersect the radial interval with the requested inequalities. The meridian reduction gives an elementary inner integral and one remaining angular integral even for an offset, capped cylinder with affine strain. |
| Moving pressure interface | Integrate on the cutting plane with its physical surface measure divided by the pressure-gradient magnitude. The same formula handles an oblique plane and a plane through the query. |

## Assemble the requested term from unit moments

Put $\xi=(s-x_i)/h=(X,Y,z)$, $r=|\xi|$. On a knot interval $L<r<H\le1$ write a term of the normalized 3D kernel as $w_n r^n$, including the normalization constant in $w_n$. For monomial $\xi^\alpha$, let $M_\alpha^D(p)$ denote its integral against $r^p$ over the part of the normalized domain $D$ in this knot interval. Sum the following contributions over powers and intervals. A zero coefficient omits that power. The order $\beta$ carries the polynomial field, material, nodal test or lever prescribed by the coupling law.

| Moment on $D$ | Contribution from one kernel power |
| --- | --- |
| $\textcolor{#3979B8}{I_\beta[W]}$ | $w_n M_\beta^D(n)$ |
| $\textcolor{#AD651E}{I_\beta[K_1]}$, with $K_1=-W_r/r$ | $-n w_n M_\beta^D(n-2)$ |
| $\textcolor{#B45471}{I_\beta[W_{rr}]}$ | $n(n-1)w_n M_\beta^D(n-2)$ |
| Projected tensor $A_{jk,\beta}$, angular second derivative $D_{jk,\beta}$ | $n w_n M_{\beta+e_j+e_k}^D(n-4)$ and $n(n-1)w_n M_{\beta+e_j+e_k}^D(n-4)$ |
| Direct Laplacian and Hessian | $n(n+1)w_n M_\beta^D(n-2)$ and $n w_n[\delta_{jk}M_\beta^D(n-2)+(n-2)M_{\beta+e_j+e_k}^D(n-4)]$ |
| Volume, directional count and gradient of the normalized 3D linear cone | $M_0^D(0)$ on the specified domain and $3M_{e_j}^D(-1)/\pi$ for the gradient |

For the affine approach contraction, use $u_b=u_0+B(s-x_i)$, $b=v_i-u_0$ and $S=h(B+B^T)/2$. In unit coordinates the domain is $D_+=D\cap\{b\cdot\xi-\xi^T S\xi>0\}$. The physical projected force term before its scheme coefficient is

$$
(J_P)_j=h^{-2}\left(\sum_k b_k A_{jk,0}^{D_+}
          -\sum_{k,a} S_{ka} A_{jk,e_a}^{D_+}\right).
$$

All $A$ in this equation are unit moments. A rigid wall sets $S=0$. Unrestricted affine viscosity uses the same contraction over $D$. A spatial test adds its exponent to both moment indices. The projected force density is central, so its torque about a body centre uses the particle lever times the integrated force. A noncentral force needs the additional spatial lever inside the integral. [Physical-unit restoration](boundary-coupling-integrals.md#evaluate-the-moments-at-unit-support) · [Load assembly](boundary-coupling-integrals.md#3-boundary-force-torque-and-work-in-either-scheme)

## 1. One transverse integral for the finite cylinder

Use query-centred coordinates with the cylinder axis through $(d,0)$, radius $R$, and ends $c_-<c_+$. All lengths are in support units. Put $u=X^2+Y^2$, and let $A_{ij}(\Theta)=\int_{-\Theta}^{\Theta}\cos^i\phi\sin^j\phi\,d\phi$. For $d\sqrt u>0$ put $v=(u+d^2-R^2)/(2d\sqrt u)$. The angle $\Theta$ is $\pi$ for $v\le-1$, zero for $v\ge1$, and $\arccos v$ otherwise. For $d=0$ use a full circle at $u<R^2$ and an empty circle outside. Isolated points have zero measure. Odd $j$ gives zero by reflection. For even $j=2l$, expand $(1-\cos^2\phi)^l$ and use the elementary cosine-power recurrence.

For a ball endpoint $H$ define $z_l=\max(c_-,-\sqrt{H^2-u})$ and $z_u=\min(c_+,\sqrt{H^2-u})$. Let $F_{kp}(u,z)$ be a signed primitive of $z^k(u+z^2)^{p/2}$ in $z$. The even and odd $k$ formulas in the uncapped derivation apply at either signed endpoint. The unsubtracted ball moment is

$$
\boxed{V_{ijk,p}(H)=\frac12\int_0^{H^2}
 u^{(i+j)/2} A_{ij}(\Theta(u))\,
 [F_{kp}(u,z_u)-F_{kp}(u,z_l)]\,du.}\tag{1}
$$

Set the bracket to zero for $z_u\le z_l$. A knot layer gives $V(H)-V(L)$ for powers locally integrable with the spatial factors; otherwise apply the shell restriction before evaluating its inner integral. The transverse events are $0,H^2,(d\pm R)^2$ and $H^2-c_\pm^2$ when in range. Keep the signed intervals: a single real cap can give a nonzero odd axial moment. For example, for an unweighted volume $F_{00}=z$ and for its axial first moment $F_{10}=z^2/2$. Both use exactly the same arc and endpoints. At $u=0$ take the limit of the weighted expression. [Signed axial primitives](cylinder-moments.md#1-eliminate-the-infinite-coordinate)

**Elementary coaxial solution.** When $d=0$, odd $i$ or $j$ gives zero. For the even indices set $l=(i+j)/2$, $m=i+j+k$ and $\mu=z/r$. Clip $[-1,1]$ by $c_-/r\le\mu\le c_+/r$. For $r>R$ also require $|\mu|\ge\sqrt{1-R^2/r^2}$. On each retained interval $[a,b]$, integrate the angular polynomial exactly:

$$
M_{ijk}(p)= A_{ij}(\pi)\int_L^H r^{m+p+2}\!
 \sum_{[a,b]}[P(b)-P(a)]\,dr,\qquad
 P(\mu)=\sum_{j'=0}^l(-1)^{j'}{l\choose j'}
       \frac{\mu^{k+2j'+1}}{k+2j'+1}.
$$

Split at $R,|c_\pm|,\sqrt{R^2+c_\pm^2}$ inside the layer. Every remaining differential is rational in $r$ and $\sqrt{r^2-R^2}$, hence elementary (for example use $r+\sqrt{r^2-R^2}$ on $r>R$). This also covers a half-space or a slab within support when $R\ge1$. For an offset rim, equation (1) is a shared one-dimensional residual. Its minimum special-function basis and its FP32/FP64 evaluation remain open.

### Measured coaxial occupancy and axial gradient

For a solid cylinder with $d=0$, take one kernel layer $P(r)$ with outer
knot $k$. Its radial tail $T(q)=\int_q^k rP(r)\,dr$ vanishes for $q\ge k$.
The area integral on a slice at $z$ and its two uses are

$$
C(z)=2\pi\big[T(|z|)-T(\sqrt{R^2+z^2})\big],\qquad
\lambda=\int_{c_-}^{c_+}C(z)\,dz,\qquad
hG_z=C(c_-)-C(c_+).
$$

Here $P$ includes the 3D normalization and lengths are in support units.
The transverse gradient is zero by axial symmetry. For a layer power
$(k-r)^j$, the tail polynomial is
$k(k-q)^{j+1}/(j+1)-(k-q)^{j+2}/(j+2)$.
Occupancy integrates that polynomial along two straight chords using the
existing exact line moments at distances zero and $R$. The gradient evaluates
the two cap values with a divided polynomial difference, using
$R^2/(\sqrt{R^2+z^2}+|z|)$ for the radial interval width when the side limits the slice.

The independent Maple reference integrates spherical shells. At fixed $r$, on
the positive half from $0$ to cap height $c$, the occupied axial interval is
$[\sqrt{\max(0,r^2-R^2)},\min(c,r)]$ when the endpoints are ordered.
The shell measure is $2\pi r\,dr\,dz$. Integrating $W$ and $-zW'(r)/r$ over
these bands checks the occupancy and the oriented gradient independently,
including the sign when the nearer cap changes. The report includes seven
kernel profiles and controls at additional lengths. [Measured fields](../../results/capped-cylinder/capped-cylinder.html) · [Warp terms](../../scripts/cylinder_moments/capped_axis.py) · [Maple reference](../../maple/capped_cylinder_axis.mpl)

## 2. Both caps, the side and a moving pressure plane

For the cap at $z=c$, set $U=H^2-c^2$. Its unoriented surface moment for a ball endpoint is zero if $U\le0$. Otherwise it is

$$
C_{ijk,p}(c;H)=\frac{c^k}{2}\int_0^U
  u^{(i+j)/2} A_{ij}(\Theta(u))(u+c^2)^{p/2}\,du .
$$

The outward cap normals are $-e_z$ and $+e_z$. For matched scalar integrands, $\partial_{c_+}V=C(c_+)$ and $\partial_{c_-}V=-C(c_-)$ at regular heights. For example, $G_z=C[W](c_-)-C[W](c_+)$ by the query-gradient sign. On the side put $q=(d-R\cos\phi,R\sin\phi)$, $u=|q|^2$. The corresponding scalar trace is $R\int q_1^i q_2^j[F_{kp}(u,z_u)-F_{kp}(u,z_l)]\,d\phi$, restricted to $u<H^2$ and nonempty intervals. Its outward normal is $(-\cos\phi,\sin\phi,0)$. These three traces integrate a prescribed traction, its body-centred torque and a tested normal membrane flux with their own signs and measures. For an unweighted load on the whole body omit the support restriction. The rim has zero surface area.

For physical pressure $p_0+g\cdot(s-x_i)$ let $g_u=h g$. On its zero plane with $g\ne0$ choose the unit-coordinate foot $q_0=-p_0 g_u/|g_u|^2$, and a unit in-plane direction $v(\phi)$. Then $\xi=q_0+\rho v$, $r^2=|q_0|^2+\rho^2$ and $d\widehat A=\rho\,d\rho\,d\phi$. At each angle intersect $\rho\ge0$ with the shell radii, cap heights and cylinder inequality (quadratic in $\rho$). A polyhedron uses its face crossings instead. Every inner monomial integral is a sum of $\int\rho^j(|q_0|^2+\rho^2)^{p/2}d\rho$, elementary by the same signed primitives. This leaves one angular integral for the actual moving surface. Restore its physical surface moment and divide by $|g|$. If $g=0$ the sign is constant and there is no regular moving plane.

### Off-axis cap trace and axial gradient

For the trace $C(c)$, take $c$ to be the absolute height of one cap in
support units. For a layer with knot $k>c$, set
$T(r)=\int_r^k q W(q)\,dq$ and $A(r)=T(c)-T(r)$. In the cap plane,
the radial vector field $\boldsymbol\rho A(r)/|\boldsymbol\rho|^2$
has divergence $W(r)$ and a regular limit at the projected query.
Integrating over the intersection of the cap and the support cross-section gives

$$
C_k=2\Theta A(k)+2\int_0^\psi
  \left[A(r)+(R^2-d^2)\frac{A(r)}{r^2-c^2}\right]dt,\qquad
r^2=N^2+4Rd\sin^2 t,\quad N^2=(R-d)^2+c^2 .
$$

Here $2\Theta$ is the angle of the support-circle boundary inside the cap,
and $2\psi$ is the angle from the nearest rim point to one intersection,
measured at the cylinder axis. When the entire rim is in support,
$\Theta=0$ and $\psi=\pi/2$. A complete support footprint uses the planar
radial integral directly. The kernel-weighted upper-cap surface trace is a
scalar request on its own. The oriented volume gradient uses
$hG_z=C(|c_-|)-C(|c_+|)$.

The polynomial $A$ vanishes at $r=c$. Dividing it by $r^2-c^2$ leaves a
polynomial and one multiple of $1/(r+c)$. The polynomial uses the existing
centered disc rim moments. For the single remaining pole, put
$Q=r(\psi)$, $F^2=(R+d)^2+c^2$, and $S=2N/(Q+N)$. Change variable to
$y=S(Q-r)/(r-N)$. The rim measure is proportional to $r$ times the Carlson
measure with roots $S(F-Q)/(F-N)$, $S(F+Q)/(F+N)$ and $1$. The pole then uses

$$
\frac{r}{r+c}=\frac{N}{N+c}
+\frac{S c(Q-N)}{(N+c)^2}\frac{1}{y+p},
\qquad p=\frac{S(Q+c)}{N+c},\quad 1\le p\le2.
$$

Thus one $R_J$ in addition to the disc periods suffices **per distinct cap
and knot endpoint**, shared by every radial power. At $c=0$ the multiplier
in the pole correction vanishes; at $d=R$ the entire quotient drops out.
The partial-rim case needs ordinary elliptic integrals for these two terms.
The finite-cylinder occupancy also needs the curved-side contribution.

[Measured cap and gradient fields](../../results/capped-cylinder-rim/capped-cylinder-rim.html) · [Warp implementation](../../scripts/cylinder_moments/cap_trace.py) · [Independent Maple periods](../../maple/cap_trace_reference.mpl)

### A finite basis at an offset rim without field-dependent cuts

The [Appell formulas for an infinite cylinder](infinite-cylinder-endpoints.md) use the entire half-arc from the nearest side point to the support sphere or farthest point. A fixed cap can partition that arc, leaving endpoint differences on shorter intervals. The following bound also covers those intervals.

Equation (1) gives a direct reference reduction. To bound how many different functions an ungated implementation needs, apply the regular radial divergence flux to the **whole side and both whole caps**, carrying its exterior power-law tail. This avoids a separate solid-angle correction at the rim. On the side, split the axial interval at its intersections with each knot sphere. An endpoint is then either a signed sphere height or a fixed cap height $c$. The sphere endpoints already have the [uncapped endpoint basis](cylinder-moments.md#3-what-remains-after-axial-integration). The following list gives a sufficient basis for the fixed-height endpoints.

Write $a=(d-R)^2$, $b=(d+R)^2$, $D=(u-a)(b-u)$, $Y_c^2=D(u)(u+c^2)$ and $Y_0^2=uD(u)$. Pair the reflected halves of the rim. Odd transverse powers cancel and even powers give a polynomial in $u$ times $du/\sqrt D$. The signed axial recurrence at $z=c$ adds rational expressions in $u$ and $\sqrt{u+c^2}$ and at most three functions:

$$
L_c=\operatorname{asinh}(c/\sqrt u),\qquad T_c=\arctan(c/\sqrt u),
\qquad J_c=\log(u+c^2).
$$

The even axial powers produce $L_c$ with polynomial coefficient or $T_c/\sqrt u$ with Laurent-polynomial coefficient. Odd axial powers produce powers of $u+c^2$ or $J_c$ with polynomial coefficient. The two cap traces reduce to their circular rim by the [planar face modes](polyhedral-moments.md#one-face-integral-including-the-exceptional-radial-power). For their angular mean the face primitive integrates $r(r^2-c^2)^s r^p$ and can contain a constant times $\log r$. Its rim flux multiplies this by $(q\cdot n)/u$, a linear polynomial in $u$ divided by $u$. Carry the mean primitive continuously across knot circles; where the surface profile is zero its constant still contributes to the rim formula. Nonzero angular modes have no mean primitive.

| Fixed cap height, generic $c\ne0$, $a>0$ | Sufficient remaining endpoint differences |
| --- | --- |
| Algebraic | Elementary conic terms and $\int u^j\,du/Y_c$, $j=-1,0,1$. Possible poles of the rational factors are $0,-c^2,\infty$. |
| Inverse hyperbolic sine | One weighted value $\int L_c\,du/\sqrt D$. |
| Inverse tangent | Two weighted values $\int u^j T_c\,du/Y_0$, $j=0,1$. |
| Logarithm from an odd axial power or a cap mean | $\int J_c\,du/\sqrt D$ and $\int J_c\,du/(u\sqrt D)$. Both reduce to elementary functions and dilogarithms. |

For the algebraic row write $Q=Y_c^2$. Differentiating $(u+c^2)^{-n}Y_c$ removes a pole of order $n\ge1$ at the branch point $-c^2$ in the differential numerator: its leading coefficient there is $(1/2-n)Q'(-c^2)$. The Laurent recurrence for $u^nY_c$ then leaves the three displayed powers. For the weighted rows, integrate the polynomial or Laurent coefficient by parts as for the uncapped case. The derivatives $L_c'=-c/(2u\sqrt{u+c^2})$, $T_c'=-c/(2\sqrt u(u+c^2))$ and $J_c'=1/(u+c^2)$ return algebraic differentials. For the last row the substitution $t=\sqrt{(u-a)/(b-u)}$ makes $u$ and $du/\sqrt D$ rational. Factoring the log argument and applying partial fractions leaves primitives of $\log(t-A)/(t-B)$, as in the planar-face dilogarithm. Use continuous branches on each retained interval. [NIST elliptic reductions](https://dlmf.nist.gov/19.14#ii) · [NIST dilogarithm](https://dlmf.nist.gov/25.12#i)

The list bounds the distinct functions per cap and interval for every polynomial degree. It does not prove that all the weighted values are independent. For $c=0$, $a=0$, vanishing intervals or coincident roots, take the unsplit weighted integral or its continuous limit before separating singular seeds. Oblique field-dependent cuts break the reflection or introduce moving axial endpoints and instead use the following reduction.

## 3. A common radial cut for rigid and straining walls

Along a ray $\xi=r e$, $r>0$, define $a=b\cdot e$ and $q=e^T S e$. Approach means $a-rq>0$. Starting with an occupied knot interval $[l,u]$, the exact clipping rule is

| Value of $q$ | Retained interval |
| --- | --- |
| $q>0$ | $[l,\min(u,a/q)]$ |
| $q<0$ | $[\max(l,a/q),u]$ |
| $q=0$ | The full interval if $a>0$, empty otherwise |

Discard intervals of nonpositive length. This includes directions where strain turns the interaction on **beyond** a positive radius. Affine positive pressure similarly tests $p_0+r\,g_u\cdot e>0$. A specified angular sector restricts $e$ directly. On each retained interval the bulk contribution is

$$
e^\alpha\frac{u^{m+p+3}-l^{m+p+3}}{m+p+3}\,d\Omega,
\qquad m=|\alpha|.
$$

The powers in the inventory have $m+p+3>0$ after including the required coordinate factors. An open surface and a clipped volume retain their respective measures. Cases where the fitted field is affine only on a face require its supplied trace; computing a bulk integral also requires a bulk field or specified extension.

**Eliminate a second coordinate for a cylinder.** At transverse azimuth $\phi$ let $\theta$ be polar angle from the cylinder axis. Along the transverse ray the occupied distance $s=r\sin\theta$ satisfies

$$
d\cos\phi-\sqrt{R^2-d^2\sin^2\phi}\le s\le d\cos\phi+\sqrt{R^2-d^2\sin^2\phi},\qquad s\ge0.
$$

A negative discriminant or empty intersection contributes zero. At fixed $\phi$ these endpoints are constants. The remaining radial endpoints are them divided by $\sin\theta$, cap heights divided by $\cos\theta$, knot radii, and the applicable gate roots. Handle zero direction components in the original inequality. For planar-faced solids use face distances divided by $n\cdot e$ and retain actual occupied intervals, including disjoint intervals in nonconvex meshes.

With $v=\tan(\theta/2)$ both $e$ and $\sin\theta\,d\theta=4v\,dv/(1+v^2)^2$ are rational in $v$. At fixed azimuth all candidate radial endpoints are rational in $v$, including $a/q$. Split at poles, changes of sign and crossings of endpoints on their valid faces. On each resulting interval integrate a rational function of $v$ by partial fractions. This leaves **one azimuthal integral** for the gated volume, including a cap, oblique pressure plane and affine approach gate together. Endpoint coincidences use the original inequalities; poles of the angle parameter are taken as one-sided limits. General azimuthal endpoint functions and stable finite-cost evaluation remain open. For gates on a physical cap the planar surface formula applies; on the side the approach test is at most quadratic in $z$, so split the existing axial interval at its real roots.

The remaining function class can also be specified without choosing a numerical method. Set $t=\tan(\phi/2)$. On an interval of fixed endpoint order the two meridian bounds $v_-(t),v_+(t)$ solve polynomial equations over the algebraic functions of $t$. The inner rational integrand has algebraic partial-fraction coefficients and poles $\lambda(t)$. A pole of order $j>1$ gives the algebraic endpoint difference $[(v-\lambda)^{1-j}/(1-j)]_{v_-}^{v_+}$; a simple pole gives $\log((v_+-\lambda)/(v_--\lambda))$. Including $d\phi=2\,dt/(1+t^2)$, all the gated bulk moments therefore reduce cell by cell to

$$
\int_{t_0}^{t_1}\left(A(t)+\sum_j B_j(t)\log C_j(t)\right)\,dt
$$

with algebraic $A,B_j,C_j$. Pair conjugates or continue the log along the cell, and combine terms before taking singular endpoint limits. For the planar moving-pressure trace the inner square root $\sqrt{|q_0|^2+\rho^2}$ rationalizes by the same one-radical substitution, giving this class as well. This is a common exact target for the one-sided terms. A reduction of every such residual to the ordinary cylinder elliptic functions has not been established.

## Maple reference and checked scope

The [Maple module](../../maple/cylinder_reference.mpl) evaluates a coaxial bulk moment for exact numeric geometry, one radial power and one unit-support knot interval. It also supplies the signed axial primitive, the integrated transverse arc and the positive-length approach interval. For example, the following call integrates $z^2/r^2$ over the upper unit hemisphere and returns $2\pi/9$.

```maple
read "maple/cylinder_reference.mpl":
CylinderReference:-CoaxialMoment([0,0,2], -2, [0,1], 2, [0,2]);
```

The [verification script](../../maple/34_unit_support_and_cuts.mpl) differentiates the elementary primitives and compares complete moments on independent geometries. For all five radial profiles, the assembled Wendland C2 slab moments agree with independent horizontal-annulus integrals. The offset check uses a sphere cutting both the cylindrical side and a cap, including a nonzero odd axial moment. The strain check uses normalized 3D Wendland C2 with $b=e_z$, $S=I$, for which the occupied part of unit support satisfies $z>r^2$. Its projected axial component is $-35/36$ before the scheme coefficient, computed both by radial rays and by horizontal annuli. Adding a cap at $z=1/4$ switches the active radial endpoint partway across the same force integral; both calculations agree there as well. These examples verify the reductions. The general offset and affine-gated residuals are mathematical targets for a future evaluator.
