# Exact endpoint functions for the infinite cylinder

For an infinite cylinder with polynomial fields, every ungated kernel knot sees a **whole physical arc**: it starts at the nearest point on the side and ends at the support sphere or the farthest point. Exploiting both endpoints changes the classification. The three weighted integrals in the [cylinder moment derivation](cylinder-moments.md#3-what-remains-after-axial-integration) are three parameter choices or combinations of the classical Appell function $F_3$. The ordinary elliptic values are complete. For a query on the cylinder side, both angle-weighted integrals reduce to ordinary elliptic terms in the physical moments. An oblique field cutoff or fixed physical cap has different endpoints.

| Request on a generic off-axis interaction | Sufficient special-function data per knot |
| --- | --- |
| Occupancy, gradient, direct Laplacian, unregularized Morris, combined Hessian, polynomial fields and linear drag | Ordinary complete elliptic values as needed and one real $F_3$ value for the logarithmic weight. |
| Separate projected viscosity and angular second derivative | Two further real $F_3$ values give both angle weights. The two angular coefficients can be independent even for a constant contact. |
| Unweighted support volume | Ordinary elliptic values. |
| Query on the cylinder side | The angle terms reduce to ordinary elliptic integrals. The log weight reduces to one single-variable generalized hypergeometric function. |
| Query on the axis | All the ungated moments are elementary. |

These counts are sufficient. A relation that reduces every generic $F_3$ value to ordinary elliptic integrals or classical dilogarithms remains open. No curvature or series truncation is part of the model.

## 1. The three ordinary values are complete

Let $d$ be the query's distance from the cylinder axis, $R$ the cylinder radius, and $H$ a knot radius. Set $a=(d-R)^2$, $b=(d+R)^2$, $s=H^2$, $D(u)=(u-a)(b-u)$, $Y_s^2=D(u)(s-u)$ and $U=\min(s,b)$. Distances can all be in units of the particle support. Below, $a>0$, $b>a$ and $s>a$. Each integral runs from $a$ to $U$ on **one** reflected half of the side. For $s\le a$ the arc has zero measure. Define

$$
 C_j=\int_a^U\frac{u^j\,du}{Y_s},\qquad
 \mathcal L=\int_a^U\frac{\operatorname{acosh}(H/\sqrt u)}{\sqrt D}\,du,\qquad
 \mathcal T_j=\int_a^U\frac{u^{j-1/2}\arccos(\sqrt u/H)}{\sqrt D}\,du .
$$

Write $v=U-a$, $w=\max(s,b)-a$, $m=v/w$. Substitution $u=a+v\sin^2\theta$ runs all the way to $\theta=\pi/2$. Using **parameter** $m$ for Legendre's functions gives

$$
 C_0=\frac{2K(m)}{\sqrt w},\quad
 C_1=\frac{2}{\sqrt w}\big[(a+w)K(m)-w E(m)\big],\quad
 C_{-1}=\frac{2\Pi(-v/a\mid m)}{a\sqrt w}.
$$

Maple uses modulus $\sqrt m$. At $s=b$ some bare algebraic integrals diverge, so take limits after assembling each physical combination. The weighted values themselves stay finite for $a>0$.

## 2. All three weighted values in terms of Appell F3

Use $\Delta=b-a$, $A=a/\Delta$, $x=(s-a)/\Delta$ and $y=x/(A+x)=1-a/s$. Differentiating in $H$ yields $\partial_H\mathcal L=C_0$ and $\partial_H\mathcal T_j=C_j/H$. On a moving upper boundary the weight vanishes like $\sqrt{s-u}$, so these identities still apply. All three weighted primitives vanish at $s=a$. For $0<x<1$, write $k(t)={}_2F_1(1/2,1/2;1;t)=2K(t)/\pi$ and $e(t)={}_2F_1(1/2,-1/2;1;t)=2E(t)/\pi$. Then $C_0=\pi k(x)/\sqrt\Delta$ and $C_1=\pi[bk(x)-\Delta e(x)]/\sqrt\Delta$. Both derivatives integrate using the same primitive.

$$
 J_{\nu,p}=\int_0^x\frac{{}_2F_1(1/2,\nu;1;t)}{(A+t)^p}\,dt
 =\frac{x}{(A+x)^p} F_3\!\left(\tfrac12,p;\nu,1;2;x,y\right).
$$

To see the identity, set $t=xz$ and factor $A+xz=(A+x)[1-y(1-z)]$. In the two power expansions, the mixed coefficient integrates $z^m(1-z)^n$ from zero to one, giving $m!n!/(m+n+1)!$. This produces exactly the defining $F_3$ coefficients. The three physical answers are

$$
 \boxed{\mathcal L=\tfrac\pi2\Re J_{1/2,1/2}},\qquad
 \boxed{\mathcal T_0=\frac{\pi}{2\sqrt\Delta}\Re J_{1/2,1}},\qquad
 \boxed{\mathcal T_1=\frac{\pi}{2\sqrt\Delta}
       \Re\big[bJ_{1/2,1}-\Delta J_{-1/2,1}\big]} .
$$

For $x>1$ continue in $x$ from the upper complex half-plane, with $A$ fixed and $y=x/(A+x)$. Either conjugate boundary value gives the same real part. In the sine representations of $K(x)$ and $E(x)$ the part beyond $\sin^2\theta=1/x$ is purely imaginary. Their real parts reproduce the complete physical $C_0,C_1$ above, including the change of endpoint to $U=b$. The derivatives of the weighted moments have at most a logarithmic singularity at $x=1$, fixing the integration constant by continuity. This continuation is essential for a whole ring inside the knot sphere. The defining double series alone covers only the interior of its convergence domain. [NIST definition of Appell $F_3$](https://dlmf.nist.gov/16.13.E3) · [Legendre continuation](https://dlmf.nist.gov/19.7)

An alternative count uses values **and derivatives** of just $\mathcal L$ and $\mathcal T_1$. Put $\partial_* = \partial_a+\partial_b$ at fixed $H$. In side angle $\phi$, $u=a+(b-a)\sin^2(\phi/2)$ so $\partial_*u=1$ and $du/\sqrt D=d\phi$. The same vanishing endpoint weights give, away from tangency,

$$
 C_0=\partial_H\mathcal L,\quad C_{-1}=-2\partial_*\mathcal L/H,
 \quad C_1=H\partial_H\mathcal T_1,\quad
 \mathcal T_0=2\partial_*\mathcal T_1+C_0 .
$$

This identifies shared analytic derivatives. It does not imply that two scalar evaluations alone give all six numbers.

**One obstruction to eliminating the angles.** Continue the *clipped-arc formula* from $a<s<b$ towards $s=0$ at fixed $0<a<b$. The physical arc is empty below $a$. Analytic continuation here tests whether two functions agree on the original interval. Put $u=a+(s-a)\sin^2\theta$. Then $C_0$ and $C_1$ continue as $2\int_0^{\pi/2}u^j\,d\theta/\sqrt{b-u}$ and are analytic at $s=0$, with strictly positive limits. For $C_{-1}$, splitting off $1/(\sqrt b\,u)$ leaves the analytic integrand $1/[\sqrt b\sqrt{b-u}(\sqrt b+\sqrt{b-u})]$. Thus $C_{-1}=\pi/\sqrt{a\,b\,s}+O(1)$ with an analytic remainder. Since $\partial_s\mathcal L=C_0/(2\sqrt s)$, $\mathcal L$ is analytic in $\sqrt s$ there. All algebraic combinations of these four functions and the geometry have local expansions in fractional powers of $s$.

In contrast, $\partial_s\mathcal T_j=C_j/(2s)$ gives a term $\tfrac12 C_j(0)\log s$ in each angle function. This rules out an algebraic recombination of the ordinary values and $\mathcal L$ for either angle. Even the ratio of the two log coefficients is generally nonalgebraic in the geometry: at $s=0$ it is $C_1(0)/C_0(0)=b[1-E(a/b)/K(a/b)]$, with inverse-logarithmic behaviour as $a/b\to1$. The test does not rule out identities using additional logarithms, other special-function arguments or derivatives.

## 3. What survives in the physical operators

**Logarithmic weight.** Take the actual normalized 3D Wendland C2 kernel at unit support. Up to its positive normalization it is $1-10r^2+20r^3-15r^4+4r^5$. In the gradient trace the odd powers give the axial log coefficient $15u^2+5u^3/2$. Write $u=M-N\cos\phi$, $M=d^2+R^2$, $N=2dR$. The coefficient of $\mathcal L$ after the polynomial reduction is proportional to the constant Fourier coefficient of $\cos\phi(15u^2+5u^3/2)$, namely $-15MN-(5/2)(3M^2N/2+3N^3/8)$. It is nonzero for every $dR>0$ with a positive-length arc. Summing the actual kernel powers therefore retains this weight.

**Angle weights.** The only negative even radial power in the five physical profiles comes from the $r^2$ kernel coefficient and gives $r^{-2}$ in the two separate angular tensors. To inspect it without auxiliary negative powers, use the homogeneous divergence flux for one ball-truncated monomial $P r^p$, $m=\deg P$:

$$
 (m+p+3)I[P r^p]=
 \int_{\mathrm{side}\cap B_H}(y\cdot n)P r^p\,dA
 +H^{m+p+3}\int_{e:\,He\ \mathrm{inside\ cylinder}} P(e)\,d\Omega .
$$

The spherical trace contributes no angle or log weights. To see this, project its upper and lower halves onto the transverse plane. Odd axial powers cancel. For $P=X^iY^j z^{2k}$ the radial factor in $du$ is proportional to $u^{(i+j)/2}(s-u)^{k-1/2}$. Integrate $\cos^i\phi\sin^j\phi$ between the two circle intersection angles. Odd transverse $j$ vanishes. The nonconstant Fourier modes integrate to sines at the intersection, hence give algebraic terms on $Y_s$ after multiplying out the transverse powers. A constant Fourier mode requires $i+j$ even. Its coefficient in $du$ has an algebraic primitive by substitution $s-u=z^2$. Integrate that mode by parts: the derivative of the intersection half-angle is $-(u+R^2-d^2)/(2u\sqrt D)$. Full or empty transverse circles supply elementary endpoints. Thus ordinary elliptic reduction suffices for the sphere, including polynomial weights.

In the side flux for $P=X^2,Y^2,z^2$, put $\delta=R^2-d^2$, $Q=uD$. The respective numerators multiplying $\arccos(\sqrt u/H)\,du/\sqrt Q$, up to the same nonzero factor, are

$$
 P_x=(u+\delta)(u-\delta)^2/(4d^2),\quad
 P_y=(u+\delta)D/(4d^2),\quad P_z=-u(u+\delta).
$$

Their sum is zero, as required by the trace. Reduce each polynomial modulo $j u^{j-1}Q+u^j Q'/2$ (the numerator of $d(u^j\sqrt Q)$) to $c_0+c_1u$. Integrating the exact differentials by parts gives only algebraic elliptic differentials. The $x,y$ coefficient rows have determinant $-2R^2(d^2-R^2)^3/(5d^2)$. Thus two independent combinations survive in this reduction for a generic off-axis query. Taking the trace or forming the combined Hessian removes them. This rank test does not prove functional independence over all special-function identities.

## 4. Exact simplifications on the side and at tangency

**On the physical side, $d=R$.** Here $a=0$, $b=4R^2$. All physical angle weights disappear as independent functions, for any polynomial field degree. Indeed the side flux carries the factor $u+\delta=u$, and the even axial primitive at $p=-2$ has angle coefficient proportional to $(-u)^k/\sqrt u$ for $z^{2k}$. Reflection leaves a transverse polynomial in $u$. Since $\sqrt Q=u\sqrt{b-u}$, the remaining angular term is a polynomial times $T_H\,du/\sqrt{b-u}$, with $T_H=\arccos(\sqrt u/H)$. The polynomial differential has an algebraic primitive. Integrating by parts against $T_H'=-1/(2\sqrt{u(s-u)})$ gives ordinary elliptic terms. On this cubic zero is a branch point, so the polynomial or Laurent numerators needed here reduce to first and second kinds. The bare $\mathcal T_0$ diverges. Cancel $u$ before separating endpoint functions. In particular, its finite companion is

$$
 \mathcal T_1=\pi\sqrt b-
 \begin{cases}
 2\sqrt b\,E(s/b),&s\le b,\\
 2H\,[E(b/s)-(1-b/s)K(b/s)],&s>b .
 \end{cases}
$$

The log weight survives. With $k=H/\sqrt b$, integrating its complete first-kind derivative gives single-variable functions:

$$
 \mathcal L=
 \begin{cases}
 \pi k\,{}_3F_2(1/2,1/2,1/2;1,3/2;k^2),&0<k<1,\\
 4G,&k=1,\\
 \pi\log(4k)-\dfrac{\pi}{8k^2}\,{}_4F_3(1,1,3/2,3/2;2,2,2;k^{-2}),&k>1 ,
 \end{cases}
$$

where $G$ is Catalan's constant. The lower branch has derivative $2K(k^2)$ in $k$ and zero initial value. The upper has derivative $2K(k^{-2})/k$ and the large-$k$ constant follows from averaging $\log(2H/\sqrt u)$. In particular the log weight is itself non-elementary as a function of shape: its derivative already contains a complete elliptic integral of varying modulus.

For a physical example take $h=1$, $d=R=1/2$ and the normalized 3D Wendland C2 kernel. With the cylinder axis offset along positive $X$, the complete gradient has a nonzero component

$$
 G_X=\frac{21}{2\pi}\left(\frac{7295}{448}-\frac{555}{32}G\right)\simeq 1.3275561.
$$

In the side trace $u=\sin^2(\phi/2)$. The axial logarithm becomes $\log\cot(\phi/4)$. The mean of its polynomial coefficient multiplies $4G$ and the other Fourier modes integrate to elementary values. Independently, in query-centred spherical coordinates the occupied transverse angles satisfy $\cos\gamma\ge r\sin\theta$. Integrating $XK_1$ over those angles gives the same result from $20\pi C_3\int_0^1 r^3(1-r)^3\,{}_2F_1(-1/2,3/2;2;r^2)\,dr$, where $C_3=21/(2\pi)$. The four polynomial powers have ordinary hypergeometric endpoint values. The Maple test uses these independent volume values to check the assembled side trace and its sign.

**At the far tangency, $H=d+R$.** This log weight simplifies even off the side. Here $\sqrt{1-u/H^2}=\kappa\cos(\phi/2)$, $\kappa=2\sqrt{dR}/(d+R)$. Integrate $\operatorname{atanh}(\kappa\cos(\phi/2))$ from $0$ to $\pi$. Its derivative in $\kappa$ is $2\arcsin(\kappa)/(\kappa\sqrt{1-\kappa^2})$. Substitution $v=\tan(\arcsin(\kappa)/2)$ and the zero initial value give

$$
 \mathcal L=4\int_0^v \frac{\arctan t}{t}\,dt
 =4\Im\operatorname{Li}_2(iv),\qquad
 v=\sqrt{\min(d,R)/\max(d,R)}.
$$

**A literature identity for all offsets.** Let $m(P)$ denote the angular average of $\log|P|$ over the unit two-torus. Jensen's identity averages $\log|2H-2\sqrt u\cos\theta|$ to $\log\sqrt u+\Re\operatorname{acosh}(H/\sqrt u)$. Combining the two cosine modes of amplitudes $d$ and $R$ gives that same $\sqrt u$ after a relative angular shift. The mean of $\log\sqrt u$ is $\log\max(d,R)$. Therefore

$$
 \mathcal L=\pi\left[m\!\left(2H-d(z+z^{-1})-R(w+w^{-1})\right)-\log\max(d,R)\right].
$$

Lengths here are in a common reference unit and its logarithm cancels. This is the studied two-parameter Mahler measure. For $d=R=1$ the published identity $m(5)=6m(1)$ translates into $\mathcal L(5/2)=6\mathcal L(1/2)$, across the two support regimes. [Two-parameter Mahler measures](https://arxiv.org/abs/2006.09922) · [Lalín's proof of the $5$ versus $1$ identity](https://dms.umontreal.ca/~mlalin/boydconj.pdf)

## Reference evaluation and limits

The [Maple reference](../../maple/cylinder_reference.mpl) exposes `CylinderReference:-InfiniteWeight(kind,d,R,H)`, with `kind` equal to `"log"`, `"angle0"` or `"angle1"` and exact real geometric inputs. Generic Appell values are evaluated at Maple's working `Digits`. For example, `InfiniteWeight("log",2,1,2)` inside the module's namespace evaluates the partially covered half-ring. The [checks](../../maple/35_infinite_cylinder_endpoints.mpl) exercise the clipped and fully covered ring, the degenerate cases and physical tensor coefficients. The formulas supply an independent special-function target. Bounded-cost FP32/FP64 evaluation remains open.
