# Boundary moments on triangles and directed polygons in 2D

## Status at a glance

**Derived and elementary.** Every specified integral in the table has an elementary solution for 2D triangles and straight-sided polygons, with the piecewise-polynomial simulation kernels and polynomial fields assumed here. Ordinary wall coupling uses three moment families, $\textcolor{#3979B8}{I_\alpha[W]}$, $\textcolor{#AD651E}{I_\alpha[K_1]}$ and $\textcolor{#B45471}{I_\alpha[W_{rr}]}$. Here $I_\alpha[K]$ integrates a coordinate monomial times $K$ over the occupied support, and $K_1=-W_r/r$. Constant, linear and distributed loads select different monomials from the same families. [Equations by term](#straight-sided-moment-inventory) · [Maple checks](#8-what-maple-checked)

The ordinary moments reduce to finite combinations of powers, square roots, logarithms and inverse trigonometric functions. The Maple endpoint formulas establish the reduction in real arithmetic. The archived Warp prototypes evaluated some of those endpoint expressions with finite continued fractions to mitigate cancellation. Their runtime evaluation paths were rejected. [Elementary line primitives](#what-the-line-primitive-actually-integrates) · [Implementation review](../../results/consistency-audit/history/integral-work-plan.md#runtime-evaluation-and-cost)

| Term a solver needs | What has actually been implemented |
| --- | --- |
| Constant-contact pressure and continuity gradient $G$ | **Live** for both geometries and all seven simulation kernels in the read-only continuity and pressure calculations. |
| Occupancy, linear fields and polynomial bulk drag | **Shared evaluator** for C2 triangle occupancy and the two first kernel moment components on both geometries. Higher polynomial material products remain partial. |
| Direct Laplacian for viscosity | **Live** for $L_0$ in the read-only artificial mirror viscosity. Both first moment components are now shared requests. The internal numerical inventory measures all three second moments and the rigid-rotation trace. [Status](../../results/consistency-audit/history/integral-work-plan.md#direct-laplacian-for-the-first-target) |
| Unregularized Morris, projected viscosity and split Hessian | **Internal Warp baseline** for scalar unregularized Morris, the separate two-sided projected components and the full unweighted Hessian. The weighted projected and radial terms have edge diagnostics through field degree two. The named parked Morris operator uses a shifted denominator. |
| Cone gradient, support area and wedge area | **Parked** for triangles and polygons. |
| Positive affine pressure, active gradient and moving pressure chord | **Parked for one case** with a nonperiodic convex polygon container, exterior solid and Wendland C2. The general straight-sided clipping formula is derived. |
| Approach-only projected viscosity | **Derived only.** Rigid motion gives a half-plane cut. General affine motion gives an elementary rational integral. A general evaluator still needs stable handling of the changing interval endpoints. |
| Prescribed polynomial surface traction, torque and membrane flux | **Derived only for prescribed surface fields.** All three use ordinary powers integrated along a segment. Parked bulk material loads use a different measure. |

**Fully open.** No integral in the table awaits a mathematical reduction. A traction or membrane flux that has yet to be specified is an open **physical law**. A nonlinear approach condition or a nonpolynomial surface field needs its particular law before its integral can be classified. FP32/FP64 accuracy and cost of the general formulas are separate implementation questions. Shifting disabled or handled by geometric projection adds no integral.

The parked request vocabulary covered Wendland C2, C4, C6 and cubic spline. Its limits varied by geometry and action. [Live triangle term](../../src/warpSPHBoundaries/fluxbridge/triangles/terms.py) · [Live polygon term](../../src/warpSPHBoundaries/fluxbridge/polygons/terms.py) · Parked requests and actions (`5092c76:parked/src/warpSPHBoundaries/evaluator.py`) · [General coupling inventory](boundary-coupling-integrals.md#summary-of-the-core-moment-integrals)

## 1. The shared edge integral

Let $x$ be the query, $s$ a source point, $y=s-x$, $r=\lVert y\rVert$, $h$ the support radius, and $S=E\cap B_h(x)$ the occupied overlap. Write $W(r)=C_2 h^{-2}w(r/h)$, with $C_2$ the kernel's 2D normalization. Orient a boundary edge with solid on its left. Its unit tangent is $t$, its outward normal is $n=(t_2,-t_1)$, and $\Gamma=\partial E\cap B_h(x)$ is the union of physical boundary pieces inside support.

Use dimensionless edge coordinates $y/h=b n+u t$. The signed height $b$ is constant and $q=r/h=\sqrt{b^2+u^2}$. For a radial layer of radius $R$, intersect the finite edge interval with $[-\sqrt{R^2-b^2},\sqrt{R^2-b^2}]$ when $|b|<R$. An empty interval or tangency has zero line measure. The current gradient sums the clipped line traces:

$$
\textcolor{#AD651E}{G}=\int_S\nabla_x W\,dA
=-\int_\Gamma W n\,d\ell
=-\frac{C_2}{h}\sum_{\rm edges}n\int_{u_0}^{u_1} w(q)\,du .
$$

The minus sign follows from $\nabla_x W=-\nabla_s W$. The circular support boundary contributes zero because $W(h)=0$. The triangle kernel corrects for the sign of its vertex ordering. Directed polygon edges take their orientation from the supplied contour. [Shared Warp line primitive](../../src/warpSPHBoundaries/fluxbridge/edges/kernel_trace.py) · [Independent Maple reduction of the gradient](../../maple/27_continuity_wall.mpl)

For a profile written in truncated powers $(R-q)^m_+$, define $T_m=\int(R-q)^m\,du$ and $U_m=\int(R-q)^m/q\,du$ over the clipped interval. Differentiating $u(R-q)^m$ and using $u^2=q^2-b^2$ gives

$$
T_m=\frac{[u(R-q)^m]_{u_0}^{u_1}+m R T_{m-1}-m b^2 U_{m-1}}{m+1},
\qquad U_m=R U_{m-1}-T_{m-1}.
$$

The seeds are $T_0=u_1-u_0$ and, for $b\ne0$, $U_0=[\operatorname{asinh}(u/|b|)]_{u_0}^{u_1}$. At $b=0$ the recurrence needs only the zero product $b^2U_{m-1}$. Each knot clips its own interval. The live primitive forms $R-q=(R^2-b^2-u^2)/(R+q)$ with a factored numerator near the chord endpoints. This avoids reconstructing a small positive tail by subtracting large radial moments. Weighted traces also contain powers of $u$ from the field. The parked triangle reduction collects those powers before endpoint evaluation. [Line primitive](../../src/warpSPHBoundaries/fluxbridge/edges/line_moments.py) · Parked endpoint algebra (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/triangle_plan.py`) · [Maple edge primitives](../../maple/10_edge_primitives.mpl)

Each knot radius evaluates its endpoint quantities once, including one logarithm per endpoint; the degree is at most 11 (Wendland6). Against Core's point evaluation along test segments, these shifted moments reach about $5\times10^{-12}$ in FP64 (the sampling limit) and between $10^{-7}$ and $5\times10^{-6}$ in FP32, worst for Wendland6. Expanding $(R-q)^m$ binomially in moments of $q$ instead cost up to $10^{-3}$ relative in FP32 for Wendland6, so the live primitive does not use it.

### Fifth-power trace on a clipped line

For the [tensile gradient](../../src/warpSPHBoundaries/fluxbridge/edges/tensile_trace.py),
the scalar integral in the edge formula for $G$ becomes $\int w(q)^5\,du/5$.
Expand neither the fifth power nor its deficit factors in ordinary powers
of $q$ near the rim. The implementation contracts Bernstein factors of
the exact Wendland polynomial. [Maple 72](../../maple/72_triangle_tensile_shift.mpl)
uses independent monomial antiderivatives at high precision.

Write $d=|b|$, $x=q+u$, $x=x_0(1+et)$, $\rho=\sqrt{x_1/x_0}$,
$D=1+et$. Then $q=(x+d^2/x)/2$ and $du=e q\,dt/D$. The polynomials
$Dq$ and $D(1-q)$ are quadratic in $t$. Including the Jacobian gives
degree 82 against $D^{-42}$ for C4. For C2 the identity $(D/D)^{15}=1$
elevates the degree to match C4. Scale Bernstein coefficients of index
$i$ by $\rho^{-i}$ and their moments by $\rho^i$.

The two central moments $i=40,41$ seed the outward Pearson recurrences.
Put $a=i+1$, $\zeta=((\rho-1)/(\rho+1))^2$, and
$v=\zeta/(1-\zeta)=(\rho-1)^2/(4\rho)$. Euler's beta integral,
the quadratic transformation and Pfaff's identity give

$$
\begin{aligned}
M_i&=\rho^i\int_0^1 B_i^{82}(t)D^{-42}\,dt
=\frac{\rho^i}{83}\,{}_2F_1(42,a;84;-e)\\
&=\frac{(1-\zeta)^a}{83\rho}\,{}_2F_1(a-41.5,a;42.5;\zeta)\\
&=\frac{(1+v)^{-41.5}}{83\rho}\,{}_2F_1(a-41.5,42.5-a;42.5;-v).
\end{aligned}
$$

The last two special-function values for $i=40,41$ are respectively
$1+(3v/170)S_1(v)$ and $S_0(v)$. Here $S_j(v)=E[1/(1+vX_j)]$ and

$$
E[X_j^n]=\frac{(1/2)_n(1/2+2j)_n}{(1+j)_n(42.5+j)_n}.
$$

These identities follow by comparing coefficients at zero. Each ratio
of rising factorials is the moment of a beta variable, so $X_j$ can be
taken as their independent product in $[0,1]$. The expectation establishes
the analytic identity and involves no runtime sampling.

**Finite continued-fraction bound.** Every such transform has the form
$S(v)=1/(1+\alpha v H(v))$, where $\alpha=E[X]$ and $H$ is another
normalized Stieltjes transform on $[0,1]$. To see this, let $T$ multiply
by $\sqrt X$ in the probability space, let $p$ be the constant unit vector,
and write $y=Tp$, $A=T(I-pp^*)T^*$. Both $T^*T$ and $A$ are positive
contractions. Applying the rank-one inverse identity to $TT^*=A+yy^*$
gives

$$
\langle p,(I+vT^*T)^{-1}p\rangle
=\frac{1}{1+v\langle y,(I+vA)^{-1}y\rangle}.
$$

Here $\alpha=\|y\|^2$ and the normalized inner product gives $H$ by
the spectral theorem. Iteration keeps every tail in $[0,1]$ for $v\ge0$.
The coefficients follow by exact rational division of the moments at
zero using $G(t)=S(-t)$ and $G(t)H(-t)=(G(t)-1)/(\alpha t)$.

For $x_1/x_0\le32$, $0\le v<1$. Each fraction step contracts absolute
errors by at most $\alpha v$. With twelve fixed coefficients and final
tail one the two absolute truncation bounds before the common scale are
$(3/170)\prod\alpha_{1,k}<1.295\times10^{-17}$ and
$\prod\alpha_{0,k}<8.744\times10^{-17}$. These bounds cover truncation
in exact arithmetic. Roundoff in the full contraction is tested separately.

**Long intervals.** Reflect a negative interval onto the positive side.
For $x_1>32x_0$ combine endpoint primitives from the perpendicular foot.
Unequal opposite-side primitives add. For a same-side difference with
$u_0>0$ we have $d\le x_0\le1/16$, $u_0\le1/32$ and $u_1>4u_0$.
On $[u_0,4u_0]$, $q\le\sqrt5/16$, where both decreasing fifth powers
exceed $0.4$. The desired integral exceeds $1.2u_0$, while the removed
prefix is at most $u_0$. The subtraction condition is therefore below
$1+2/1.2=8/3$.

For a primitive ending at $s=|u|$ and $R=\sqrt{d^2+s^2}$ use the same
Euler formula when $R+s\le32d$. Otherwise
$\kappa=2d/(R+d)<128/1089<1/8$ and the degree-41 chord moments follow
from the elementary logarithm. Indeed, for $z=1-\kappa$ the substitution
$q=d+(R-d)t$ gives measure $(s/(R+d))q\,dt/\sqrt{t(\kappa+zt)}$.
The constant moment is $2\log((1+\sqrt z)/\sqrt\kappa)/\sqrt z$.
At $d=0$ the zero-index coefficient vanishes and each remaining
Bernstein weight is $1/i$. Symmetric endpoints share their primitive.

## 2. Recovering area and first moments

The gradient needs only intersecting edges. Occupancy $\textcolor{#3979B8}{\lambda}=\int_S W\,dA$ also needs to distinguish a support wholly inside the solid from one wholly outside. In physical coordinates let $Q(r)=\int_r^h vW(v)\,dv$ inside support, extended by zero outside. For $0<r<h$ the vector field $F(y)=-yQ(r)/r^2$ has divergence $W(r)$. Its flux on a small circle about the origin tends to $-2\pi Q(0)=-1$ for a normalized kernel. For a query off the contour this gives

$$
\textcolor{#3979B8}{\lambda}
=\operatorname{wind}_E(x)-\int_\Gamma \frac{y\cdot n}{r^2}Q(r)\,d\ell,
\qquad
\textcolor{#18816E}{(m_1)_a}=\int_S y_a W\,dA=-\int_\Gamma Q(r)n_a\,d\ell .
$$

The second identity follows directly from $\partial_{s_a}Q=-y_aW$. For the bounded polygon, counterclockwise outer loops and clockwise holes give the solid winding. On an edge or vertex the occupancy base uses the local occupied angle divided by $2\pi$. For a complement, subtract the bounded-domain moment from its full-support moment. The first moment of a full disk is zero. A single open directed edge supplies a flux contribution. Its endpoints alone do not determine occupied area. Polygon winding, first moments and complements (`5092c76:parked/docs/derivations/fluxbridge-polygon-domain.md`) · Winding and full-support implementation (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_device_polygon.py`) · First-moment implementation (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_polygon_first_moment.py`)

The parked triangle code also used a regular area reduction. For a homogeneous spatial weight $P(y)=y^\alpha$ of degree $m$ and a radial power valid throughout the triangle, Euler's identity gives

$$
\nabla_s\cdot\left(\frac{yP(y)r^p}{m+p+2}\right)=P(y)r^p
\qquad(m+p+2\ne0).
$$

This directly reduces a triangle contained in one polynomial piece to its three edges when the flux is regular at the query. A triangle crossing a kernel knot needs the corresponding piecewise flux. The parked regular Green construction retains its exterior tail even on remote edges. The compact polygon construction can discard support-disjoint edges because its winding term restores the full-support contribution. Mixing those two edge-selection rules loses mass. Triangle Green reduction (`5092c76:parked/docs/derivations/fluxbridge-triangle-collection.md`) · Parked volume and boundary recurrences (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/plan.py`)

## 3. Which parked outputs supply the three moment families?

Take $P=y^\alpha$ and write $I_\alpha[K]=\int_S P K(r)\,dA$. A parked ordinary request with a derivative acts on the kernel at fixed $s,h$, with $P$ held outside that derivative. Let $H_{jk}[P]=\int_S P\,\partial_{x_j}\partial_{x_k}W\,dA$. Define the parked projected-viscosity component with its original sign:

$$
A_{jk}[P]=\int_S P\frac{y_jy_k}{r^2}\frac{W_r}{r}\,dA .
$$

| Inventory target | Formula in terms of parked outputs | Scope |
| --- | --- | --- |
| $\textcolor{#3979B8}{I_\alpha[W]}$ | Ordinary value request with weight $P$. | Includes occupancy, affine value and material product moments. |
| $\textcolor{#AD651E}{I_{\alpha+e_j}[K_1]}$ | Ordinary gradient component $\int_S P\,\partial_{x_j} W\,dA$, since $K_1=-W_r/r$. | Includes $G_j$ at $P=1$ and $C_{ja}$ at $P=y_a$. Any nonzero index can be reduced by removing one factor $y_j$. |
| $\textcolor{#AD651E}{I_0[K_1]}$ | $-A_{11}[1]-A_{22}[1]$. | The trace works because $(y_1^2+y_2^2)/r^2=1$ almost everywhere. This gives the unregularized Morris input. The parked `viscosity_morris` profile includes a denominator shift and gives a different value. |
| Direct Laplacian $L[P]$ | $H_{11}[P]+H_{22}[P]$. | $P=1,y_j,y_jy_a$ yields the constant, affine and distributed-torque coefficients, respectively, wherever the weighted Hessians are available. |
| $\textcolor{#B45471}{I_\alpha[W_{rr}]}$ | $L[P]+\textcolor{#AD651E}{I_\alpha[K_1]}$ in 2D. | A reconstruction from two operator outputs. A request for $L[P]$ alone can use the Hessian trace directly. |
| Projected viscosity and the split Hessian | $A_{jk}[P]$ is a `viscosity_alpha` request with index $\alpha+e_j+e_k$. The angular $W_{rr}$ input is $H_{jk}[P]+A_{jk}[P]+\delta_{jk} I_\alpha[K_1]$. | The parked projected profile admits total indices of degrees 2–4, hence spatial weights $P$ through degree two. All terms must use the same domain. |

These identities recover the split inputs without assuming that the parked interface exposed independent $K_1$ and $W_{rr}$ profiles. For example, the constant-contact density, gradient and viscosity coefficient can be read as one ordinary scalar, two ordinary gradient components and the trace of the ordinary Hessian. Separate diagonal terms can be much larger than their trace. A trace identity establishes the physical quantity, while the direct edge flux below gives an independent way to evaluate it. Parked ordinary triangle selectors (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_triangle_direct.py`) · Polygon Hessian (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_polygon_boundary_hessian.py`) · Projected and Morris profiles (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/plan.py`) · Projected-viscosity reduction and degree limits (`5092c76:parked/docs/derivations/fluxbridge-alpha-viscosity.md`)

The parked evaluator stops at total degree four. The singular radial factor explains its additional line algebra. Section 6 gives a reduction at arbitrary finite spatial degree. A piece $c_p q^p$ of the dimensionless kernel gives $p c_p q^{p-4}$ in $w'(q)/q^3$. The two coordinate factors keep the tensor bounded for a smooth kernel, even when the radial factor alone is singular. In the parked reduction a $q^{-2}$ term times a monomial is split into its angular mean and an angular derivative. The derivative becomes a tangential flux with zero normal component on a support circle. On a line, the extra integrals have the form $J_m=\int_{u_0}^{u_1}u^m/(u^2+b^2)\,du$. For $m\ge2$, polynomial division gives

$$
J_m=\frac{u_1^{m-1}-u_0^{m-1}}{m-1}-b^2J_{m-2}.
$$

The two seeds for $b\ne0$ are $J_0=[\arctan(u/|b|)]/|b|$ and $J_1=\tfrac12[\log(u^2+b^2)]$, with brackets denoting endpoint differences. At zero height take the limit of the weighted flux. This is the additional line algebra behind $A_{jk}$ on both geometries. Parked angular reduction (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/plan.py`) · Projected edge primitives (`5092c76:parked/docs/derivations/fluxbridge-alpha-viscosity.md`)

## 4. Edges for affine gradients and viscosity

For a polynomial field on one element, integration by parts gives

$$
\int_S P\,\partial_{x_j}W\,dA
=\int_S W\,\partial_{s_j}P\,dA-\int_\Gamma P W n_j\,d\ell .
$$

For $P=y_a$ this is $\textcolor{#8565B0}{C_{ja}}=\delta_{ja}\textcolor{#3979B8}{\lambda}-\int_\Gamma y_a W n_j\,d\ell$. A constant field removes the volume term. The parked polygon code has weighted gradient and Hessian traces. In a triangle mesh an internal edge cancels when its two traces carry the same field and coefficient. Discontinuous element fields, unequal contact pressures or nodal test weights require the two contributions separately. The polygon field action takes one polynomial over the filled polygon. Independent edge values would require a specified interior continuation for these area integrals. Ordinary polygon field gradient (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_polygon_field.py`) · Ordinary P0/P1 Hessian trace (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_polygon_boundary_hessian.py`) · Field coefficient layouts (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/fields.py`)

For direct viscosity, $W(h)=W_r(h)=0$ removes the support arc in Green's second identity. For each straight edge $e$, let $d_e=y\cdot n_e$ be its signed **physical** height, constant along the edge. Then

$$
L[P]=\sum_e\int_{e\cap B_h(x)}
\left(P\,d_e\frac{W_r}{r}-W\,\partial_{n_e}P\right)d\ell
+\int_S W\,\Delta P\,dA .
$$

At $P=1$ the only trace is $d_e W_r/r$. At $P=y_j$ the second trace is $-W(n_e)_j$. At $P=y_jy_a$ the remaining volume term is $2\delta_{ja}\lambda$. These are exact straight-edge targets for the three degrees. The parked direct triangle path included a specialized FP32 Laplacian for fully supported, non-thin Wendland C2 triangles and a Hessian trace for other configurations. The weighted flux identity alone does not establish a dedicated evaluator for every degree or kernel. Triangle direct Laplacian (`5092c76:parked/docs/fluxbridge-direct-triangles.md`) · Triangle derivative primitives (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_triangle_direct_jets.py`)

### Component formulas in the unit-support chart

Let $u$ denote the tangent coordinate, $d$ the signed outward height, $q^2=u^2+d^2$, and $[f]=f(u_1)-f(u_0)$. Extend $w$ and $J(q)=-\int_q^1 v w(v)\,dv$ by zero beyond support. Define $T_0=\int w\,du$, $T_1=\int u w\,du=[J]$ and $F_0=d\int w'/q\,du$. For each layer $c_k(R-q)_+^k$, the contribution to $J$ inside the knot is $c_k(-R(R-q)^{k+1}/(k+1)+(R-q)^{k+2}/(k+2))$. The existing line recurrence therefore also integrates $J$.

| Scalar component | Edge flux before normalization | Closed-domain addition |
| --- | --- | --- |
| $(m_1)_j$ | $n_j\int J\,du$ | zero |
| $C_{jk}$ | $-n_j(t_k T_1+n_k d T_0)$ | $\delta_{jk}\lambda$ |
| Full kernel Hessian $H_{jk}$ | $n_j(t_k[w]+n_k F_0)$ | zero |

The Hessian follows by integrating $\partial_j(\partial_k w)$ over the solid. The signed edge share can be asymmetric. Multiply the edge sum by $C_2 h$ for $m_1$, $C_2$ for $C$, or $C_2/h^2$ for $H$. The closed-domain additions already have physical scaling.

For $L_{jk}$ let $A=t_jt_k$, $N=n_jn_k$ and $B=t_jn_k+n_jt_k$. Substitute $y/h=u t+d n$ in Green's identity for $P=y_j y_k$. Integration by parts gives $\int u^2 w'/q\,du=[u w]-T_0$ and $d^2\int w'/q\,du=\int(qw'+w)\,du-[u w]$. The result for one requested component is

$$
L_{jk}=2\delta_{jk}\lambda+C_2\sum_e\left\{
 d\int\left(Nq w'-\delta_{jk}w\right)du
 +d(A-N)[u w]+B\left(d^2[w]-T_1\right)\right\}.
$$

The trace uses $N=1$, $A=1$, $B=0$ and $\sum_j\delta_{jj}=2$. Measured component matrix (`80e009d:docs/validation.md`)

### Quadratic trace for planar rigid rotation

Rigid viscous torque needs the scalar $L[|y|^2]=L_{11}+L_{22}$. In two dimensions $\Delta |y|^2=4$ and $\partial_n |y|^2=2y\cdot n$. Set $\eta_e=d_e/h$, let $s$ be the tangent coordinate divided by $h$, and write $q=\sqrt{s^2+\eta_e^2}$. With $W=C_2 w(q)/h^2$, Green's identity becomes

$$
L[|y|^2]=4\lambda+C_2\sum_e \eta_e\int_{e/h}\bigl(qw'(q)-2w(q)\bigr)\,ds .
$$

The occupancy $\lambda$ already includes $C_2$. The result is dimensionless. A whole support disc has $\lambda=1$, zero boundary flux and trace $4$. On a radial wedge whose other boundaries lie outside support the result is four times the occupied angle fraction.

For a truncated layer $c_k u^k$, $u=(R-q)_+$, the boundary profile inside its knot is $(k-2)c_k u^k-kR c_k u^{k-1}$. Combining these coefficients before integration reuses the ordinary line moments and evaluates just one scalar on the edge. The closed-element Maple check independently sums the two Cartesian second moments of $W_{rr}-K_1$. [Implementation and measurements](../../results/consistency-audit/history/validation.md#quadratic-laplacian-trace-for-planar-rigid-rotation)

### Definite line moments for the polynomial edge flux

With $T_k=\int (R-r)^k\,ds$ and $U_k=\int (R-r)^k/r\,ds$ on
the clipped line interval, advance $D_k=R T_k-d^2U_k$ directly:

$$
T_{k+1}=\frac{[s(R-r)^{k+1}]+(k+1)D_k}{k+2},\qquad
D_{k+1}=R(T_{k+1}+D_k)-(R^2-d^2)T_k.
$$

This follows from $U_{k+1}=R U_k-T_k$. It avoids reconstructing
$D_k$ by subtracting the two independently rounded moments at
every degree. The recurrence has exactly the degree of the radial
polynomial. Evaluate $R^2-d^2$ as $(R-|d|)(R+|d|)$.

For clipped endpoints $s_0,s_1$ let $\ell=s_1-s_0$,
$Q=r_0+r_1$ and $P=Q-\ell=(r_0+s_0)+(r_1-s_1)$. Split the definite
inverse-radius integral into two logarithmic increments:

$$
U_0=\log(1+\ell/Q)+\log(1+\ell/P),\qquad
\frac{d^2}{P}=\frac{(r_0-s_0)(r_1+s_1)}{(r_0-s_0)+(r_1+s_1)}.
$$

Rationalize a cancelling endpoint sum using
$(r_i-s_i)(r_i+s_i)=d^2$. The ratio on the right is half the
harmonic mean. Set $\phi(x)=\log(1+x)/x$, continuously equal to one
at zero. Factoring out $\ell$ and centering each logarithmic term
on half the radius gives

$$
D_0=\ell\left[
 \left(\frac R2-\frac{d^2}{Q}\phi(\ell/Q)\right)
+\left(\frac R2-\frac{d^2}{P}\phi(\ell/P)\right)\right].
$$

At $d=0$ take $D_0=R\ell$. The algebra applies to every layer and
does not depend on the field or solid. It reduces absolute error in
the quadratic flux and also affects the kernel trace and first mass
flux through the same line evaluator. Relative error in a very small
grazing signal can still be large.
[Maple checks](../../maple/30_triangle_polygon_moments.mpl)

### Elementary seed for the constant Laplacian flux

In support units let $a=|d|>0$, $r=\sqrt{a^2+s^2}$, and write the merged kernel profile $w'(r)/r=\sum_{j\ge-1}c_j r^j$ on a knot interval. The constant flux on that interval is $C_2 d/h^2$ times the corresponding sum of line primitives. For $F_j' = r^j$, the identity $(s r^j)'=(j+1)r^j-j a^2 r^{j-2}$ gives

$$
F_{-1}=\operatorname{asinh}(s/a),\qquad F_0=s,\qquad
F_j=\frac{s r^j+j a^2 F_{j-2}}{j+1}\quad(j\ge1).
$$

The only transcendental term is $\operatorname{asinh}(s/a)$, with coefficient $A(a)=\sum_j c_j A_j(a)$, where $A_{-1}=1$, $A_0=0$, and $A_j=j a^2 A_{j-2}/(j+1)$. The even nonnegative powers integrate as polynomials in $s$. Maple finds precisely two knot intervals with $A(a)$ identically zero among the seven kernels. They are the innermost quartic spline and B7 pieces, which are already represented in the inner-spline fragment.

The outer pieces can still have severe cancellation. In Wendland6 the magnitude of the asinh contribution alone divided by the magnitude of the trace is $2.83\times10^7$ on the complete chord at $a=7/8$ and $9.21\times10^{21}$ on the short partial chord at $a=1/2$ from $s=443/512$ to the rim. The constant Laplacian uses fewer elementary seeds than occupancy. Its outer trace still requires a stable evaluation before it can be used at Core precision. [Maple verification](../../maple/47_laplacian_log_seed.mpl) · Inner-spline fragment at `80e009d:scripts/straight_moments/laplacian.py`

## 5. Limits that affect reuse

- **Kernels and conditioning.** The current gradient uses Core's simulation-kernel layers. The four-kernel parked contract has narrower kernel coverage even where its spatial degree range is wider. In physical units $I_\alpha[W]$ scales as $h^{|\alpha|}$ and $I_\alpha[K_1]$ and $I_\alpha[W_{rr}]$ as $h^{|\alpha|-2}$. Clip cubic pieces at $r=h/2$. Near grazing, a knot, a vertex or a thin rotated triangle, endpoint differences and polynomial translations can cancel. Preserve local support deficits and compare individual edge or element contributions when symmetry cancels the total. [Current kernel contract](../discretization-interface.md) · Triangle conditioning analysis (`5092c76:parked/docs/derivations/fluxbridge-edge-interval.md`)
- **Fields, material and loads.** A coefficient multiplying $P$ stays outside the integral. A test function or source lever multiplies $P$ before integration. Parked triangle material code contracts polynomial resistance, skeleton velocity and nodal weights. The polygon paths have their own limits, including constant resistance and skeleton velocity for periodic materials. Polygon field derivatives above cubic are rejected, and compact periodic quadratic/cubic fields have a Wendland C2 restriction. Body pose, periodic image and torque lever must use the same physical coordinates. Triangle and polygon material actions (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/material.py`) · Field restrictions (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/fields.py`)
- **Cone and sector.** The 2D cone gradient uses the same boundary identity as $G$ with the normalized cone in place of $W$. The whole-support and wedge counts integrate $1$ against area. The triangle sector primitive clips the occupied part of each triangle. The polygon sector action combines edge contributions with the occupied angular fraction. These are available precedents for the inventory's cone/count terms. Triangle sector (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_triangle_sector.py`) · Polygon sector (`5092c76:parked/docs/derivations/fluxbridge-polygon-domain.md`)
- **Clipped fields and surface measures.** A pressure cutoff creates a new straight boundary at $p_b=0$. The parked positive-affine action evaluates the clipped pressure, active gradient and pressure curvature for one nonperiodic convex polygon container with exterior solid and Wendland C2. Its restrictions matter when considering a general polygon, a triangle soup or an approach-only viscosity law. For affine relative velocity the approach inequality can even be quadratic in $y$. A prescribed traction or membrane flux on an open segment instead integrates the given surface field with $d\ell$. The shared kernel line trace by itself supplies neither field. Clipped pressure primitive (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_positive_affine.py`) · Parked entry-point checks (`5092c76:parked/src/warpSPHBoundaries/evaluator.py`)
- **Shifting.** The no-shift first pass and geometric projection add zero boundary moments. Parked fifth-power edge traces are specific to solid support completion in the tensile shifting law. [Shifting scope](boundary-coupling-integrals.md#particle-shifting-at-a-wall) · Parked powered-profile derivation (`5092c76:parked/docs/derivations/fluxbridge-power5-terms.md`)

### A two-geometry sign and scale check

Take $x=(0,0)$ and the triangle with vertices $(-2h,0),(2h,0),(0,2h)$, or the closed polygon given by the same oriented contour. Both overlaps are the upper half of the support disk. For the normalized 2D Wendland C2 kernel $W=7(1-q)^4(1+4q)/(\pi h^2)$ inside support, the lower edge has outward normal $(0,-1)$ and is the only edge in support. The exact targets are

$$
\lambda=\tfrac12,\qquad G_x=0,\qquad
G_y=2\int_0^h W(r)\,dr=\frac{14}{3\pi h},\qquad
I_0[K_1]=\pi W(0)=\frac{7}{h^2},\qquad L[1]=0.
$$

This configuration tests the polygon's half-angle base, the gradient sign and the distinction between a nonzero $K_1$ moment and a vanishing Laplacian. The same physical triangle can be reordered in the triangle representation. For a polygon, the edge directions must continue to encode the solid side.

## 6. One edge formula for the bulk inventory

Use **physical** lengths in this section. For $P(y)=y^\alpha$ put $m=\alpha_1+\alpha_2$. Extend the requested radial profile $K$ by zero beyond $h$. Its one-dimensional primitive and its value at the support boundary are

$$
B_m(r)=\int_0^{\min(r,h)} v^{m+1}K(v)\,dv,\qquad M_m=B_m(h).
$$

The subscript records the degree of the **whole** spatial monomial, including any coordinate factors from the operator. On one radial kernel piece write $W(r)=\sum_n c_n r^n$, absorbing physical normalization and powers of $h$ into $c_n$. Each nonzero summand contributes $a r^k$ to $K$ as follows.

| Requested component | Spatial index $\alpha$ | $a$ | $k$ |
| --- | --- | --- | --- |
| $\textcolor{#3979B8}{I_\beta[W]}$ | $\beta$ | $c_n$ | $n$ |
| $\textcolor{#AD651E}{I_\beta[K_1]}$ | $\beta$ | $-n c_n$ | $n-2$ |
| $\textcolor{#B45471}{I_\beta[W_{rr}]}$ | $\beta$ | $n(n-1)c_n$ | $n-2$ |
| $A_{jk}[y^\beta]$ | $\beta+e_j+e_k$ | $n c_n$ | $n-4$ |
| Angular $W_{rr}$ component | $\beta+e_j+e_k$ | $n(n-1)c_n$ | $n-4$ |

On a knot interval starting at $l$, accumulate each term from its **lower** endpoint,

$$
B_m(r)=B_m(l)+\sum_{(a,k)}a\frac{r^{m+2+k}-l^{m+2+k}}{m+2+k}.
$$

Every contributing exponent $m+2+k$ in the table is positive. For example, in the projected row $m\ge2$ and the derivative removes $n=0$. Keeping the two coordinate factors in $P$ therefore removes the apparent obstruction at the origin. The cone component uses $m=1$, $K=1/r$ with an external factor $3/(\pi h^3)$. For coverage area use $m=0$, $K=1$ within support.

### Which radial integrals are independent?

Write $B_m[K]$ when comparing profiles and put $s=\min(r,h)$ in the following identities only. Since $K_1=-W_r/r$, one integration by parts gives

$$
\textcolor{#AD651E}{B_m[K_1]}=
\begin{cases}
W(0)-W(s), &m=0,\\
\int_0^s W(v)\,dv-sW(s), &m=1,\\
m\,\textcolor{#3979B8}{B_{m-2}[W]}-s^m W(s), &m\ge2.
\end{cases}
$$

A second integration by parts gives the primitive for the radial second derivative. Moving the two extra powers of radius from the angular indices into the profile gives two more identities,

$$
\textcolor{#B45471}{B_m[W_{rr}]}=s^{m+1}W_r(s)+(m+1)\textcolor{#AD651E}{B_m[K_1]},\qquad
B_{m+2}[W_r/r^3]=-\textcolor{#AD651E}{B_m[K_1]},\qquad
B_{m+2}[W_{rr}/r^2]=\textcolor{#B45471}{B_m[W_{rr}]} .
$$

Thus $W_{rr}$ is a separate **area moment** with a radial primitive determined by $W_r$ and the existing $K_1$ primitive. Each angular component also needs its own edge weight, with two more coordinate factors and two more powers of $r$ in the flux denominator. All components of the same spatial degree can share the indicated radial values. For the assembled 2D Laplacian the primitive is $s^{m+1}W_r(s)+m\,\textcolor{#AD651E}{B_m[K_1]}$. At $m=0$ its full-support value is zero since $W_r(h)=0$. Substitution in the compact flux below gives exactly $\sum_e d_e\int W_r/r\,d\ell$ from section 4.

### From the radial primitive to straight edges

Set $F=yP B_m(r)/r^{m+2}$. Euler's identity $y\cdot\nabla P=mP$ cancels the derivative of the denominator, giving $\nabla_s\cdot F=P B_m'(r)/r^{m+1}=P K(r)$. The flux through a shrinking circle is proportional to $B_m(r)$ and tends to zero. The flux is continuous across each kernel knot and the support boundary. Thus for a **bounded** filled domain, using every oriented side $e$ in physical coordinates $y=d_en+ut$ gives

$$
I_\alpha[K]=\sum_{e\subset\partial E}d_e
\int_{u_0}^{u_1}P(d_en+ut)\frac{B_m(r)}{r^{m+2}}\,du,
\qquad r=\sqrt{d_e^2+u^2}.
$$

An edge outside support still sees $B_m=M_m$. For a search that supplies only nearby edges, use the compact flux with $B_m-M_m$ inside support and zero outside. Excise a small circle about the query. Its inner normal is $-y/r$, so its flux contributes the following **positive** correction. Let $D_x$ be the set of locally occupied directions $e_\theta=(\cos\theta,\sin\theta)$ at $x$. For a solid interior point this is the full circle, for a fluid point it is empty, and at a contour it consists of the solid angular intervals. Then

$$
I_\alpha[K]=M_m\int_{D_x} P(e_\theta)\,d\theta+
\sum_{e}d_e\int_{e\cap B_h(x)}
 P(d_en+ut)\frac{B_m(r)-M_m}{r^{m+2}}\,du .
$$

Both forms apply to triangles and oriented polygon loops, with holes contributing their outward solid normals. The compact formula also applies directly to an exterior solid using its occupied directions. An edge through the query carries zero radial flux away from the query. Use the angular correction at that point. At a vertex the **angular moment** matters. For $P=y_1y_2$ the full-circle angular integral vanishes, but the first-quadrant integral is $1/2$. Multiplying the full-support moment by the occupied angle fraction would miss this entry. Each angular integral is elementary, for example using $z=\tan(\theta/2)$ as in section 7.

### Support-local projected viscosity and scalar Morris

For the unweighted two-sided law, the radial primitive in unit-support
coordinates is $w(r)-w(0)$ for $A_{jk}$ and its negative for scalar
Morris. Use the compact form of the radial primitive by moving the
constant into the occupied-direction correction. Define
$e=(s\,t+d\,n)/r$ for a unit tangent $t$, outward normal $n$, and radius
$r=\sqrt{s^2+d^2}$. The compact edge contributions are

$$
A_{jk,e}=d\int_{e\cap B_1}\frac{w(r)}{r^2}\,e_j e_k\,ds,\qquad
I_{0,e}[K_1]=-d\int_{e\cap B_1}\frac{w(r)}{r^2}\,ds.
$$

An edge through the query has zero flux. If the occupied directions have
angle $\Theta$ and second moment $D_{jk}$, add $-w(0)D_{jk}$ to the
projected sum and $w(0)\Theta$ to scalar Morris. Both values have units of
$h^{-2}$ after multiplication by $C_2/h^2$.

With a support candidate, choose the nearest point on the supplied
oriented segments of the same solid. The sign of $d$ decides which side
contains the query when the closest point is on a side. At a nearest
vertex, the query displacement from the vertex has nonpositive dot
product with both incident rays. It lies in their common normal cone, so
the nonzero signed heights of the incident edges agree. Use the larger
absolute height on a distance tie so a tangent continuation with zero
height does not obscure the other edge's sign. If an open-side foot and
one of that side's endpoints compete, the foot is strictly closer by
Pythagoras. Endpoint identity gives that ordering even if the squared
distances round equal or reverse. At the oblique triangle's dense-grid
query $(-247/128,56259/32768)$, the nearer exterior foot is on the side
incident to the other candidate's closest vertex. The rounded vertex
comparison previously added one to the exterior occupancy and two to
each diagonal quadratic Laplacian component. Maple checks the exact
feature ordering and the complete solid and cavity integrals.
An interior query
has $\Theta=2\pi$ and $D=\pi I$. An exterior query has $\Theta=0$ and
$D=0$. This classification makes no claim for a boundary-only empty row.
Known containment supplied by a filled element separately gives the
complete-circle values.

At exact contour contact, let $a$ point along the outgoing ray and $b$
point away from the query along the incoming side. The solid sweep
counterclockwise from $a$ to $b$ gives $\Theta$, including the reflex
angle at a reentrant or clockwise hole vertex. The angular entries are

$$
D_{xx}=\tfrac12(\Theta+b_xb_y-a_xa_y),\qquad
D_{yy}=\tfrac12(\Theta-b_xb_y+a_xa_y),\qquad
D_{xy}=\tfrac12(b_y^2-a_y^2).
$$

At a side contact $b=-a$, so $D=(\pi/2)I$. The same local scalar angle
supplies occupancy, diagonal affine gradients, and quadratic Laplacian
occupancy contributions. The vector angular correction for the weighted
Laplacian comes from $(b_y-a_y,a_x-b_x)$.

Translate one truncated layer to $\sum_j c_jr^j$ on its chord. Let
$V_j=d\int r^{j-2}\,ds$,
$N_j=d^3\int r^{j-4}\,ds$ and $X_j=d^2\int sr^{j-4}\,ds$.
The projected contraction is
$t_jt_k V+(n_jn_k-t_jt_k)N+(t_jn_k+n_jt_k)X$, with world axes as
subscripts on the frame vectors. Scalar Morris uses $-V$.
The constant seeds are the signed chord angle $\Theta$,
$N_0=(\Theta+[ds/r^2])/2$ and $X_0=-[d^2/r^2]/2$.
The remaining identities are

$$
V_1=d[\operatorname{asinh}(s/|d|)],\quad V_2=d[s],\quad
V_j=\frac{d[sr^{j-2}]+(j-2)d^2V_{j-2}}{j-1}\quad(j\geq3),
$$
$$
N_1=d[s/r],\quad N_j=d^2V_{j-2}\quad(j\geq2),\qquad
X_j=\begin{cases}
d^2[\log r],&j=2,\\
d^2[r^{j-2}]/(j-2),&j\ne2 .
\end{cases}
$$

Summing the projected diagonals gives $-I_0[K_1]$. The two diagonals
are nonpositive and scalar Morris is nonnegative on a closed solid for
the seven kernels. Near grazing, signed layer and contour contributions
can cancel in floating point.
[Maple endpoint and sector checks](../../maple/30_triangle_polygon_moments.mpl)

#### Projected affine moments at the support rim

In support coordinates the degree-two and degree-three projected moments
use the compact radial primitives $F_2(r)=w(r)$ and
$F_3(r)=r w(r)+\int_r^R w(q)\,dq$ for a layer of radius $R$. They satisfy
$F_m'(r)=r^{m-2}w'(r)$ and vanish at $R$. Each edge contributes

$$
A_{m,p,e}=d\int \frac{F_m(r)}{r^2}e_t^p e_n^{m-p}\,ds,
\qquad 0\le p\le m,\quad m\in\{2,3\},
$$

over its layer-clipped interval. The affine contraction uses the
solid–fluid velocity difference at the query with degree two and the
support-scaled velocity Jacobian with degree three. Including the
occupied-direction term, its physical scale is $-C_2/h^2$. The resulting
units are $\mathrm{m}^{-1}\,\mathrm{s}^{-1}$ before the viscosity coefficient.

The C4 tank probe has $h=1/16\,\mathrm m$ and a query $7h/8$ above the
floor. Its query-centred triangle in support units is
$[(-265/1024,-7/8),(-265/1024,-17/8),(265/1024,-7/8)]$.
The two nonhorizontal edges are one-sided partial intervals clipped at
the rim. The horizontal edge spans its perpendicular foot and has both
ends inside support. On these edges, the sum of absolute monomial terms
divided by the magnitude of the compact $xx$ moment is about
$2.86\times10^8$, $2.96\times10^9$ and $1.18\times10^7$, respectively.
Subtracting two foot-to-endpoint primitives for the first two edges still
gives ratios of $2.93\times10^8$ and $4.39\times10^6$. The contracted
tangential and normal components have signed-edge ratios of 1.10 and
1.01 on the same inputs. The loss occurs within individual edge moments.
[Exact Maple diagnostics](../../maple/30_triangle_polygon_moments.mpl) ·
[Force contractions](../../results/projected-rim-20261217/review/README.md)

For $a=|d|>0$, use $z=s/(r+a)$ and $L=\sqrt{(R-a)/(R+a)}$. On the actual
clipped interval, the half-angle identities give

$$
r=a\frac{1+z^2}{1-z^2},\qquad
R-r=\frac{(R+a)(L+z)(L-z)}{1-z^2},\qquad
e_t=\frac{2z}{1+z^2},\qquad
e_n=\operatorname{sgn}(d)\frac{1-z^2}{1+z^2},\qquad
\frac{d}{r^2}\,ds=\frac{2\operatorname{sgn}(d)}{1+z^2}\,dz.
$$

For a layer expressed in powers of $R-r$, these identities keep the rim
zeros in the numerator of the exact rational integral. Its denominators
are powers of $1-z^2$ and $1+z^2$. Their reciprocal product can be split
at the two poles in $z^2$ with nonnegative residues before contracting
the numerator. A trial evaluator uses the resulting real and conjugate
linear poles and Legendre moments directly on each clipped interval.
The analytic identity holds for all nonzero heights. The trial's bounded
continued fraction covers only its short intervals. Full-domain accuracy
and the production implementation remain open.
[Interval identities and measured conditioning](../../results/projected-rim-20261217/review/README.md) ·
[CUDA measurements](../../results/projected-rim-20261217/evidence/README.md)

#### Streamed pole moments on the short interval

In the half-angle chart, write $z=m+Hx$ with $-1\le x\le1$ and
$H\le(1-|m|)/2$. Apart from the signed width and a common scale, the
degree-two and degree-three edge terms use
$\omega(x)=(1-z^2)^{-A}(1+z^2)^{-4}$, with $A=K+1$ for a layer of degree
$K$. Their factored numerators have degree at most $D=2K+8$ in $x$.
Split only the denominator, first into poles at $z^2=\pm1$ and then into
the two real poles and the conjugate pair. In the first split the
coefficient of $(1-z^2)^{-j}$ is
$2^{j-A-4}\binom{A+3-j}{A-j}$, with the pole at $-1$ exchanging $A$ and
$4$. The second split uses the same identity in $z$ or $iz$.

For a linear factor $1-pz=c(1-\lambda x)$, $c=1-pm$ and
$\lambda=pH/c$. The short interval bound implies $|\lambda|\le1/2$
for each pole. Form $1-|z|$ from $(a/(r+a))(1+a/(r+|s|))$ and the interval
width from the factored difference $(s_1-s_0)(1-z_0z_1)/(r_0+r_1)$.
The same-sign product deficit uses the factored endpoint deficits.
Scaling the small real pole centre out of the denominator before taking
powers preserves the interval as $z$ approaches either real pole.
Write $L_{n,j}=\int_{-1}^1P_n(x)/(1-\lambda x)^j\,dx$.
Use $L_{0,2}=2/(1-\lambda^2)$ and compute the order-two moments in
scaled form $b_n\propto L_{n,2}/\lambda^n$, with their continuous limit
at $\lambda=0$. The degree recurrence and the order recurrence are

$$
\begin{aligned}
b_{n-1}&=\frac{(2n+1)b_n-n\lambda^2 b_{n+1}}{n+1},\\
L_{n,1}&=\frac{L_{n,2}-\lambda L_{n+1,2}}{n+1},\\
L_{n,j+2}&=\frac{2j^2 L_{n,j+1}+[n(n+1)-j(j-1)]L_{n,j}}
                   {j(j+1)(1-\lambda^2)}.
\end{aligned}
$$

The degree recurrence follows by differentiating the Legendre $Q_n$
degree recurrence. The order recurrence follows by differentiating its
differential equation. Contract the pole orders at each degree, with
the scale and residues of that pole. All requested angular terms share
the resulting moment sequence.

For the trial, start at $N=D+16$ with $b_N=1$ and $b_{N+1}=0$.
Set $\ell=|\lambda|$ and
$\rho_\ell=\ell^2/[4(1-\ell^2/2)^2]$. The backward maps for the
order-two moment ratios preserve the disk $|L_{n,2}/L_{n-1,2}|\le\ell$
and contract by at most $\rho_\ell$. For real $\lambda$, Rodrigues'
formula places the exact high-degree ratios in this disk. Uniform
backward convergence extends the moment relation to complex $\lambda$.
Normalization at degree zero makes the error in the order-two sequence
a complementary Legendre $P_n$ branch. If $e$ is the error in
$L_{1,2}$, its exact magnitude is bounded by
$2\ell\rho_\ell^N/(1-\ell^2)$. At degree $n$ and order $j$ the error
magnitude is $|e\lambda^{2-j}P_n^{(j-1)}(1/\lambda)/(j-1)!|$.

The sum of the integrals of the absolute pole densities is at most 16
times the positive measure's zeroth moment $M_0$. The real residues
contribute positively. For the conjugate part, each pole's absolute
density on $|z|\le1$ is bounded by its density at $z=0$. The positive
first-split terms bound that sum by $2^4$ times their values at $z$.
Since $\int_{-1}^1|1-\lambda x|^{-j}dx\ge 2/(1+\ell)^j$, this pole-mass
bound controls the sum of the normalized prefactors. Bounding the
Legendre coefficient mass at $1/\ell$ by
$((1+\sqrt{1+\ell^2})/\ell)^n$ and the derivative binomials by $2^n$
then gives, for the required degrees,

$$
\frac{|\delta M_n|}{M_0}
\le \frac{16\ell^2(1+\ell)^A}{1-\ell^2}\,
\rho_\ell^{D+16}\left[\frac{2(1+\sqrt{1+\ell^2})}{\ell}\right]^D.
$$

The bound increases with $\ell$ and is below $6.04\times10^{-19}$
at $\ell=1/2$ for the supported degrees. This bounds exact terminal
truncation. The streamed evaluator uses one degree sweep for each real
pole and one for the conjugate pair. Each sweep raises the pole order at
every active degree, so work also depends on the kernel degree.
The trial retains the ordinary-radius evaluator on longer intervals.
Warp rounding, accuracy of that outer chart and the complete-action
CUDA cost require separate checks.
[Exact Maple bound](../../maple/30_triangle_polygon_moments.mpl) ·
[Measured controls](../../results/projected-recurrence-20261217/evidence/)

#### Common moment recurrence on the short interval

For the same measure on $z=m+Hx$, set

$$
Q=\frac{1-z^4}{1-m^4},
\qquad \zeta=\frac{(Q\omega)'}{\omega}
=\frac{H\,[2(A-4)z+2(A+2)z^3]}{1-m^4}.
$$

Primes here denote differentiation in $x$. For $n\ge1$ the Legendre
primitive $V_n=(P_{n+1}-P_{n-1})/(2n+1)$ vanishes at both ends.
Integrating $(Q\omega V_n)'$ gives
$\int_{-1}^1 \omega(QP_n+\zeta V_n)\,dx=0$. Multiplication by $Q$
and $\zeta$ couples at most four adjacent degrees on either side.
The same moments serve both force components. A finite trial solves
these equations after prescribing the zeroth and first moments and
setting moments beyond the last retained degree to zero. The omitted
moments enter only the last four equations.

To bound its pivots in exact arithmetic, take a mean-zero polynomial
$p$ and its primitive $v$ with $v(-1)=v(1)=0$. The quadratic form of
$p\mapsto Qp+\zeta v$ is

$$
\int_{-1}^1 Q|v'|^2-\tfrac12\zeta'|v|^2\,dx.
$$

The chart gives $Q\ge1/2$. With $\delta=1/100$ and $q=Q-\delta$, use the
positive auxiliary function $f=u/\sqrt q$, where

$$
u=(1-x^2)\left(1-\frac{563x^2+1776x^4}{25000}\right)
 (1-x^4/40).
$$

The ground-state identity, obtained by substituting $v=f(v/f)$ and
integrating the cross term by parts, bounds the quadratic form below by
$\delta\int |v'|^2\,dx$ if $-(q f')'-\zeta'f/2\ge0$. After clearing
positive factors this condition is
$-4q^2u''+[2q(Q''-\zeta')-(Q')^2]u\ge0$. Reflection allows $m\ge0$,
and $\zeta'$ increases with $A$. For $A=12$, multiplying by
$[(1+m)(1+m^2)]^2$ gives a rational polynomial in
$m$, $2H/(1-m)$ and $(x+1)/2$. Maple checks positivity of every Bernstein
coefficient on the unit cube. Lower supported degrees obey the same
bound. The polynomial $u$ serves only as a proof witness.

Every finite compression of the recurrence to orthonormal Legendre
polynomials, and every leading Schur complement, inherits the exact
bound. For the Schur complement, extend a vector by the solution that
zeros the leading rows and apply the same quadratic-form inequality.
The transpose preserves the quadratic form. Rescaling to the original
Legendre basis is a diagonal similarity and preserves scalar elimination
pivots, so the moment equations have pivots at least $\delta$.
This bound addresses exact elimination. Rounding in equation assembly
and elimination, terminal truncation, the longer intervals and CUDA
cost require separate evidence.
[Exact Maple certificate](../../maple/30_triangle_polygon_moments.mpl)

### What the line primitive actually integrates

Split the physical edge at each intersection with a radial knot (and at the support boundary for the all-edge formula). On a piece expand $P(d_en+ut)$ in $u$. The remaining integrals have the form $\int u^i r^\ell\,du$ for integer $\ell$. Write $u^{2s}=(r^2-d_e^2)^s$. This reduces even $i$ to $E_\ell=\int r^\ell\,du$ and odd $i$ to $\int u r^\ell\,du$. For $d_e\ne0$,

$$
E_0=u,\qquad E_{-1}=\operatorname{asinh}(u/|d_e|),\qquad
E_{-2}=\frac{1}{|d_e|}\arctan\frac{u}{|d_e|},
$$

$$
(\ell+1)E_\ell=u r^\ell+\ell d_e^2 E_{\ell-2},\qquad
\int u r^\ell\,du=
\begin{cases}r^{\ell+2}/(\ell+2),&\ell\ne-2,\\ \log r,&\ell=-2.\end{cases}
$$

Use the recurrence towards positive orders starting at $0,-1$, or solve it for $E_{\ell-2}$ towards negative orders starting at $-1,-2$. Take endpoint differences on each piece. For a **line measure** through the query, split at $u=0$ and integrate the complete weighted expression with $r=|u|$. The radial flux's zero-height rule applies only to an edge multiplied by $d_e$. These primitives are exact in real arithmetic. In particular, the factors $d_e^{-2}$ in a downward recurrence and cancellation of $B_m-M_m$ near support still require a conditioning study before using these expressions at Core precision.

### Positive Wendland tangential trace

The tangential part of the affine edge trace is $\int s\,w(r)\,ds$. In support units its primitive uses $s\,ds=r\,dr$. Let $[a,b]$ be the increasing interval between the two endpoint radii clipped at 1. Multiply its integral by the sign of the original radial difference. For the Wendland profiles write $r w(r)=(1-r)^m P(r)$, where $P(r)=r+c_2r^2+c_3r^3+c_4r^4$ has nonnegative coefficients and $m=4,6,8$.

Set $r=a+(b-a)t$ and $P(r)=\sum_j p_jt^j$. The binomial identity gives

$$
\int_a^b (1-r)^m P(r)\,dr
=(b-a)\sum_{k=0}^m (1-a)^{m-k}(1-b)^k
\sum_{j=0}^4 p_j\,b_{kj},\qquad
b_{kj}=\int_0^1 \binom{m}{k}t^{k+j}(1-t)^{m-k}\,dt.
$$

The weights are rational and satisfy $b_{k0}=1/(m+1)$ and $b_{k,j+1}=b_{kj}(k+j+1)/(m+j+2)$. The contraction uses only nonnegative terms before restoring the direction sign. In the comparison driver both contractions share the original radial endpoint construction. [Maple verification](../../maple/41_wendland_bernstein_trace.mpl) · Field diagnostics (`80e009d:docs/validation.md`)

### Direct bulk tensor on complete chords

A thin strip crossing the query can have $C_{nn}=I_{2e_n}[K_1]$ smaller than one rounding unit of either term in $B_{nn}+\lambda$. A direct expression is available when an oriented edge spans a complete support chord. Use unit support, the outward normal $n$, tangent $t$, and signed height $d$. First take $0<d<R$ for one layer $W(r)=(R-r)^p_+$. The centred slab runs from $y_n=0$ to $y_n=d$. Define

$$
P(r)=\frac{1}{r^4}\int_0^r s^3 K_1(s)\,ds
=\frac{\sum_{k=0}^{p-1}(k+1)(k+2)R^{p-1-k}(R-r)^k}
 {r(p+1)(p+2)},\qquad K_1=-W_r/r .
$$

The field $y\,y_n^2 P(r)$ has divergence $y_n^2K_1(r)$. Its flux through the lower chord vanishes. On the upper chord it gives $d^3P$, and on the two circular arcs it gives $R^4P(R)\sin^2\phi\,d\phi$, with $\phi$ measured from the tangent. Thus for $s_*=\sqrt{(R-d)(R+d)}$ and $\theta=\arcsin(d/R)$ the slab's normal component is

$$
N(d)=d^3\int_{-s_*}^{s_*}P\bigl(\sqrt{s^2+d^2}\bigr)\,ds
+R^4P(R)(\theta-\sin\theta\cos\theta).
$$

The line integral uses the existing $U_k=\int(R-r)^k\,ds/r$. At small $d$, the arc factor also has an explicit cubic factor. For $z=\tan(\theta/2)$ it is $2z^3[(3+z^2)/(1+z^2)^2-(z-\arctan z)/z^3]$, with remainder limit $1/3$. Tangential integration by parts gives $T=\lambda_{\rm slab}$. Normal integration by parts gives $T-N=dJ$ for $J=\int_{-s_*}^{s_*}W\,ds$. The mixed component vanishes by reflection. The signed slab tensor is consequently $N I+dJ\,tt^\mathsf{T}$ with $N$ odd in $d$. At $d=0$ the slab vanishes. Beyond a layer's radius the slab saturates at its signed half-disc tensor.

For a positive height the complementary cap instead has tensor $\lambda_{\rm cap} I+dJ\,nn^\mathsf{T}$. This form retains a small grazing cap. For a closed contour with complete intersecting chords, start with the occupied fraction at the query times the normalized full-disc tensor $I$. Each intersecting edge adds its signed slab tensor and subtracts $\operatorname{sgn}(d) I/2$, or equivalently subtracts the signed exterior-cap tensor. Tangent contacts have zero cap measure. For a chord through the query, the occupied fraction includes the appropriate half. The constant halves can be combined before adding the small slab contributions. Partial edge intervals lose the reflection symmetry used above. [Maple identities](../../maple/38_straight_bulk_chord.mpl)

### Occupancy on partial and centred chords

For a one-sided partial chord, reflect the tangent coordinate if needed so $0\le s_0<s_1$. In the Euler coordinate $e=r+s$ the inverse map is

$$
s=\frac{e-d^2/e}{2},\qquad r=\frac{e+d^2/e}{2},\qquad
\frac{ds}{de}=\frac{r}{e}.
$$

The archived prototype evaluated a continued fraction on pieces with Euler step $x=e_1/e_0-1\le1/4$. It split wider intervals into $m=2$ or $4$ pieces with common ratio $(1+x)^{1/m}$. This gave the prototype its bound $(5/4)^4-1=369/256$. Rationalizing the half-step as $x/(1+\sqrt{1+x})$ retains small differences. Maple verifies that the exact integrals on the pieces add to the original integral. The step bounds come from the prototype's approximation domain. [Maple partition check](../../maple/39_occupancy_euler_partition.mpl) · [Implementation review](../../results/consistency-audit/history/integral-work-plan.md#runtime-evaluation-and-cost)

On a complete chord near the query, subtract the signed half-support mass analytically from the outward deficit. The remaining outward deficit is $-(dJ+N(d))$ by the normal integration-by-parts identity in the preceding section. The correction $N(d)$ carries its cubic height factor through the calculation. This avoids computing a small mass from two rounded half-support contributions.

#### Positive radial tails

In unit support, write the unnormalized profile as $w(r)=(1-r)^8(1+8r+25r^2+32r^3)$. The compact occupancy flux uses the radial **tail** $H(r)=\int_r^1 q\,w(q)\,dq$. Substitute $q=(1-t)+rt$ and integrate the polynomial in $t$. Its nonnegative Bernstein factors give

$$
H(r)=\frac{(1-r)^9}{156}\left(7+63r+237r^2+453r^3+384r^4\right).
$$

For a clipped edge with signed height $d$, let $u=1-r$ and define $T_j=\int u^j\,ds$, $U_j=\int u^j/r\,ds$ and $V_j=d\int u^j/r^2\,ds$. The signed tail integral used in the occupancy diagnostic is

$$
d\int\frac{H(r)}{r^2}\,ds
=\frac{7V_9+d\left[63U_9+237T_9+453(T_9-T_{10})+384(T_9-2T_{10}+T_{11})\right]}{156}.
$$

The last two differences are the moments of $u^9r$ and $u^9r^2$. They still round in finite precision. This contraction uses the same recurrence as the archived middle interval. The original contraction combines $V_9,\ldots,V_{13}$ as $\sum_{k=8}^{11}c_k(V_{k+1}/(k+1)-V_{k+2}/(k+2))$, with $(c_8,c_9,c_{10},c_{11})=(66,-154,121,-32)$. The positive radial tail removes that alternating contraction. [Maple verification](../../maple/42_wendland_bernstein_occupancy.mpl) · Matched grid and diagnostic scope (`80e009d:docs/validation.md`)

The same integration gives $H(r)=(1-r)^5(1+5r+8r^2)/14$ for Wendland2 and $H(r)=(1-r)^7(1+7r+19r^2+21r^3)/18$ for Wendland4. A spline layer of degree $p$ and radius $R$ has the tail

$$
H_{p,R}(r)=\frac{(R-r)^{p+1}[R+(p+1)r]}{(p+1)(p+2)},\qquad r\le R.
$$

Before applying the layer coefficient and Core's planar normalization, its signed integral is $[R V_{p+1}+(p+1)d U_{p+1}]/[(p+1)(p+2)]$ with $u=R-r$. Clip the line to the layer radius and sum the layer contributions. Wendland uses one layer at $R=1$. Each starts with the exact seeds $T_0=[s]$, $U_0=[\operatorname{asinh}(s/|d|)]$ and $V_0=[\operatorname{atan}(s/d)]$. The trace recurrence in the shared line moments advances $T_j,U_j$ and the identity $V_{j+1}=R V_j-d U_j$ advances the third seed. These are finite algebraic updates fixed by the kernel degree. The grazing subtraction in the forward updates is ill-conditioned at Core precision, including a registered `drivenSquare` query. [Edge evaluator](../../src/warpSPHBoundaries/fluxbridge/edges/occupancy.py) · [Numerical findings](../../results/consistency-audit/history/integral-work-plan.md)

#### Grazing factors for complete and partial chords

Take $a=|d|>0$ and clip the line to the layer chord of half-width $c=\sqrt{(R-a)(R+a)}$. For one radial tail $H_R(r)=\int_r^R \rho w(\rho)\,d\rho$, the compact flux on the clipped edge $[s_0,s_1]$ is, before applying the planar normalization and any signed layer coefficient,

$$
\Phi_R=\operatorname{sgn}(d)\int_{\arctan(s_0/a)}^{\arctan(s_1/a)} H_R(a\sec\theta)\,d\theta.
$$

This integrates the outer portion of the support between the circle and the line on the rays hitting the clipped interval. On a complete chord, swapping the two integrals gives the signed complementary cap $2\operatorname{sgn}(d)\int_a^R r w(r)\arccos(a/r)\,dr$. The compact flux already represents this cap. The cubic height factor of the centred slab addresses the small-$a$ limit. The cap has its own small factor as $a\to R$.

Set $\delta=R-a$, $q=\delta/(R+a)$ and $t=s/(r+a)=\sqrt q\,z$. For $H_R(r)=(R-r)^m P_R(r)$ this gives

$$
r=a\frac{1+q z^2}{1-q z^2},\qquad
\frac{\Phi_R}{2\operatorname{sgn}(d)\sqrt q\,\delta^m}
=\int_{z_0}^{z_1}\frac{(1-z^2)^m P_R(r)}{(1-qz^2)^m(1+qz^2)}\,dz.
$$

On the complete chord, $[z_0,z_1]=[-1,1]$. The scaled integral tends to $P_R(R)B(1/2,m+1)$, where $B(1/2,m+1)=\int_{-1}^1(1-z^2)^m\,dz$ is a rational polynomial integral for integer $m$. Thus the full cap scales as $\delta^{m+1/2}$. This is power $19/2$ for Wendland6 and $p+3/2$ for a spline layer of degree $p$.

For a one-sided partial interval reflected to $0\le z_0<z_1\le1$, let $\ell=z_1-z_0$, $\alpha=1-z_0$, and $z=z_0+\ell v$ with $0\le v\le1$. Extract the additional factor $\ell[\alpha(1+z_0)]^m$ using

$$
1-z^2=\alpha(1+z_0)\bigl(1-(\ell/\alpha)v\bigr)\bigl(1+(\ell/(1+z_0))v\bigr),\qquad
t_1-t_0=(1-t_1t_0)\frac{s_1-s_0}{r_1+r_0}.
$$

The same endpoint difference with $s_1=c$ gives $\alpha=(\sqrt q-t_0)/\sqrt q$. The factor covers short arcs that meet the rim even when $a/R$ is moderate. Opposite-side intervals add two one-sided contributions. The formula applies separately at each spline knot radius.

The scaled integral is rational in $z$ and has an elementary primitive. The straightforward partial-fraction sum still cancels large terms. In the diagnostic, even forming those terms exactly in Maple and rounding only before the FP32 sum loses the signal on both chord cuts. A stable scalar evaluation of the scaled rational integral is open. [Maple checks](../../maple/43_grazing_occupancy.mpl) · Matched slices (`80e009d:docs/validation.md`)

#### Positive integration of the limit and a finite-distance enclosure

On a reflected interval $0\le z_0<z_1\le1$, write $z=z_0(1-t)+z_1t$. The factors $1-z$, $1+z$ and $z$ are linear with nonnegative endpoint coefficients. Their products can be kept in Bernstein form. If $b_i$ are the coefficients of a degree-$n$ polynomial, multiplying by $A(1-t)+Bt$ gives

$$
b'_i=\frac{n+1-i}{n+1}A b_i+\frac{i}{n+1}B b_{i-1}.
$$

Use zero for unavailable coefficients. Each degree-$n$ basis function integrates to $1/(n+1)$ on $[0,1]$. This integrates the grazing-limit polynomial exactly, including short intervals at the rim. Extract the interval width and the largest endpoint value of each linear factor before the product.

For Wendland6, let $v=qz^2$ and $P(r)=\sum_{j=0}^4 p_jr^j$. The radial multiplier in the scaled integral has the positive expansion

$$
g(v)=\sum_{j=0}^4 p_ja^j\frac{(1+v)^j}{(1-v)^{8+j}(1-v^2)}.
$$

Keeping powers $0$ through $N-1$ of $v$ gives a lower polynomial. With $B_k=\binom{k+12}{12}$ the coefficient of $v^k$ is at most $16P(a)B_k$. This follows by replacing $(1-v^2)^{-1}$ with its coefficientwise majorant $(1-v)^{-1}$ and bounding the finite numerator by the sum of its nonnegative coefficients. Also $B_{N+k}\le B_N B_k$. Therefore on the clipped interval, with $v_{\max}=qz_1^2$, the integrated amount omitted from the scaled flux is at most

$$
\frac{16P(a)B_N v_{\max}^N}{(1-v_{\max})^{13}}
\int_{z_0}^{z_1}(1-z^2)^9\left(\frac{z}{z_1}\right)^{2N}\,dz.
$$

The same positive Bernstein calculation integrates every retained polynomial and the polynomial in the bound. The truncation bound holds in exact arithmetic and is separate from rounding in Warp. The eight-term diagnostic isolates truncation from rounding. Its bound becomes loose away from grazing, where the polynomial is unsuitable as an evaluator. A stable exact elementary evaluator at finite distance remains open. [Maple verification](../../maple/44_grazing_enclosure.mpl) · Comparison procedure (`80e009d:docs/validation.md`)

#### Direct elementary formula for the clipped interval

The half-angle substitution gives the primitive
$F(t)=2[A\arctan t+B\operatorname{atanh}t+tP(w)]$ with $w=(1-t^2)^{-1}$ and $P(w)=\sum_k p_k w^k$. The coefficients follow from partial fractions of $2H_R(a(1+t^2)/(1-t^2))/(1+t^2)$ and the algebraic pole recurrence. In particular $A=H_R(0)$. For $-1<t_0<t_1<1$, let $D=t_1-t_0$ be the rationalized width above. The differences of the elementary functions can be evaluated directly on the interval.

$$
\begin{aligned}
\Delta\arctan &= \arctan\frac{D}{1+t_0t_1},\\
\Delta\operatorname{atanh}
 &= \frac12\log\left(1+\frac{2D}{(1-t_1)(1+t_0)}\right),\\
\Delta(tP(w)) &= D\left[P(w_1)+t_0(t_1+t_0)w_0w_1
    \sum_{k=1}^{\deg P}p_k\sum_{j=0}^{k-1}w_0^j w_1^{k-1-j}\right].
\end{aligned}
$$

The last line factors $w_1-w_0=D(t_1+t_0)w_0w_1$ out of each power difference. The signed flux is $2\operatorname{sgn}(d)[A\Delta\arctan+B\Delta\operatorname{atanh}+\Delta(tP(w))]$. The formula has no normalized remainder and avoids subtracting separately rounded endpoint primitives.

The three interval contributions still cancel. On a complete chord their angle term is proportional to $H_R(0)\sqrt q$ near grazing, while the flux is proportional to $\sqrt q\,\delta^m$. For a nonzero radial tail with $H_R(0)\ne0$, the ratio of the sum of the absolute contributions to the absolute flux grows at least as $\delta^{-m}$. On a one-sided interval approaching the rim at fixed $a$, the angle is proportional to $D$. The integrand $H_R(r)$ on that interval is of order at most $(R-r_0)^m$, so extracting $D$ alone leaves the same high-order cancellation in the rim deficit.

For Wendland6 at $a=7/8$, Maple measures cancellation ratios of $2.50\times10^9$ on the full chord and $7.75\times10^9$ on the clipped interval from $s_0=1/8$ to the rim. The ratios are measured with high-precision coefficients, before allowing for coefficient generation in Warp. This elementary identity verifies the interval reduction and leaves stable evaluation open. [Maple verification](../../maple/45_occupancy_interval.mpl)

#### Backward recurrence in the radial deficit

Reflect each one-sided interval to $0\le s_0<s_1$ after clipping. Write $r_i=\sqrt{a^2+s_i^2}$, $b=R-r_0$, and set

$$
x=\frac{R-r}{b},\qquad x_0=\frac{R-r_1}{b},\qquad
p=\frac{b}{R-a},\qquad q=\frac{b}{R+a},\qquad
\eta=\frac{b}{R},\qquad g(x)=(1-px)(1-qx).
$$

Then $s=\sqrt{R^2-a^2}\sqrt{g(x)}$ and the integration interval is $[x_0,1]$. The local scale $b$ can be much smaller than $R-a$ for a short interval near the rim. Define

$$
M_k=\int_{x_0}^1\frac{x^k}{\sqrt g}\,dx,\qquad
N_k=\int_{x_0}^1\frac{x^k}{(1-\eta x)\sqrt g}\,dx,\qquad
C=\frac{a b}{R\sqrt{R^2-a^2}} .
$$

The unsigned flux is $C b^m\sum_j P_j N_{m+j}$ with $P_R(R-bx)=\sum_j P_j x^j$. If comparing a complete chord, double the flux of its positive half. Differentiating $x^k\sqrt g$ gives

$$
[x^k\sqrt g]_{x_0}^1
=kM_{k-1}-(k+\tfrac12)(p+q)M_k+(k+1)pqM_{k+1},
\qquad M_k=N_k-\eta N_{k+1}.
$$

The forward recurrence divides by $pq$ for $M_{k+1}$ and by $\eta$ for $N_{k+1}$. Substituting the second equation into the first gives a backward recurrence for $N_{k-1}$ with divisor $k$ for $k\ge1$. It needs three upper moments. This is a finite identity for any kernel degree.

Both a direct elementary evaluation of the upper moments and an exact recurrence closed with the usual low-order seeds inherit the angular term. Indeed, $C N_0=\Delta\theta$ and $M_k$ has only algebraic endpoint terms and an asinh seed. Holding these terms fixed, $\partial N_k/\partial N_0=\eta^{-k}$. Because $0\le x\le1$, the relative sensitivity of the $k$th moment to independent rounding of $N_0$ is at least $(R/b)^k$. In the final flux its coefficient collects to $R^m P_R(0)\Delta\theta=H_R(0)\Delta\theta$. Solving the same equations with the same seeds in the reverse direction leaves that sensitivity unchanged.

Maple recovers the low-order seed from exact upper moments and matches the independent occupancy oracle on the complete `drivenSquare` chord, a short partial chord, and a B7 knot crossing. The largest upper-moment angle sensitivities are $2.19\times10^{12}$ on the complete chord, $1.91\times10^{42}$ on the short partial chord, and $2.10\times10^{58}$ for the grazing $3/7$ layer alone. These measure sensitivity to the angle, with the other terms held fixed. The backward identity is exact and still lacks an independently stable starting value. [Maple verification](../../maple/46_occupancy_backward.mpl)

#### Direct special-function evaluation on a finite interval

For Wendland6 in unit support take one reflected, clipped interval $0\le s_n<s_f$ at height $a=|d|>0$. Set $e=r+s$, $e_\pm=1\pm\sqrt{1-a^2}$, $D=e_f-e_n$ and $e=e_f-Dv$. Two identities retain the rim zeros inside the integrand:

$$
1-r=\frac{(e_+-e)(e-e_-)}{2e},\qquad
d\theta=\frac{2a}{e^2+a^2}\,de.
$$

Write $X=D/e_f$, $Y=D/(e_f+ia)$ and $H=(1-r)^9P(r)$ for the unnormalized Wendland6 tail above. Then $(1-Xv)^{13}H(r(v))$ is a polynomial of degree at most 26. The diagnostic constructs its coefficients $b_k$ in the basis $v^k(1-v)^{26-k}$ by multiplying the endpoint factors directly. The binomial coefficients are included in $b_k$. Euler's integral for Appell's $F_1$ gives the unsigned flux, before planar normalization,

$$
-2D\sum_{k=0}^{26}\frac{b_k}{27\binom{26}{k}}
\operatorname{Im}\left(
\frac{F_1(k+1;13,1;28;X,Y)}{e_f+ia}\right).
$$

The width and rim zeros appear before any special-function call. Each moment integrates over the actual clipped interval. The experiment uses up to 27 complex Appell values per side. It supplies each at high precision through a partial-fraction reduction to Gauss functions, rounds it to the tested precision, and measures the resulting contraction. This studies the conditioning attainable with a direct interval residual. The repeated special functions and high-precision backend preclude using this evaluator in Warp. [Maple identities](../../maple/48_occupancy_appell.mpl) · Precision comparison (`80e009d:docs/validation.md`)

## 7. Restricted domains and prescribed surface fields

**Affine positive pressure.** For $p=p_0+a\cdot y$, clip the occupied polygon by $p>0$ before applying section 6. Retain the new edges on $p=0$, including each disjoint chord of a nonconvex solid and the cuts at holes. For $a\ne0$ set $y_0=-p_0 a/\lVert a\rVert^2$ and let $t$ be a unit vector perpendicular to $a$. With $D=S\cap\{p>0\}$ and $I^D$ denoting moments over this set, the positive pressure, its offset derivative, and the derivative of the active moment are

$$
\int_S (p)_+\partial_{x_j} W\,dA
=p_0\textcolor{#AD651E}{I^D_{e_j}[K_1]}
 +\sum_k a_k\textcolor{#AD651E}{I^D_{e_j+e_k}[K_1]},
\qquad
\partial_{p_0}\int_S(p)_+\partial_{x_j}W\,dA=\textcolor{#AD651E}{I^D_{e_j}[K_1]},
$$

$$
\partial_{p_0}\textcolor{#AD651E}{I^D_{e_j}[K_1]}
=\frac{1}{\lVert a\rVert}\sum_{[u_0,u_1]}
\int_{u_0}^{u_1}(y_0+ut)_j K_1\!\left(\sqrt{\lVert y_0\rVert^2+u^2}\right)du .
$$

The intervals are the portions of the line inside the occupied support. The last identity uses a regular moving interface. At an offset where a cutoff coincides with a physical side, the two one-sided derivatives can differ. If $a=0$, the sign of the constant pressure selects the entire domain or the empty set and the positive part has its usual kink at zero.

**Directional area and cone.** Intersect the solid with the requested angular wedge. Its radial bounding rays have $d_e=0$, so the area uses only the original physical edges in the wedge and the local angular intersection. For wedge $\mathcal W$ (identified with its ray directions in the angle term),

$$
|S\cap\mathcal W|
=\frac{h^2}{2}|D_x\cap\mathcal W|
+\frac12\sum_e d_e\int_{e\cap B_h(x)\cap\mathcal W}
\left(1-\frac{h^2}{r^2}\right)du .
$$

Here the first pair of bars on the right measures **angle in radians**. Taking the whole circle gives the count area. The cone vector is $-\int_\Gamma W_c n\,d\ell$, equivalently $3I_{e_j}[1/r]/(\pi h^3)$ componentwise.

**Approach-only projected viscosity.** Define the *relative* field by $v_i-u_b(s)=b+B y$. Then $x_{ib}=-y$ gives the active inequality $b\cdot y+y^T B y>0$. With $B+B^T=0$, including rigid wall motion, clipping is by the half-plane $b\cdot y>0$. If also $b=0$, the strict active set is empty. General affine motion gives a conic through the query. There is still an elementary reduction for all five rows of section 6. In direction $e=e_\theta$, keep each occupied radial interval in $[0,h]$ satisfying

$$
b\cdot e+r\,e^T B e>0,\qquad
r_*=-\frac{b\cdot e}{e^T B e}\quad(e^T B e\ne0).
$$

When the denominator vanishes the constant $b\cdot e$ decides that ray. Write $[r_-,r_+]$ for each retained interval, splitting at kernel knots. With $z=\tan(\theta/2)$,

$$
I^{\rm approach}_\alpha[K]=
\sum_{\rm intervals}\int
P(e(z))\bigl[B_m(r_+(z))-B_m(r_-(z))\bigr]\frac{2\,dz}{1+z^2},
\qquad e(z)=\frac{(1-z^2,\,2z)}{1+z^2}.
$$

Partition angles at polygon vertex directions, the half-angle pole, zeros of the gate coefficients and changes of endpoint order. The possible radial endpoints are $0$, a knot or $h$, a physical edge at $d_e/(n\cdot e)$, or the conic at $r_*$. Split at relevant poles and pairwise crossings, restricting edge hits to their finite segments and keeping only positive radii. Handle coincident endpoints as one boundary. On each interval every endpoint is rational in $z$. Since $B_m$ on that knot piece has only nonnegative integer powers and a constant, the angular integrand is rational and has an elementary antiderivative by partial fractions. This settles existence for the affine approach gate. Robust event ordering, repeated roots, and the cost and accuracy of endpoint evaluation for general $B$ remain open. An unspecified nonlinear velocity field has no such degree bound.

**Traction, torque and membrane flux.** On a physical segment write $s=s_0+ut$, $0\le u\le L$, define $\mu_k=[u^{k+1}/(k+1)]_{u_0}^{u_1}$ on its loaded interval, and set $\ell_0=s_0-c_b$. For a prescribed polynomial traction $\tau(u)=\sum_k \tau_k u^k$, nodal weight $N_A(u)=\sum_i n_i u^i$ and prescribed normal flux $j_n(u)=\sum_k f_k u^k$,

$$
F=\sum_k\tau_k \mu_k,\qquad
T=\ell_0\times F+t\times\sum_k\tau_k \mu_{k+1},\qquad
\int N_A j_n\,d\ell=\sum_{i,k}n_i f_k \mu_{i+k}.
$$

The 2D cross product is the scalar out-of-plane moment. A linear test on a traction uses the same product rule as the membrane. If a law adds a known radial kernel factor, the segment integral uses the weighted line primitive in section 6. A membrane conductance alone leaves the pressure jump and flux law to be specified. An arbitrary prescribed trace also needs its own line primitive if it is outside these polynomial forms.

## 8. What Maple checked

For values on a specific geometry, use the [callable Maple reference and worked examples](../validation.md#maple-reference-for-2d-wall-integrals).

Run `bash maple/verify_scripts.sh 30_triangle_polygon_moments` from the checkout root. The script operates on exact expressions and checks the following identities against separate integrations. [Maple verification](../../maple/30_triangle_polygon_moments.mpl)

- On every knot of the seven simulation profiles, it differentiates the accumulated $B_m$ for field degrees zero through nine for all five rows and compares endpoint values with direct radial integration. Separate checks cover the integration-by-parts identities, the shared tensor primitives, the radial divergence, and the line seeds and recurrences.
- On an off-centre triangle, it compares the five radial reductions against Cartesian polynomials integrated in affine triangle coordinates. On a four-sided polygon it compares the contour sum with two triangle area integrals. A smooth polynomial probe permits these independent area references even for the angular $W_{rr}$ and projected terms. Weighted gradient, direct Laplacian and Hessian signs have separate checks.
- Cartesian slices of a circular cap check the compact flux sign and the constant and quadratic moments of two overlapping radial layers. A Cartesian quadrant integral checks the nonzero $y_1y_2$ corner correction. The normalized Wendland C2 half-disk checks the gradient direction, physical scale, occupancy, $I_0[K_1]$ and Laplacian.
- Direct differentiation of an affine-pressure force on a rectangle checks the active moment and the chord factor. For the quadratic approach gate $y_1-2y_1^2-8y_2^2>0$, integrating the projected component over a translated ellipse independently checks the rational-ray integral. Direct segment integration checks a slanted traction lever and a membrane test times flux. A half disk checks the normalized cone gradient.

The live continuity term uses the gradient trace in section 1. The wider formulas below have exact references. FP32/FP64 accuracy and throughput for a general evaluator remain open, including near grazing edges and nearly coincident angular events. Sections 3–5 give the narrower kernel, field and geometry ranges exercised by the parked paths.

## Straight-sided moment inventory

| Integral to evaluate | Equation to use | Remaining dependency |
| --- | --- | --- |
| $\textcolor{#3979B8}{I_\alpha[W]}$, including $\alpha=0$ | [Radial reduction](#6-one-edge-formula-for-the-bulk-inventory), row 1 and the regular or compact edge sum | Requested field, material and test indices |
| $\textcolor{#AD651E}{I_\alpha[K_1]}$, including $0$ and $e_j$ | [Radial reduction](#6-one-edge-formula-for-the-bulk-inventory), row 2. [Direct second moment on complete chords](#direct-bulk-tensor-on-complete-chords). For $G$, section 1 gives the live edge trace | Matched support and measure for reuse in pressure, projection and Morris |
| $\textcolor{#B45471}{I_\alpha[W_{rr}]}$ and $L[y^\alpha]=\textcolor{#B45471}{I_\alpha[W_{rr}]}-\textcolor{#AD651E}{I_\alpha[K_1]}$ | [Radial reduction](#6-one-edge-formula-for-the-bulk-inventory), row 3. Section 4 evaluates the assembled Laplacian directly | Stable weighted evaluation across the requested kernels and degrees |
| $I_{\beta+e_j+e_k}[W_r/r^3]$, $I_{\beta+e_j+e_k}[W_{rr}/r^2]$ | [Radial reduction](#6-one-edge-formula-for-the-bulk-inventory), rows 4–5. Section 3 assembles the Hessian | Parked projected request limited to total degrees 2–4 |
| $3I_{e_j}[1/r]/(\pi h^3)$, $I_0[1]$, $I_0^{\mathcal W}[1]$ | Sections 6–7, cone normalization and wedge flux | Occupied angles and physical edges |
| $I^D_{e_j}[K_1]$, $I^D_{e_j+e_k}[K_1]$, $\int_{S\cap\{p=0\}}y_jK_1\,d\ell$ | [Clipped contours and pressure chord](#7-restricted-domains-and-prescribed-surface-fields) | Active chords, one-sided limits at degeneracy |
| $I^{\rm approach}_{\beta+e_j+e_k}[W_r/r^3]$ | [Half-plane or rational-ray integral](#7-restricted-domains-and-prescribed-surface-fields) | General affine numerical evaluation and cost open |
| $\int\tau\,d\ell$, $\int(s-c_b)\times\tau\,d\ell$, $\int N_A j_n\,d\ell$ | Segment moments $\mu_k$ and $\mu_{k+1}$. [Surface fields](#7-restricted-domains-and-prescribed-surface-fields) | Supplied traction or flux law and exposed intervals |
