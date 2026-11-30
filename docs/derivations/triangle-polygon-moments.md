# Boundary moments on triangles and directed polygons in 2D

A filled triangle and a solid described by a closed polygon have the same local integration problem. Each straight side contributes line integrals on a clipped segment. They differ in how the segments reconstruct the occupied area and which field lives on that area. This note maps the [coupling integral inventory](boundary-coupling-integrals.md#summary-of-the-core-moment-integrals) to those reductions.

The current Warp continuity term already computes the integrated kernel gradient for both geometries through the same segment primitive. The wider set below comes from the parked Warp evaluator. Its request vocabulary covered Wendland C2, C4, C6 and the cubic spline, with spatial degree at most nine and kernel derivative order at most two. Those are outer limits. The geometry, kernel, field and action determined which requests could be executed together. [Current triangle term](../../src/warpSPHBoundaries/fluxbridge/triangles/terms.py) · [Current polygon term](../../src/warpSPHBoundaries/fluxbridge/polygons/terms.py) · [Parked request definitions](../../parked/src/warpSPHBoundaries/fluxbridge/contract.py) · [Parked evaluator selection](../../parked/src/warpSPHBoundaries/fluxbridge/evaluate.py)

## 1. The shared edge integral

Let $x$ be the query, $s$ a source point, $y=s-x$, $r=\lVert y\rVert$, $h$ the support radius, and $S=E\cap B_h(x)$ the occupied overlap. Write $W(r)=C_2 h^{-2}w(r/h)$, with $C_2$ the kernel's 2D normalization. Orient a boundary edge with solid on its left. Its unit tangent is $t$, its outward normal is $n=(t_2,-t_1)$, and $\Gamma=\partial E\cap B_h(x)$ is the union of physical boundary pieces inside support.

Use dimensionless edge coordinates $y/h=b n+u t$. The signed height $b$ is constant and $q=r/h=\sqrt{b^2+u^2}$. For a radial layer of radius $R$, intersect the finite edge interval with $[-\sqrt{R^2-b^2},\sqrt{R^2-b^2}]$ when $|b|<R$. An empty interval or tangency has zero line measure. The current gradient sums the clipped line traces:

$$
\textcolor{#AD651E}{G}=\int_S\nabla_x W\,dA
=-\int_\Gamma W n\,d\ell
=-\frac{C_2}{h}\sum_{\rm edges}n\int_{u_0}^{u_1} w(q)\,du .
$$

The minus sign follows from $\nabla_x W=-\nabla_s W$. The circular support boundary contributes zero because $W(h)=0$. The triangle kernel corrects for the sign of its vertex ordering. Directed polygon edges take their orientation from the supplied contour. [Shared Warp line primitive](../../src/warpSPHBoundaries/fluxbridge/edges/integrals.py) · [Independent Maple reduction of the gradient](../../maple/27_continuity_wall.mpl)

For a profile written in truncated powers $(R-q)^m_+$, define $T_m=\int(R-q)^m\,du$ and $U_m=\int(R-q)^m/q\,du$ over the clipped interval. Differentiating $u(R-q)^m$ and using $u^2=q^2-b^2$ gives

$$
T_m=\frac{[u(R-q)^m]_{u_0}^{u_1}+m R T_{m-1}-m b^2 U_{m-1}}{m+1},
\qquad U_m=R U_{m-1}-T_{m-1}.
$$

The seeds are $T_0=u_1-u_0$ and, for $b\ne0$, $U_0=[\operatorname{asinh}(u/|b|)]_{u_0}^{u_1}$. At $b=0$ the recurrence needs only the zero product $b^2U_{m-1}$. Each knot clips its own interval. The live primitive forms $R-q=(R^2-b^2-u^2)/(R+q)$ with a factored numerator near the chord endpoints. This avoids reconstructing a small positive tail by subtracting large radial moments. Weighted traces also contain powers of $u$ from the field. The parked triangle reduction collects those powers before endpoint evaluation. [Line primitive](../../src/warpSPHBoundaries/fluxbridge/edges/integrals.py) · [Parked endpoint algebra](../../parked/src/warpSPHBoundaries/fluxbridge/triangle_plan.py) · [Maple edge primitives](../../maple/10_edge_primitives.mpl)

## 2. Recovering area and first moments

The gradient needs only intersecting edges. Occupancy $\textcolor{#3979B8}{\lambda}=\int_S W\,dA$ also needs to distinguish a support wholly inside the solid from one wholly outside. In physical coordinates let $Q(r)=\int_r^h vW(v)\,dv$ inside support, extended by zero outside. For $0<r<h$ the vector field $F(y)=-yQ(r)/r^2$ has divergence $W(r)$. Its flux on a small circle about the origin tends to $-2\pi Q(0)=-1$ for a normalized kernel. For a query off the contour this gives

$$
\textcolor{#3979B8}{\lambda}
=\operatorname{wind}_E(x)-\int_\Gamma \frac{y\cdot n}{r^2}Q(r)\,d\ell,
\qquad
\textcolor{#18816E}{(m_1)_a}=\int_S y_a W\,dA=-\int_\Gamma Q(r)n_a\,d\ell .
$$

The second identity follows directly from $\partial_{s_a}Q=-y_aW$. For the bounded polygon, counterclockwise outer loops and clockwise holes give the solid winding. On an edge or vertex the occupancy base uses the local occupied angle divided by $2\pi$. For a complement, subtract the bounded-domain moment from its full-support moment. The first moment of a full disk is zero. A single open directed edge supplies a flux contribution. Its endpoints alone do not determine occupied area. [Polygon winding, first moments and complements](../../parked/docs/derivations/fluxbridge-polygon-domain.md) · [Winding and full-support implementation](../../parked/src/warpSPHBoundaries/fluxbridge/_device_polygon.py) · [First-moment implementation](../../parked/src/warpSPHBoundaries/fluxbridge/_polygon_first_moment.py)

The parked triangle code also used a regular area reduction. For a homogeneous spatial weight $P(y)=y^\alpha$ of degree $m$ and a radial power valid throughout the triangle, Euler's identity gives

$$
\nabla_s\cdot\left(\frac{yP(y)r^p}{m+p+2}\right)=P(y)r^p
\qquad(m+p+2\ne0).
$$

This directly reduces a triangle contained in one polynomial piece to its three edges when the flux is regular at the query. A triangle crossing a kernel knot needs the corresponding piecewise flux. The parked regular Green construction retains its exterior tail even on remote edges. The compact polygon construction can discard support-disjoint edges because its winding term restores the full-support contribution. Mixing those two edge-selection rules loses mass. [Triangle Green reduction](../../parked/docs/derivations/fluxbridge-triangle-collection.md) · [Parked volume and boundary recurrences](../../parked/src/warpSPHBoundaries/fluxbridge/plan.py)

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

These identities recover the split inputs without assuming that the parked interface exposed independent $K_1$ and $W_{rr}$ profiles. For example, the constant-contact density, gradient and viscosity coefficient can be read as one ordinary scalar, two ordinary gradient components and the trace of the ordinary Hessian. Separate diagonal terms can be much larger than their trace. A trace identity establishes the physical quantity, while the direct edge flux below gives an independent way to evaluate it. [Parked ordinary triangle selectors](../../parked/src/warpSPHBoundaries/fluxbridge/_triangle_direct.py) · [Polygon Hessian](../../parked/src/warpSPHBoundaries/fluxbridge/_polygon_boundary_hessian.py) · [Projected and Morris profiles](../../parked/src/warpSPHBoundaries/fluxbridge/plan.py) · [Projected-viscosity reduction and degree limits](../../parked/docs/derivations/fluxbridge-alpha-viscosity.md)

The degree restriction on the projected profile has a geometric origin. A piece $c_p q^p$ of the dimensionless kernel gives $p c_p q^{p-4}$ in $w'(q)/q^3$. The two coordinate factors keep the tensor bounded for a smooth kernel, even when the radial factor alone is singular. In the parked reduction a $q^{-2}$ term times a monomial is split into its angular mean and an angular derivative. The derivative becomes a tangential flux with zero normal component on a support circle. On a line, the extra integrals have the form $J_m=\int_{u_0}^{u_1}u^m/(u^2+b^2)\,du$. For $m\ge2$, polynomial division gives

$$
J_m=\frac{u_1^{m-1}-u_0^{m-1}}{m-1}-b^2J_{m-2}.
$$

The two seeds for $b\ne0$ are $J_0=[\arctan(u/|b|)]/|b|$ and $J_1=\tfrac12[\log(u^2+b^2)]$, with brackets denoting endpoint differences. At zero height take the limit of the weighted flux. This is the additional line algebra behind $A_{jk}$ on both geometries. [Parked angular reduction](../../parked/src/warpSPHBoundaries/fluxbridge/plan.py) · [Projected edge primitives](../../parked/docs/derivations/fluxbridge-alpha-viscosity.md)

## 4. Edges for affine gradients and viscosity

For a polynomial field on one element, integration by parts gives

$$
\int_S P\,\partial_{x_j}W\,dA
=\int_S W\,\partial_{s_j}P\,dA-\int_\Gamma P W n_j\,d\ell .
$$

For $P=y_a$ this is $\textcolor{#8565B0}{C_{ja}}=\delta_{ja}\textcolor{#3979B8}{\lambda}-\int_\Gamma y_a W n_j\,d\ell$. A constant field removes the volume term. The parked polygon code has weighted gradient and Hessian traces. In a triangle mesh an internal edge cancels when its two traces carry the same field and coefficient. Discontinuous element fields, unequal contact pressures or nodal test weights require the two contributions separately. The polygon field action takes one polynomial over the filled polygon. Independent edge values would require a specified interior continuation for these area integrals. [Polygon weighted gradient](../../parked/src/warpSPHBoundaries/fluxbridge/_polygon_weighted_gradient.py) · [Weighted Hessian](../../parked/src/warpSPHBoundaries/fluxbridge/_polygon_weighted_hessian.py) · [Field coefficient layouts](../../parked/src/warpSPHBoundaries/fluxbridge/fields.py)

For direct viscosity, $W(h)=W_r(h)=0$ removes the support arc in Green's second identity. For each straight edge $e$, let $d_e=y\cdot n_e$ be its signed **physical** height, constant along the edge. Then

$$
L[P]=\sum_e\int_{e\cap B_h(x)}
\left(P\,d_e\frac{W_r}{r}-W\,\partial_{n_e}P\right)d\ell
+\int_S W\,\Delta P\,dA .
$$

At $P=1$ the only trace is $d_e W_r/r$. At $P=y_j$ the second trace is $-W(n_e)_j$. At $P=y_jy_a$ the remaining volume term is $2\delta_{ja}\lambda$. These are exact straight-edge targets for the three degrees. The parked direct triangle path included a specialized FP32 Laplacian for fully supported, non-thin Wendland C2 triangles and a Hessian trace for other configurations. The weighted flux identity alone does not establish a dedicated evaluator for every degree or kernel. [Triangle direct Laplacian](../../parked/docs/fluxbridge-direct-triangles.md) · [Triangle derivative primitives](../../parked/src/warpSPHBoundaries/fluxbridge/_triangle_direct_jets.py)

## 5. Limits that affect reuse

- **Kernels and conditioning.** The current gradient uses Core's simulation-kernel layers. The four-kernel parked contract has narrower kernel coverage even where its spatial degree range is wider. In physical units $I_\alpha[W]$ scales as $h^{|\alpha|}$ and $I_\alpha[K_1]$ and $I_\alpha[W_{rr}]$ as $h^{|\alpha|-2}$. Clip cubic pieces at $r=h/2$. Near grazing, a knot, a vertex or a thin rotated triangle, endpoint differences and polynomial translations can cancel. Preserve local support deficits and compare individual edge or element contributions when symmetry cancels the total. [Current kernel contract](../discretization-interface.md) · [Triangle conditioning analysis](../../parked/docs/derivations/fluxbridge-edge-interval.md)
- **Fields, material and loads.** A coefficient multiplying $P$ stays outside the integral. A test function or source lever multiplies $P$ before integration. Parked triangle material code contracts polynomial resistance, skeleton velocity and nodal weights. The polygon paths have their own limits, including constant resistance and skeleton velocity for periodic materials. Polygon field derivatives above cubic are rejected, and compact periodic quadratic/cubic fields have a Wendland C2 restriction. Body pose, periodic image and torque lever must use the same physical coordinates. [Triangle and polygon material actions](../../parked/src/warpSPHBoundaries/fluxbridge/material.py) · [Field restrictions](../../parked/src/warpSPHBoundaries/fluxbridge/fields.py)
- **Cone and sector.** The 2D cone gradient uses the same boundary identity as $G$ with the normalized cone in place of $W$. The whole-support and wedge counts integrate $1$ against area. The triangle sector primitive clips the occupied part of each triangle. The polygon sector action combines edge contributions with the occupied angular fraction. These are available precedents for the inventory's cone/count terms. [Triangle sector](../../parked/src/warpSPHBoundaries/fluxbridge/_triangle_sector.py) · [Polygon sector](../../parked/docs/derivations/fluxbridge-polygon-domain.md#support-sector-area)
- **Clipped fields and surface measures.** A pressure cutoff creates a new straight boundary at $p_b=0$. The parked positive-affine action evaluates the clipped pressure, active gradient and pressure curvature for one nonperiodic convex polygon container with exterior solid and Wendland C2. Its restrictions matter when considering a general polygon, a triangle soup or an approach-only viscosity law. For affine relative velocity the approach inequality can even be quadratic in $y$. A prescribed traction or membrane flux on an open segment instead integrates the given surface field with $d\ell$. The shared kernel line trace by itself supplies neither field. [Clipped pressure primitive](../../parked/src/warpSPHBoundaries/fluxbridge/_positive_affine.py) · [Parked entry-point checks](../../parked/src/warpSPHBoundaries/evaluator.py)
- **Shifting.** The no-shift first pass and geometric projection add zero boundary moments. Parked fifth-power edge traces are specific to solid support completion in the tensile shifting law. [Shifting scope](boundary-coupling-integrals.md#particle-shifting-at-a-wall) · [Parked powered-profile derivation](../../parked/docs/derivations/fluxbridge-power5-terms.md)

### A two-geometry sign and scale check

Take $x=(0,0)$ and the triangle with vertices $(-2h,0),(2h,0),(0,2h)$, or the closed polygon given by the same oriented contour. Both overlaps are the upper half of the support disk. For the normalized 2D Wendland C2 kernel $W=7(1-q)^4(1+4q)/(\pi h^2)$ inside support, the lower edge has outward normal $(0,-1)$ and is the only edge in support. The exact targets are

$$
\lambda=\tfrac12,\qquad G_x=0,\qquad
G_y=2\int_0^h W(r)\,dr=\frac{14}{3\pi h},\qquad
I_0[K_1]=\pi W(0)=\frac{7}{h^2},\qquad L[1]=0.
$$

This configuration tests the polygon's half-angle base, the gradient sign and the distinction between a nonzero $K_1$ moment and a vanishing Laplacian. The same physical triangle can be reordered in the triangle representation. For a polygon, the edge directions must continue to encode the solid side.
