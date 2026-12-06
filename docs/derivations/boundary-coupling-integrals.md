# Exact integrals for particle–boundary coupling

A constant contact pressure, a linear wall field and a porous material weight the same particle support in different ways. Sections 1–5 reduce each coupling law to its scalar moments. The final [integral inventory](#summary-of-the-core-moment-integrals) collects the targets for a geometry-specific derivation. In WCSPH, region 13 currently returns the element continuity rate as a read-only comparison. Other equations below describe their stated closures, including research targets. [Continuity implementation](../../../warpSPH/src/warpSPH/modules/momentum/elementWall.py) · [Triangle and polygon moment derivations](triangle-polygon-moments.md) · [Maple-checked straight-sided inventory](triangle-polygon-moments.md#straight-sided-moment-inventory) · [Exact disc moment inventory](disc-moments.md) · [3D tetrahedra and oriented planar meshes](polyhedral-moments.md) · [Infinite cylinders without caps](cylinder-moments.md) · [Finite cylinders and approach-only moments](capped-cylinder-and-one-sided-moments.md) · [Disc continuity derivation](circle-boundary.md) · [Historical inventory of consumer terms and units](../../parked/docs/fluxbridge-primal-matrix.md#mathematical-requests)

## Domain, measure and moment convention

Let $x_i$ be the query, $h_i$ its support radius, $s$ the source position, $y=s-x_i$, $r=\lVert y\rVert$, and $d$ the ambient dimension. For an occupied element or solid region $E$, write $S=E\cap B_{h_i}(x_i)$. Every bulk integral below is per particle and contributing element set before summation. Unless a correction is explicitly shown, the gradient is the uncorrected radial gradient. A filled disc uses area. A closed polygon represents a filled domain through its oriented outline. An open edge or face carrying an actual surface field uses arc length or surface area. A specified pressure may vary between element sets or particles while remaining constant in $s$ on each set.

For a compact radial kernel, write $W=W_{h_i}(r)=C_d h_i^{-d}k(r/h_i)$ and $W_r=\partial W_{h_i}(r)/\partial r$. The gradient is with respect to the query at fixed source and support. A source-particle volume sum becomes an integral with the **same measure and weight**.

$$
\sum_{j\in E} V_j f(s_j)K_i(s_j)
\;\longrightarrow\; \int_S f(s)K_i(s)\,dV,
\qquad
\nabla_i W=-\frac{W_r}{r}y.
$$

The examples use a common support or gather kernel. A rest-volume sum uses rest-volume measure. Any packing or density ratio converting geometric volume to that measure must also appear in the integral. Below, formulas in geometric volume take that factor as one unless displayed.

### Integral color key

| Color | Integral to follow |
| --- | --- |
| Blue | $\textcolor{#3979B8}{\lambda}$ (occupancy) and general $\textcolor{#3979B8}{I_\alpha[W]}$ value moments |
| Orange | $\textcolor{#AD651E}{I_\alpha[K_1]}$ moments, including the integrated kernel gradient $\textcolor{#AD651E}{G}$ |
| Teal | $\textcolor{#18816E}{m_1}$, the first spatial moment of the kernel value |
| Violet | $\textcolor{#8565B0}{C}$, the first spatial moment of the kernel gradient |
| Rose | $\textcolor{#B45471}{L_0}$, $\textcolor{#B45471}{L_j}$ and $\textcolor{#B45471}{L_{ja}}$, assembled Laplacian moments. Their radial second-derivative input is $\textcolor{#B45471}{I_\alpha[W_{rr}]}$. |

In each reduction, follow the colored integral past the equals sign to see which particle or field coefficient multiplies it. Subscripts identify components and moment orders.

For a multi-index $\alpha$, define $y^\alpha=\prod_a y_a^{\alpha_a}$. The ordinary moments and their kernel derivatives are

$$
M_{\alpha,\beta}[W]=\int_S y^\alpha\,\partial_{x_i}^{\beta}W_{h_i}(\lVert x_i-s\rVert)\,dV,
\qquad [M_{\alpha,\beta}]=L^{|\alpha|-|\beta|}.
$$

Only the kernel is differentiated inside this definition. Differentiating a complete query-centred moment would also differentiate $y^\alpha$. The same definition with a measure of dimension $m$ has units $L^{|\alpha|-|\beta|+m-d}$. We use the following contractions, with the gradient index first in $\textcolor{#8565B0}{C}$.

$$
\textcolor{#3979B8}{\lambda}=\textcolor{#3979B8}{\int_S W\,dV},\qquad \textcolor{#AD651E}{G}=\textcolor{#AD651E}{\int_S\nabla_i W\,dV},\qquad
\textcolor{#18816E}{m_1}=\textcolor{#18816E}{\int_S y W\,dV},\qquad \textcolor{#8565B0}{C}=\textcolor{#8565B0}{\int_S (\nabla_i W)y^T\,dV}.
$$

### Scalar integrals used in the five coupling problems

Fix a particle, an element set and its clipped domain $S$. Write $e_j$ for a Cartesian unit multi-index and define one scalar integral for each listed radial weight $K$ and monomial $y^\alpha$:

$$
\boxed{I_\alpha[K]=\int_S y^\alpha K(r)\,dV.}
$$

The zero multi-index $\alpha=(0,\ldots,0)$ gives $y^\alpha=1$, so evaluating the family at zero gives $I_0[K]=\int_S K(r)\,dV$. Constant contact pressure also uses a member of this family at a different index. The factor $y_j$ in the kernel gradient gives $\textcolor{#AD651E}{G_j=I_{e_j}[K_1]}$ even when the pressure is constant.

The displacement has components $y_j=s_j-(x_i)_j$ and length $r$. For $r>0$, the **direction** $\hat y=y/r$ has components $\hat y_j=y_j/r$. In 2D, writing $y=(X,Y)$ gives

$$
r=\sqrt{X^2+Y^2},\qquad \hat y_1=X/r,\qquad \hat y_2=Y/r.
$$

The indices $j$ and $k$ select coordinate axes. The field factor $y^\beta$ is a single polynomial term, such as $1$, $X$ or $XY$. In a moment index, adding $e_j$ multiplies the integrand by $y_j$. For example, $I_{\beta+e_1+e_2}[K]=\int_S y^\beta XY K(r)\,dA$ in 2D. The radial derivatives are $W_r=dW/dr$ and $W_{rr}=d^2W/dr^2$.

For the ordinary gradient, Hessian and Laplacian the needed weights, for $r>0$, are

$$
K_1=-\frac{W_r}{r},\qquad
K_2=\frac{W_{rr}-W_r/r}{r^2},\qquad
K_\Delta=W_{rr}+(d-1)\frac{W_r}{r}=W_{rr}-(d-1)K_1.
$$

Use the integrable **weighted** expressions at the origin or their continuous limits where they exist. In particular, the Hessian uses $y_jy_k K_2$. Linearity in the radial weight gives the same decomposition for every spatial index:

$$
\boxed{\textcolor{#B45471}{I_\alpha[K_\Delta]}
=\textcolor{#B45471}{I_\alpha[W_{rr}]}-(d-1)\textcolor{#AD651E}{I_\alpha[K_1]}.}
$$

### Evaluate the moments at unit support

For each gather query set $h=h_i>0$, $\xi=(s-x_i)/h$ and $t=\lVert\xi\rVert$. The normalized domain is $\widehat S=((E-x_i)/h)\cap B_1(0)$, and the unit kernel is $W_1(t)=C_d k(t)$. Scale every geometric length in the integral this way, including face offsets, cylinder radii and cap heights. A kernel knot at $H$ becomes $H/h$; a substitution $u=\lVert y_\perp\rVert^2$ becomes $\hat u=u/h^2$. All radial primitives can then use fixed dimensionless knot locations.

For a radial profile satisfying $K_h(ht)=h^{-d-\ell}\widehat K(t)$, write $\widehat I_\alpha$ for the corresponding unit-support moment. The Jacobian of an $m$-dimensional measure gives the physical result

$$
\int_S y^\alpha K_h(r)\,d\mu_m
=h^{|\alpha|+m-d-\ell}
\underbrace{\int_{\widehat S}\xi^\alpha \widehat K(t)\,d\widehat\mu_m}_{\widehat I_\alpha}.
$$

| Radial profile | Extra inverse powers $\ell$ |
| --- | --- |
| $W$ | $0$ |
| $K_1=-W_r/r$, $W_{rr}$, $K_\Delta$ | $2$ |
| $K_2$, $K_P=W_r/r^3$ | $4$ |

Thus for bulk moments $\lambda=\widehat\lambda$, $G=h^{-1}\widehat G$, $C=\widehat C$ and $L_0=h^{-2}\widehat L_0$. A projected component $I_{\beta+e_j+e_k}[K_P]$ scales as $h^{|\beta|-2}$ because its two coordinate factors contribute $h^2$. The same kernel-weighted moment on a physical surface has one fewer power of $h$ than in bulk. For an unweighted surface load, use the area Jacobian $h^{d-1}$ and transform any moment arm about the specified body centre along with the geometry.

Evaluate supplied fields and cuts at $s=x_i+h\xi$. An affine wall velocity $u_b=u_0+B y$ becomes $u_0+hB\xi$. With $b=v_i-u_0$, the physical approach test becomes

$$
y\cdot(b-B y)>0
\quad\Longleftrightarrow\quad
\xi\cdot b-h\,\xi^\mathsf{T}B\xi>0.
$$

Use the scaled field coefficients when contracting unit moments, or the physical coefficients when contracting the restored moments. These give the same result. Normalization removes one common length scale; the relative sizes, offsets and active parts of the element remain in $\widehat S$.

### Which scalar moments does a request add?

**What must be derived.** For each geometry, a moment formula must cover a radial profile $K$, the required spatial indices $\alpha$, and the integration domain and measure. In the volume decomposition above, viscosity introduces the $W_{rr}$ profile alongside the existing $K_1$ profile. Its integral needs an analytic reduction even when another operator supplies every required $K_1$ value. The reduction can share an evaluator. For example, on a polynomial kernel piece $W(r)=\sum_n a_n r^n$, differentiating twice gives $W_{rr}(r)=\sum_{n\ge2}n(n-1)a_n r^{n-2}$. A geometry formula covering those radial powers on that piece can use these coefficients directly. Extending the spatial degree or changing the clipped domain can also require derivation for a familiar profile.

**What must be computed for this interaction.** Once the formula covers $(K,\alpha)$, evaluate that entry only if a requested contraction needs it and its value is missing for the same query, kernel, support, domain, measure and frame. For $\textcolor{#B45471}{L_0}$ the two inputs are $\textcolor{#B45471}{I_0[W_{rr}]}$ and $\textcolor{#AD651E}{I_0[K_1]}$. With neither value supplied, evaluate both. With one supplied, evaluate the other. With both supplied, only the subtraction and its factor $d-1$ remain. A supplied $\textcolor{#AD651E}{G_j}$ has index $e_j$ and helps assemble $\textcolor{#B45471}{L_j}$ instead.

| Physical request | Radial profiles the derivation must cover | Scalar entries the interaction needs |
| --- | --- | --- |
| Constant density, contact pressure and rigid continuity | $W$ for density and $K_1$ for the gradient. | $\textcolor{#3979B8}{I_0[W]}=\textcolor{#3979B8}{\lambda}$ for density. Pressure and continuity share $\textcolor{#AD651E}{I_{e_j}[K_1]}=\textcolor{#AD651E}{G_j}$. |
| Contact projection | Same $K_1$ as contact pressure. | Reuse $\textcolor{#AD651E}{G_j}$ for matched volume weights. Changing the trial pressure changes its coefficient. |
| Direct viscosity, constant contact velocity | $W_{rr}$ is the additional profile in the volume decomposition. | $\textcolor{#B45471}{I_0[W_{rr}]}$ and $\textcolor{#AD651E}{I_0[K_1]}$. A diagonal Hessian of spatial degree zero uses the latter in section 4. |
| Direct viscosity, affine velocity | Same $W_{rr}$ and $K_1$, now also through spatial degree one. | Alongside $\textcolor{#B45471}{L_0}$, each required $\textcolor{#B45471}{L_j}$ uses $\textcolor{#B45471}{I_{e_j}[W_{rr}]}$ and $\textcolor{#AD651E}{G_j}$. |
| Linear element value and gradient | Same $W$ and $K_1$ through spatial degrees one and two, respectively. | Alongside $\textcolor{#3979B8}{\lambda}$ and $\textcolor{#AD651E}{G_j}$, value uses $\textcolor{#18816E}{(m_1)_a}=\textcolor{#18816E}{I_{e_a}[W]}$ and gradient uses $\textcolor{#8565B0}{C_{ja}}=\textcolor{#8565B0}{I_{e_j+e_a}[K_1]}$. Symmetric pairs share one entry. |
| Reaction force and torque | Same profiles as the force law. A source lever can increase spatial degree by one. | Reaction force and central pressure torque reuse the fluid force. For distributed noncentral torque, a surviving lever on $I_\alpha[K]$ requests $I_{\alpha+e_j}[K]$. Section 3 gives the direct viscosity indices. |
| Permeable material force, work and nodal loads | $W$ through the degrees of the products in section 5. | Each distinct monomial with a nonzero coefficient uses $\textcolor{#3979B8}{I_\alpha[W]}$. One value can supply force, work and nodal load. |

For example, the pressure-gradient components in 2D integrate $y_1K_1$ and $y_2K_1$. The affine correction integrates $y_1^2K_1$, $y_1y_2K_1$ and $y_2^2K_1$. These are scalar integrands. A curved geometry can still give an elliptic antiderivative.

**Specialization to a disc.** These volume equations specify exact circle integrals even for terms which have no simple normal-flux reduction. For a disc of centre $c$ and radius $R$, set $D=\lVert c-x_i\rVert$. Use polar directions $e_\theta$ about the query, with angle zero toward $c$. At shell radius $t$ the condition $\lVert x_i+t e_\theta-c\rVert\le R$ gives the angular set $\Theta(t)$. For $Dt>0$, put $z=(D^2+t^2-R^2)/(2Dt)$. The shell is full for $z\le-1$, empty up to measure zero for $z\ge1$, and otherwise spans $[-\arccos z,\arccos z]$. At $D=0$, shells up to $R$ are full. Thus every bulk integrand $F$ below has the exact target

$$
\int_S F(s)\,dA
=\int_0^{h_i}t\int_{\Theta(t)}F(x_i+t e_\theta)\,d\theta\,dt .
$$

For a disc, the angular integral can also be removed from the targets. Choose local axis 1 toward $c$, write $\phi(t)$ for the half-angle (zero for an empty shell and $\pi$ for a full one), and put

$$
I_{(a,b)}[K]=\int_0^{h_i}t^{a+b+1}K(t)H_{ab}(\phi(t))\,dt,\qquad
H_{ab}(\phi)=\int_{-\phi}^{\phi}\cos^a\theta\,\sin^b\theta\,d\theta .
$$

Odd $b$ gives zero by reflection. For the constant and linear coupling rows above, all surviving angular factors through degree two are elementary:

$$
H_{00}=2\phi,\quad H_{10}=2\sin\phi,\quad
H_{20}=\phi+\sin\phi\cos\phi,\quad H_{02}=\phi-\sin\phi\cos\phi .
$$

For example, in this frame the disc density, direct viscous coefficient, and two diagonal entries of the affine gradient moment reduce to

$$
\begin{aligned}
\textcolor{#3979B8}{\lambda} &=\textcolor{#3979B8}{2\int_0^{h_i}t W(t)\phi(t)\,dt},
&\textcolor{#B45471}{L_0}&=\textcolor{#B45471}{2\int_0^{h_i}t K_\Delta(t)\phi(t)\,dt},\\
\textcolor{#8565B0}{C_{11}}&=\textcolor{#8565B0}{-\int_0^{h_i}t^2 W_r(t)(\phi+\sin\phi\cos\phi)\,dt},
&\textcolor{#8565B0}{C_{22}}&=\textcolor{#8565B0}{-\int_0^{h_i}t^2 W_r(t)(\phi-\sin\phi\cos\phi)\,dt} .
\end{aligned}
$$

Here $\textcolor{#8565B0}{C_{12}}=0$ by reflection, and the first value moment has only the axial component $\textcolor{#18816E}{2\int_0^{h_i}t^2W(t)\sin\phi(t)\,dt}$. At the disc centre any local axis can be used.

For higher degrees with $b=2m$, expand $\sin^{2m}\theta=(1-\cos^2\theta)^m$. Each term uses $J_n=\int_0^\phi\cos^n\theta\,d\theta$ with $J_0=\phi$, $J_1=\sin\phi$ and $nJ_n=\sin\phi\cos^{n-1}\phi+(n-1)J_{n-2}$ for $n\ge2$. Rotate the resulting vector or tensor back to the physical axes. A wedge or pressure cutoff changes the angular endpoints and can break reflection symmetry. These one-dimensional identities specify the exact integrals independently of the evaluator. [Disc occupancy and moment geometry](../../parked/docs/derivations/fluxbridge-disc-scalar.md)

## 1. WCSPH with contact pressure held constant on each element set

**Density, continuity and pressure.** Summation density weights occupied volume by the source density $\rho_b$. Difference-form continuity weights the relative velocity by the query gradient. The pressure pair operator multiplies that gradient by its selected scalar coefficient $\Pi_{iE}$, here including the acceleration's density factors:

$$
\begin{aligned}
\rho_i^{\rm wall}&=\sum_E\int_S \rho_b(s)W\,dV,\\
\dot\rho_i^{\rm wall}&=\rho_i\sum_E\int_S(v_i-u_b(s))\cdot\nabla_iW\,dV,\\
a_i^p&=-\sum_E\Pi_{iE}\textcolor{#AD651E}{G_{iE}}.
\end{aligned}
$$

A constant source density gives $\rho_b\textcolor{#3979B8}{\lambda}$. For the pressure-sum branch with geometric volume, $\Pi_{iE}=(p_i+p_{iE}^{c})/\rho_i$; the difference branch uses $(p_{iE}^{c}-p_i)/\rho_i$. Here $p_{iE}^{c}$ is the pressure evaluated at the contact for this query and set. A hydrostatic correction evaluated **at the contact** also belongs in this scalar. A hydrostatic field varying throughout $S$ needs section 4. Apply each coefficient before summing sets with different pressures. [Density operator](../../../warpSPH/src/warpSPH/modules/density/density.py) · [WCSPH pressure branches](../../../warpSPH/src/warpSPH/modules/pressure/_warp_surfaceAware.py) · [WCSPH stages](../../../warpSPH/src/warpSPH/schemes/weaklyCompressible/deltaSPH.py)

**Continuity, reduced per particle and element set.** Expand the source velocity as $u_b(s)=u_0+B y$ on the set. Both $v_i$ and $u_0=u_b(x_i)$ are constant in this integration. Distribute the dot product before integrating:

$$
\begin{aligned}
\frac{\dot\rho_{iE}}{\rho_i}
&=\sum_j(v_{i,j}-u_{0,j})\underbrace{\textcolor{#AD651E}{\int_S y_jK_1(r)\,dV}}_{\textcolor{#AD651E}{G_j}}
  -\sum_{j,a} B_{ja}\underbrace{\textcolor{#8565B0}{\int_S y_j y_aK_1(r)\,dV}}_{\textcolor{#8565B0}{C_{ja}}}\\
&=(v_i-u_0)\cdot \textcolor{#AD651E}{G}-B:\textcolor{#8565B0}{C} .
\end{aligned}
$$

For a constant contact velocity $B=0$. For an exactly rigid velocity $B=\Omega_b$ is skew-symmetric and $\textcolor{#8565B0}{C}$ is symmetric, so $B:\textcolor{#8565B0}{C}=0$ before any moment is computed. Thus **the only integral for rigid continuity is $\textcolor{#AD651E}{G}$**. Contact pressure reuses the same $\textcolor{#AD651E}{G}$ with its own coefficient. In a planar disc frame $\textcolor{#AD651E}{G_\perp}=0$ and there is just one independent scalar. With $\hat a=(c-x_i)/D$ for $D>0$ and $K_1=-W_r/r$, it is

$$
\boxed{\textcolor{#AD651E}{G_\parallel}=\textcolor{#AD651E}{I_{(1,0)}[K_1]}
=\textcolor{#AD651E}{-2\int_0^{h_i} t\,W_r(t)\sin\phi(t)\,dt}},\qquad
\dot\rho_{iE}=\rho_i\big[(v_i-u_0)\cdot\hat a\big]\textcolor{#AD651E}{G_\parallel} .
$$

Only partially occupied shells contribute to this component. Put $t_-=\lvert D-R\rvert$, $t_+=\min(h_i,D+R)$. Substituting the angular endpoint gives the single radial integral with all geometric factors explicit:

$$
\textcolor{#AD651E}{G_\parallel}=\textcolor{#AD651E}{-\frac{1}{D}\int_{t_-}^{t_+} W_r(t)
\sqrt{(t^2-(D-R)^2)((D+R)^2-t^2)}\,dt} .
$$

An empty interval contributes zero. At $D=0$ the vector is zero by symmetry. Equivalently, the divergence theorem gives $\textcolor{#AD651E}{G}=\textcolor{#AD651E}{-\int_{\partial E\cap B_{h_i}(x_i)}W n_E\,dS}$, with $n_E$ outward from the solid and $W(h_i)=0$. On a straight edge the normal factors out, leaving the scalar line integral $\int_{\rm edge\cap support} W\,dS$. An oriented edge may supply one piece of this boundary integral. Interior faces cancel for a common coefficient. A piecewise field with a jump retains the two traces. [Continuity equation and geometry convention](../discretization-interface.md) · [Maple derivation](../../maple/27_continuity_wall.mpl)

### Constant and affine pressure beside a flat floor

Take a query whose support intersects a stationary wall and lies below the
free surface. For positive uniform pressure $p$ the Antuono pair law uses
$2p$ for every fluid and wall interaction. With the geometric wall gradient
$G_{iw}$ and particle volumes $V_j=m_j/\rho_j$, the acceleration is

$$
a_i^p=-\frac{2p}{\rho_i}
  \left(\sum_{j\in\mathrm{fluid}} V_j\nabla_i W_{ij}+G_{iw}\right).
$$

The continuum fluid integral over the rest of the support is $-G_{iw}$,
since the kernel vanishes on the support rim. A sampled wall on a complete
uniform lattice instead cancels the equal-volume fluid sum by pairing
opposite lattice offsets. The hybrid operator combines the discrete fluid
sum with the continuous wall measure. Those two cancellation identities do
not imply that the hybrid sum vanishes. For example, on the fourth floor row
in the tank the solid starts at $3.5\Delta x$ and the support ends at
$4\Delta x$. All missing lattice neighbours are on or beyond the support
rim, where their gradients vanish. The wall integral still has a nonzero
normal component.

A separate contribution arises for an affine hydrostatic pressure field.
Write $z_c$ for the floor height and $p'=dp/dz$. Holding the source
pressure at its contact value omits $p'(z-z_c)$ throughout the solid.
Integration by parts gives
$\int_S (z-z_c)\partial_{x_{i,z}}W\,dV=\int_S W\,dV=\lambda$.
The surface term vanishes at the floor because $z=z_c$, and at the support
rim because $W=0$. The missing vertical acceleration is $-p'\lambda/\rho_i$.
It vanishes in the uniform-pressure experiment. The two terms can therefore
be measured independently on a frozen state.
[Exact floor and lattice calculations](../../maple/67_hydrostatic_floor.mpl) ·
[Registered tank procedure](../validation.md#periodic-hydrostatic-tank) ·
[Discrete pressure consistency and physical wall traction](compatible-pressure-traction.md)

### Constant reproduction on a half-lattice

Let $K$ be a normalized, compactly supported kernel in two dimensions.
Use $h$ as the unit of length and write $\epsilon=\Delta x/h$. Take the
fluid to occupy $v>0$, with particles at $\epsilon(i,j+\alpha)$ for
$i\in\mathbb Z$, $j=0,1,\ldots$ and $0\leq\alpha\leq1$. The square
lattice assigns area $\epsilon^2$ to each point. At query $(0,s)$ the
exact solid integral completes the continuous fluid integral to one.
The hybrid interpolation error on a unit field is therefore exactly

$$
E_\epsilon(s)=\epsilon^2\sum_{i\in\mathbb Z,\;j\geq0}
 K(i\epsilon,(j+\alpha)\epsilon-s)
 -\int_0^\infty\int_{\mathbb R}K(u,v-s)\,du\,dv .
$$

This is a Riemann-sum discrepancy. It tends to zero for continuous $K$
as $\epsilon\to0$ at fixed $s$. The normalized geometry is unchanged
if $h$ and $\Delta x$ shrink in the same proportion.

For the midpoint lattice $\alpha=1/2$, the square cells tile the fluid
exactly to the wall. Assume $K$ is $C^2$ including its extension by zero.
Taylor integration over each cell gives its midpoint value times area
plus $\epsilon^4\Delta K/24+o(\epsilon^4)$, with the Laplacian evaluated
at the cell centre. Summing over $O(\epsilon^{-2})$ cells and taking the
Riemann limit in the Laplacian term yields

$$
E_\epsilon(s)=-\frac{\epsilon^2}{24}\int_{v>0}\Delta K(u,v-s)\,du\,dv
+o(\epsilon^2)
=\frac{\epsilon^2}{24}g'(-s)+o(\epsilon^2),\qquad
g(t)=\int_{\mathbb R}K(u,t)\,du .
$$

Only the normal derivative at the wall survives integration. Equivalently,
if $A(s)$ is the solid occupancy then $A''(s)=g'(-s)$, so its profile
alone predicts the leading interpolation error. For a radial decreasing
kernel this term is positive on the fluid side, negative on the solid
side and zero at the interface. At other row offsets the cells begin at
$v=(\alpha-1/2)\epsilon$. The signed integral of the strip between that
plane and the wall gives the leading term
$(1/2-\alpha)\epsilon g(-s)+O(\epsilon^2)$. These orders concern a
grid-aligned plane with equal particle volumes.

For the raw normal gradient at fixed physical $h$, apply the same
sum-minus-integral formula to $-\partial_v K$ and multiply by $1/h$.
Convergence of the dimensional gradient in a simultaneous $h\to0$ limit
requires its dimensionless discrepancy to be $o(h)$. Operator convergence
at fixed support and stability of time evolution are separate properties.
[Wendland C2 coefficient and fixed-support gradient check](../../maple/67_hydrostatic_floor.mpl) ·
[SPH smoothing and particle limits](https://arxiv.org/abs/1410.4222)

For a square particle cell $C_j$ with centre $x_j$ and support disc
$B_h(x_i)$, its signed midpoint error in physical coordinates is

$$
e_j=\Delta x^2 W_h(x_j-x_i)-\int_{C_j\cap B_h(x_i)}W_h(x-x_i)\,dx .
$$

The self cell samples the maximum of a radially decreasing kernel, so its
point weight exceeds its area integral for a strictly decreasing profile.
Both self gradients vanish by symmetry. A rim cell with an excluded centre
misses its entire integral. For an included centre, the weight assigned to
exterior area is $|C_j\setminus B_h|W_h(x_j-x_i)$. The remaining error is
the midpoint weight minus the varying kernel integrated over the overlap,
with the midpoint weight scaled to the overlap area. Their sum may have
either sign.

In support-scaled coordinates, if $K(q)=O((1-q)^p)$ near the rim, a cut
cell has area $\epsilon^2$ and kernel values of order at most
$\epsilon^p$. A circle cuts $O(\epsilon^{-1})$ cells, so their **summed
absolute error** is $O(\epsilon^{p+1})$. For the Wendland C2 interpolation
kernel $p=4$. The larger $O(\epsilon^2)$ midpoint term at a generic
flat-wall query can therefore persist even when every rim cell is integrated
exactly. The Maple check partitions square cells by their minimum and
maximum distance to the query and checks their integrals against the entire
fluid-side integral. [Cell and support-rim calculation](../../maple/71_lattice_cell_weights.mpl)

### Initial viscosity basis: the direct kernel Laplacian

Consider constant kinematic viscosity $\nu$ and a contact model that supplies a velocity $u^*_{iE}$ held constant over the element set for this particle. This may be a prescribed or reflected velocity according to the wall law. The direct wall diffusion model needs one scalar per interaction. In the scalar moment basis it is

$$
\boxed{\textcolor{#B45471}{L_0}
=\textcolor{#B45471}{I_0[W_{rr}]}-(d-1)\textcolor{#AD651E}{I_0[K_1]}.}
$$

Here $\textcolor{#AD651E}{I_0[K_1]}=\textcolor{#AD651E}{\int_S K_1\,dV}$, while the pressure gradient uses $\textcolor{#AD651E}{G_j}=\textcolor{#AD651E}{\int_S y_j K_1\,dV}$. On a domain symmetric about the query, every $\textcolor{#AD651E}{G_j}$ vanishes by oddness while $\textcolor{#AD651E}{I_0[K_1]}$ can be nonzero. If the geometry evaluates the combined profile or its boundary flux directly, that single scalar already supplies the full viscous coefficient:

$$
\textcolor{#B45471}{L_0}=\textcolor{#B45471}{\int_S\Delta_i W\,dV}
=\textcolor{#B45471}{\int_{\partial E\cap B_{h_i}(x_i)}\partial_{n_E}^{(s)} W\,dS},\qquad
a_{iE}^{\nu}=\nu(u^*_{iE}-v_i)\textcolor{#B45471}{L_0} .
$$

Here $\partial_{n_E}^{(s)} W=(W_r/r)y\cdot n_E$ is the outward **source** normal derivative. The flux identity follows from $\Delta_i W=\Delta_s W$ and $W_r(h_i)=0$. It applies on disc arcs and straight edges. The geometry supplies a scalar with units $L^{-2}$, shared by all velocity components. WCSPH and a projection scheme can use the same term in their viscous acceleration.

If the velocity varies across the element or the consumer requests distributed torque, the same profile supplies the weighted terms. For a polynomial weight $P(y)$, Green's second identity gives

$$
\textcolor{#B45471}{\int_S P\Delta_i W\,dV}
=\int_{\partial E\cap B_{h_i}(x_i)}
  (P\partial_{n_E}^{(s)}W-W\partial_{n_E}P)\,dS
 +\int_S W\Delta_s P\,dV .
$$

For $u_b(s)=u_0+B y$ the reduced acceleration is $a_{iE}^\nu=\nu[(u_0-v_i)\textcolor{#B45471}{L_0}+B \textcolor{#B45471}{L}]$, with $\textcolor{#B45471}{L_j}=\textcolor{#B45471}{I_{e_j}[W_{rr}]}-(d-1)\textcolor{#AD651E}{G_j}$. The boundary integrands for these entries follow by setting $P=y_j$ and writing $\Gamma=\partial E\cap B_{h_i}(x_i)$:

$$
\textcolor{#B45471}{L_j}=\textcolor{#B45471}{\int_\Gamma \left[y_j\,\frac{W_r}{r}(y\cdot n_E)-W(n_E)_j\right]dS} .
$$
This includes rigid rotation. Net force follows from particle mass times acceleration. Distributed torque adds one lever factor as in section 3, so its degree is one for constant velocity and up to two for affine velocity. For a quadratic weight $\Delta_s P$ is constant and the remaining volume term uses the ordinary occupancy $\textcolor{#3979B8}{\lambda}$.

### Continuum Morris and projected viscosity

The direct wall term is a choice of viscosity model. Coupling it to fluid particles that use Morris or projected diffusion gives a mixed discretization. A linear Couette profile provides two separate checks on that choice: the assembled viscous acceleration vanishes and the wall shear is finite.

**Morris viscosity.** Write $v_{ib}=v_i-u_b(s)$ and $x_{ib}=x_i-s=-y$. For $r>0$, the radial numerator satisfies $x_{ib}\cdot\nabla_i W=rW_r$. Dividing by $r^2$ gives $W_r/r=-K_1$. For a smooth radial kernel with $W_r(0)=0$ and finite $W_{rr}(0)$, $W_r(r)=W_{rr}(0)r+o(r)$, so the quotient extends continuously to $W_{rr}(0)$. For a polynomial kernel piece at the origin the factor of $r$ can be cancelled before evaluating the profile. The unregularized Morris integral therefore uses the existing gradient-factor moments. With $u_b=u_0+B y$ its velocity contraction is

$$
J_M^{(0)}=\int_S (v_i-u_b)\frac{W_r}{r}\,dV
=-(v_i-u_0)\textcolor{#AD651E}{I_0[K_1]}+B\textcolor{#AD651E}{G}.
$$

A constant contact velocity needs only the degree-zero entry. An affine velocity adds the degree-one entries already used by pressure. This is the Morris pair operator with zero shift. The direct kernel Laplacian above has a different radial weight.

**Projected viscosity.** This law acts on the component of $v_{ib}$ along the separation. For $r>0$, $\hat y=y/r$ is the unit vector pointing from the particle to the integration point. Its $j$th Cartesian component is $\hat y_j=y_j/r$. Projecting a velocity $v$ onto this direction gives the vector $(v\cdot\hat y)\hat y$. Substituting $\nabla_i W=yK_1$ gives

$$
J_P=\int_S\frac{v_{ib}\cdot x_{ib}}{r^2}\nabla_i W\,dV
=-\int_S K_1(r)\,\hat y\hat y^T v_{ib}\,dV .
$$

For a monomial $y^\alpha$ of velocity component $k$, output component $j$ uses the scalar entry

$$
I_{\alpha+e_j+e_k}[K_P]
=-\int_S y^\alpha K_1(r)\,\hat y_j\hat y_k\,dV,
\qquad K_P(r)=\frac{W_r}{r^3}.
$$

The two coordinate factors belong inside the integral. With bounded $K_1$, the weighted integrand stays bounded as $r\to0$, although the projector generally has a direction-dependent limit. The single point $r=0$ has zero bulk measure. The componentwise Hessian split in section 4 uses these same angular moments on the same domain. Their trace reuses the Morris moment because $\sum_j\hat y_j^2=1$. An approach-only closure restricts the domain to $v_{ib}\cdot x_{ib}<0$. A fixed-normal quadratic velocity extension needs spatial degrees through two for Morris and through four against $K_P$ for the projected law. [Projected moments](../../parked/docs/derivations/fluxbridge-alpha-viscosity.md) · [Mirror Laplacian](../../parked/docs/derivations/laplacian-wall.md)

**Example of projected viscosity in 2D.** Take constant relative velocity with components $v_X,v_Y$. The projection onto the line from the particle to $s$ has horizontal component $(X^2 v_X+XY v_Y)/r^2$. The horizontal viscous contribution therefore uses two scalar moments:

$$
(J_P)_1
=v_X\int_S \frac{X^2}{r^2}\frac{W_r}{r}\,dA
+v_Y\int_S \frac{XY}{r^2}\frac{W_r}{r}\,dA .
$$

Here $XY/r^2$ is exactly $\hat y_1\hat y_2$. It describes how much vertical velocity contributes to the horizontal projection at this integration point. At $r=0$ the direction is undefined, but that single point has zero area.

### Density diffusion

For the gradient-corrected delta-SPH density diffusion branch, let $f_i,f_b$ be the diffused scalar and $g_i,g_b$ its reconstructed gradients. Before the scheme's diffusivity multiplier the solid contribution is

$$
J_\delta=\int_S\left[-(g_i+g_b(s))+
\frac{2(f_b(s)-f_i)y}{r^2}\right]\cdot\nabla_i W\,dV .
$$

**Density-diffusion integrals.** Expand the supplied extensions as $f_b(s)-f_i=\sum_\alpha b_\alpha y^\alpha$ and $(g_i+g_b(s))_j=\sum_\alpha d_{j\alpha}y^\alpha$. For $r>0$, $y\cdot\nabla_iW=r^2K_1$ cancels the denominator before integration. The reduced integrand extends to the origin for a smooth radial kernel and continuous fields. Thus

$$
\begin{aligned}
J_\delta
&=\int_S K_1(r)\big[2(f_b(s)-f_i)-(g_i+g_b(s))\cdot y\big]dV\\
&=2\sum_\alpha b_\alpha\textcolor{#AD651E}{I_\alpha[K_1]}
-\sum_{j,\alpha}d_{j\alpha}\textcolor{#AD651E}{I_{\alpha+e_j}[K_1]} .
\end{aligned}
$$

For constant extensions, the scalar difference uses $\textcolor{#AD651E}{I_0[K_1]}$ and the gradient sum uses $\textcolor{#AD651E}{G}$. An affine field shared across the wall gives a check independent of geometry. If $f_b(s)-f_i=g\cdot y$ and $g_i=g_b=g$, the two terms cancel pointwise, even on a clipped element.

Density-only and gradient-only variants retain the corresponding summand. A first-order gradient reconstruction uses $\textcolor{#8565B0}{C}$ and $\int_S(f_b(s)-f_i)\nabla_iW\,dV$ along with the fluid sums before applying the reconstruction matrix. Ghost or contact interpolation to supply $f_b,g_b,u_b$ is a separate fluid-neighbour operation at the sample location. [Density diffusion pair law](../../../warpSPH/src/warpSPH/modules/deltaSPH/_warp_densityDelta.py) · [Density-gradient reconstruction](../../../warpSPH/src/warpSPH/modules/density/gradRhoL.py) · [mDBC ghost reconstruction](../../../warpSPH/src/warpSPH/modules/mdbc/densityBand.py)

### Close separations in a boundary element

The continuum target uses the actual distance to each point of the element. For example, if a flat element has thickness $\Delta x$ along the query normal and its centre is at distance $D$, a query outside its near face along that normal has gap $D-\Delta x/2$. Even at ordinary centre spacing, a layer of the element can lie much closer to the query than its centre. As the gap tends to zero, its integral includes arbitrarily small separations.

The sampled denominators illustrate how carrying a particle guard into this layer would change the weights. Relative to the continuum integrand, a denominator $r^2+\epsilon h_i^2$ multiplies the corresponding term by $r^2/(r^2+\epsilon h_i^2)$. A denominator $(r+\delta h_i)^2$ multiplies it by $(r/(r+\delta h_i))^2$. For the sampled Morris value $\epsilon=0.0025$, a point at $0.05h_i$ gets half the continuum weight. The sampled projected term reaches half weight at $10^{-7}h_i$ for $\epsilon=10^{-14}$. The sampled density-difference term retains one quarter at $r=10^{-14}h_i$ for $\delta=10^{-14}$. In the affine density check above, damping just the difference term spoils the pointwise cancellation. The size of any integrated bias depends on the measure of the affected layer, kernel and field. A physical smoothing length prescribed by a wall law would enter that law explicitly. [Sampled viscosity denominators](../../../warpSPH/src/warpSPH/modules/deltaSPH/_warp_viscosityDelta.py) · [Sampled density diffusion denominator](../../../warpSPH/src/warpSPH/modules/deltaSPH/_warp_densityDelta.py)

## 2. Pressure projection with a contact closure

For IISPH write $q_i=p_i/\rho_0$ and $d_i=\rho_i/\rho_0$. For a fixed wall, the sampled rest-volume equations translate into the following wall parts of the pressure acceleration $P$ and normalized density-rate operator $D$. Here $\textcolor{#AD651E}{G_{iE}}$ carries the same rest-volume weight as the sampled wall gradient:

$$
P_w(q)_i=-\sum_E\left(\frac{q_i}{d_i^2}+q^c_{iE}\right)\textcolor{#AD651E}{G_{iE}},
\qquad D_w(v)_i=\sum_E v_i\cdot \textcolor{#AD651E}{G_{iE}}.
$$

**Projection integrals.** The scalar entries are precisely $\textcolor{#AD651E}{I_{e_j}[K_1]}$. Multiply entry $j$ by $-(q_i/d_i^2+q^c_{iE})$ for acceleration component $j$, or by $v_{i,j}$ and sum over $j$ for the wall rate. A pressure iteration changes these multipliers. A prescribed rigid velocity supplies the known relative-velocity correction $-\sum_E u_b(x_i)\cdot \textcolor{#AD651E}{G_{iE}}$ to the predictor's rate. For contact Shepard interpolation, let $x^c_{iE}$ be the contact, $V_j^0$ the fluid rest volume and $W_{cj}$ the kernel at the contact and fluid source. For a supported contact with positive denominator,

$$
q^c_{iE}=\sum_{j\in\mathrm{fluid}} H_{iE,j}q_j,
\qquad H_{iE,j}=\frac{V_j^0W_{cj}}{\sum_{k\in\mathrm{fluid}}V_k^0W_{ck}} .
$$

The current sampled IISPH helper takes one contact per query. The $E$ index states the per-set extension when the closures differ. A normalized pressure shared over a set is still a function of the trial pressure vector. [IISPH acceleration](../../../warpSPH/src/warpSPH/modules/iisph/_warp_pressureAcceleration.py) · [Gradient sum](../../../warpSPH/src/warpSPH/modules/iisph/_warp_gradientSum.py) · [Density rate](../../../warpSPH/src/warpSPH/modules/iisph/_warp_densityRate.py) · [Contact interpolation](../../../warpSPH/src/warpSPH/modules/iisph/contactPressure.py)

For frozen geometry and a linear contact map, put $P=P_f+P_w$ and $D=D_f+D_w$ on the pressure-induced velocity increment. Known wall motion and known pressure offsets go in the source. The pressure action, its diagonal, and its cross contributions obey

$$
Aq=D(P(q)),\qquad A_{ii}=[D(P(e_i))]_i,\qquad
A=D_fP_f+D_fP_w+D_wP_f+D_wP_w ,
$$

where $e_i$ is the unit pressure vector for row $i$. For a velocity correction $v^+=v^*+\Delta t P(q)$, the divergence correction is $\Delta t\,Aq$. An end-of-step density constraint that integrates that rate for another $\Delta t$ gets $\Delta t^2 A q$. The chosen density or divergence residual fixes the right-hand side and its sign. DFSPH variants may use different row scalings or boundary unknowns. The composition principle carries over with the variant's own operators. Contact weights, the fluid rows, and all contributing bodies enter the action and diagonal. The products here are products of **integrated operators**. Projection by itself calls for neither $\int_S\lVert\nabla W\rVert^2dV$ nor a second kernel derivative. [Projection composition in warpSPH](../../../warpSPH/src/warpSPH/modules/dfsph/pressureBoundaries.py) · [IISPH solver](../../../warpSPH/src/warpSPH/modules/iisph/solver.py)

## 3. Boundary force, torque and work in either scheme

Let $f_{iE}(s)$ be force **on the fluid particle per unit source volume**, including its mass and all physical coefficients. Its integral is $m_i a_{iE}$. For body centre of mass $c_b$, the reaction and its moment are

$$
F_b=-\sum_{i,E\subset b}\int_S f_{iE}(s)\,dV,\qquad
\tau_b=-\sum_{i,E\subset b}\int_S (s-c_b)\times f_{iE}(s)\,dV .
$$

In 2D the cross product gives the scalar out-of-plane torque. For central pressure forces $f_{iE}(s)\parallel y$, the extra lever $y$ vanishes in the cross product, even for a varying scalar pressure. Each torque is exactly $(x_i-c_b)\times(-m_i a_{iE})$. A normal projection or a tensor correction that rotates the force requires checking centrality again. For a noncentral force the additional integral is $-\int_S y\times f_{iE}(s)\,dV$. Even a constant-direction Morris force can need a first spatial moment. A body total loses the individual particle levers. Perform the torque contraction while they are known.

**Distributed viscous torque in 2D.** Write $\ell=x_i-c_b$ and $u_b(s)-v_i=b+B y$. For the direct viscosity law set $\textcolor{#B45471}{L}=(\textcolor{#B45471}{L_1},\textcolor{#B45471}{L_2})$ and $\textcolor{#B45471}{L_{ja}}=\textcolor{#B45471}{I_{e_j+e_a}[W_{rr}]}-(d-1)\textcolor{#8565B0}{C_{ja}}$. For each surviving index pair, an affine gradient request already supplies $\textcolor{#8565B0}{C_{ja}}$. Otherwise its $K_1$ moment is also needed in this decomposition. If $F_{b,iE}=-m_i\nu(b\textcolor{#B45471}{L_0}+B \textcolor{#B45471}{L})$ is the reaction from this pair, expansion of $y_1 f_2-y_2 f_1$ gives

$$
\tau_{b,iE}=\ell\times F_{b,iE}
-m_i\nu\left[b_2 \textcolor{#B45471}{L_1}-b_1 \textcolor{#B45471}{L_2}
+\sum_a(B_{2a}\textcolor{#B45471}{L_{1a}}-B_{1a}\textcolor{#B45471}{L_{2a}})\right].
$$

A constant wall velocity drops the last sum. For rigid rotation in 2D it becomes $\omega_b(\textcolor{#B45471}{L_{11}}+\textcolor{#B45471}{L_{22}})$, so just the trace $\textcolor{#B45471}{\int_S r^2K_\Delta\,dV}$ suffices for that part.

For a rigid body the received power is $v_b\cdot F_b+\omega_b\cdot\tau_b$ (scalar angular product in 2D). A projection delivers the reaction to the accepted pressure increment, with the same timestep or stage weight as its fluid impulse. If the body responds **inside** the projection, its pressure-induced translation and rotation must enter $D$ through the relative wall motion. A prescribed body needs only the load reporting part. [Body-load and reaction convention](../discretization-interface.md#reactions) · [Pressure contraction and physical levers](../../parked/docs/derivations/fluxbridge-pressure-contraction.md)

A continuum surface traction specified independently of particle-pair forces is a different physical input. For a wetted surface $\Gamma_b$ with outward body normal $n_b$ and fluid stress $\sigma_f$, write $t_k=(\sigma_f n_b)_k$ for traction component $k$. Its force contribution is $\int_{\Gamma_b}t_k\,dS$. Torque about body centre $c_b$ uses the surviving lever moments $\int_{\Gamma_b}(s-c_b)_j t_k\,dS$ in the cross product. Select one physical load definition when balancing fluid and solid.

## 4. Linear element fields and their loads

For an affine **source field** on the integration domain, write $a(s)=a_0+B y$ with $a_0=a(x_i)$ from that element's affine extension. Componentwise,

$$
\int_S a_k(s)W\,dV=a_{0k}\textcolor{#3979B8}{\lambda}+\sum_a B_{ka}\textcolor{#18816E}{(m_1)_a},
\qquad
\int_S a_k(s)\partial_{x_{i,j}}W\,dV
=a_{0k}\textcolor{#AD651E}{G_j}+\sum_a B_{ka}\textcolor{#8565B0}{C_{ja}}.
$$

Thus hydrostatic pressure varying in the volume, $p_b=p_c+g_p\cdot(s-x^c)$, contributes $[p_c+g_p\cdot(x_i-x^c)]\textcolor{#AD651E}{G}+\textcolor{#8565B0}{C}g_p$ before density factors. The trace and antisymmetric part of the integrated vector gradient give divergence and curl with the chosen component ordering. The first weighted gradient also has an exact boundary identity. For an affine basis $N$ on a closed volume element, the product rule and $W(h_i)=0$ give

$$
\int_S N(s)\nabla_i W\,dV
=(\nabla_s N)\textcolor{#3979B8}{\lambda}-\int_{\partial E\cap B_{h_i}(x_i)} N(s)W n_E\,dS .
$$

This explains the extra occupancy term in the linear-field gradient and retains a simple weighted arc on a disc. For a kernel Hessian request, replace $W$ by $\partial_{x_{i,j}}\partial_{x_{i,k}}W$ in the same moment definition; its trace gives the Laplacian. Derivative order and spatial field degree are independent.

**Scalar entries for field derivatives and nodal weights.** A monomial $y^\alpha$ uses $\textcolor{#3979B8}{I_\alpha[W]}$ for value and $\textcolor{#AD651E}{I_{\alpha+e_j}[K_1]}$ for gradient component $j$. For the mixed kernel Hessian the radial derivative identity gives

$$
\int_S y^\alpha\,\partial_{x_{i,j}}\partial_{x_{i,k}}W\,dV
=-\delta_{jk} \textcolor{#AD651E}{I_\alpha[K_1]}+I_{\alpha+e_j+e_k}[K_2].
$$

For each requested Hessian entry, the $K_2$ moment carries index $\alpha+e_j+e_k$. Only a diagonal entry also needs $\textcolor{#AD651E}{I_\alpha[K_1]}$, which the decomposed Laplacian of the same index shares. If the full diagonal of this weighted Hessian is already available, its trace supplies $\textcolor{#B45471}{I_\alpha[K_\Delta]}$ with no further integration.

**Shared term with projected viscosity.** Use $j$ for the output axis and $k$ for the input axis in both operators. Expanding the radial Hessian separates the two weights within $K_2$. With $\delta_{jk}=1$ for equal axes and zero otherwise,

$$
\begin{aligned}
\int_S y^\alpha\,\partial_{x_{i,j}}\partial_{x_{i,k}}W\,dV
={}&\int_S y^\alpha\frac{y_jy_k}{r^2} W_{rr}\,dV
-\underbrace{\int_S y^\alpha\frac{y_jy_k}{r^2}\frac{W_r}{r}\,dV}_{I_{\alpha+e_j+e_k}[K_P]}
-\delta_{jk}\textcolor{#AD651E}{I_\alpha[K_1]} .
\end{aligned}
$$

The underbraced integral is exactly the projected-viscosity entry. When both operators use the same kernel, monomial and integration domain, this split evaluates it once. The Hessian also needs the angular $W_{rr}$ moment and, on the diagonal, the scalar gradient-factor moment. A Hessian evaluated directly with the combined $K_2$ weight gives only the difference of the two angular moments. Applying an approach-only restriction to viscosity changes its domain and hence its integral.

For $N_A=n_A+b_A\cdot y$, the actual interpolation and gradient weights are $n_A\textcolor{#3979B8}{\lambda}+b_A\cdot \textcolor{#18816E}{m_1}$ and $n_A \textcolor{#AD651E}{G}+\textcolor{#8565B0}{C} b_A$. A product $N_A N_B$ is expanded before integration. For example its value weight is

$$
n_A n_B\textcolor{#3979B8}{\lambda}+(n_A b_B+n_B b_A)\cdot \textcolor{#18816E}{m_1}+
\sum_{j,k} b_{A,j}b_{B,k} \textcolor{#3979B8}{I_{e_j+e_k}[W]}.
$$

In a nodal basis $a(s)=\sum_A N_A(s)a_A$, a physical test load contracts the same basis, e.g. $F_A=-\sum_i\int_S N_A f_{iE}\,dV$. For P1, a linear trial field times a linear test can require **degree two**. For affine bases reproducing position, $\sum_A N_A=1$ and $\sum_A s_A N_A=s$, so consistent nodal forces reproduce both total force and its moment since the nodal loads use the same spatial measure as the force. If only a trace on an edge is supplied, an area model needs a specified continuation into the solid. A surface model instead integrates the trace against $dS$. [Field weights and units](../../parked/docs/fluxbridge-primal-matrix.md#mathematical-requests) · [Affine disc fields](../../parked/docs/derivations/fluxbridge-disc-scalar.md#linear-c2-disc-fields)

## 5. Permeable bulk material

For the linear drag law, the overlapping volume carries a symmetric positive semidefinite resistance $D_b(s)$ with units $T^{-1}$ and skeleton velocity $u_s(s)$. Let $w(s)=u_i(s)-u_s(s)$. The weighted Rayleigh dissipation potential, fluid force and tested skeleton force are

$$
\mathcal R_i=\frac{m_i}{2}\int_S W w^TD_b w\,dV,\qquad
F_i=-m_i\int_S W D_b w\,dV,\qquad
F_A^{s}=m_i\int_S W N_A D_b w\,dV.
$$

These forces follow by taking the negative velocity derivatives of the potential. Dissipation power is $2\mathcal R_i$. For a point fluid velocity $u_i(s)=v_i$ the only drag coefficients are $A_i=\int_S W D_b\,dV$ and $b_i=\int_S W D_b u_s\,dV$, giving $F_i=-m_i(A_i v_i-b_i)$. For a supplied affine fluid reconstruction $u_i(s)=v_i+L_i y$, its work-conjugate gradient load is

$$
Q_i=-m_i\int_S W(D_b w)y^T\,dV,\qquad
\mathcal P_i=F_i\cdot v_i+Q_i:L_i .
$$

**Material integrals.** Expand $w=\sum_\alpha w_\alpha y^\alpha$, $D_b=\sum_\beta D_\beta y^\beta$ and $N_A=\sum_\gamma n_{A\gamma}y^\gamma$ on each element. All material and velocity coefficients can now be applied after a common set of scalar $W$ moments:

$$
\begin{aligned}
F_i &=-m_i\sum_{\alpha,\beta}D_\beta w_\alpha \textcolor{#3979B8}{I_{\alpha+\beta}[W]},\\
F_A^s &=m_i\sum_{\alpha,\beta,\gamma}n_{A\gamma}D_\beta w_\alpha \textcolor{#3979B8}{I_{\alpha+\beta+\gamma}[W]},\\
(Q_i)_{:j}&=-m_i\sum_{\alpha,\beta}D_\beta w_\alpha \textcolor{#3979B8}{I_{\alpha+\beta+e_j}[W]},\\
2\mathcal R_i&=m_i\sum_{\alpha,\beta,\gamma}
 (w_\gamma^T D_\beta w_\alpha) \textcolor{#3979B8}{I_{\alpha+\beta+\gamma}[W]}.
\end{aligned}
$$

For constant resistance and relative velocity, force and dissipated power both use only $\textcolor{#3979B8}{\lambda}$. For constant resistance and affine $w=w_0+B y$, force uses $-m_iD_b(w_0\textcolor{#3979B8}{\lambda}+B \textcolor{#18816E}{m_1})$. A polynomial solid fraction contracts its coefficients with $\textcolor{#3979B8}{I_\alpha[W]}$ for value and $\textcolor{#AD651E}{I_{\alpha+e_j}[K_1]}$ for gradient.

The gradient load matters for rotational work and the transpose of the reconstruction. A point-only noncentral drag balances net force but can have a residual couple. In a constant-density Darcy example $D_b=\nu K^{-1}$, with permeability $K$ in $L^2$. A polynomial $K$ generally has a nonpolynomial inverse. The polynomial degree count applies to the **supplied resistance**. [Material work, nodal reactions and affine coupling](../../parked/docs/fluxbridge-operators.md#work-reaction-and-mobility) · [Porous model scope](../../parked/plan-porous-coupling.md#operator-and-material-contract)

With resistance degree $q$, relative-velocity degree $p$ and test degree $t$, the respective maximum spatial degrees are $q+p$ for net force, $q+p+t$ for nodal force, $q+p+1$ for gradient load, and $q+2p$ for dissipation. Constant resistance and skeleton need only occupancy for point drag. All-linear material, relative velocity and tests need up to cubic moments for force distribution and work. Three cubic factors can reach degree nine.

Bulk drag specifies momentum exchange. A volume-averaged porosity model additionally needs the chosen solid-fraction field and its weighting, e.g. $\int_S\phi_s W\,dV$ and $\int_S\phi_s\nabla_i W\,dV$ for smoothed fraction and gradient. If linear drag is stepped implicitly with frozen $A_i$, the point velocity response to forcing is multiplied by $B_i=(I+\Delta t A_i)^{-1}$. A projection using that update has the corresponding action $D(BP(q))$ and its matching diagonal. Porosity-dependent pressure and continuity laws also depend on the definition of fluid velocity and porosity. A thin permeable membrane instead needs a surface law for normal flux, with $j_n$ the prescribed normal flux and $N_A$ the nodal test weight in $\int_\Gamma N_A j_n\,dS$. Bulk permeability alone specifies neither that flux law nor its units of surface conductance. [Bulk and membrane distinction](../../parked/plan-porous-coupling.md#operator-and-material-contract)

## Additional complexity at fixed field degree

| Request | Exact geometric quantity or change | What increases |
| --- | --- | --- |
| Tensile shifting with solid support completion (deferred) | $\tfrac15\int_S\nabla_i(W^5)\,dV=\int_S W^4\nabla_iW\,dV$, alongside $\textcolor{#AD651E}{G}$ | Radial kernel power. The unweighted term is still spatial degree zero. |
| Barecasco coverage and count in 2D | $\int_S\nabla_i W_c\,dA$ for $W_c=3(1-r/h_i)_+/(\pi h_i^2)$, plus $\int_S 1\,dA$ and $\int_{S\cap\mathcal W}1\,dA$ for the chosen directional wedge $\mathcal W$ | Different kernel, then unweighted clipped area. |
| Separation, impact and characteristic speed | Closest point, normal, signed distance, and the maximum of the specified relative-velocity projection over occupied directions | A geometric query or extremum. A finite list of low-order moments generally cannot recover it. |
| Pointwise release or one-sided dissipation | For affine pressure $p_b$, $\int_{S\cap\{p_b>0\}}p_b\nabla_iW\,dV$; the corresponding approach restriction appears in $J_P$ | The active subdomain moves with the field. Clamping a single contact pressure keeps the original domain. |
| Higher-degree fields or constitutive laws | A product of polynomial factors of degrees $p_1,\ldots,p_k$ adds up to $\sum_j p_j$; a norm, inverse or spatially varying slip projector may cease to be polynomial | Degree, angular dependence, or a new radial/constitutive profile. |

For example, with pressure varying affinely and clipped inside the material, a variation of a constant pressure offset gives the gradient moment on the positive subdomain. A further change of the active region introduces a lower-dimensional integral. With $p_b=p_0+a\cdot y$, $a\ne0$, away from degenerate contacts,

$$
\frac{\partial}{\partial p_0}\int_S (p_b)_+\nabla_i W\,dV
=\textcolor{#AD651E}{\int_{S\cap\{p_b>0\}}\nabla_i W\,dV},\qquad
\frac{\partial}{\partial p_0}\textcolor{#AD651E}{\int_{S\cap\{p_b>0\}}\nabla_i W\,dV}
=\frac{1}{\lVert a\rVert}\int_{S\cap\{p_b=0\}}\nabla_i W\,dS .
$$

For clipped affine pressure the force uses $p_0\textcolor{#AD651E}{G}+\textcolor{#8565B0}{C}a$ evaluated on the positive-pressure subdomain. Its moving interface introduces the surface measure in the second identity. [Pressure-active domain](../../parked/docs/derivations/fluxbridge-ac-pressure-coupling.md) · [Characteristic-speed definition](../../parked/docs/fluxbridge-primal-matrix.md#mathematical-requests)

### Cone coverage and directional count

For physical distance $r=\lVert s-x_i\rVert$ and particle support radius $h_i>0$,

$$
W_c(r)=
\begin{cases}
\dfrac{3}{\pi h_i^2}\left(1-\dfrac{r}{h_i}\right), & 0\le r<h_i,\\
0, & r\ge h_i .
\end{cases}
$$

The peak is $3/(\pi h_i^2)$ and the value decreases linearly to zero at the support radius. The prefactor gives unit area integral, $2\pi\int_0^{h_i}rW_c(r)\,dr=1$. Inside the support $W_{c,r}=-3/(\pi h_i^3)$, and outside it $W_{c,r}=0$. With $y=s-x_i$, the query gradient inside is $\nabla_iW_c=3y/(\pi h_i^3r)$ for $r>0$. The centre and the support circle have zero area, so the gradient moment needs no pointwise convention there.

The coverage vector integrates this gradient on $S$. The counts use the unweighted areas of $S$ and $S\cap\mathcal W$, where $\mathcal W$ is the selected angular wedge. [Cone and sector derivation](../../parked/docs/derivations/fluxbridge-disc-scalar.md#barecasco-cone-gradient-and-sector-area)

### Particle shifting at a wall

**Shifting in the first pass.** Start the $\delta$-SPH comparison with particle shifting disabled. The existing mDBC no-penetration correction acts on relative velocity using contact geometry and has no kernel moment of its own. When explicit particle shifting is enabled, first try projecting the fluid particle's proposed displacement against the wall geometry. Both stages add **zero shifting-specific boundary moments**. Compare the first-layer spacing and wall penetration under repeated shifts. Revisit solid support completion only if a practical case shows that the projected fluid shift is inadequate. [mDBC no-penetration correction](../../../warpSPH/src/warpSPH/modules/mdbc/_warp_nopenshift.py)

**Constraining an explicit shift at a solid wall.** A fixed wall has zero artificial displacement. It can still contribute to a neighbouring fluid particle's concentration sum. The implicit shifter has wall particle rows whose right-hand side and initial guess are zeroed. An explicit fluid-only shifter can instead constrain its proposed displacement $s_0$ directly. As a precedent for tangential shifting, Sun et al. treat fluid particles closest to the solid analogously to free-surface particles in their water-entry study. [Implicit shifting rows](../../../warpSPH/src/warpSPH/modules/shifting/implicitShifting.py) · [Sun et al., section 2.2](https://iris.cnr.it/retrieve/26db5a56-4a1a-4c82-bb4a-c3d6ee3f5f7d/prod_411684-doc_184240.pdf)

For one flat wall at its current stage pose, let the unit normal $n$ point from solid into fluid and let $g\ge0$ be the current perpendicular gap. Nonpenetration of the artificial displacement $s$ requires $g+n\cdot s\ge0$. The closest admissible displacement to $s_0$ is

$$
s=s_0+\max(0,-g-n\cdot s_0)n .
$$

This keeps the tangential displacement and allows motion toward the wall up to the available gap. Tangent-only shifting, $s=s_0-(n\cdot s_0)n$, preserves the current flat-wall gap in both directions. It is a different near-wall spacing condition. On a smooth disc the normal at the closest point is radial. At a corner or between solids, an average normal can allow a shift through one face. In a fluid region bounded by intersecting planar half-spaces, each bounding face imposes its own gap inequality. For a general solid or curved wall the finite shift can instead be shortened to where its segment first enters the solid. This requires intersection with the exposed geometry and shortens the tangential motion as well.

A geometric constraint supplies admissibility of the shift. Restoring the concentration gradient lost to truncated kernel support is a separate purpose of wall neighbours. For uniformly spaced fluid beside a planar wall, the fluid-only sum can drive the first layer toward the wall even when its proposed endpoint is still admissible. The near-wall equilibrium spacing under repeated shifts is therefore a relevant comparison between these closures. The geometric condition here is a candidate for that comparison.

**Deferred alternative for shifting.** A fifth-power **wall** integral arises when the solid supplies the missing part of the Sun/Michel tensile shifting sum. For a reference value $W_0>0$ and tensile coefficient $R$ held constant on the element set, the geometric part of the shift is

$$
\int_S \left[1+R\left(\frac{W}{W_0}\right)^4\right]\nabla_i W\,dV
=\textcolor{#AD651E}{G}+\frac{R}{W_0^4}\,T,
\qquad
T=\int_S W^4\nabla_i W\,dV=\frac15\int_S\nabla_i(W^5)\,dV .
$$

If a radial kernel piece has polynomial degree $p$, its fifth power has degree $5p$ and its radial derivative has degree $5p-1$. In 2D the cubic spline pieces go from degree 3 to 15, and Wendland C2, C4 and C6 go from 5 to 25, 8 to 40 and 11 to 55. These are **radial degrees**. The spatial field weight for $T$ is the constant $1$. Each vector component comes from a single kernel gradient. [Powered kernel shapes](../../parked/docs/derivations/fluxbridge-power5-terms.md#physical-profile-and-units)

For a filled element, $W(h_i)=0$ and the divergence theorem give the same boundary reduction as for $\textcolor{#AD651E}{G}$, with the outward solid normal $n_E$:

$$
T=-\frac15\int_{\partial E\cap B_{h_i}(x_i)} W^5 n_E\,dS .
$$

The deferred wall request is the single vector $T$, with units $L^{-4d-1}$. The scheme supplies the reference normalization and the shifting coefficient. [Sun shift](../../../warpSPH/src/warpSPH/modules/shifting/delta.py) · [Michel shift](../../../warpSPH/src/warpSPH/modules/shifting/michel.py)

## Summary of the core moment integrals

### Spatial moment families

| Scalar integral on $S$ | Indices $\alpha$ for constant contact | Indices $\alpha$ for fields, material and distributed loads |
| --- | --- | --- |
| $\textcolor{#3979B8}{I_\alpha[W]=\int_S y^\alpha W\,dV}$ | $0$ for occupancy $\textcolor{#3979B8}{\lambda}$. | $e_a$ for $\textcolor{#18816E}{(m_1)_a}$, $e_a+e_b$ for affine trial and test products. Material force, nodal load, gradient load and work use the nonzero product indices through degrees $q+p$, $q+p+t$, $q+p+1$ and $q+2p$, respectively. [Section 5](#5-permeable-bulk-material) |
| $\textcolor{#AD651E}{I_\alpha[K_1]=\int_S y^\alpha(-W_r/r)\,dV}$ | $0$ for the direct Laplacian, $e_j$ for the pressure and rate component $\textcolor{#AD651E}{G_j}$. | $e_j+e_a$ for $\textcolor{#8565B0}{C_{ja}}$. For a field monomial $y^\beta$, use $\beta$ for Morris viscosity or a density difference and $\beta+e_j$ for a gradient component. |
| $\textcolor{#B45471}{I_\alpha[W_{rr}]=\int_S y^\alpha W_{rr}\,dV}$ | $0$ for the direct Laplacian, paired with $\textcolor{#AD651E}{I_0[K_1]}$. | $e_j$ for affine viscosity or constant-velocity torque, $e_j+e_a$ for affine-velocity torque. Pair with $\textcolor{#AD651E}{I_\alpha[K_1]}$ at the same index. |

### Additional moments for specific operators

| Request | Scalar integral and domain |
| --- | --- |
| Projected viscosity and shared Hessian term, axes $j,k$ | $\displaystyle\int_S y^\beta\frac{y_jy_k}{r^2}\frac{W_r}{r}\,dV$ |
| Second-derivative input to the split Hessian, axes $j,k$ | $\displaystyle\int_S y^\beta\frac{y_jy_k}{r^2}W_{rr}\,dV$ |
| Cone gradient and directional coverage in 2D | $\displaystyle\frac{3}{\pi h_i^3}\int_S\frac{y_j}{r}\,dA,\qquad\int_S 1\,dA,\qquad\int_{S\cap\mathcal W}1\,dA$ |
| Approach-only projected viscosity | $\displaystyle\int_{S\cap\{v_{ib}\cdot x_{ib}<0\}}y^\beta\frac{y_jy_k}{r^2}\frac{W_r}{r}\,dV$ |
| Positive-pressure region and moving cutoff | $\displaystyle\int_{S\cap\{p_b>0\}} y^\alpha K_1\,dV\quad(\alpha=e_j,\ e_j+e_a),\qquad\int_{S\cap\{p_b=0\}} y_jK_1\,dS$ |
| Surface traction and torque | $\displaystyle\int_{\Gamma_b}t_k\,dS,\qquad\int_{\Gamma_b}(s-c_b)_j t_k\,dS$ |
| Prescribed membrane flux | $\displaystyle\int_\Gamma N_A j_n\,dS$ |

## Special-function domains in unit support

The table gives sufficient exact endpoint functions for the radial profiles above,
including the unregularized Morris law. For 3D it distinguishes ungated bulk
moments from separately requested angular components. Geometric bounds
include every nondegenerate interaction, even when a configured case samples
a much smaller subset. The bounds describe real arithmetic. Endpoint
conditioning and bounded-cost evaluation at Core precision remain open.

| Geometry and request | Sufficient non-elementary functions |
| --- | --- |
| Triangles and directed polygon edges in 2D | None for the surveyed polynomial kernel pieces and fields, including the affine pressure and approach cuts. |
| Discs | Incomplete Legendre $F,E$, equivalently Carlson $R_F,R_D$. Whole monotone half-arcs use the complete values. |
| Tetrahedra and oriented triangle meshes | None for ordinary bulk moments, the combined Hessian, planar pressure cuts and polynomial surface traces. Separate projected and second-derivative angular moments can require the complex dilogarithm $\operatorname{Li}_2$. |
| Ungated infinite cylinders | Complete $K,E,\Pi$ as needed and one physical real $F_3$ value per knot for ordinary kernel moments off axis. Separate angular tensors can require two additional $F_3$ values. |
| Finite cylinders with fixed caps, ungated bulk | Algebraic Euler integrals and their first logarithmic derivatives give a common reference basis for every surveyed spatial index. They can be expressed with Lauricella $F_D$ and first parameter derivatives. Simpler cap and axial components use elementary or ordinary elliptic integrals. A bounded-cost general Warp evaluator remains open. [Reduction and evaluated component inventory](capped-flux-euler-export.md) |

### Local frames

For a primitive origin $o$, choose an orthonormal, orientation-preserving
frame $Q$. Transform the query and source by $q=Q^\mathsf T(x_i-o)/h$ and
$s'=Q^\mathsf T(s-o)/h$. The query-centred argument is then $\xi=s'-q$.
Use the same periodic chart for these vectors and the physical lever.
Integrate in the rotated frame and restore the moment's tensor orientation
and [physical units](#evaluate-the-moments-at-unit-support).

- For an oriented edge, put its first vertex at the origin and the second
  at $(\ell,0)$ with $\ell>0$. A triangle's last vertex lies in the same
  plane. The edge integrals need only the query's signed height and the
  interval relative to its perpendicular foot. On an edge clipped to
  knot $H$ these are $d_e,t$ with $d_e^2+t^2\le H^2\le1$.
- Put a face's first vertex at the origin, the next on the positive
  $x$-axis and the face in $z=0$, with the oriented normal fixing the frame.
  For a tetrahedron the fourth vertex lies off that plane. In the
  query-centred face-to-edge reduction the inputs are signed face height
  $a_f$, signed in-face edge offset $w$ and endpoints $t_0,t_1$ measured
  from the projected foot. There $r^2=a_f^2+w^2+t^2$. On clipped pieces
  $r\le H$. The whole-face exterior tail can extend beyond unit support
  and uses elementary endpoints.
- Put a disc centre at the origin and the query at $(d,0)$. For a cylinder,
  align its axis with $z$, put the origin at the query's axial projection,
  and put the query at $(d,0,0)$. The radius is $R>0$. Any cap height $c$
  is now signed relative to the query. Rotating or reflecting the local
  integration variables to use the equivalent query-centred formulas does
  not change the scalar endpoint arguments.

For either circular geometry, all lengths hereafter are in support units.
Let $a=(d-R)^2$, $b=(d+R)^2$, $\Delta=b-a=4dR$, and $s=H^2$ for a knot
$0<H\le1$. Squared transverse distance on the side is
$u=a+\Delta\sin^2(\phi/2)$. A positive-length side interval requires
$a<s$ and, off axis, has $a\le u\le\min(b,s)$. The sign of $d-R$ still
determines the query's solid-side relation and some physical coefficients.
The bound $|d-R|<H$ on side interactions puts no upper bound on $d+R$.

### Disc elliptic inputs

For $0<a<b$, at a retained side endpoint $u$ the Legendre parameter and
amplitude are $m=\Delta/b=1-a/b\in(0,1)$ and
$\psi=\arcsin\sqrt{(b-u)/\Delta}\in[0,\pi/2]$. The squared modulus is $m$.
The $R_F,R_D$ arguments are $(X,Y,1)$ with

$$
 X=\frac{u-a}{\Delta},\qquad
 Y=\frac{u}{b}=(1-m)+mX,\qquad 0\le X\le Y\le1,\quad Y>0 .
$$

Thus only two ratios are needed, with $X$ set by each endpoint. A knot or
field gate can shorten the interval while leaving the same $m$. Exact
concentric and on-contour cases use elementary limits. The double-zero
corner $X=Y=0$ is the singular bare first-kind endpoint as $a\to0$.
Combine the physical terms before taking that limit. The approved live
disc gradient uses a different model on $R\ge2$ in these units.
[Disc endpoint reduction](disc-moments.md#3-two-non-elementary-endpoint-values) · [Carlson forms](https://dlmf.nist.gov/19.25#i)

### Dilogarithm inputs for planar faces

For the exceptional split tensor, let $W_e=|w|>0$,
$B=\sqrt{a_f^2+W_e^2}$, $\theta=\arctan(t/W_e)$ and
$\rho=(B-W_e)/(B+W_e)$. With $L(z)=\operatorname{Li}_2(z)$, the planar
logarithmic edge term has the primitive

$$
\operatorname{sgn}(w)
\left[
 \theta\log(B+W_e)
-\frac12\operatorname{Im}
 \bigl(L(-\rho e^{2i\theta})-L(-e^{2i\theta})\bigr)
\right].
$$

Indeed, $dt/(t^2+W_e^2)=d\theta/W_e$ and
$a_f^2+W_e^2+t^2=(B^2\cos^2\theta+W_e^2\sin^2\theta)/\cos^2\theta$.
For $A,B'>0$, factor $A^2\cos^2\theta+B'^2\sin^2\theta$ as the
squared modulus of $(A+B')(1+\rho' e^{2i\theta})/2$, where
$\rho'=(A-B')/(A+B')$. Differentiation of $L$ integrates the two log
moduli. The only function arguments are $-\rho e^{2i\theta}$ and
$-e^{2i\theta}$, with $0\le\rho<1$ and $|\theta|<\pi/2$ for finite $t$.
Both lie in the closed unit disk, with $1$ reached in the limit. The
support bound permits $\rho\to1$ and $|\theta|\to\pi/2$ as $w\to0$.
Use the oriented flux limit for an edge through the projected foot.
[Planar resonance and its cancellation in the Hessian](polyhedral-moments.md#one-face-integral-including-the-exceptional-radial-power) · [Dilogarithm definition](https://dlmf.nist.gov/25.12#i)

### Infinite-cylinder inputs

For $0<a<\min(b,s)$ let $U=\min(b,s)$, $v=U-a$, $w_+=\max(b,s)-a$.
The complete elliptic parameter is $m=v/w_+\in(0,1]$ and the third-kind
characteristic is $n=-v/a\in(-\infty,0)$. They are independent away
from tangency. Put $r_*=a/U=1/(1-n)\in(0,1)$. The $K,E$ seeds take
Carlson arguments $(0,1-m,1)$. In the $\Pi$ seed, homogeneity of $R_J$
maps $(0,1-m,1,1-n)$ to $(0,r_*(1-m),r_*,1)$. The complete $K$ and
$\Pi$ seeds diverge at $s=b$ with $a>0$. Take tangency limits on the
assembled physical combinations. [Complete endpoint formulas](infinite-cylinder-endpoints.md#1-the-three-ordinary-values-are-complete) · [Legendre and Carlson conversions](https://dlmf.nist.gov/19.25#i)

The Appell calls have only three parameter tuples. In
$F_3(1/2,p;\nu,1;2;x,y)$ the pairs $(\nu,p)$ are
$(1/2,1/2)$ for the log weight and $(1/2,1),(-1/2,1)$ for the two
additional angular values. The geometry maps to $x=(s-a)/\Delta$ and
$y=1-a/s$:

| Side arc | Two independent ratios | Physical Appell arguments |
| --- | --- | --- |
| Clipped by the knot, $a<s<b$ | $x,y\in(0,1)$ | $(x,y)$ inside the series domain. Both coordinates can approach 1. |
| Far tangency, $s=b$ | $y=1-a/b\in(0,1)$ | $(1,y)$ by continuity. |
| Whole ring, $s>b$ | $q=b/s\in(0,1)$ and $\lambda=a/b\in(0,1)$ | $x=(1-q\lambda)/(q(1-\lambda))>1$, $y=1-q\lambda\in(0,1)$. Use the real part of the analytic continuation across $x=1$. |

In the whole-ring regime $x$ has no finite upper bound. For example,
shrinking $d,R$ together with the knot fixed and $d/R\ne1$ fixed drives
$x\to\infty$. For fixed geometry both arguments follow
$y=x/(a/\Delta+x)$. The cut is a physical endpoint change at the far
side of the cylinder, so the ordinary double series cannot cover the
whole geometry.

The weighted integrals themselves admit a real formulation on the bounded
ratios in the table. In the clipped regime use $u=a+(s-a)z$, $0\le z\le1$,
so that $u/s=1-y+yz$ and
$du/\sqrt{(u-a)(b-u)}=\sqrt{x}\,dz/\sqrt{z(1-xz)}$.
For the whole ring take $u=a+\Delta z$. Then
$u/s=q[\lambda+(1-\lambda)z]$ and the measure is
$dz/\sqrt{z(1-z)}$. In both coordinates the log and angle weights are
$\operatorname{atanh}\sqrt{1-u/s}$ and $\arcsin\sqrt{1-u/s}$, respectively.
The latter includes $u^{j-1/2}$ for angular moment $\mathcal T_j$.
This specifies the real branch with two bounded geometric inputs in
each regime. A bounded-cost endpoint evaluator for the full domain
remains open. [Physical Appell continuation](infinite-cylinder-endpoints.md#2-all-three-weighted-values-in-terms-of-appell-f3) · [Appell series domain](https://dlmf.nist.gov/16.13.E3) · [Published continuations](https://arxiv.org/abs/2403.02237)

On axis the physical moments are elementary. On the side ($a=0$), the
physical angular terms reduce to ordinary elliptics. The log weight has
a $_3F_2(1/2,1/2,1/2;1,3/2;s/b)$ form for $s<b$ and a
$_4F_3(1,1,3/2,3/2;2,2,2;b/s)$ form plus elementary terms for $s>b$.
At $s=b$ the log weight is $4\operatorname{Im}\operatorname{Li}_2(i\tau)$
with $\tau=\sqrt{\min(d,R)/\max(d,R)}\in(0,1]$, giving $4$ times Catalan's
constant at $a=0$. At $s=b,\ a>0$ Gauss summation of the first Appell
index gives the single-variable alternative
$_3F_2(p,1,3/2-\nu;3/2,2-\nu;y)$ times a constant depending on $\nu$.
[Exact limits](infinite-cylinder-endpoints.md#4-exact-simplifications-on-the-side-and-at-tangency) · [Maple tangency checks](../../maple/35_infinite_cylinder_endpoints.mpl)

### Fixed cylinder caps and other cuts

A cap cutting the knot ball has $|c|<H$ and projected squared radius
$H^2-c^2$. For the finite-height elliptic differentials, set
$\phi=\arcsin\sqrt{(b-u)/\Delta}$. The curve $(u-a)(b-u)(u+c^2)$
gives $F,E$ with parameter $m=\Delta/(b+c^2)$ and $\Pi$ with
characteristic $n=\Delta/b$. For generic $a>0,\ c\ne0$,
$0<m<n<1$ and $\phi\in[0,\pi/2]$. The four symmetric arguments are
$(\cos^2\phi,1-m\sin^2\phi,1,1-n\sin^2\phi)$, all in $[0,1]$.
The $c=0$ cubic instead has its zero at a branch root.

The cap logarithmic integrals involving $\log(u+c^2)$ also reduce to
dilogarithms in the unit disk. With $t=\sqrt{(u-a)/(b-u)}$, their
measures are $2dt/(1+t^2)$ and $2dt/(a+bt^2)$. Use $\theta=\arctan t$
for the first and $\theta=\arctan(\sqrt{b/a}\,t)$ for the second.
The first gives $u+c^2=(a+c^2)\cos^2\theta+(b+c^2)\sin^2\theta$.
The second gives

$$
 u+c^2=\frac{(a+c^2)\cos^2\theta+(a/b)(b+c^2)\sin^2\theta}
 {\cos^2\theta+(a/b)\sin^2\theta}.
$$

The log factorization above therefore gives arguments
$-\rho' e^{2i\theta}$ with $|\rho'|<1$ and $0\le\theta\le\pi/2$.

The remaining fixed-height weights use $\lambda=a/b$, the signed cap
ratio $c/\sqrt{b+c^2}\in(-1,1)$ and two retained interval endpoints
$(u-a)/\Delta\in[0,1]$. For a cutting pressure plane $p_0+g_u\cdot\xi=0$
with $g_u=hg\ne0$, the unit normal and offset $-p_0/\|g_u\|$ suffice.
The offset lies in $[-1,1]$ when the plane meets support. For an affine
approach cut $b_v\cdot\xi-\xi^\mathsf TS\xi>0$ one can divide
$(b_v,S)$ by $\sqrt{\|b_v\|^2+\|S\|_F^2}$ when nonzero. The retained
radial endpoints are in $[0,1]$ even when the unclipped quotient
$(b_v\cdot e)/(e^\mathsf TSe)$ is unbounded. Circular directional
cuts use a unit axis and a half-angle in $[0,\pi]$.

The endpoint basis remains open for the fixed-height weights on
shortened arcs, the general 3D affine approach cut, circular directional
cuts on planar volumes, and oblique cylinder cuts. [Cap and cut reductions](capped-cylinder-and-one-sided-moments.md#2-both-caps-the-side-and-a-moving-pressure-plane) · [Planar-solid cut reductions](polyhedral-moments.md#operators-domains-and-measures)

### Hypergeometric alternatives

Gauss $_2F_1$ represents $2K(m)/\pi$ and $2E(m)/\pi$ with fixed tuples
$(1/2,\pm1/2;1)$ and real $m\in[0,1)$ for generic complete seeds. The
near-endpoint behavior at $m=1$ still applies. Incomplete $F,E$ also
have Appell representations
$\sin\psi\,F_1(1/2;1/2,\pm1/2;3/2;z,mz)$ for $z=\sin^2\psi$.
The arguments obey $0\le mz\le z\le1$. These forms supply the same
elliptic values as Carlson's integrals.

The [standalone Warp Gauss evaluator](gauss-hypergeometric.md)
also supports bounded charts for general real parameters. Its
coverage and accuracy are tracked separately.

Gauss $_2F_1$ also represents elementary straight-edge remainders.
For those remainders the geometric argument is
$v=t^2/(d_e^2+t^2)\in[0,1)$ at nonzero height. The
archived fraction's grazing subdomain $|d_e|\ge H/2$ gives $v\le3/4$.
For an archived layer with tail starting at degree $k$, the two
tuples are $(1,k+1/2;k+3/2)$ and $(1,k+1;k+3/2)$. An incomplete beta
description has the same input dependence.

The archived Wendland6 interval diagnostic uses
$F_1(k+1;13,1;28;X,Y)$ for $k=0,\ldots,26$. On a reflected positive
interval let $e_f=r_f+t_f$, $e_n=r_n+t_n$, $D=e_f-e_n$, and
$\eta=|d_e|/e_f$. Then $X=D/e_f\in(0,1-\eta]$ and
$Y=X/(1+i\eta)$ with $0<\eta<1$. The complex argument satisfies
$|Y|\le X<1$. These Gauss and Appell forms provide analytic diagnostic
representations for elementary integrals. They add no required
function family for the ordinary straight-edge inventory.
[Gauss and elliptic identities](https://dlmf.nist.gov/19.5) · [Appell integral representation](https://dlmf.nist.gov/16.15.E1) · [Straight-edge diagnostic](triangle-polygon-moments.md#direct-special-function-evaluation-on-a-finite-interval) · [Archived fraction bounds](../../results/consistency-audit/history/integral-work-plan.md#runtime-evaluation-and-cost)
