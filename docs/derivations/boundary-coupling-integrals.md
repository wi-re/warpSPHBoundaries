# Exact integrals for particle–boundary coupling

A constant contact pressure, a linear wall field and a porous material weight the same particle support in different ways. This note gives the continuum integral for each request and shows how it follows from the consuming operator. The five sections describe mathematical requirements. In WCSPH, region 13 currently returns the element continuity rate as a read-only comparison. Other equations below describe their stated closures, including research targets. [Continuity implementation](../../../warpSPH/src/warpSPH/modules/momentum/elementWall.py) · [Disc continuity derivation](circle-boundary.md) · [Historical inventory of consumer terms and units](../../parked/docs/fluxbridge-primal-matrix.md#mathematical-requests)

| Coupling question | Least geometry required under the stated assumptions |
| --- | --- |
| WCSPH contact pressure and rigid continuity | Zeroth spatial moment of the kernel gradient and the zeroth kernel value moment for summation density. |
| Projection with contact pressure | The same moments, plus a discrete pressure map at the contact and the composition with the fluid operator. |
| Force and torque | The fluid force with the opposite sign, plus a first lever moment when the pair force is noncentral. |
| Linear boundary field | First spatial moments for a forward evaluation and up to second degree for a linear field tested against a linear basis. |
| Permeable material | Degree zero suffices for uniform point drag. Spatially varying resistance, relative velocity and test fields contribute their degrees to the product. |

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

For a multi-index $\alpha$, define $y^\alpha=\prod_a y_a^{\alpha_a}$. The ordinary moments and their kernel derivatives are

$$
M_{\alpha,\beta}[W]=\int_S y^\alpha\,\partial_{x_i}^{\beta}W_{h_i}(\lVert x_i-s\rVert)\,dV,
\qquad [M_{\alpha,\beta}]=L^{|\alpha|-|\beta|}.
$$

Only the kernel is differentiated inside this definition. Differentiating a complete query-centred moment would also differentiate $y^\alpha$. The same definition with a measure of dimension $m$ has units $L^{|\alpha|-|\beta|+m-d}$. We use the following contractions, with the gradient index first in $C$.

$$
\lambda=\int_S W\,dV,\qquad G=\int_S\nabla_i W\,dV,\qquad
m_1=\int_S y W\,dV,\qquad C=\int_S (\nabla_i W)y^T\,dV.
$$

**Specialization to a disc.** These volume equations specify exact circle integrals even for terms which have no simple normal-flux reduction. For a disc of centre $c$ and radius $R$, set $D=\lVert c-x_i\rVert$. Use polar directions $e_\theta$ about the query, with angle zero toward $c$. At shell radius $t$ the condition $\lVert x_i+t e_\theta-c\rVert\le R$ gives the angular set $\Theta(t)$. For $Dt>0$, put $z=(D^2+t^2-R^2)/(2Dt)$. The shell is full for $z\le-1$, empty up to measure zero for $z\ge1$, and otherwise spans $[-\arccos z,\arccos z]$. At $D=0$, shells up to $R$ are full. Thus every bulk integrand $F$ below has the exact target

$$
\int_S F(s)\,dA
=\int_0^{h_i}t\int_{\Theta(t)}F(x_i+t e_\theta)\,d\theta\,dt .
$$

For a radial weight times a Cartesian monomial, the inner integral is a trigonometric moment. A kernel knot separates radial pieces. A wedge or pressure cutoff further restricts the integration set. This identity defines the integral independently of any choice of analytic evaluator. [Disc occupancy and moment geometry](../../parked/docs/derivations/fluxbridge-disc-scalar.md)

## 1. WCSPH with contact pressure held constant on each element set

**Density, continuity and pressure.** Summation density weights occupied volume by the source density $\rho_b$. Difference-form continuity weights the relative velocity by the query gradient. The pressure pair operator multiplies that gradient by its selected scalar coefficient $\Pi_{iE}$, here including the acceleration's density factors:

$$
\begin{aligned}
\rho_i^{\rm wall}&=\sum_E\int_S \rho_b(s)W\,dV,\\
\dot\rho_i^{\rm wall}&=\rho_i\sum_E\int_S(v_i-u_b(s))\cdot\nabla_iW\,dV,\\
a_i^p&=-\sum_E\Pi_{iE}G_{iE}.
\end{aligned}
$$

A constant source density gives $\rho_b\lambda$. For the pressure-sum branch with geometric volume, $\Pi_{iE}=(p_i+p_{iE}^{c})/\rho_i$; the difference branch uses $(p_{iE}^{c}-p_i)/\rho_i$. Here $p_{iE}^{c}$ is the pressure evaluated at the contact for this query and set. A hydrostatic correction evaluated **at the contact** also belongs in this scalar. A hydrostatic field varying throughout $S$ needs section 4. Apply each coefficient before summing sets with different pressures. [Density operator](../../../warpSPH/src/warpSPH/modules/density/density.py) · [WCSPH pressure branches](../../../warpSPH/src/warpSPH/modules/pressure/_warp_surfaceAware.py) · [WCSPH stages](../../../warpSPH/src/warpSPH/schemes/weaklyCompressible/deltaSPH.py)

For rigid motion $u_b(s)=u_b(x_i)+\Omega_b y$ with $\Omega_b^T=-\Omega_b$, $(\Omega_b y)\cdot y=0$ pointwise. Consequently the rigid continuity term is $\rho_i(v_i-u_b(x_i))\cdot G_{iE}$. The divergence theorem gives the exact gradient for any closed solid, with $n_E$ outward from the solid and $W(h_i)=0$:

$$
G_{iE}=-\int_{\partial E\cap B_{h_i}(x_i)} W n_E\,dS .
$$

For one circular boundary this is the normal-weighted arc in the continuity derivation. An oriented edge may supply one piece of this boundary integral. Interior faces cancel for a common coefficient. A piecewise field with a jump retains the two traces. [Continuity equation and geometry convention](../discretization-interface.md) · [Maple derivation](../../maple/27_continuity_wall.mpl)

### Initial viscosity basis: the direct kernel Laplacian

Consider constant kinematic viscosity $\nu$ and a contact model that supplies a velocity $u^*_{iE}$ held constant over the element set for this particle. This may be a prescribed or reflected velocity according to the wall law. The direct wall diffusion model needs one scalar per interaction,

$$
L_0=\int_S\Delta_i W\,dV
=\int_{\partial E\cap B_{h_i}(x_i)}\partial_{n_E}^{(s)} W\,dS,\qquad
a_{iE}^{\nu}=\nu(u^*_{iE}-v_i)L_0 .
$$

Here $\partial_{n_E}^{(s)} W=(W_r/r)y\cdot n_E$ is the outward **source** normal derivative. The flux identity follows from $\Delta_i W=\Delta_s W$ and $W_r(h_i)=0$. It applies on disc arcs and straight edges. The geometry supplies a scalar with units $L^{-2}$, shared by all velocity components. WCSPH and a projection scheme can use the same term in their viscous acceleration.

If the velocity varies across the element or the consumer requests distributed torque, the same profile supplies the weighted terms. For a polynomial weight $P(y)$, Green's second identity gives

$$
\int_S P\Delta_i W\,dV
=\int_{\partial E\cap B_{h_i}(x_i)}
  (P\partial_{n_E}^{(s)}W-W\partial_{n_E}P)\,dS
 +\int_S W\Delta_s P\,dV .
$$

An affine velocity $u_b(s)=u_b(x_i)+B y$ adds $B\int_S y\Delta_iW\,dV$ to the constant-velocity contraction before multiplying by $\nu$. This includes rigid rotation. Net force follows from particle mass times acceleration. Distributed torque adds one lever factor as in section 3, so its degree is one for constant velocity and up to two for affine velocity. For a quadratic weight $\Delta_s P$ is constant and the remaining volume term uses the ordinary occupancy $\lambda$.

### When the fluid's pair law must be reproduced

The direct wall term is a choice of viscosity model. Coupling it to fluid particles that use Morris or projected diffusion gives a mixed discretization. A linear Couette profile provides two separate checks on that choice: the assembled viscous acceleration vanishes and the wall shear is finite. The following profiles apply when the wall must reproduce the corresponding fluid pair law. For $v_{ib}=v_i-u_b(s)$ and $x_{ib}=x_i-s=-y$, the geometric integrals in the Morris and projected velocity-diffusion laws are respectively

$$
\begin{aligned}
J_M&=\int_S \frac{rW_r}{r^2+0.0025h_i^2}\,v_{ib}\,dV,\\
J_P&=\int_S \frac{v_{ib}\cdot x_{ib}}{r^2+\epsilon h_i^2}\,\nabla_iW\,dV
=\int_S\frac{W_r}{r(r^2+\epsilon h_i^2)}yy^T v_{ib}\,dV.
\end{aligned}
$$

The sampled projected branch uses $\epsilon=10^{-14}$. The continuum projected profile with $\epsilon=0$ has tensor weight $(W_r/r)\hat y\hat y^T$. Keep the selected denominator when matching a particular operator. With constant material data the viscosity and density factors multiply these integrals. An approach-only switch restricts $J_P$ to $v_{ib}\cdot x_{ib}<0$. A fixed-normal quadratic wall extension adds weights $1,\ell,\ell^2$ with $\ell=\ell_0+n\cdot y$. Morris then needs spatial degrees through two. The projected tensor already contains two factors of $y$ and needs degrees through four against its scalar profile. [Velocity diffusion pair law](../../../warpSPH/src/warpSPH/modules/deltaSPH/_warp_viscosityDelta.py) · [Morris moments](../../parked/docs/derivations/fluxbridge-morris-viscosity.md) · [Projected moments](../../parked/docs/derivations/fluxbridge-alpha-viscosity.md) · [Mirror Laplacian](../../parked/docs/derivations/laplacian-wall.md)

### Density diffusion

For the gradient-corrected delta-SPH density diffusion branch, let $f_i,f_b$ be the diffused scalar and $g_i,g_b$ its reconstructed gradients. Before the scheme's diffusivity multiplier the solid contribution is

$$
J_\delta=\int_S\left[-(g_i+g_b(s))+
\frac{2(f_b(s)-f_i)y}{(r+10^{-14}h_i)^2}\right]\cdot\nabla_i W\,dV .
$$

Density-only and gradient-only variants retain the corresponding summand. A first-order gradient reconstruction uses $C$ and $\int_S(f_b(s)-f_i)\nabla_iW\,dV$ along with the fluid sums before applying the reconstruction matrix. Ghost or contact interpolation to supply $f_b,g_b,u_b$ is a separate fluid-neighbour operation at the sample location. [Density diffusion pair law](../../../warpSPH/src/warpSPH/modules/deltaSPH/_warp_densityDelta.py) · [Density-gradient reconstruction](../../../warpSPH/src/warpSPH/modules/density/gradRhoL.py) · [mDBC ghost reconstruction](../../../warpSPH/src/warpSPH/modules/mdbc/densityBand.py)

## 2. Pressure projection with a contact closure

For IISPH write $q_i=p_i/\rho_0$ and $d_i=\rho_i/\rho_0$. For a fixed wall, the sampled rest-volume equations translate into the following wall parts of the pressure acceleration $P$ and normalized density-rate operator $D$. Here $G_{iE}$ carries the same rest-volume weight as the sampled wall gradient:

$$
P_w(q)_i=-\sum_E\left(\frac{q_i}{d_i^2}+q^c_{iE}\right)G_{iE},
\qquad D_w(v)_i=\sum_E v_i\cdot G_{iE}.
$$

A prescribed rigid velocity supplies the known relative-velocity correction $-\sum_E u_b(x_i)\cdot G_{iE}$ to the predictor's rate. For contact Shepard interpolation, let $x^c_{iE}$ be the contact, $V_j^0$ the fluid rest volume and $W_{cj}$ the kernel at the contact and fluid source. For a supported contact with positive denominator,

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

For a rigid body the received power is $v_b\cdot F_b+\omega_b\cdot\tau_b$ (scalar angular product in 2D). A projection delivers the reaction to the accepted pressure increment, with the same timestep or stage weight as its fluid impulse. If the body responds **inside** the projection, its pressure-induced translation and rotation must enter $D$ through the relative wall motion. A prescribed body needs only the load reporting part. [Body-load and reaction convention](../discretization-interface.md#reactions) · [Pressure contraction and physical levers](../../parked/docs/derivations/fluxbridge-pressure-contraction.md)

A continuum surface traction specified independently of particle-pair forces is a different physical input. With $n_b$ outward from the solid and fluid stress $\sigma_f$, its load on a wetted boundary $\Gamma_b$ is $\int_{\Gamma_b}\sigma_f n_b\,dS$, and its torque uses the same surface integrand times the lever. Select one physical load definition when balancing fluid and solid.

## 4. Linear element fields and their loads

For an affine **source field** on the integration domain, write $a(s)=a_0+B y$ with $a_0=a(x_i)$ from that element's affine extension. Componentwise,

$$
\int_S a_k(s)W\,dV=a_{0k}\lambda+\sum_a B_{ka}(m_1)_a,
\qquad
\int_S a_k(s)\partial_{x_{i,j}}W\,dV
=a_{0k}G_j+\sum_a B_{ka}C_{ja}.
$$

Thus hydrostatic pressure varying in the volume, $p_b=p_c+g_p\cdot(s-x^c)$, contributes $[p_c+g_p\cdot(x_i-x^c)]G+Cg_p$ before density factors. The trace and antisymmetric part of the integrated vector gradient give divergence and curl with the chosen component ordering. The first weighted gradient also has an exact boundary identity. For an affine basis $N$ on a closed volume element, the product rule and $W(h_i)=0$ give

$$
\int_S N(s)\nabla_i W\,dV
=(\nabla_s N)\lambda-\int_{\partial E\cap B_{h_i}(x_i)} N(s)W n_E\,dS .
$$

This explains the extra occupancy term in the linear-field gradient and retains a simple weighted arc on a disc. For a kernel Hessian request, replace $W$ by $\partial_{x_{i,j}}\partial_{x_{i,k}}W$ in the same moment definition; its trace gives the Laplacian. Derivative order and spatial field degree are independent.

In a nodal basis $a(s)=\sum_A N_A(s)a_A$, each interpolation weight is $w_A=\int_S N_A W\,dV$ and each gradient weight is $g_A=\int_S N_A\nabla_iW\,dV$. A physical test load contracts the same basis, e.g. $F_A=-\sum_i\int_S N_A f_{iE}\,dV$. For P1, a linear trial field times a linear test can require **degree two**. For affine bases reproducing position, $\sum_A N_A=1$ and $\sum_A s_A N_A=s$, so consistent nodal forces reproduce both total force and its moment since the nodal loads use the same spatial measure as the force. If only a trace on an edge is supplied, an area model needs a specified continuation into the solid. A surface model instead integrates the trace against $dS$. [Field weights and units](../../parked/docs/fluxbridge-primal-matrix.md#mathematical-requests) · [Affine disc fields](../../parked/docs/derivations/fluxbridge-disc-scalar.md#linear-c2-disc-fields)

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

The gradient load matters for rotational work and the transpose of the reconstruction. A point-only noncentral drag balances net force but can have a residual couple. In a constant-density Darcy example $D_b=\nu K^{-1}$, with permeability $K$ in $L^2$. A polynomial $K$ generally has a nonpolynomial inverse. The polynomial degree count applies to the **supplied resistance**. [Material work, nodal reactions and affine coupling](../../parked/docs/fluxbridge-operators.md#work-reaction-and-mobility) · [Porous model scope](../../parked/plan-porous-coupling.md#operator-and-material-contract)

With resistance degree $q$, relative-velocity degree $p$ and test degree $t$, the respective maximum spatial degrees are $q+p$ for net force, $q+p+t$ for nodal force, $q+p+1$ for gradient load, and $q+2p$ for dissipation. Constant resistance and skeleton need only occupancy for point drag. All-linear material, relative velocity and tests need up to cubic moments for force distribution and work. Three cubic factors can reach degree nine.

Bulk drag specifies momentum exchange. A volume-averaged porosity model additionally needs the chosen solid-fraction field and its weighting, e.g. $\int_S\phi_s W\,dV$ and $\int_S\phi_s\nabla_i W\,dV$ for smoothed fraction and gradient. If linear drag is stepped implicitly with frozen $A_i$, the point velocity response to forcing is multiplied by $B_i=(I+\Delta t A_i)^{-1}$. A projection using that update has the corresponding action $D(BP(q))$ and its matching diagonal. Porosity-dependent pressure and continuity laws also depend on the definition of fluid velocity and porosity. A thin permeable membrane instead needs a surface law for normal flux, for example a supplied $j_n$ in $\int_\Gamma N_A j_n\,dS$. Bulk permeability alone specifies neither that flux law nor its units of surface conductance. [Bulk and membrane distinction](../../parked/plan-porous-coupling.md#operator-and-material-contract)

## Additional complexity at fixed field degree

| Request | Exact geometric quantity or change | What increases |
| --- | --- | --- |
| Sun/Michel tensile shifting | $\tfrac15\int_S\nabla_i(W^5)\,dV=\int_S W^4\nabla_iW\,dV$, alongside $G$ | Radial kernel power. The unweighted term is still spatial degree zero. |
| Barecasco coverage and count in 2D | $\int_S\nabla_i W_c\,dA$ for $W_c=3(1-r/h_i)_+/(\pi h_i^2)$, plus $\int_S 1\,dA$ and $\int_{S\cap\mathcal W}1\,dA$ for the chosen directional wedge $\mathcal W$ | Different kernel, then unweighted clipped area. |
| Separation, impact and characteristic speed | Closest point, normal, signed distance, and the maximum of the specified relative-velocity projection over occupied directions | A geometric query or extremum. A finite list of low-order moments generally cannot recover it. |
| Pointwise release or one-sided dissipation | For affine pressure $p_b$, $\int_{S\cap\{p_b>0\}}p_b\nabla_iW\,dV$; the corresponding approach restriction appears in $J_P$ | The active subdomain moves with the field. Clamping a single contact pressure keeps the original domain. |
| Higher-degree fields or constitutive laws | A product of polynomial factors of degrees $p_1,\ldots,p_k$ adds up to $\sum_j p_j$; a norm, inverse or spatially varying slip projector may cease to be polynomial | Degree, angular dependence, or a new radial/constitutive profile. |

For example, with pressure varying affinely and clipped inside the material, a variation of a constant pressure offset gives the gradient moment on the positive subdomain. A further change of the active region introduces a lower-dimensional integral. With $p_b=p_0+a\cdot y$, $a\ne0$, away from degenerate contacts,

$$
\frac{\partial}{\partial p_0}\int_S (p_b)_+\nabla_i W\,dV
=\int_{S\cap\{p_b>0\}}\nabla_i W\,dV,\qquad
\frac{\partial}{\partial p_0}\int_{S\cap\{p_b>0\}}\nabla_i W\,dV
=\frac{1}{\lVert a\rVert}\int_{S\cap\{p_b=0\}}\nabla_i W\,dS .
$$

This extension belongs to a pressure-dependent constitutive law. Constant contact pressure in sections 1 and 2 has no internal pressure interface. The fifth-power gradient has units $L^{-4d-1}$ in bulk. Thresholds, reference-kernel normalizations and particle shifting coefficients belong to the consuming scheme. Taken together, the five coupling problems are a useful physical split. The quantities that govern integration difficulty are the **measure and domain, radial profile, spatial degree, and kernel derivative order**. Solver composition can increase coupling between particles and bodies while leaving all four unchanged. [Shifting pair equation](../../../warpSPH/src/warpSPH/modules/shifting/delta.py) · [Cone and sector derivation](../../parked/docs/derivations/fluxbridge-disc-scalar.md#barecasco-cone-gradient-and-sector-area) · [Characteristic-speed definition](../../parked/docs/fluxbridge-primal-matrix.md#mathematical-requests) · [Pressure-active domain](../../parked/docs/derivations/fluxbridge-ac-pressure-coupling.md)
