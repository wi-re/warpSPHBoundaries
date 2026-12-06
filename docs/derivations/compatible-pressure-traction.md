# Pressure consistency and physical wall traction

A solid sees pressure on its **wetted surface**. A fluid particle sees the **divergence of pressure stress**. A constant pressure can therefore push on a floor while every particle has zero pressure acceleration. The discrete relation connecting those observations is integration by parts. This note derives a candidate for the pressure and continuity terms at one frozen stage. It gives an existence test before any choice of solver or implementation.

## Findings from the literature

| Question | What the primary sources establish | Consequence for this representation |
| --- | --- | --- |
| What does an exact boundary integral buy? | Macià et al. analyze consistency of the boundary-integral approximation. Boregowda and Liu distinguish kernel consistency from particle consistency. Degand et al. separately vary particle and face resolution on a half-plane, including disorder. Their conference study finds that particle error dominates once faces are sufficiently well resolved. | Exact integration removes one error term. The discrete fluid measure and its derivative still enter the same balance. [Macià et al.](https://academic.oup.com/ptp/article/128/3/439/1841294) · [Boregowda and Liu](https://www.sciencedirect.com/science/article/abs/pii/S0378475423001234) · [Degand et al., §§II–III](https://spheric2025.upc.edu/wp-content/uploads/2025/06/Book_of_ABSTRACTS_SPHERIC2025.pdf#page=143) |
| How do wall placement and wall state enter? | Ferrand assigns boundary vertices volume. Mayrhofer includes those vertices in the fluid sum and identifies a near-wall discrete adjointness defect. Chiron uses a normal characteristic pressure flux with support renormalization. | A wall fit, a vertex volume and a velocity-dependent pressure each have distinct physical effects. The characteristic increment vanishes at rest. [Ferrand et al., §§3.1–3.2](https://doi.org/10.1002/fld.3666) · [Mayrhofer et al., §§2–3](https://arxiv.org/pdf/1304.3692) · [Chiron et al., §§4–5](https://doi.org/10.1016/j.cpc.2018.08.001) |
| Which part can be solved analytically? | Winchenbach and Kolb derive closed forms for generalized 2D SPH boundary integrals. Litvinov et al. identify a separate integration error from replacing the fluid integral by a particle sum in conservative SPH. | Retain the analytic geometry. Assess the particle derivative at the resolution and disorder of the intended flow. [Winchenbach and Kolb](https://arxiv.org/abs/2507.21686) · [Litvinov et al.](https://www.sciencedirect.com/science/article/abs/pii/S0021999115005690) |
| What does conservation require? | Cercos-Pita et al. derive a wall treatment through the SPH energy balance. Bender et al. derive pressure and rigid-fluid coupling together for a divergence-free solver. | Test the actual wall power and its conjugate volume rate. Energy conservation alone does not establish affine accuracy. [Cercos-Pita et al.](https://arxiv.org/abs/2410.08573) · [Bender et al.](https://animation.rwth-aachen.de/media/papers/84/2023-VMV-SPH_ConsistentBoundaryHandling.pdf) |
| Can a point cloud support a discrete divergence theorem? | Hopkins derives antisymmetric effective faces from a volume partition. Trask, Bochev and Perego impose flux and polynomial moment conditions on a graph. Hicken, Del Rey Fernández and Zingg derive volume-accuracy conditions for diagonal-norm summation by parts (SBP). | Antisymmetry, constant closure and affine accuracy are separate conditions. Exact physical boundary moments can enter as prescribed data. [Hopkins](https://arxiv.org/abs/1409.7395) · [Trask et al.](https://arxiv.org/abs/1903.04621) · [Hicken et al.](https://arxiv.org/abs/1505.03125) |
| What makes a hydrostatic scheme well balanced? | Berberich et al. match the reconstruction, pressure flux and gravity source to the same discrete equilibrium. | A nonlinear EOS needs its own equilibrium consistency check after the spatial pressure tests. [Berberich et al.](https://arxiv.org/abs/1807.11825) |

## Why a local wall correction cannot do the whole job

On the current positive-pressure branch let $V_j=m_j/\rho_j$, $G_{iE}=\int_{E\cap B_i}\nabla_i W\,dV$, and $r_{ji}=x_j-x_i$ in the particle's periodic chart. For uniform pressure $p_0$ the existing acceleration is

$$
a_i=-\frac{2p_0}{\rho_i}\left(\sum_{j\in F} V_j\nabla_i W_{ij}+\sum_E G_{iE}\right).
$$

Moving one fluid neighbour tangentially near a flat wall can change the tangential component of the first sum. Exact inviscid pressure traction on that plane is normal for *every* pressure distribution. No adjustment of a physical wall pressure can cancel an arbitrary tangential defect. In the interior there may be no wall at all. At a corner, assigning a combined residual to two bodies also leaves their individual loads undetermined. These are structural obstructions to a universal wall-only force correction. [Current pressure and load contract](../discretization-interface.md#δ-pressure-force-plan-step-13)

Affine continuation has a related limit. Let $M_F=\sum_j V_j(\nabla_i W_{ij})r_{ji}^T$ and $b_F=\sum_j V_j(\nabla_i W_{ij})(p_j-p_i)$. If the unknown gradient $g_i$ itself is used to continue pressure into the solid, the combined gradient-reproduction equation reads $(M_F+C)g_i=b_F+Cg_i$, where $C$ is the analytic solid first gradient moment. It reduces to $M_Fg_i=b_F$. The continuation supplies information only if it carries an independent boundary condition. A local difference-gradient fit can recover a slope on a full-rank stencil. Its use as a pressure force still requires a definition of wall traction and conjugate continuity. [Moment definitions](boundary-coupling-integrals.md#domain-measure-and-moment-convention)

## A compatible pressure operator

Take a frozen fluid domain $\Omega$ with particles $x_i$, positive volumes $V_i$, mass matrix $M=\mathrm{diag}(m_i)$ and volume matrix $H=\mathrm{diag}(V_i)$. The outward normal $n$ points *out of the fluid*, into a solid at a wetted wall. Include the rest of the fluid boundary in the identities below. Paired periodic cuts cancel for periodic fields. Coordinate reproduction across a seam uses a continuous local chart with its cut terms, or a coordinate independent of the seam.

Let $Tp(s)=\sum_i t_i(s)p_i$ denote the pressure reconstructed on a boundary patch at $s$. Require $T1=1$ and $T x_k=s_k$. Use the identical trace for each velocity component. Denote surface integration against these functions by $[T^* f]_i=\int_{\partial\Omega}t_i f\,dS$. For each Cartesian component $k$, prescribe

$$
E_k=T^* n_k T,\qquad
Q_k+Q_k^T=E_k,\qquad Q_kP=H P_{,k},\qquad
P_i=(1,x_i^T).
$$

Here $E_{k,ij}=\int t_i t_j n_k\,dS$ and $P_{,k}$ contains the exact derivatives of the affine basis. $H^{-1}Q_k$ is a derivative. $Q_k$ and $E_k$ have units of area in 3D or length in 2D. $Q_k1=0$ kills a constant pressure row by row. $Q_k x_l=H1\,\delta_{kl}$ recovers its affine gradient. The first equation for $Q_k$ supplies the discrete integration-by-parts identity for **all** particle fields.

Let $p^*$ be the pressure applied at the boundary and $u_n^*$ the normal velocity there. Define the particle pressure force and integrated volume rate by

$$
F_{i,k}=-(Q_kp)_i-[T^*((p^*-Tp)n_k)]_i,\qquad
\dot V_i=\sum_k(Q_k u_k)_i+[T^*(u_n^*-Tu\cdot n)]_i.
$$

Equivalently $F_k=Q_k^Tp-T^*(p^*n_k)$. This form exposes the interaction ownership. The fluid distribution of the force on a single primitive is $-\int_e t_i p^*n\,dS$. Its sum is exactly the opposite of that primitive's reaction because $\sum_i t_i=1$. The interior contribution can be written as antisymmetric exchanges $Q_{k,ji}p_j-Q_{k,ij}p_i$ since the row sum of $Q_k$ vanishes.

Use $M^{-1}F$ for acceleration and $\dot\rho_i=-(\rho_i/V_i)\dot V_i$ when $V_i=m_i/\rho_i$. A rigid impermeable face prescribes $u_n^*=u_b(s)\cdot n$ with the actual velocity of its body. The resting, nondissipative pressure trace is $p^*=Tp$. A moving-wall acoustic choice is $p^*=Tp+Z(Tu-u_b)\cdot n$ with $Z\ge 0$ in pressure per velocity. This is a possible consumer flux; its impedance, wake dynamics and nonpenetration require separate physical qualification. At a free surface prescribe the ambient traction and use the kinematic surface velocity. The free-surface measure matters even when it is well outside the floor's support.

For each exposed primitive $e$ of body $b$, take the reaction from that same trace,

$$
F_b=\sum_{e\subset b}\int_e p^*n\,dS,\qquad
\tau_b=\sum_{e\subset b}\int_e(s-c_b)\times p^*n\,dS .
$$

Three consequences follow directly.

- Testing by a translation gives $\sum_i F_i=-\int_{\partial\Omega} p^*n\,dS$. Each separate body receives its own exposed-surface load. For a fully wetted closed solid $B$ in an affine ambient pressure, Gauss gives $F_b=-|B|\nabla p$ and $\tau_b=(\bar x_B-c_b)\times F_b$. A constant offset integrates to zero on that closed solid and contributes $pA$ on a flat floor.
- Testing by a rigid rotation gives the corresponding torque balance. The trace reproduces the rigid velocity at the surface, and its discrete divergence is zero. This tests off-centre loads as well as net force. On periodic domains a whole-domain angular-momentum statement must include the moments transported across the cuts.
- For the barotropic pressure subsystem the internal-energy rate is $-p^T\dot V$. Adding fluid kinetic pressure work, internal pressure work and body power gives, on impermeable faces, $-\int (p^*-Tp)(Tu-u_b)\cdot n\,dS$. The centred flux gives zero and the acoustic choice gives $-\int Z[(Tu-u_b)\cdot n]^2dS$. Free and open faces carry their own external work. This is a semidiscrete pressure identity. Viscosity, shifting, density diffusion, geometry updates and time integration enter the full energy budget separately.

## Construction and existence on the actual geometry

A concrete trace on a wetted patch uses a scaled affine basis $b(s)$ and the nearby fluid interpolation matrix $B_{i,:}=b(x_i)^T$. With patch-fixed positive weights $W$, the row $t(s)^T=b(s)^T(B^TWB)^{-1}B^TW$ reproduces coordinates whenever $B$ has full column rank. This describes a trace mathematically. In a half-space with all centres strictly inside, reproducing a point on the wall necessarily involves extrapolation. Positive trace weights cannot reproduce the wall's normal coordinate. Conditioning and bounded trace norms matter on one-sided, disordered clouds.

With this choice, the needed component of the geometry is the *unweighted* oriented surface moment $\int_e b_\alpha b_\beta n_k\,dS$. Affine pressure and torque also use moments through degree two. Straight edges and planar faces have polynomial primitives. Circular arcs use endpoint trigonometric primitives. In 3D the same tensor notation applies, with geometry-specific integration over the wetted surface. The patch fit is fixed over each integration piece; changing a fit point by point generally loses polynomial integrability. Acoustic work with variable impedance or curved normals may need higher moments of the normal. The derivation does not confer evaluator coverage for those cases.

The physical surface must be covered once with its element and body ownership. Internal faces of a filled mesh cancel or are excluded. Intersecting supports do not each get a full copy of an element's pressure load. Long faces can need more than one supported reconstruction patch. Distinct bodies in a narrow gap need distinct traces and normals, and stencils cannot connect fluid through impermeable solids. Partial wetting, contact lines and the free surface require a defined exposed measure. None of those measures follows from a surface-classification flag alone. The existing $G,C,\lambda$ remain correct for their kernel-weighted bulk and trace requests. The physical traction measure here is a different request. [Interface and measure ownership](../discretization-interface.md#evaluating-interactions)

Given $H,T$, write $Q_k=E_k/2+S_k$. The unknown $S_k$ is skew and must satisfy $S_kP=R_k=H P_{,k}-E_kP/2$. A **necessary compatibility test**, independent of the solver, is

$$
P^T H P_{,k}+P_{,k}^T H P
=P^T E_kP=\int_{\partial\Omega}P(s)^TP(s)n_k\,dS .
$$

On a full-rank polynomial basis, this condition is sufficient for an unrestricted skew matrix. In fact, with $L=(P^TP)^{-1}P^T$, one solution is $S_k=R_k L-(R_k L)^T+L^T R_k^T P L$. Multiplication by $P$ verifies the construction, and $P^TR_k+R_k^TP=0$ verifies skew symmetry. This dense formula is an existence proof. On the actual fluid adjacency, constrain the skew unknowns to allowed edges and test whether $R_k$ lies in the range of that *sparse* moment system. Trace coupling in $E_k$ must also fit the allowed stencil. If feasible, the minimum weighted change from the existing antisymmetric particle coefficients selects one solution. Global moment agreement alone gives no guarantee about sparse solvability, conditioning or stable time steps. In particular, the weights cannot be adjusted silently if the EOS and continuity already use $m_i/\rho_i$.

For a geometrically initialized consumer, one possible volume construction is to choose positive $V_i$ closest to reference cell volumes subject to the moment identities. With a prescribed total mass also impose $\sum_i\rho_i V_i=M_{\rm total}$ and initialize $m_i=\rho_i V_i$. This is a feasibility problem on the given cloud. Some boundary shapes, stencils or prescribed masses can make it infeasible. If individual masses and densities are already fixed, there is no volume degree of freedom. In that case one must change a modeling assumption, such as the assumed fluid domain or the order of exactness, and report the resulting identity defect.

For the normal direction of a periodic flat tank let $z_i$ be height above the floor, $w_i$ the volume per unit horizontal area, and $D$ the fluid depth. The test reduces to $\sum w_i=D$ and $\sum w_i z_i=D^2/2$. These follow by applying integration by parts to $(1,z)$ and $(z,z)$. The second identity still tests the model when the first is used to infer an otherwise unknown top. The reproducible Maple calculation constructs $Q$ on the equal-volume tank using only first- and second-neighbour rows, verifies constant and affine response and pressure work in exact arithmetic, then evaluates both compatibility moments on the **recorded** mass/density weights. The equal-volume construction uses the top of the last cell and sets zero gauge pressure there. The registered initializer places its zero at the top particle centre. [Maple derivation](../../maple/69_pressure_compatibility.mpl) · [Measured comparisons](../../results/pressure-compatibility/)

The same construction covers the entire equal-volume 2D tank. Let $Q_y^{(1)}$ be the normal row operator, $C_x$ the periodic centred difference with coefficients $\pm1/2$, and $H_x^s$ the exact surface Gram matrix of piecewise-linear traces between adjacent horizontal particle columns. Each segment contributes $\Delta x\,[2,1;1,2]/6$ in row-major matrix notation. With column-major blocks indexed by horizontal location, take
$$
H=\Delta x^2 I,\qquad Q_x=\Delta x\,C_x\otimes I_y,\qquad Q_y=H_x^s\otimes Q_y^{(1)} .
$$
Since $H_x^s1=\Delta x\,1$ and $C_x^T=-C_x$, the constant, affine and surface-work identities follow directly from the one-dimensional factors. The most distant coupled node is $\sqrt{5}\,\Delta x$ away, within the configured support. This is an exact analytic construction on the periodic product lattice. Transfer to a disordered wake needs the sparse compatibility test above.

## Hydrostatic equilibrium and scope of the result

For constant density, $p=p_{\mathrm{ref}}+\rho\,g\cdot(x-x_{\mathrm{ref}})$, $m_i=\rho V_i$, and matching boundary pressure, affine reproduction gives $F_i+m_i g=0$ individually. The bottom still carries the weight of the column. For a variable-density barotrope in a conservative body force $g=-\nabla\Phi$, equilibrium satisfies $h(\rho)+\Phi=\text{constant}$ with $dh=dp/\rho$. The tank's linear EOS gives $h=c_0^2\log(\rho/\rho_0)$. Its initialized linear pressure with varying density has a small physical acceleration even under exact differentiation.

For a planar resting column of known mass per area $\sigma$, zero top gauge pressure and constant downward acceleration of magnitude $g$, the exact floor pressure is $g\sigma$ and the isothermal depth is $(c_0^2/g)\log[1+g\sigma/(\rho_0 c_0^2)]$. More locally the interface pressure drop across a layer is $g$ times its mass per area, and its thickness is $\int dp/(g\rho(p))$. These give force and height references that respect **both mass and EOS**. For general equilibria a well-balanced discretization must use the same reconstructed equilibrium in the pressure flux, gravity source, boundary trace and any active density diffusion. A specific construction to test is to discretize perturbations about a hydrostatic state, subtract its discrete momentum residual with the same operators and retain its physical wall traction. It requires a known or locally reconstructible equilibrium, consistency of the compensating source under refinement, and a new work balance including gravitational potential. Exact affine reproduction alone establishes none of these nonlinear properties.

In a moving solve $H$, the trace and any wet surface depend on the configuration. The geometric volume evolution must agree with the continuity volume rate (a discrete geometric conservation law), including particle transport, moving walls and periodic seams. Replacing the current norm by geometric volumes would require a corresponding decision about particle masses, density and their initialization. Keeping the existing norm instead makes the measured compatibility defect a quantitative lower-level constraint. A wall-pressure fit cannot resolve that choice.

## Connection to the existing software

Core already provides particle adjacency, polynomial reconstruction and a meshless face-closure solve. Its closure solves for the unforced sum of particle face vectors. Its public closure call does not accept a physical boundary bilinear form or an affine moment target of the kind above. warpSPH already consumes the face geometry in its meshless flux path and owns the acoustic flux, EOS, pressure and continuity in their respective schemes. The active δ⁺ operator is a distinct particle pressure sum. A new graph solver in the wall library would duplicate infrastructure and violate ownership. The proposed equations are a mathematical comparison for review; using them in a simulation depends on consumer-side capabilities, wetted geometry, volume compatibility and measured cost. [Core closure](../../../warpSPHCore/src/warpSPHCore/mfm/backend.py) · [Core reconstruction](../../../warpSPHCore/src/warpSPHCore/polyfit/reconstruction.py) · [warpSPH meshless geometry](../../../warpSPH/src/warpSPH/modules/meshless/geometry.py) · [δ⁺ pressure caller](../../../warpSPH/src/warpSPH/modules/pressure/elementWall.py)

The discriminating physical comparisons are a constant pressure and independent affine gradients on the same disordered fluid cloud, integrated traction and torque on each of two bodies, rigid translation and rotation work, then a mass- and EOS-matched hydrostatic first force. A driven wake further tests normal approach and containment. The column and closed-disc identities provide analytic references for part of that work. Run the existing tank pressure-balance capture, then run `TANK_BALANCE=results/tank/float64 bash maple/verify_scripts.sh 69_pressure_compatibility`. Sparse solvability on the wake graph, evolving wet geometry, positivity and dynamic stability remain open.
