# Wall moments on tetrahedra and oriented planar meshes in 3D

A tetrahedron, a planar-faced hexahedron and a watertight oriented polygon mesh use **one volume-to-face reduction**. Each planar face then uses the same face-to-edge integral, regardless of its number of sides. A single exposed triangle carrying traction uses that face calculation directly with surface measure. [General coupling inventory](boundary-coupling-integrals.md#summary-of-the-core-moment-integrals) · [Infinite cylinders](cylinder-moments.md) · [Shared affine approach contraction and cut intervals](capped-cylinder-and-one-sided-moments.md#3-a-common-radial-cut-for-rigid-and-straining-walls)

## Status by term

$y=s-x_i$, $r=\lVert y\rVert$, $S=E\cap B_h(x_i)$ and $I_\alpha[K]=\int_S y^\alpha K(r)\,dV$. Use the **3D** kernel shape and normalization $W=C_3 h^{-3}w_3(r/h)$. The evidence below concerns real-arithmetic identities. Production 3D Warp evaluation and its finite-precision qualification are open.

| Request | Exact result for a planar-faced solid |
| --- | --- |
| Occupancy, polynomial wall fields and bulk porous loads | $\textcolor{#3979B8}{I_\alpha[W]}$ is elementary on each edge. Products of trial fields, resistance, nodal tests and levers change the polynomial weight. |
| Continuity, contact pressure and projection | $G_j=\textcolor{#AD651E}{I_{e_j}[K_1]}$ and affine $C_{ja}=\textcolor{#AD651E}{I_{e_j+e_a}[K_1]}$ are elementary, $K_1=-W_r/r$. Pressure and divergence assembly use the same signs and body ownership as the general inventory. |
| Unregularized Morris, direct viscosity and torque | $\textcolor{#AD651E}{I_\alpha[K_1]}$ and $\textcolor{#B45471}{I_\alpha[W_{rr}]}$ are elementary. In 3D $L_\alpha=I_\alpha[W_{rr}]-2I_\alpha[K_1]$. |
| Projected viscosity and Hessian | The two **separate** angular moments can require one logarithmic edge integral expressible with dilogarithms. The **assembled kernel Hessian is elementary**, including polynomial weights. |
| Positive affine pressure and its moving cutoff | Clip by a plane. The new face uses the same evaluator and its physical surface measure. Both the active pressure integral and the regular moving-interface integral are elementary. |
| Approach-only projected viscosity | Rigid or constant relative velocity gives a plane cut and the ordinary projected integral above. General affine strain gives a quadric cut. Its exact reduced target is given below. A common special-function basis for that cut is open. |
| Coverage | For a specified linear 3D cone kernel its gradient is elementary. Unweighted support volume and sectors bounded by planes are elementary. A circular cone in direction space introduces conic edges. Angular aperture and the 3D classification law are consumer inputs. |
| Prescribed surface traction, torque and membrane flux | Polynomial traces on exposed planar polygons are elementary, including ball clipping. Net force, torque and tested normal flux use the same face moments. |

The parked work describes a tetrahedral/triangle-face analytic reference, FEM contractions and a separate tetrahedral quadrature implementation. The current shared Warp frontend is planar. The projected-tensor and clipping reductions below extend the inventory of the older face derivation. [Parked face reduction](../../parked/docs/derivations/tet-face-edge-chain.md) · [Parked surface and field coverage](../../parked/docs/derivations/tri-mesh-surfaces-3d.md) · [Historical implementation matrix](../../parked/docs/fluxbridge-coverage.md)

## One volume integral for all closed polyhedra

Face heights, edge distances and radial knots can all be expressed in units of the query support. Restore the requested bulk or surface moment with the [unit-support scaling rule](boundary-coupling-integrals.md#evaluate-the-moments-at-unit-support).

Rotate or translate a supplied polynomial into query-centred coordinates and integrate one homogeneous monomial $P=y^\alpha$ of degree $m$ at a time. For a kernel piece $c_n r^n$, the five scalar inputs are as follows. The last two indices already include the two direction factors.

| Moment | Spatial index | Radial factor $K$ |
| --- | --- | --- |
| Kernel value | $\beta$ | $c_n r^n$ |
| $K_1$ | $\beta$ | $-n c_n r^{n-2}$ |
| $W_{rr}$ | $\beta$ | $n(n-1)c_n r^{n-2}$ |
| Projected tensor $A_{jk}$ | $\beta+e_j+e_k$ | $n c_n r^{n-4}$ |
| Angular second derivative $D_{jk}$ | $\beta+e_j+e_k$ | $n(n-1)c_n r^{n-4}$ |

Define $B_m(r)=\int_0^{\min(r,h)}v^{m+2}K(v)\,dv$ and $f_m=B_m/r^{m+3}$. Each nonzero piece $c r^p$ has $m+p+3>0$. Integrate the power on its own knot interval and carry the endpoint value into the next interval. Euler's identity gives $\nabla_s\cdot(yP f_m)=PK$ inside support and zero outside. The flux of a shrinking sphere tends to zero. Writing $a_f=y\cdot n_f$ for the constant signed height of an outward face gives

$$
I_\alpha[K]=\sum_f a_f\int_f P(y) f_m(r)\,dA .
$$

This regular flux uses **whole faces**, including the exterior tail $B_m(h)/r^{m+3}$. A face through the query has zero volume flux. Its surface integral can still be nonzero. Equivalently use the compact flux $(B_m-B_m(h))/r^{m+3}$ inside support and add $B_m(h)\int_{D_x}P(e)\,d\Omega$ over locally occupied unit directions. At an edge or vertex this is a tensor angular moment when $P$ is nonconstant. Exterior solid occupancy is the full-support moment minus the bounded cavity moment.

A tetrahedron supplies four faces. Shared faces cancel for equal field traces, coefficients and tests. Preserve the two weighted contributions when these differ. Closed meshes may be nonconvex and may enclose cavities if oriented consistently. A boundary trace by itself does not specify an interior polynomial. Planar polygon faces may be subdivided without changing the sum. A warped bilinear hexahedral face or a general trilinear isoparametric field needs its actual map. Triangulating a warped face chooses a different surface. These assumptions delimit reuse for hexahedra and polymeshes.

### Local sidedness and solid winding

Order the vertices $(a,b,c)$ of each boundary triangle so that $N_f=(b-a)\times(c-a)$ points **out of the material**, including into a cavity. For a nondegenerate face the signed predicate is $\sigma_f(x)=N_f\cdot(x-a)$. Positive is the outward side of the plane, negative the material side, and zero is coplanar. Local crossing through the relative interior of the triangle changes sides. Coplanarity alone does not put a point on the finite triangle. Keep this sign for one-sided surface laws and the outward orientation for signed fluxes; bulk flux assembly can require contributions from either side of a face.

For a bounded solid with an embedded, closed, consistently oriented boundary, a point off the boundary has material indicator

$$
\chi_E(x)=\frac{1}{4\pi}\sum_f\Omega_f(x),\qquad
\Omega_f(x)=\int_f\frac{(s-x)\cdot n_f}{\lVert s-x\rVert^3}\,dA.
$$

This winding is one in material and zero in the exterior or a cavity. It defines membership in the exact volume identity above. Only support-intersecting faces contribute its compact face flux. The directional correction uses the full or empty sphere off the boundary, a hemisphere in a face interior, and the material tangent cone at an edge or vertex. For higher moments it integrates $P(e)$ over those directions.

For a local surface-wall interaction, adjacency pairs the particle with candidate faces. Each face supplies its orientation and owning body. If the support reaches no face, there is no surface interaction to assemble. Discovering the containing body for bulk drag deep inside a solid represented only by its skin would be a separate body-containment query, outside this surface-wall request. A permeable volume represented by tetrahedra already has particle–element pairs wherever support intersects the material. [Particle–element adjacency](../discretization-interface.md#adjacency-and-update-lifetime) · [Permeable bulk terms](boundary-coupling-integrals.md#5-permeable-bulk-material)

For an indexed manifold mesh, a boundary edge with one incident face identifies an open seam at any geometric scale. Two incident faces traverse a shared edge in opposite directions on an oriented manifold. This incidence test concerns connectivity; coincident coordinates with distinct vertex IDs can still form a seam in the supplied topology. A closed tunnel or cavity has no such boundary edge. An open patch still defines oriented surface terms. Its generalized winding can be fractional away from the patch. Choosing a region such as $w>1/2$ defines an additional volume model whose boundary can include surfaces absent from the input; integrating flux only on the supplied faces would omit those contributions. [Jacobson, Kavan and Sorkine-Hornung, generalized winding numbers](https://igl.ethz.ch/projects/winding-number/)

For example, each outward cube face subtends $4\pi/6$ at its centre. Removing one face gives $w=5/6$ there even in exact arithmetic. Roundoff in a nearly coplanar orientation test is a separate issue from this change of domain; a geometric distance tolerance cannot establish mesh connectivity. [Maple cube check](../../maple/33_spatial_wall_moments.mpl)

## One face integral, including the exceptional radial power

Write $y=a n+q$ in a face, with $q$ tangential, $\rho=\lVert q\rVert$, and $r^2=a^2+\rho^2$. For a volume flux the face profile is $f_m$; for an actual surface load it is its supplied profile. On each radial layer both reduce here to sums of powers of $r$. Split the polynomial in the face into finite angular modes using $q_1\pm i q_2=\rho e^{\pm i\theta}$. For a mode $P_l$ with $l\ne0$, let $J$ be rotation through $+\pi/2$ in the oriented face. Then

$$
\nabla_f\cdot\left(\frac{Jq}{i l} P_l(q) f(r)\right)=P_l(q) f(r).
$$

The flux is tangential to every knot circle. On a straight edge $q=w\mu+t\tau$ with outward conormal $\mu$, only polynomials in $t$ times integer powers of $r=\sqrt{a^2+w^2+t^2}$ remain. They are elementary line primitives.

The angular mean is a sum of $\rho^{2s}$. Its regular face flux is $qH/\rho^2$, where

$$
H(r)=\int_{|a|}^{r} v(v^2-a^2)^s f(v)\,dv,\qquad
\int_f \rho^{2s} f(r)\,dA
=\sum_e w_e\int_e\frac{H(r(t))}{t^2+w_e^2}\,dt .
$$

Carry $H$ continuously across knots and integrate each finite edge interval. For $f=r^p$ its primitives are powers except when $p+2j+2=0$ for an index $0\le j\le s$, when one term is $\log r$. For a volume tail $p=-m-3$ with $2s\le m$ this resonance is impossible. For the five requested profiles it occurs only at $p=-2$ in the angular rows, from $n=2$. Nonlogarithmic edge integrands are rational in $t$ and $\sqrt{a^2+w^2+t^2}$, hence elementary by rationalization. For the remaining term it suffices to evaluate one family

$$
\mathcal D(a,w;t_0,t_1)=\frac{w}{2}
\int_{t_0}^{t_1}\frac{\log(a^2+w^2+t^2)}{t^2+w^2}\,dt .
$$

For $w\ne0$, factor the quadratic inside the log and split the denominator at $t=\pm i|w|$. Each term has the form $\int\log(t-A)\,dt/(t-B)$. For $A\ne B$ a primitive is $\log(B-A)\log(t-B)-\operatorname{Li}_2((t-B)/(A-B))$, with continuous logarithm branches along the interval. For $A=B$ use $\tfrac12\log^2(t-B)$. Combine conjugates and endpoint constants consistently to obtain a real value. A reference length inside the log only changes the elementary constant in $H$. Take zero-height limits of the complete flux. On an open face through the query combine the spatial and radial powers before evaluating a singular seed. [NIST dilogarithm definition](https://dlmf.nist.gov/25.12#i)

A tetrahedron shows why the logarithm matters. Take the query at the origin and vertices $(0,0,0),(0,0,1),(L,0,1),(0,L,1)$, with support containing the cell. For the projected quadratic kernel term $y_3^2/r^2$, three faces have zero radial flux. On the remaining face the two edges through its projected origin also have zero flux. The entire moment comes from one edge,

$$
\int_T \frac{y_3^2}{r^2}\,dV
=\frac16\int_{-1}^1
\frac{\log(1+L^2(1+t^2)/2)}{1+t^2}\,dt .
$$

The same result follows by slicing parallel to the base. Differentiating in $L$ gives an elementary upper-edge integral and the value at $L=0$ is zero. Thus a cancellation between different faces cannot be assumed for a separately requested tensor component.

**Why a general elementary formula is impossible.** Call this tetrahedron moment $M$ and use the algebraic shape parameter $x=L/\sqrt{2+L^2}$, $0<x<1$. Differentiating under the integral and integrating the resulting rational function of $t$ gives

$$
\frac{dM}{dx}
=\frac{x}{3(1-x^2)}\int_{-1}^1\frac{dt}{1+x^2t^2}
=\frac{2}{3}\frac{\arctan x}{1-x^2}.
$$

Here is the obstruction for the definite moment as a function of shape. Write $T=\arctan x$, so $T'=1/(1+x^2)$. In the differential field $\mathbb C(x,T)$, Liouville's elementary integration theorem would express $M'$ as a rational derivative plus a constant linear combination of logarithmic derivatives. Expand these at $T=\infty$. Logarithmic derivatives of rational functions have no positive powers of $T$, and the derivative of a proper rational part stays proper. Hence the coefficient of $T$ must come from differentiating a polynomial in $T$ with rational coefficients in $x$. Its degree is at most two: at degree $n>2$ the leading coefficient must be constant, and cancelling the next coefficient would require a rational primitive of a nonzero multiple of $T'$, which has simple poles with nonzero residues at $x=\pm i$. At degree two the leading coefficient is again constant. Matching the linear coefficient therefore requires

$$
\frac{2}{3(1-x^2)}=A'(x)+\frac{k}{1+x^2},
\qquad A\in\mathbb C(x),\quad k\in\mathbb C .
$$

At $x=1$ the left side has residue $-1/3$. A rational derivative has zero residue there, and the last term is regular. Thus no elementary shape formula exists for this component, even on the interval $0<x<1$. This is a statement about a family of tetrahedra; individual symmetric configurations and tensor contractions can simplify. [Rosenlicht, Liouville's theorem on functions with elementary integrals](https://msp.org/pjm/1968/24-1/pjm-v24-n1-p16-p.pdf)

For the kernel Hessian at weight $y^\beta$ the assembly is $H_{jk}=D_{jk}-A_{jk}-\delta_{jk}I_\beta[K_1]$. The two angular coefficients subtract **before** evaluation, giving $n(n-2)c_n r^{n-4}$. This kills the entire resonant $n=2$ term. The trace of projected viscosity also simplifies to $-I_\beta[K_1]$. Individual projected components retain the exceptional family in general.

## Operators, domains and measures

For $\Gamma=\partial E\cap B_h(x_i)$ and outward $n$, integration by parts gives

$$
G=-\int_\Gamma Wn\,dA,\qquad
\int_S P\Delta_iW\,dV=\int_\Gamma
\left(P(y\cdot n)W_r/r-W\partial_nP\right)dA+\int_S W\Delta P\,dV .
$$

The kernel and its first derivative vanish at support. Surface force, torque about a specified point $c_b$, and membrane flux use $\int_\Gamma \tau\,dA$, $\int_\Gamma(s-c_b)\times\tau\,dA$ and $\int_\Gamma N_A j_n\,dA$. Apply the physical surface law on its exposed area. Open sheets supply area and orientation. Occupancy, per-volume drag and the volume direct Laplacian require a defined solid side and volume. For normalized 3D $W$, value moments on volume and surface have units $L^m$ and $L^{m-1}$, respectively.

For $p_b=p_0+g\cdot y$, keep $p_b>0$ and include its cut face with outward normal $-g/\lVert g\rVert$. The moving-interface term is $\int_{S\cap\{p_b=0\}}y_jK_1\,dA/\lVert g\rVert$ at regular offsets. For relative velocity $b+B y$, approach means $b\cdot y+y^T B y>0$. Rigid motion removes the quadratic part. For general $B$, in direction $e$ the additional radial endpoint is $r_*=-b\cdot e/(e^T B e)$ wherever positive and finite. The exact restricted moment is

$$
\int_{\mathbb S^2} P(e)\sum_{[l,u]}[B_m(u)-B_m(l)]\,d\Omega ,
$$

with occupied radial intervals clipped to the support, the actual faces and that inequality. Planar intersections give $r=a_f/(n_f\cdot e)$ on finite faces. Split where endpoint order changes. Stereographic coordinates make $e$, $d\Omega$ and these endpoints rational. On each angular cell one coordinate can therefore be integrated by rational partial fractions between algebraic bounds, leaving a one-dimensional integral. Degenerate rays use the original linear inequality in $r$. A general tractable endpoint evaluator for the remaining integral is open.

For a 3D extension of the normalized linear cone, $W_c=3(1-r/h)_+/(\pi h^3)$ and $\nabla_i W_c=3y/(\pi h^4r)$ inside support. A dihedral wedge or polyhedral sector clips by planes. A circular sector of half-angle $\eta$ about unit $k$ restricts the angular integral above to $e\cdot k\ge\cos\eta$. A true circular direction cone clips planar faces by a conic and has zero radial flux on its generators. Its area/volume count requires the chosen directional domain. No extra shifting integral arises from a geometric no-penetration projection.

**Verification.** Maple checks the face modes and logarithmic primitive, the $n=2$ cancellation, and the agreement of a hexahedron's oriented boundary with its tetrahedral partition and an independent Cartesian volume integral. It also checks a normalized kernel on a support-clipped tetrahedron. [3D inventory checks](../../maple/33_spatial_wall_moments.mpl) · [Earlier Maple face checks](../../maple/22_mesh3d.mpl)
