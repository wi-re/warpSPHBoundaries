# Which parked wall moments can be computed directly?

The current triangle and directed-edge gradient is ready for the next constant-pressure consumer. The strongest *new* candidates are triangle occupancy, first spatial and gradient moments, and the scalar Laplacian on both straight-sided geometries. These can be studied on supplied geometry, query and support while the frontend work proceeds. Here **direct** means computing and consuming a moment without retaining a global row of analytic intermediates per interaction. Geometry, CSR, requested outputs and per-stage primitive loads still occupy memory. Compiler-local memory and bounded worker scratch are separate costs.

## Straight-sided 2D inventory

Write $y=s-x_i$, $P=y^\alpha$, $I_\alpha[K]=\int_S P K\,dA$ and $K_1=-W_r/r$. Each row identifies what can be taken from the parked arithmetic and what still needs work. The seven live simulation kernels include quartic, quintic and B7 splines. Parked evidence for Wendland C2/C4/C6 and cubic alone leaves those other profiles open. [Exact reductions and index inventory](triangle-polygon-moments.md#straight-sided-moment-inventory)

| Target | Direct computation found | What the port requires |
| --- | --- | --- |
| Constant continuity and pressure, $G_j=I_{e_j}[K_1]$ | **Live.** Triangles sum three signed edge fluxes. A polygon edge supplies one. Both evaluate the same support-deficit recurrence at Core precision. Registered continuity checks compare individual hit gradients and the returned rate with Maple, including a first-stage seven-kernel gradient sweep. | Use the existing $G$ in the pressure contraction. The remaining accuracy question is the assembled fluid acceleration, per-primitive reaction and torque. [Edge primitive](../../src/warpSPHBoundaries/fluxbridge/edges/kernel_trace.py) · [Registered checks](../../tests/test_continuity_wall.py) |
| Occupancy $\lambda=I_0[W]$ and first moments $I_{e_a}[W]$ | **Parked direct.** The three Wendland triangle profiles use a scalar Green primitive and a first-moment boundary flux. On polygons the ordinary compact first-moment flux uses the remaining radial mass. Odd full-support moments vanish, while occupancy requires the filled-side contribution. | Contract requested indices locally. Preserve triangle orientation, loop winding, holes and the full-support value in the polygon bulk law. A support-disjoint edge of the regular triangle flux cannot simply be dropped. Triangle scalar (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_triangle_direct_scalar.py`) · Polygon first moment, power one (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_polygon_first_moment.py`) |
| Affine pressure and projection, $C_{ja}=I_{e_j+e_a}[K_1]$ | **Parked direct.** Triangle `covariance` evaluates one mass and one edge traversal for the matrix. Ordinary polygon field gradients include the volume correction. | Reuse $C_{ja}=\delta_{ja}\lambda-\int_\Gamma y_a W n_j\,d\ell$. Check diagonals after the subtraction and the off-diagonal signs on rotated geometry. Keep element coefficients attached until contraction. Triangle covariance (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_triangle_direct_jets.py`) · Ordinary polygon field path (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_polygon_field.py`) |
| Direct viscosity, $L[P]=\int_S P\,\Delta W\,dA$ | **Parked direct for selected profiles and degrees.** Triangle P0 has a dedicated FP32 C2 flux for fully supported non-thin triangles and local Hessian traces, including cubic. The polygon ordinary P0/P1 Hessian trace is callable for C6 and cubic. The clipped-square check below exercises C6. | For P0 evaluate the scalar edge flux $d_e\int_e W_r/r\,d\ell$, with $d_e=y\cdot n_e$. For P1 include the normal derivative of $P$. At P2 also include $\int_S W\Delta P\,dA$. Compare the scalar flux and the Hessian trace on the same nonzero viscosity and torque contributions. [Weighted flux identity](triangle-polygon-moments.md#4-edges-for-affine-gradients-and-viscosity) · Ordinary polygon Hessian trace (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_polygon_boundary_hessian.py`) |
| Standalone $I_0[K_1]$, $I_\alpha[W_{rr}]$ and the angular tensors | **Recoverable in part.** A nonzero $K_1$ index uses an ordinary weighted gradient. The missing zero index is minus the trace of the projected tensor. In 2D, $I_\alpha[W_{rr}]=L[P]+I_\alpha[K_1]$. The parked projected profile accepts total degree two to four. | Supply only the combination the operator asks for. The shifted Morris denominator changes the integral. Separate angular components need the rational line primitives and a finite limit of the weighted expression at zero height. Check those components independently of their trace. General no-scratch accuracy is open. [Profile identities](triangle-polygon-moments.md#3-which-parked-outputs-supply-the-three-moment-families) · Parked selectors (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/evaluate.py`) |
| Field, material and distributed-load products | **Mixed.** Constant triangle fields and constant point resistance/skeleton velocity have local contractions. Higher-degree material code labelled “direct” uses bounded worker arrays. Polygon field code can keep a request-sized vector local and contract one polynomial over the domain. | Select indices from the product of field, material, test and lever. Preserve the distinction between a filled-domain field and a prescribed edge trace. Use the existing particle–element adjacency for force and torque. Measure register pressure and spills at the requested degree. Constant material (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_triangle_constant_material.py`) · Worker storage (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_device_material_direct.py`) |
| Coverage, restricted domains and physical surfaces | **Partial.** Triangle cone, support and sector areas have local precedents. Polygon sector counts also need the occupied angular fraction. Positive affine pressure has a parked C2 convex exterior-container path. General approach-only clipping and prescribed segment traction or membrane flux have exact 2D reductions. | Verify the occupied side and any extra cut endpoints. The callable bulk oracle needs extensions for restricted domains and separate surface measures. No-shift and geometric projection add no powered kernel integral. Sector primitive (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_triangle_sector.py`) · Clipped pressure (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_positive_affine.py`) · [Restricted domains](triangle-polygon-moments.md#7-restricted-domains-and-prescribed-surface-fields) |

## Numerical evidence and port boundaries

A fresh probe used the two triangles of the archived clipped square and the same square as four directed polygon edges. It called the unmodified parked Wendland C6 functions in FP32/FP64 on CPU/CUDA. Exact binary inputs give the Maple reference the same geometry on all four runs. The triangle check compared occupancy, both first moments, three independent components of $C$ and the unweighted Laplacian **on each triangle**. The polygon check compared $L[1],L[y_1],L[y_2]$ on the complete loop. All reference components were nonzero. Worst component-relative errors over both devices were $1.56\times10^{-6}$ and $1.31\times10^{-13}$ for triangles, and $1.53\times10^{-7}$ and $4.26\times10^{-16}$ for the polygon, in FP32 and FP64 respectively. This checks local arithmetic on one clipped geometry. Registered-case pressure, viscosity and load accuracy still need their own comparisons. [Inputs, Maple expressions, drivers and per-component errors](../../../warpSPHDevelopment/curvatureBoundaries/results/parked-moment-audit-20261201/README.md)

The earlier triangle benchmark measured zero retained pair results and zero analytic workspace for its low-order direct requests. Its timing geometry placed all three vertices inside support. FP64 jets sometimes slowed down, and compiler-local bytes were nonzero for some kernels. The archived Laplacian benchmark adds long, clipped floor chords, but used numerical integration for its accuracy control. The distributed consumer benchmark also recorded failing body couples despite passing particle outputs. These runs identify promising formulas, conditioning cases and costs. Use the independent Maple reference for port decisions. [Direct triangle measurements](../../../warpSPHDevelopment/curvatureBoundaries/results/direct-triangle-adoption-20261121T121207Z/README.md) · [Long-floor comparison](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-naive-laplacian-20261124/README.md) · [Distributed loads](../../../warpSPHDevelopment/curvatureBoundaries/results/direct-consumer-chain-20261121T130615Z/README.md)

**First new numerical target.** The scalar Laplacian can reuse an intermediate in the live gradient recurrence. For a straight edge at signed unit-support height $d$, let $s$ be its unit-support tangent coordinate and $t=\sqrt{s^2+d^2}$. For a kernel layer $\sum_n c_n(R-t)_+^n$, its contribution is

$$
L_e[1]= -\frac{C_2}{h^2}\,d\sum_{n\ge1} n c_n U_{n-1},\qquad
U_j=\int_{e\cap\{t<R\}}\frac{(R-t)^j}{t}\,ds .
$$

Here the sum is for one knot radius $R$ and $C_2$ is the kernel's 2D normalization. Sum the knot contributions for the edge. The live edge loop already advances $U_j$ to compute its $W$ trace. Accumulating the derivative coefficients needs one additional scalar sum and no additional endpoint logarithm. At $d=0$ the weighted flux has limit zero, even when the unweighted seed diverges. Relative errors in $U_j$ can be amplified by cancellation, so accuracy of the live gradient alone does not certify this contraction. Compare it with Maple first on existing triangle case inputs, then on their directed polygon boundary. Check per-element contributions at grazing and on long chords, dimensional scaling as $h^{-2}$, and physical outputs once a consumer exists. Apply the same procedure to $\lambda$ and $C$ when affine pressure is requested. Use Core's scalar type and the current shared edge implementation. The parked code generates precision-specific functions and includes geometry-dependent endpoint approximations. A literal transplant would carry those mechanisms along. Compare complete action rates and storage at matched accuracy, including register use and local-memory traffic if available. [Live continuity throughput](../../../warpSPHDevelopment/curvatureBoundaries/results/continuity-wall/README.md) · [Maple reference](../validation.md#maple-reference-for-2d-wall-integrals)

## Parallel work on the straight-edge primitives

Three calculations can be developed independently on the same oriented segment. Let $n$ be its outward unit normal, $\tau$ its unit tangent, and $y/h=d n+s\tau$. For a normalized radius $r=\sqrt{d^2+s^2}$ and one kernel layer $k_R(r)=\sum_j c_j(R-r)_+^j$, define the remaining radial mass

$$
Q_R(r)=\int_{\min(r,R)}^R v k_R(v)\,dv
=\sum_j c_j\left(\frac{R u^{j+1}}{j+1}-\frac{u^{j+2}}{j+2}\right),
\qquad u=(R-r)_+ .
$$

Use $k=\sum_R k_R$, $Q=\sum_R Q_R$, and $c$ for Core's 2D kernel normalization. Compute each endpoint in the same query-relative support units. The outputs meet at the following contractions.

| Work that can proceed separately | Output consumed downstream |
| --- | --- |
| Occupancy | Each edge gives $d\int Q(r)/r^2\,ds$. Subtract $c$ times the signed sum from the local occupied angle fraction to get $\lambda$. Triangles determine that fraction from their vertices. For a directed polygon the numerical probe takes the winding or occupied fraction as input. |
| Affine boundary trace | Compute $B_{ja}=-c\sum_e n_j\bigl(d n_a\int k(r)\,ds+\tau_a[Q(r_0)-Q(r_1)]\bigr)$ with $r_0,r_1$ the endpoint radii. The transverse part reuses the live unweighted trace. The tangential endpoint difference follows from $r\,dr=s\,ds$. Assemble $C_{ja}=B_{ja}+\delta_{ja}\lambda$. |
| Constant scalar Laplacian | The signed derivative flux above only needs the $U_j$ recurrence. It can be evaluated and checked before either occupancy or affine assembly is available. |

These same ingredients narrow the next work. For example, the first bulk moment is $(m_1)_a=-c h\sum_e n_a\int Q(r)\,ds$ by the divergence theorem. Its line integral uses the same remaining radial mass, although it has a different weight from occupancy. Higher Laplacian weights and distributed loads can then select the moments they actually consume.

The three CPU research candidates were checked against independent Maple expressions, then the computed $B$ and $\lambda$ were combined in Warp at Core precision. The shared registered input was one corner particle from the first stage of the configured `drivenSquare` case. The comparison includes both individual triangles, the directed square contour and all seven kernels. An additional grazing cap isolates two failures. Its horizontal edge gives $C_{xx}=\lambda$ by symmetry, so the negative FP32 occupancy appears directly in a physically positive diagonal. The transverse $B_{yy}$ also loses accuracy with exact occupancy supplied. Both failures point back to conditioning of the line moments. Before using these candidates in a solver, compare a stable grazing evaluation on individual edges and on the assembled moments. GPU performance comparisons belong after that accuracy check. [Candidate source, CPU checks and joint results](../../../warpSPHDevelopment/curvatureBoundaries/results/parallel-straight-moments-20261201/README.md)

### Centring the primitive on a clipped interval

A knot can intersect the support near the middle of a long edge or close to just one endpoint. In the second case, even an accurate primitive measured from the perpendicular foot can lose most of the interval integral when its two endpoint values are subtracted. Translate by the query and divide by $h$ before constructing the edge chart. For a nonzero absolute line height $a=|d|$, set $s=a\sinh u$ and $r=a\cosh u$. Given the clipped endpoints $s_0<s_1$, define

$$
u_m=\tfrac12(u_0+u_1),\quad
\eta=\frac{s_1-s_0}{r_0+r_1},\quad
p=\frac{\eta}{1+\sqrt{1-\eta^2}},\quad q=p^2,\quad
z=\frac{\tanh((u-u_m)/2)}{p}.
$$

Then $z$ runs from $-1$ to $1$. Write $r_m=a\cosh u_m$ and $s_m=a\sinh u_m$. For a layer of radius $R$, the following quadratic and differential are exact.

$$
D(z)=(R-r)(1-qz^2)
    =(R-r_m)-2p s_m z-(R+r_m)qz^2,
\qquad \frac{ds}{r}=\frac{2p\,dz}{1-qz^2}.
$$

In particular $U_j=2p\int_{-1}^1 D(z)^j(1-qz^2)^{-j-1}\,dz$. The degree follows from the kernel. Use endpoint deficits to construct the small coefficients, e.g. $R-r=(s_{\max}-|s|)(s_{\max}+|s|)/(R+r)$ with $s_{\max}=\sqrt{(R-a)(R+a)}$. Finite polynomial contractions and integration by parts reduce the even rational moments to a shared elementary remainder,

$$
A_m(q)=\int_0^1\frac{z^{2m}}{1-qz^2}\,dz
=\frac{\operatorname{atanh}(\sqrt q)/\sqrt q-
             \sum_{k=0}^{m-1}q^k/(2k+1)}{q^m},
\qquad A_m(0)=\frac{1}{2m+1}.
$$

The displayed subtraction is ill-conditioned near $q=0$. For example, on the full Wendland6 grazing chord at $d=1-2^{-8}$, it gave $h^2 L=-2.60\times10^{-13}$ in FP64, against Maple's $+1.45\times10^{-15}$. The research evaluator uses a bounded continued fraction for the scalar remainder on $0\le q\le1/4$ and evaluates lower orders downwards via $A_j=1/(2j+1)+q A_{j+1}$. This approximates an elementary function in finite precision. The change of variables and polynomial reduction preserve the exact kernel and geometry. A bound on the numerical seed alone cannot certify the subsequent contractions or the sum around an element.

For occupancy on a one-sided interval $0\le s_0<s_1=b$, let $A=(r_b+b)/2$, $B=(r_b-b)/2$ and $w=(r_b+b)/(r+s)$. Moving from $b$ towards $s_0$ increases $w$ from one. Then

$$
r=A/w+Bw,\qquad s=A/w-Bw,\qquad
\frac{ds}{r^2}=-\frac{dw}{A+Bw^2},\qquad
w(R-r)=(R-r_b)+(R-r_b+b)(w-1)-B(w-1)^2 .
$$

Consequently the occupancy flux $d\int Q(r)\,ds/r^2$ on that interval also reduces to a rational integral. The small interval width and the endpoint support deficit can be retained before raising the polynomial to a kernel power. This recovered the small positive mass of a partial corner overlap in the registered square case. Separate losses remain when opposite edge fluxes almost cancel around a thin triangle. The [Maple identity checks](../../maple/36_straight_interval_moments.mpl) verify both substitutions. The [integral work plan](../../results/consistency-audit/history/integral-work-plan.md#term-status-for-2d-triangles-and-directed-polygon-loops) tracks the numerical scope of each term.

### Differences of fluxes on two edges

For a thin area element, projecting each edge accurately can still leave a bulk moment smaller than the rounding error of either edge flux. For two available, nearly coincident segments, orient both tangent coordinates in the same direction. The signed sum in the original loop is then a difference. For any scalar expression $f$ let $\delta f=f_1-f_0$ denote its change between these two physical segments. Products satisfy $\delta(fg)=g_0\,\delta f+f_1\,\delta g$. This identity lets the evaluator carry the geometric difference from endpoint displacements through the finite recurrence.

For a clipped interval in support units, define $T_k,U_k,V_k$ as the integrals of $(R-r)^k$ against $ds$, $ds/r$ and $ds/r^2$, respectively. Let $E_k=[s(R-r)^k]_{s_0}^{s_1}$ denote the endpoint term for **one** edge. Subtracting the two edge recurrences gives

$$
\begin{aligned}
\delta U_{k+1} &= R\,\delta U_k-\delta T_k, &
\delta V_{k+1} &= R\,\delta V_k-\delta U_k,\\
(k+2)\,\delta T_{k+1} &= \delta E_{k+1}+
(k+1)\bigl(R\,\delta T_k-(d_1+d_0)\,\delta d\;U_{k,0}-d_1^2\,\delta U_k\bigr).
\end{aligned}
$$

For a monomial $(R-r)^k$, the direct Laplacian uses the signed factor $-k d U_{k-1}$. The occupancy deficit uses $d(RV_{k+1}/(k+1)-V_{k+2}/(k+2))$. Apply the same product identity to $d$ and restore the kernel normalization and physical scale after contraction. Evaluate contact limits before using individual singular seeds. When the two edges intersect different layers, clip each edge to its own interval.

For the affine trace, the off-diagonal difference on one edge is $B_{xy}-B_{yx}=-\int rW(r)\,dr$. The endpoint terms telescope around each closed contour. Symmetry therefore supplies a check on the assembled tensor. Per-edge forces can retain distinct off-diagonals. Likewise, evaluating a difference jointly requires both edges at the point of evaluation. An independently dispatched polygon CSR entry supplies one edge. [Maple checks against analytic monomial integrals](../../maple/37_straight_flux_differences.mpl)

**Later geometries.** The current disc gradient evaluates the withdrawn tube model on $R\ge 2H$, pending its exact replacement. The parked disc dispatcher has local formulas for selected values, fields and tensor components with request-specific restrictions. For the exact disc backend, evaluating shared elliptic endpoints and controlling cancellation in the arc sum are still open numerical work. The parked public evaluator explicitly rejects 3D analytic integrals. Tetrahedra and oriented triangle meshes share the planar-face reduction. Infinite cylinders have the complete elliptic and Appell endpoint targets. These are derivation targets for their scheduled milestones. Disc dispatcher (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_disc_evaluate.py`) · [Exact disc moments](disc-moments.md) · 3D evaluator scope (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/evaluate.py`) · [Planar faces](polyhedral-moments.md) · [Cylinder endpoints](infinite-cylinder-endpoints.md)
