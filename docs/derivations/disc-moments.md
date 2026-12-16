# Exact disc moments for wall coupling

**Two elliptic integrals suffice for the disc inventory.** They are the incomplete elliptic integrals of the first and second kinds, $F$ and $E$, at the endpoints of the occupied disc arcs. All terms for the same particle and disc share the same elliptic modulus. A kernel knot or pressure cutoff can introduce a new endpoint. Raising the kernel or field degree changes only the finite algebra multiplying those values.

**Measured result for $G$ and $L_0$.** The factored evaluators for the three Wendlands and all four splines passed the normalized gradient-sign, magnitude and tangency checks on CPU and CUDA, in both precisions. The splines share moments at coincident arc endpoints. [Derivation](disc-wendland6.md#wendland2-wendland4-and-spline-knots) · [Fields, Maple comparisons and timings](../../results/disc-moments/disc-fields.html)

The [disc inventory](../../results/disc-inventory/disc-inventory.html) measures the edge inventory’s term classes in the disc’s outward radial frame. It includes closed-area moments, split and approach-only tensors, prescribed circular arcs, a half-plane sector and the moving-cutoff chord. The table below describes the broader wall laws, including requests above the measured field degrees.

## Status by term

Here $I_\alpha[K]=\int_S y^\alpha K(r)\,dA$ on the occupied support, $y$ points from query to source, $r=\lVert y\rVert$, and $K_1=-W_r/r$. **Elliptic** in the table means elementary terms plus at most $F,E$ for an off-centre disc. Each row has an exact reduction for the indicated law.

| Term | Exact integral required | Implementations and measured components |
| --- | --- | --- |
| Occupancy, density, polynomial fields and bulk porous loads | $\textcolor{#3979B8}{I_\alpha[W]}$. Elliptic in general. The field, nodal test and lever only select $\alpha$. | Occupancy and the first axial mass moment have separate scalar evaluations. |
| Constant-contact pressure, continuity and projection | $\textcolor{#AD651E}{G_j=I_{e_j}[K_1]}$. One disc arc for each contributing kernel piece. Affine pressure uses $\textcolor{#AD651E}{I_{e_j+e_k}[K_1]}$. Elliptic. | The gradient and `C − λI` evaluate this reduction in the factored Carlson measure for every radius. The diagnostics evaluate the exact gradient and both diagonal second moments of $K_1$. |
| Direct viscosity and unregularized Morris | $L_\alpha=\textcolor{#B45471}{I_\alpha[W_{rr}]}-\textcolor{#AD651E}{I_\alpha[K_1]}$ in 2D. Morris uses the second family alone, with its operator sign. Elliptic. | The diagnostics cover unregularized Morris, scalar $W_{rr}$, $L_0$, the axial first Laplacian moment, both diagonal second Laplacian moments and the scalar trace for rigid rotation. |
| Projected viscosity and split Hessian | $I_{\beta+e_j+e_k}[W_r/r^3]$ and $I_{\beta+e_j+e_k}[W_{rr}/r^2]$. Elliptic, with the same two primitives. | The tensor diagnostic returns both complete constant-field tensors in the radial frame. |
| Cone gradient and directional counts | The normalized cone uses $3I_{e_j}[1/r]/(\pi h^3)$, generally elliptic. The support and wedge **areas are elementary**. | The surface diagnostic measures the cone gradient, lens area and a sector cut by a through-query line. |
| Positive affine pressure and its moving interface | The active area moments use the same elliptic pair. The integral along the pressure chord is **elementary**. | The offset chord diagnostic measures length and scalar and first moments of $W,K_1$. General active-area pressure assembly is open. |
| Approach-only projected viscosity | Same elliptic pair on the retained disc arcs. The added cutoff is **elementary** for both rigid and general affine relative velocity. | The measured projected tensor accepts a through-query half-plane normal. The general affine approach cut is open. |
| Prescribed surface traction, torque and membrane flux | **Elementary** for polynomial surface data integrated on exposed arcs. | Measured arc length and first moments on a supplied angular interval, plus elliptic kernel-weighted traces. |

**What remains open.** The analytic reduction is closed for these laws and the seven piecewise-polynomial simulation kernels. Stable FP32/FP64 evaluation and cost across small gaps, near tangency and large radius remain open. The earlier exact gradient recurrence showed severe cancellation in this regime. A nonlinear wall law, a spatially inverted permeability or an unspecified membrane flux needs its own integrand. Shifting disabled or handled by projection adds no integral. Even the deferred polynomial $W^5$ would change the degree alone. [Coupling inventory](boundary-coupling-integrals.md#summary-of-the-core-moment-integrals) · [Gradient conditioning measurements](circle-boundary.md#3-the-exact-closed-form-and-why-it-fails-numerically)

Implementation scope can be checked in the [live disc term](../../src/warpSPHBoundaries/fluxbridge/discs/terms.py), parked disc requests (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_disc_evaluate.py`), material action (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_disc_material.py`), sector action (`5092c76:parked/src/warpSPHBoundaries/fluxbridge/_disc_sector.py`) and parked pressure restrictions (`5092c76:parked/src/warpSPHBoundaries/evaluator.py`).

### Normalized evaluator

For the plots the centre is $(-d,0)$ and the outward axis is $+x$. The full disc has $I_{e_y}[W]=0$ and zero mixed diagonal-frame tensor components by reflection. A supplied oblique gate or a partial exposed arc breaks that symmetry. The half-plane tests use $3x+4y>0$. The cutoff line uses $(3x+4y)/5=1/8$.

| Evaluation group | Construction |
| --- | --- |
| Volume | Apply the radial divergence formula below at each occupied knot. For a layer $(k-r)^n$, the radial primitive reduces to a finite polynomial by expanding $k-tr=(k-r)+r(1-t)$ on $0\le t\le1$. The coefficients $\int_0^1t^p(1-t)^j\,dt=p!j!/(p+j+1)!$ use integer products. The first mass and first Laplacian use integration by parts around the physical circle. [Implementation](../../scripts/disc_moments/volume.py) |
| Tensor | With $e=y/r$, radial integration gives the primitives $W(r)-W(0)$ and $rW_r(r)-W(r)+W(0)$ multiplying $ee^T\,d\theta$. A retained query ray has zero radial flux. The circle endpoints split at knot and gate intersections. The evaluator shares radial moments among components. [Implementation](../../scripts/disc_moments/tensor.py) |
| Surface and coverage | Integrate $1,x,y,W,xW,yW$ and the cone on the exposed physical arc inside support. Reflection changes the sign of the transverse first moments. Intersect the offset line with both discs for the chord traces. The cone gradient and the two areas use the whole lens or its specified sector. [Implementation](../../scripts/disc_moments/surface.py) |

The disc volume evaluator has one scalar output per request. Occupancy, Morris and the radial second derivative each use the normal flux of their own radial primitive. The two axial first moments each use an angularly weighted boundary trace of the requested profile. The transverse gradient moment uses the angular integral alone. The axial gradient moment requires the trace minus that transverse integral. Both are local intermediates in the axial calculation, and only the axial result leaves the interaction. [Request-specific contractions](../../scripts/disc_moments/volume.py)

### Exterior of a circular cavity

For a cavity, the solid occupies the complement of the filled circle. The
kernel gradient, normalized tensile gradient, constant Laplacian and first
moments of $W$ and $\Delta W$ have zero full-support integrals. The full-support
$C-\lambda I$ also vanishes. Their cavity terms therefore reverse the sign of
the corresponding filled-disc terms at the same query and support. The gap
and signed normal reverse together, which preserves the position on the circle.

For occupancy and Morris viscosity, the full-support integrals are $1$ and
$2\pi W(0)$, respectively. The scalar reduction evaluates the angular
fraction on the exterior side at each support knot and reverses the flux on
the physical circle. On a clipped arc the two rim angles are
$\operatorname{atan2}(s,c)$ for the disc and $\operatorname{atan2}(s,-c)$ for
the cavity, where $s\geq0$ and $c$ are the unnormalized sine and cosine of
the intersection angle. A concentric cavity reduces to the radial tail from
the circle to each kernel knot. The candidate search includes queries whose
support intersects the exterior, including supports wholly in the solid.

### Second Laplacian moment and rigid-rotation trace

Let $P$ be homogeneous of degree two and let $K_\Delta=W_{rr}+W_r/r$.
Write $W/C=\sum_n c_n(k-r)^n$ for a kernel layer of radius $k$ at unit
support. The profile $rK_\Delta/C$ is a polynomial of degree one less than
the layer, with coefficient of $(k-r)^j$ given by

$$
b_j=k(j+1)(j+2)c_{j+2}-(j+1)^2c_{j+1}.
$$

For $A(r)=r^{-3}\int_0^r t^2\sum_j b_j(k-t)^j\,dt$,
the radial field $C P(y)y A(r)/r$ has divergence $P K_\Delta$.
Thus the existing quadratic volume calculation applies with this combined
profile. Its physical arc uses the normal factor and the shared $du/r$
Carlson measure, while the query-centred rim uses the corresponding
finite radial primitive. In the radial frame the mixed component is zero
by reflection. The transverse request contracts $P=y_y^2$. The axial
request uses the trace integral minus the transverse integral within that
interaction. The trace request contracts $P=r^2$ directly and skips the
transverse contraction. The three launches each write one scalar and hold
the centred coefficients and moments locally.

For outward radial unit vector $n$ and tangent $t=(-n_y,n_x)$, the world
component at indices $i,j$ is
$n_i n_j L_{xx}+t_i t_j L_{yy}$. The scalar evaluator can apply these two
weights to the same primitive via a weighted trace and transverse moment.
On a concentric disc of radius $R<h$, integration over the angle makes the
diagonal moments equal and the mixed moment zero. With full support,
integration by parts reduces the trace to $4\int W\,dA=4$ and each
diagonal component to $2$. Each second Laplacian moment and the trace are
dimensionless.

The world-frame probe uses physical displacement and support inputs,
including $R=1/4$ and $h=1/16$ from `obstaclePair` at its configured
resolution. It checks axis-aligned, oblique, reflected, full-support and
concentric configurations. The same probe assembles the Hessian from
the measured radial tensor $H^r$ and the projected tensor $P$ as
$H=H^r+\mathrm{tr}(P)I-P$, rotates it into the world frame and scales it
by $h^{-2}$. The [Maple checker](../../maple/60_disc_world_moments.mpl)
integrates the Cartesian monomials with the independent Legendre reference
in physical units. The [probe driver](../../scripts/check_disc_world_moments.py)
is a field validation and the inventory viewer times the individual
normalized radial-frame Laplacian requests.

On one clipped arc put $a=|d-\rho|$, $b=d+\rho$, $H=q-a$, $v=(r-a)/H$ and $z=2v-1$. The Carlson moments already contain one factor of $v$. The volume angular weight has precisely this factor,

$$
\frac{(r^2-a^2)(b^2-r^2)}{H(b^2-a^2)}
= v\,(r+a)\left(1-\frac{Hv}{b-a}\right)\left(1+\frac{Hv}{b+a}\right).
$$

For $P=vQ$, with $Q(z)=\sum_j q_j z^j$, its $du/r$ contraction is the arc prefactor times $\sum_j q_j\langle vz^j\rangle$. For $du$ use the coefficients of $rQ$. The three factors following $v$ are linear in $z$. For a degree-$k$ layer, the first mass moment therefore reaches degree $k+1+3$, and the quadratic gradient moment reaches $(k-1)+2+3$. At $k=11$ both require moments through $j=15$. For the other requests, the normal factor adds two degrees to $W$, $-W_r$, or $W_{rr}$, giving $k+2$ for occupancy, $k+1$ for Morris, and $k$ for the radial second derivative. The first Laplacian uses $rW_{rr}+W_r$ of degree $k-1$ times the three angular factors, giving $k+2$. A request of degree $j$ uses $j+1$ coefficients. [Centred measure and prefactor](disc-wendland6.md#a-single-generating-integral-for-the-polynomial-weights) · [Symbolic check](../../maple/55_disc_arc_flux.mpl)

For Wendland4 and Wendland6, write $W=Cw$ at unit support, with $w(0)=1$ and $e=y/r$. The boundary calculation uses $w_r/r=-A F$ and retains the deficit factors

$$
(A,F)=\begin{cases}
(56/3,(1-r)^5(1+5r)), & \text{Wendland4},\\
(22,(1-r)^7(1+7r+16r^2)), & \text{Wendland6}.
\end{cases}
$$

Let $P_{jk}=\int_\Omega (W_r/r)e_je_k\,dA$ and $H^r_{jk}=\int_\Omega W_{rr}e_je_k\,dA$. Since $\partial_{xx}W=W_{rr}e_x^2+(W_r/r)e_y^2$, the divergence theorem gives

$$
H^r_{xx}=\int_{\partial\Omega}\partial_x W\,n_x\,ds-P_{yy},
\qquad
H^r_{yy}=\int_{\partial\Omega}\partial_y W\,n_y\,ds-P_{xx}.
$$

The support circle contributes zero because $W_r(1)=0$. On the physical disc arc, the projected trace uses the exact polynomial $(w-1)/r^2$. Its other factors separate the poles as $F/r=1/r+(F-1)/r$ and $F/r^2=1/r^2+(F-1)/r^2$. The remainders are polynomials since $F(0)=1$ and $F'(0)=0$. The trace, diagonal difference and Cartesian Hessian flux share one set of centred radial moments at each arc endpoint. For the mixed component, the transverse coordinate changes the integration variable to $r$, leaving a finite polynomial integral and a logarithmic residual. Evaluating the primitive at the gate intersections also gives the restricted projection. The factored evaluator carries 11 local coefficients for Wendland4 and 14 for Wendland6. It avoids the cancellation from summing raw radial powers. [Maple identities for the fluxes and residuals](../../maple/59_disc_tensor_factorization.mpl)

The count of two independent elliptic integrals describes the symbolic reduction. The tensor evaluator also uses Carlson $R_D$ at repeated arguments to compute two elementary residuals stably. For example, substituting $v=(1+u)^{-1/2}$ gives

$$
\frac{x-\arctan x}{x^3}
=\int_0^1\frac{v^2}{1+x^2v^2}\,dv
=\frac{R_D(1+x^2,1+x^2,1)}{3}.
$$

For the mixed component put $k=t/(2+t)$. Pairing the two halves of the integration interval gives

$$
\int_0^1\frac{v}{1+t v}\,dv
=\frac{1-k(1-k) R_D(1-k^2,1-k^2,1)/3}{2+t}.
$$

These identities have finite limits at zero. The tensor implementation uses half-angle reduction for the arctangent argument and the shared Carlson duplication. The [independent Maple oracle](../../maple/disc_inventory_reference.mpl) integrates piecewise radial profiles on Legendre arcs. Its odd transverse integrals reduce by $y_y\,d\phi=\pm r\,dr/d$ on a monotone arc with positive angular measure.

## 1. Reduce each kernel piece to boundary arcs

Use physical lengths. Split the occupied support into cells at the radial kernel knots and any imposed cutoffs. Rotate coordinates so the disc centre is $(d,0)$ relative to the query. Expand each field monomial in this frame. On one kernel piece each scalar integrand becomes a finite sum of $cP(y)r^p$, where $P=y_1^i y_2^j$ and $m=i+j$. A term $c_n r^n$ of $W$ contributes as follows.

| Requested profile | Coefficient | Power $p$ | Spatial weight |
| --- | --- | --- | --- |
| $W$ | $c_n$ | $n$ | $y^\beta$ |
| $K_1$ | $-n c_n$ | $n-2$ | $y^\beta$ |
| $W_{rr}$ | $n(n-1)c_n$ | $n-2$ | $y^\beta$ |
| $W_r/r^3$ | $n c_n$ | $n-4$ | $y^\beta y_j y_k$ |
| $W_{rr}/r^2$ | $n(n-1)c_n$ | $n-4$ | $y^\beta y_j y_k$ |

For every surviving coefficient $m+p+2>0$, including the two angular rows and the cone. Euler's identity therefore gives an exact flux on a cell $C$ with outward unit normal $n_C$,

$$
\int_C P r^p\,dA
=\frac{1}{m+p+2}\int_{\partial C}
 P r^p\,(y\cdot n_C)\,d\ell .
$$

An excised circle of radius $\epsilon$ about the query has flux of order $\epsilon^{m+p+2}$ and disappears in the limit. Keep the arcs on **both sides of each kernel knot** with their respective coefficients and normals. These per-monomial fluxes can differ there. On a query-centred circle of radius $s$ their contribution is elementary,

$$
\frac{\pm s^{m+p+2}}{m+p+2}\int_{\theta_0}^{\theta_1}
 P(\cos\theta,\sin\theta)\,d\theta .
$$

The sign is positive on the outer rim of a cell and negative on its inner rim. Thus only the physical disc arc and any boundary introduced by the wall law need further examination. Two familiar contractions skip the area reduction altogether. With $\Gamma$ the disc boundary inside support and $n$ its outward normal,

$$
\textcolor{#AD651E}{G}=-\int_\Gamma W n\,d\ell,\qquad
L_0=\int_\Gamma (y\cdot n)\frac{W_r}{r}\,d\ell .
$$

These follow from $W(h)=W_r(h)=0$. They exhibit the same disc-arc integrals as the general reduction.

## 2. Separate the elementary disc arcs

Let $R>0$ be the disc radius and take $d>0$. Set

$$
a=(d-R)^2,\quad b=(d+R)^2,\quad \delta=R^2-d^2,\quad
z=r^2,\quad D(z)=(z-a)(b-z).
$$

For a radial layer $l<r<u$, the ungated physical arc runs from $z_0=\max(a,l^2)$ to $z_1=\min(b,u^2)$ on each half-circle whenever $z_0<z_1$. On a query-centred rim of radius $s>0$, retain the angles with $2ds\cos\theta\ge d^2+s^2-R^2$. This also identifies wholly occupied or empty rims. Pressure and approach gates further intersect those intervals.

Split each arc at its nearest or farthest point if necessary, so $z$ is monotone, and order its limits by increasing $z$. On its upper or lower half write $\sigma=+1$ or $-1$. Starting from $y=(d-R\cos\phi,\,\sigma R\sin\phi)$ for $0\le\phi\le\pi$ gives

$$
y_1=\frac{z-\delta}{2d},\qquad y_2=\frac{\sigma\sqrt{D(z)}}{2d},
\qquad d\ell=\frac{R\,dz}{\sqrt{D(z)}},\qquad
y\cdot n=\frac{z+\delta}{2R}.
$$

Consequently the physical arc's contribution to the area moment of $P r^p$ is exactly

$$
\frac{\sigma^j}{2(2d)^m(m+p+2)}
\int_{z_0}^{z_1}(z-\delta)^i(z+\delta)
 D(z)^{j/2}\,z^{p/2}\frac{dz}{\sqrt{D(z)}} .
$$

Three cases decide what remains.

1. **Odd transverse degree $j$.** The square root of $D$ cancels. The substitution $r=\sqrt z$ leaves integer powers of $r$, elementary even on an asymmetric arc. Upper and lower contributions cancel on reflection-symmetric domains.
2. **Even $j$, even radial power $p$.** The original circle integrand is rational in $\tan(\phi/2)$, including negative even $p$. These arcs are elementary.
3. **Even $j$, odd $p$.** Set $Y=\sqrt{zD(z)}$. The remaining differential is a finite sum of $z^k dz/Y$ for integer $k$, since $z^{p/2}/\sqrt D=z^{(p+1)/2}/Y$. Increasing the field degree adds only polynomial factors. Negative radial powers introduce possible poles only at $z=0$, a root of the same cubic.

For example, the constant term of the cone trace integrates the normal by elementary circle geometry. Its term proportional to $r$ can enter case 3. A density profile with only even radial powers on the occupied pieces lies entirely in cases 1 and 2.

## 3. Two non-elementary endpoint values

Suppose $0<a<b$. Define $J_k=\int_{z_0}^{z_1} z^k dz/Y$. Differentiating $z^kY$ gives the reduction

$$
[z^kY]_{z_0}^{z_1}
=-(k+\tfrac32)J_{k+2}+(k+1)(a+b)J_{k+1}
 -(k+\tfrac12)ab J_k .
$$

For integer $k\ge0$ solve for $J_{k+2}$. For $k\le-1$ solve for $J_k$ from the next two indices. Both multipliers are nonzero in their stated domains. **Only $J_0$ and $J_1$ survive.** In particular the apparent inverse powers from projected viscosity introduce no third-kind elliptic integral.

Set $\kappa^2=(b-a)/b$ and $\psi(z)=\arcsin\sqrt{(b-z)/(b-a)}$. Write $\Delta H=H(\psi(z_0),\kappa)-H(\psi(z_1),\kappa)$. Substitution of $z=b(1-\kappa^2\sin^2\psi)$ gives

$$
\boxed{J_0=\frac{2}{\sqrt b}\,\Delta F,\qquad J_1=2\sqrt b\,\Delta E}.
$$

Here $F$ and $E$ are **Legendre's incomplete elliptic integrals**. Their upper limit $\psi$ is the amplitude determined by the arc endpoint, and $\kappa$ is the modulus. Interfaces taking the parameter use $\kappa^2$. The two definitions are

$$
F(\psi,\kappa)=\int_0^\psi\frac{d\theta}{\sqrt{1-\kappa^2\sin^2\theta}},
\qquad
E(\psi,\kappa)=\int_0^\psi\sqrt{1-\kappa^2\sin^2\theta}\,d\theta .
$$

On a whole half-circle the amplitudes are $0$ and $\pi/2$, giving the complete integrals. On a clipped arc the two endpoint differences above give $J_0,J_1$.

**Carlson's integrals** express those same endpoint values using three algebraic arguments. Let $Q(t)=\sqrt{(t+x)(t+y)(t+z)}$ with the positive square root for $t>0$ in this real disc geometry. Then

$$
R_F(x,y,z)=\frac12\int_0^\infty\frac{dt}{Q(t)},
\qquad
R_D(x,y,z)=\frac32\int_0^\infty\frac{dt}{(t+z)Q(t)} .
$$

$R_F$ is symmetric in all three arguments. The extra factor $1/(t+z)$ in $R_D$ singles out its third argument and leaves the first two interchangeable. These equations define the functions. Carlson duplication is an algorithm for evaluating their values to numerical precision. [NIST definitions of Carlson's integrals](https://dlmf.nist.gov/19.16#i)

For $s=\sin\psi$, $X=1-s^2$ and $Z=1-\kappa^2s^2$,

$$
F=sR_F(X,Z,1),\qquad
E=F-\frac{\kappa^2s^3}{3}R_D(X,Z,1).
$$

Distinct arc endpoints can require distinct evaluations. All monomials, components, kernel pieces and reflected arcs ending at the same $z$ can reuse the pair for that particle and disc. [NIST definitions of $F,E$](https://dlmf.nist.gov/19.2#ii) · [NIST conversion to symmetric integrals](https://dlmf.nist.gov/19.25#i)

### Standalone Warp elliptic endpoints

The [Warp functions](../../src/warpSPHBoundaries/fluxbridge/math/elliptic.py)
take the normalized chart $0\le X\le Y\le1$. They share the square roots
and shifts in Carlson's duplication and use the degree-five terminal
polynomials. The relative spread $(\max-\min)/\max$ falls below $2^{-5}$
in FP32 or $2^{-10}$ in FP64 before evaluating those polynomials. The
normalized deviations about both Carlson means are at most
$\delta=\text{spread}/(1-\text{spread})$. The larger of the two
tail bounds, $4\delta^6$, is below $4.6\times10^{-9}$ in FP32 and
$3.6\times10^{-18}$ in FP64. These are duplication truncation bounds.
[Carlson's algorithm, equations (9)–(14) and (34)–(41)](https://arxiv.org/abs/math/9409227)

For the iteration bound let $r$ be the middle argument divided by the
largest. One duplication raises $r$ to at least $\sqrt r$, since its
shift is at least the geometric mean of those two arguments. Starting
with a positive representable middle argument, eight FP32 or eleven FP64
rounds suffice to reach $r\ge1/2$. The next round brings the smallest
argument above $0.4$ times the largest. The relative spread then falls
by at least a factor two per round. Five more FP32 or ten more FP64
rounds suffice, giving caps of 14 and 22. Typical endpoints stop earlier.

For $Y\ge1/2$, the usual difference for $E$ above is well-conditioned
because $R_F-(1-Y)R_D/3\ge YR_F$, by the integral definitions.
For $0<Y<1/2$ use a nonnegative representation with $m'=(Y-X)/(1-X)$,
where $m'$ is the complementary parameter:

$$
E=s\left[m'R_F(X,Y,1) + (1-m')
          \left(\frac{Y-X}{3}R_D(X,1,Y)+\sqrt{X/Y}\right)\right].
$$

The second-kind term is accumulated with the prefactor $Y-X$ already
included in the duplication, so a separately unrepresentable $R_D(X,1,Y)$
does not have to be formed. This uses the same duplication as the first
kind, with the second-kind index switched. At $X=Y=0$, the bare $R_F$ and
$R_D(X,Y,1)$ diverge and the physical endpoint has $E=1$.
[Nonnegative Legendre form](https://dlmf.nist.gov/19.25.E10)

Run the standalone [checker](../../experimental/check_carlson.py) in the Warp
environment with Core's precision set before startup. It compares both
returned pairs with the [Maple Legendre reference](../../maple/carlson_reference.mpl)
on the exact rational input values. The accuracy sweep includes complete
and incomplete endpoints, subnormal complementary arguments and the
singular complete limit. The timing sweep repeats the regular argument
grid and reports endpoint pairs per second. Each pair is a single
invocation of the shared duplication.

```bash
warpSPHCore_PRECISION=float32 python experimental/check_carlson.py --device cpu --maple ~/maple2026/bin/maple
warpSPHCore_PRECISION=float64 python experimental/check_carlson.py --device cuda:0 --maple ~/maple2026/bin/maple
```

Run each device at both precisions. CSVs, Maple output and CUDA resource
reports go to the ignored `results/carlson/` directory.

The [interactive report](../../results/special-functions/index.html#rf) uses
a separate one-output kernel for each function. It interpolates over
independently checked vertices on both linear and logarithmic input axes.
On the logarithmic plot the separate strip shows the measured $X=0$
boundary. The inspector shows the selected measured value and its
Maple reference. Infinite values have a separate marker and never set
the color limits.

The work estimate counts each scalar addition, subtraction,
multiplication, division and square root as one operation. It omits the
discarded output, unary signs, comparisons and integer operations.
A separate diagnostic counts duplication rounds using the same step
and stopping test as the evaluator. The report gives means over the
visible vertices and the first 65,536 inputs of the random timing
workload. Compiler fusion, reciprocal transformations and the cost of
square roots make this a formula count.

Each timed evaluation receives its own random point, uniform in the
triangle $0\le X\le Y\le1$. Sorting two independent uniform draws
produces that point. Each batch takes a prefix from a fixed seed, so
the functions and devices see the same sequence at a given precision.
The register and memory figures are per compiled entry at 256 threads
per block. CUDA reports theoretical occupancy.

```bash
for precision in float32 float64; do
    for device in cpu cuda:0; do
        warpSPHCore_PRECISION="$precision" python experimental/check_carlson.py \
            --isolated --device "$device" --repeats 11 --maple ~/maple2026/bin/maple
    done
done
python scripts/special_function_report.py
```

**Why keep both?** Already at $P=1$, physical arc terms with $p=-1$ and $p=1$ give, up to constant factors, $J_1+\delta J_0$ and $J_2+\delta J_1$. Substituting the recurrence at $k=0$ gives coefficient rows $(\delta,1)$ and $(-ab/3,\,2(a+b)/3+\delta)$ in $(J_0,J_1)$ after extracting the elementary endpoint term. Their determinant is $8\delta R^2/3$, generically nonzero. A single fixed combination of the two would lose information across requests.

## 4. What clipping and degeneracy change

- **Affine pressure.** Clip to $p_0+g\cdot y>0$. Keep the surviving disc and knot arcs and the chord closing each cell. On the chord use $y=y_0+ut$ with $y_0\perp t$, $\lVert t\rVert=1$ and $r^2=\lVert y_0\rVert^2+u^2$. Its flux and its moving-interface integral $\int y_j K_1\,d\ell/\lVert g\rVert$ are elementary straight-line moments. The latter holds for $g\ne0$ at regular offsets. Constant pressure selects the whole or empty domain. [Straight-line primitives](triangle-polygon-moments.md#what-the-line-primitive-actually-integrates)
- **Approach-only viscosity.** If $v_i-u_b=b_v+B y$, the gate is $b_v\cdot y+y^T B y>0$. For rigid motion the added boundary is a line through the query with zero radial flux. For affine motion a nonradial part of the conic has $y=r_* e_\theta$ with $r_*=-b_v\cdot e_\theta/(e_\theta^T B e_\theta)>0$. With the cell on the left of an oriented contour, $(y\cdot n)d\ell=y_1dy_2-y_2dy_1=r_*^2 d\theta$. The cutoff contributes $\int P(e_\theta)r_*^{m+p+2}d\theta/(m+p+2)$ with oriented limits. Both $e_\theta$ and $r_*$ are rational in $\tan(\theta/2)$, so this integral is elementary. Retain intervals inside the disc, radial layer and active boundary, split at poles, intersections and tangencies. On rays where the quadratic coefficient vanishes, the linear coefficient decides the gate. Any boundary ray itself has zero radial flux. Intersections require solving algebraic endpoint equations. Sorting these reliably near repeated roots remains a numerical issue.
- **Wedge counts and surface loads.** Wedge rays likewise have zero radial flux and area uses $p=0$. For an actual surface integral along the physical circle use $d\ell=R\,d\phi$. A Cartesian-polynomial traction, nodal test or prescribed flux becomes a finite trigonometric polynomial. A torque lever or the circular normal adds at most one trigonometric factor per component. Polynomial traces in arc length are also elementary here by integration by parts. A Cartesian-polynomial trace multiplied by a piecewise-polynomial radial kernel uses the same arc parity test and elliptic pair as above.
- **Empty, concentric and contained overlaps.** External tangency or disjoint discs give zero area. At $d=0$ the upper radial bound is $\min(R,h)$ and all disc and knot arcs are query-centred. If the support is wholly inside the solid, only query-centred arcs and imposed cutoffs remain. Conversely a disc wholly inside an off-centre support still has a physical boundary and generally needs complete elliptic values if a whole half-circle lies in one cell. A solid exterior can be evaluated by subtracting the bounded disc from the same gated support.
- **Query on the physical contour, $d=R$.** Now $a=0$ and the elliptic curve degenerates. On $0\le\phi\le\pi$ use $r=2R\sin(\phi/2)$ directly. The substitution $u=\tan(\phi/4)$ makes the complete weighted arc differential rational. Combine all coordinate factors before taking an endpoint at the query. At tangency an isolated arc has zero length. These exact limits impose no lower bound on $R/h$.

## Verification and numerical scope

For values on a specific geometry, use the [callable Maple reference and worked examples](../validation.md#maple-reference-for-2d-wall-integrals).

Run `bash maple/verify_scripts.sh 31_disc_moment_basis` from the checkout root. Maple checks the flux, the circle geometry, the Laurent recurrence, both Legendre seeds and reductions from $J_{-3}$ through $J_7$. For an off-centre clipped lens, it also checks the reconstructed **area integral** of $r$ by differentiating it as the support grows. Its derivative is the independent circular-shell value $2h^2\theta$, with $2\theta$ the occupied angle, and its integration constant is fixed by external tangency. For the normalized cubic spline it compares the two sides of the internal knot and the disc arcs with independent radial-shell integration at $d=R=h/2$. Separate checks cover an affine conic flux, a mixed tensor component against independent Cartesian slices on a half-disc, and a one-sided moment for a particle exactly on the disc. [Reproducible Maple checks](../../maple/31_disc_moment_basis.mpl)

The recurrence proves which integrals suffice. It can amplify roundoff, especially when reconstructing small support deficits or subtracting nearly equal endpoint values. The exact classification gives a target for finite-precision evaluation. It assumes no curvature expansion, truncation order or radius-dependent modeling error.

## Normalized gradient and direct Laplacian experiment

[Disc field report](../../results/disc-moments/disc-fields.html) · [Warp diagnostic](../../experimental/disc_moments/arc.py) · [Normalized Maple checks](../../maple/55_disc_arc_flux.mpl)

**The original forward radial-power recurrence fails in ordinary precision.** At exact contact with $R/h=4$, the Wendland4 CUDA FP32 direct Laplacian is $-18.14$ against $-0.21248$ from the independent area moments. Both endpoint seeds on that line are elementary.

Write $d=\lVert x-c\rVert/h$, $\rho=R/h$, $a=|d-\rho|$, $b=d+\rho$, $B=4d\rho$, and $\delta=(\rho-d)b$. On the half-angle $u$, $r^2=a^2+B\sin^2u$. Each truncated kernel layer ends at $q=\min(b,\text{knot})$ and shares its two reflected arcs. Define $M_p=\int_0^{u_q}r^p\,du$. For a layer $k(r)=\sum c_n r^n$, the two dimensionless outputs are

$$
h G_{\rm out}=-\frac{2C_2}{d}\sum_n c_n[(\rho^2+d^2)M_n-M_{n+2}],
\qquad h^2 L_0=2C_2\sum_{n\ge1} n c_n[M_n+\delta M_{n-2}].
$$

Here $G_{\rm out}$ is the component along the direction from disc centre to query. A concentric query has $G=0$ and $h^2L_0=2\pi C_2\rho k'(\rho)$ inside support. A boundary at minimum distance $a\ge1$ gives zero flux for both operators, whether the support lies inside or outside the disc.

For $a>0$ let $s=\sin u_q$, $c=\cos u_q$, $z=(a/q)^2$, $x=zc^2$. Carlson homogeneity applied at the **near end** gives a single joint evaluation $F=R_F(x,1,z)$, $D=z R_D(x,1,z)$. Then

$$
M_{-1}=sF/q,\qquad M_0=\operatorname{atan2}(s,c),\qquad
M_1=sq[zF+(1-z)D/3].
$$

For $a=0$ the product $\delta M_{-1}$ vanishes in the flux limit and $M_1=bs^2/(1+c)$. The other powers follow from differentiating $B\sin u\cos u\,r^p$,

$$
(p+2)M_{p+2}=(p+1)(a^2+b^2)M_p-p a^2 b^2 M_{p-2}-Bsc\,q^p.
$$

On five off-contact arcs, Maple evaluates $M_{-1},M_0,M_1$ independently from the far turning point using the Legendre forms. Across those 15 checks the maximum relative error is $1.82\times10^{-7}$ on CUDA FP32 and $2.69\times10^{-16}$ on CUDA FP64. The probes include a whole circumference, near contact and near knot tangency.

On the contact example, CUDA FP32 gives $M_0,M_1$ to relative errors below $6\times10^{-8}$. The relative error reaches 2.7% at $M_6$ and $M_8$ has the wrong sign. The kernel coefficients have yet to enter the calculation. Replacing Carlson or rearranging the final dot product alone cannot fix this recurrence.

Two checks use the sign and magnitude of the physical outputs. On a partial shell the occupied angle has half-width $\theta$ toward the centre. Since $W$ decreases, $0\le-hG_{\rm out}\le 2C_2\int_0^1 k(r)\,dr$ follows by bounding $\sin\theta$ by one. For the direct Laplacian the full-ball integral vanishes, so any occupied subset has $|h^2L_0|\le\pi C_2\int_0^1 |(rk')'|\,dr$. Maple encloses the last integral on each knot interval by integrating the absolute Bernstein coefficients. These bounds can reject a measured field without using FP64 as its reference.

### Higher powers from Carlson duplication

Put $s=\sin u_q$, $c=\cos u_q$, $z=a^2/q^2$. Use $X=(\sin u/s)^2=1/(1+T)$, so $T$ runs from zero at the clipped endpoint to infinity at the nearest point. Then $r^2/q^2=z+(1-z)X$. The needed moments of $X$ come from two generating functions. With $b_j=\binom{2j}{j}/4^j$,

$$
\int_0^{u_q}X^j\,du
=s[t^j]R_F(c^2,1-t,1-t),\qquad
\int_0^{u_q}X^j\,\frac{du}{r}
=\frac{s}{q b_j}[t^j]R_F(zc^2,1,z(1-t)),\quad a>0.
$$

In the first identity the two repeated factors in Carlson's defining integral give $(T+1-t)^{-1}$. For the second, rescale the integration variable to $zT$; the single varying factor contributes $(1-tX)^{-1/2}$. The binomial identity for $(z+(1-z)X)^k$ then gives $M_{2k}$ and $M_{2k-1}$. For the largest requested power, $13$, only coefficients through $t^7$ can enter. No value of $t$ is chosen. Each coefficient of a product uses finite convolution through its own degree. [Carlson integral definition](https://dlmf.nist.gov/19.16.E1) · [Duplication identity](https://dlmf.nist.gov/19.26.iii)

The [coefficient evaluator](../../experimental/disc_moments/power_coefficients.py) uses the shared scalar Carlson duplication step for the constant component. It carries the other coefficients through the same roots, shift and division by four. It runs the existing FP32/FP64 duplication limits (14/22 rounds) and uses the inverse square root of the common arithmetic mean at termination. This is a numerical evaluation of the generating functions. The fixed-order coefficient extraction gives the exact moment identity; a uniform floating-point error guarantee for the evaluator remains open. Each parity uses one shared duplication per distinct endpoint.

At exact contact $M_{-1}$ has a logarithmic singularity, while every requested angular product has a finite limit. For odd $p=2k+1$, set $v=(1-\cos u)/(1-c)$. Then $r^p\,du=b^{2k+1}(1-c)^{k+1}v^k[2-(1-c)v]^k\,dv$. Expanding the last factor as $[(1+c)+(1-c)(1-v)]^k$ gives a finite sum of nonnegative polynomial integrals. The even powers still use the first generating function.

Integration by parts also removes the $1/d$ in the gradient. Write $w$ for one dimensionless kernel layer. With $\phi=2u$, $r\,dr/d\phi=\rho d\sin\phi$. The endpoint term $w\sin\phi$ vanishes at a whole-arc endpoint or a layer knot. This gives

$$
hG_{\rm out}=4C_2\rho^2d\int_0^{u_q}\sin^2(2u)\,\frac{w'(r)}{r}\,du,
\qquad \sin^2(2u)=4s^2X(1-s^2X).
$$

The same finite moments supply this angular weight. At $d=0$ the gradient is exactly zero. For near-centre queries the new expression retains the factor $d$ explicitly.

**Loss in the earlier radial-power sum.** The table records CUDA FP32 Wendland6 before the [factored radial integral](disc-wendland6.md). The middle column combines the measured moments with Maple coefficients in high precision. At the second point the Laplacian contributions have absolute sum about $1.14\times 10^9$ times the magnitude of their total. Improving only the arithmetic in the final sum would leave most of the error.

| $(R/h,d)$ and flux | Independent Maple | From measured moments | Warp output |
| --- | ---: | ---: | ---: |
| $(4.8125,4.40625)$, $hG_{\rm out}$ | $-0.3073393$ | $-0.3363310$ | $-0.3362532$ |
| $(0.9375,0.046875)$, $h^2L_0$ | $-0.0003473262$ | $+0.1438232$ | $+0.1456129$ |

[Maple checks](../../maple/55_disc_arc_flux.mpl) · [Measured contributions](../../results/disc-moments/cuda-0/float32/wendland6-contraction.csv)
