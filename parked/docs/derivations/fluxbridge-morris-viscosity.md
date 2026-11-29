# Regularized Morris viscosity

`Request(alpha, profile='viscosity_morris')` integrates

\[
 \int_S y^\alpha K(r)\,dA,\qquad
 K(r)=\frac{W'(r)r}{r^2+h^2/400},\quad y=x_{solid}-x_{query}.
\]

The regularization is the consuming fluid operator's `0.0025 H²`, with `H`
the support radius. It is not replaced by the unregularized Laplacian. The
current request domain is 2D, degree zero through two, without query derivatives;
units are `L^(degree-2)`. All four kernels use their actual polynomial pieces.

## Finite radial and angular reduction

Normalize by `h`, and put `e=1/20`. Exact polynomial division gives, per kernel
piece, `K = P(r) + (a+b*r)/(r²+e²)`, with rational compiler coefficients. The
existing collected Green producer integrates `P`; only two scalar integrals
remain: `Q0=int 1/(r²+e²)` and `Q1=int r/(r²+e²)`.

For a homogeneous monomial `p` of degree `d`, the exact angular decomposition
`p = mean*r^d + D_theta A`, `D_theta=-y*partial_x+x*partial_y`, gives

\[
 \int p K=\overline p\int r^d K+
 \int_{\partial S} A(-y,x)\cdot n\ K\,ds.
\]

The circular support flux is zero. Degree-one monomials have zero angular
mean. At degree two, `r²*(a+b*r)/(r²+e²)=a+b*r-e²*(a+b*r)/(r²+e²)`.
Thus **six requested moments need only the same two scalar primitives**;
anisotropic contributions are elementary edge recurrences through degree three.
No per-moment dilogarithm evaluation or stored primitive pack is needed.

## Scalar edge primitives

On a straight edge, let `s` be its tangential coordinate, `c>0` its absolute
height, `r²=s²+c²`, `theta=atan2(s,c)`, `B=sqrt(c²+e²)`,
`q=(B-c)/(B+c)` and `t=e/(B+c)`. For truncation radius `R`, define

\[
\begin{aligned}
 F_0(\theta)&=\tfrac12\{[2\log(B+c)-\log(R^2+e^2)]\theta
 -\Im\operatorname{Li}_2(-q e^{2i\theta})
 +\Im\operatorname{Li}_2(-e^{2i\theta})\},\\
 J(\theta)&=\tfrac\pi2\theta
 -\Re\operatorname{Li}_2(-it e^{i\theta})
 +\Re\operatorname{Li}_2(-it e^{-i\theta}),\\
 F_1(s)&=c\operatorname{asinh}(s/c)-eJ(\theta)
 -[R-e\arctan(R/e)]\theta .
\end{aligned}
\]

The clipped compact edge correction is `sign(height)*Delta F_k`. Triangle
Green flux additionally includes the complete angular tail; polygon reduction
supplies the exact full-disk moment through its existing winding convention.
The zero-height edge has its removable geometric limit. Full-disk radial
integrals are `log(1+R²/e²)/2` and `R-e*atan(R/e)`.

`Li2` is an analytic special function, not an integral-profile approximation.
Reflect arguments with real part above 1/2 using
`Li2(z)+Li2(1-z)=pi²/6-log(z)*log(1-z)`. Then set `w=-log(1-z)` and integrate
the Bernoulli generating function:

\[
 \operatorname{Li}_2(1-e^{-w})=
 w-\frac{w^2}{4}+\sum_{k\ge1}\frac{B_{2k}w^{2k+1}}{(2k+1)!}.
\]

The mapped arguments have `|w|<1.1`, within the nearest singularity at `2*pi`.
Runtime uses a fixed Horner polynomial with six exact Bernoulli coefficients
in FP32 and twelve in FP64. Coefficients come from exact rational algebra;
there is no convergence loop, fitted profile, numerical integration or wider
arithmetic. Independent area rules validate the complete physical kernel,
rather than reproducing these endpoint formulas.

## Physical contractions and no-slip balance

The fixed-wall consumer supports free-slip reflection and full no-slip
reflection. With the same local wall/fluid density, the Morris pair density
ratio is two: reflected acceleration is `2*nu*packing*int K*(v_i-v_ext)`.
Morris ignores the artificial-viscosity approach clamp, as does the fluid law.

`wallViscosityClosure='noslipMoment'` uses the actual geometric moments for
the quadratic continuation `v_ext(s)=a*s+L*s²/2`, `v_ext(d)=v_i`. For either
Morris or projected viscosity, form the fixed-frame matrices `T0,T1,T2`, then

\[
 G=T_1/d-T_0,\qquad H=(T_2-dT_1)/2,\qquad
 (\nu_{real}D+\beta H)L=f_{fluid}-\beta Gv_i,
 \quad a_{wall}=-\beta(Gv_i+HL).
\]

For Morris, `D=I`, `beta=2*nu*packing`, and the automatic realized-viscosity
calibration is the existing `n_h=4` square-lattice sum, now evaluated in the
selected device type. Explicit positive `morrisCalibration` remains supported.
For projected viscosity, `D=I+2*n*n^T`,
`beta=8*nu*packing*rho0/rho_i`; `alphaCalibration` defaults to the continuum
value one. The solve uses `d*L` internally to avoid forming separate `1/d`
terms. The inherited conditioning guard uses `d=max(contact_distance,dx/4)`,
with `dx=h/4` in this consumer. It regularizes the continuation coordinate;
contacts, particle positions and the polygon integration domain are unchanged.
Nonpositive density/calibration or a singular solve produces
nonfinite output for the solver's explicit diagnostics; no clamping or
replacement viscosity is applied. Zero viscosity writes zero.

This is a **straight-wall, fixed-frame geometric closure**. Near polygon
corners it uses the nearest wall's continuation over the actual polygon solid.
Circular turning frames require disc geometry and are not implied by these
polynomial moments. Moving-body kinematics remain outside the fixed-tank consumer.

For the historical Morris discrete-complement option, the canonical action
now traverses the solver's existing fluid CSR locally. It computes
`S_k=sum_j V_j*(rho_i+rho_j)/(2*rho_i)*K_ij*s_j^k`, `k=0,1,2`, and the fluid
kernel coverage in the same pass. The fixed-frame complement moments are
`(-S0,-S1,-cal-S2)`. The full-plane constant/first moments cancel from `G,H`;
the second spatial moment is `-cal`. At incomplete free-surface support,
`blend=clip((coverage-0.92)/0.05,0,1)` retains the existing transition to
geometric moments. Geometric moments carry wall packing; fluid sums already
carry actual particle volumes, so packing is applied once, before blending.
The shared balance then uses `beta=2*nu`. This keeps the same density ratio as
the fluid Morris operator, including at nonunit packing/density.

Coverage is necessary but insufficient for a valid missing-wall correction.
The discrete candidate must also satisfy `G_c=S0-S1/d>0` and
`M_c=-S2+d*S1>0`. These are the signs of missing-wall damping and the local
viscous balance, respectively; `B_c=2*nu*cal*G_c/M_c` must be nonnegative.
Otherwise the model retains its analytic geometric moments (`blend=0`). This
is an explicit physical-model validity rule, not a different integration method
or wider numerical fallback. The dam-break regression at step 243 demonstrates
why: coverage was 0.99826 while the balance was negative, giving acceleration
20,257. No fitted threshold or altered accuracy budget is introduced.

`complementMoments=True` requires the existing square fluid `AdjacencyList`;
there is no second search, COO reconstruction, per-particle moment buffer or
Torch numerical fallback. Particles beyond wall support receive zero wall
acceleration. Complement moments are the Morris model, not an alpha mode.

Only requested pair/query moments and the caller's physical acceleration survive.
Scalar endpoints, angular recurrences and the 2x2 solve are local; analytic
workspace remains zero bytes. See the [consumer contract](../fluxbridge-incompressible.md)
and [operator baseline](../fluxbridge-cost-stability.md) for measured scope.
