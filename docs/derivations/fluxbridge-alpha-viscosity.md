# Analytic projected-viscosity moments

`Request(alpha, profile='viscosity_alpha')` integrates

\[
 M_a=\int_S y^a\,W'(r)/r^3\,dA,\qquad y=x_{solid}-x_{query}.
\]

The support radius is `h`; the physical scale is `h**(sum(alpha)-4)`.
The three degree-two moments are the symmetric tensor
`integral (W'/r) yhat tensor yhat`. This is the projected Monaghan/Gingold
viscosity law, not the kernel Hessian. The admitted degree range is 2–4,
without kernel derivatives. Degree below two would introduce a different
singular-integral contract and rejects.

## Finite reduction

On each polynomial kernel piece, differentiating its exact coefficients gives
`n*c_n*r**(n-4)`. Wendland pieces start at power −2. The cubic outer piece
also has a −3 term; its existing Green recurrence is nonsingular (`n+2 != 0`)
and its weighted volume is integrable. Powers other than −2 use that collected
Green reduction. For the −2 term,
write the homogeneous polynomial as

\[
 y^a=\overline c_a r^d+D_\theta A_a,\qquad
 D_\theta=-y_2\partial_{y_1}+y_1\partial_{y_2}.
\]

The angular polynomial is prepared by the existing exact rational compiler
algebra. Then

\[
 \int_{S\cap B_R}\frac{y^a}{r^2}dA
 =\overline c_a\int_{S\cap B_R}r^{d-2}dA
 +\int_{\partial S\cap B_R}\frac{A_a(-y_2,y_1)\cdot n}{r^2}ds.
\]

The flux on the circle is zero. Thus no clipped polygon, arc state, numerical
integration, profile fit or special-function iteration is needed. Scalar and
weighted angular groups share one endpoint family; the family computes the
highest live tangential degree once. On a straight edge with radius squared
`s*s+c*c`, the additional primitives are

\[
 J_0=\Delta\operatorname{atan2}/c,\qquad
 J_1=\tfrac12\log\frac{s_u^2+c^2}{s_l^2+c^2},\qquad
 J_j=\frac{s_u^{j-1}-s_l^{j-1}}{j-1}-c^2J_{j-2}.
\]

The logarithmic difference uses a selected-type corrected `log(1+x)`.
At `c=0`, coefficients of the singular `J0/J1` vanish: the polynomial flux
has degree at least three. Its remaining primitives are elementary powers.
The complete degree-two disk tensor is `-pi*W(0)*identity`; for C2 this is
`-7/h**2*identity`. Polygon complements use the same exact full-disk moments.

### C6 FP32 edge conditioning

The regular radial contraction shares its even endpoint primitives with
Morris viscosity. At shallow edge heights, C6 has large alternating
coefficients in the log-remainder polynomial in `t²=(s/r)²`. In a C6 FP32
viscosity bundle, when `c²≤1/4` and `s²>c²` in truncation-radius coordinates,
the evaluator selects the equivalent `s Q(r,c²) + C(c²) asinh(s/c)` endpoint.
Here `c²/r²<1/2`, and the powers of `c²` in `Q` decrease rapidly. Both
endpoints use the same compiled coefficients and physical scaling. On the
identical clipped-square contour and triangle meshes, this change brings the
resolved C6 Morris and projected moments inside the existing FP32 budget.
[Clipped-square validation and costs](../../../warpSPHDevelopment/curvatureBoundaries/results/c6-clipped-square-viscosity-20261126/README.md)

## Required moment union and contraction

For supplied wall distance `s=d+n.y`, expand only the requested `s**k`,
`k=0,1,2`, against each tensor component. Sharing equal monomials requires
3 degree-two, 4 degree-three and 5 degree-four moments: **12 scalars total**.
The fixed free-slip consumer requests only the first three and immediately
contracts them with the reflected relative velocity. The quadratic no-slip
consumer uses all twelve and solves the local two-component viscous balance;
see the [closure derivation](fluxbridge-morris-viscosity.md#physical-contractions-and-no-slip-balance).
The artificial coefficient
is `rho0*alpha*c_s*h/xi`; the physical coefficient is `rho0*8*nu` in 2D.
Both use the existing density division and wall packing factor. A closest-wall
normal defines the existing local free-slip continuation, including at corners.
This fixed frame does not represent a circular turning frame.

The new profile allocates **zero analytic workspace**, including mixed bundles.
Each edge/radius prepares its endpoints once, shares a family's primitives,
then immediately contracts them into the live requested output accumulators.
No group moments survive in global memory. Exact finite coefficients use the
existing compiler metadata representation, not precomputed integral values.
There is no translation table or retained tensor-moment pack. The degree-two
runtime profile needs only finite endpoint algebra. Tests independently integrate the
factored physical derivative over clipped, contained, exterior, thin, rotated,
origin-crossing and full-support fixtures; numerical rules exist only under
`validation/` and tests. The budgets remain `1e-5 / 1e-10` on CPU and CUDA.
These are scaled-error budgets. Very small mixed weighted moments can have
larger relative errors; the [consumer qualification](../fluxbridge-incompressible.md)
keeps that limitation separate from the accepted degree-two fixed-wall action.

Contained triangles now use the homogeneous Euler flux
`int y^a r^n = int_boundary y^a r^n (y.n)/(degree+n+2)` on the active kernel
piece. This removes cancellation of artificial support tails. The published
33:1 thin C2 fixture at `h=0.7` now passes **relative** `1e-5 / 1e-10`
checks for every requested degree-2..4 moment on CPU/CUDA; its formerly 21.4%
FP32 mixed-moment error is `6.54e-6` relative. Noncontained requests retain the
collected Green reduction, with angular decomposition only for its singular
radial recurrence. There is no subdivision, extra workspace or precision change.
