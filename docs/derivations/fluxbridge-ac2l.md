# Analytic AC-2L wall completion

The current ACSPH consumer uses the same stationary hydrostatic continuation as
its signed pressure force. With `y = x_wall - q`, its local wall field is

\[
p_w(q+y)=p_i+a\cdot y,\qquad a=\rho_0g.
\]

This specifies the continuation in all directions. It is not a claim that every
other wall-pressure continuation, moving wall or pressure-smoothing scheme has
been connected. The domain is the published fixed nonperiodic 2D C2 tank.

## Completed pressure gradient

Let `K_ij = grad_i W_ij`, `V_j=m_j/rho_j`, and

\[
C_f=\sum_j V_j K_{ij}(x_j-x_i)^T,\qquad
b_f=\sum_j V_j(p_j-p_i)K_{ij}.
\]

The already requested wall first moments are

\[
M=\int_{\Omega_s}\nabla_qW(q-x_w)(x_w-q)^T\,dA.
\]

The corrected gradient is

\[
g_i=(C_f+\mu M)^+(b_f+\mu M a).
\]

The inverse is the existing selected-type symmetric 2-by-2 spectral
pseudo-inverse convention: discard eigenvalues no larger than
`2*eps*max(abs(eigenvalues))`. The covariance is symmetric for the radial
kernel; average its two off-diagonal entries before the spectral calculation.
A rank-deficient stencil retains the pseudo-inverse's projected gradient,
rather than silently promoting precision or inventing missing directions.

For an affine hydrostatic field, `p_j-p_i=a.(x_j-x_i)`, so the right side is
`(C_f+mu M)a`. Full-rank stencils reproduce `a`, including truncated wall rows.
The covariance is evaluated at the current pseudo-iteration positions. A frozen
surface-detection matrix from the start of the real step is not substituted.

## Wall contribution to pressure smoothing

AC-2L's fluid flux is the existing delta-SPH scalar diffusion flux, with
pressure replacing density:

\[
D_f=\sum_j V_j\left[-(g_i+g_j)
-\frac{2(p_j-p_i)x_{ij}}{(r_{ij}+10^{-14}H_i)^2}\right]\cdot K_{ij}.
\]

The tiny fluid denominator guard prevents a self-pair division by zero; it is
not the finite Morris regularization. The wall continuum has an ordinary
analytic origin limit. Since its kernel gradient is radial, the projection
of `a` along `y` has the same contraction with the gradient as `a` itself.
Therefore, with `G=int_solid grad_q W dA`,

\[
D_w=\mu\int_{\Omega_s}
\left[-(g_i+a)+2\frac{(a\cdot y)y}{r^2}\right]\cdot\nabla_qW\,dA
=\mu(a-g_i)\cdot G.
\]

No additional integral profile, radial recurrence, table or numerical
integration is required. `D_f+D_w` has units pressure/length squared. The
existing `k2` factor converts it to pressure/time. Hydrostatic affine pressure
has `g_i=a`, so both fluid and wall fluxes vanish separately up to rounding.

## Execution and lifetime

Two kernels use Core's existing typed particle/domain/CSR ABI and C2 gradient
helper. The first computes each row's covariance and pressure gradient locally;
only its two gradient components must cross the neighbor dependency. They use
the existing acceleration output until the second kernel consumes them. The
second writes the requested scalar smoothing field. It remains live across the
RK stages and is distinct from the pressure-rate output, which every residual
stage overwrites. No gradient workspace or new moment/translation pack is
allocated. Preparation selects the smoothing output explicitly.

The full unshifted step additionally requests the existing two cone gradients
and support area for the canonical free-surface detector. Its analytic request
union has 12 components; disabling surface detection retains nine. Neither
layout requests W^5 or Laplacian components.
Surface query/results and ordinary RK state tensors are accounted separately
from zero analytic integration scratch. This does not claim an allocation-free
whole solver or qualify whole-step graph capture.

Independent validation uses refined polar area integration for `G/M`, independent
fluid pair sums and a separate matrix pseudo-inverse. Runtime code imports none
of that oracle. Tests cover hydrostatic and quadratic pressure, changed pressure
inputs, both precisions/devices, and preservation of the frozen smoothing field
while residual kernels reuse the acceleration output.

## Constant-pressure cancellation in the fluid force

The signed non-conservative pressure force also needs a stable local reduction
when a hydrostatic pressure has a large constant background. Its exact identity is

\[
\sum_j V_j(p_i+p_j)K_{ij}
=\sum_j V_j(p_j-p_i)K_{ij}+2p_i\sum_j V_jK_{ij}.
\]

The canonical residual accumulates the difference term separately and uses two
selected-type local reduction corrections for the geometry sum. Products and
profiles remain ordinary FP32/FP64, with no wider accumulator, paired product or
global correction buffer. This preserves the constant-pressure force on a
truncated stencil; it does not discard that term. The large resolved hydrostatic
FP32 lattice exposed the original cancellation. A focused translated stencil
regression and independent full-pair reference protect the repair.
