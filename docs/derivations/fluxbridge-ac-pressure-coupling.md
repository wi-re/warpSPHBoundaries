# Pressure-active ACSPH wall coupling

Let `G = integral_solid grad_i W`, `a = rho0*g`, and `z = x_wall-x_i`.
The wall-only pressure force already uses

\[
 f_i^w=-\frac{\mu}{\rho_i}\left[p_i^+G_i+I_i(p_i)\right],\qquad
 I_i(p)=\int_{solid}(p+a\cdot z)^+\nabla_i W\,dV.
\]

With geometry held fixed, its pressure susceptibility is

\[
 C_i=H(p_i)G_i+G_i^+(p_i),\qquad
 G_i^+(p)=\int_{solid\cap\{p+a\cdot z>0\}}\nabla_iW\,dV.
\]

There is no additional pressure-plane boundary term: the pressure factor is
zero on that plane. The raw kernel uses the representative `H(0)=0`. The
implicit iteration completes the nonsmooth graph at zero with `H(0) in [0,1]`,
as specified below. This is a
physical analytic moment; no AD implementation or numerical differentiation
is involved.

Use the same active region in the wall's pressure evolution:

\[
 \dot p_i=\beta_i^2\rho_i\left[\mu v_i\cdot C_i-D_i^{fluid}\right]
              +k_{2,i}D_i^p.
\]

For fully positive wall and query pressure, `C=2G` recovers the signed reflected
wall. Opening motion can reduce pressure while contact pressure is positive.
At zero gravity and nonpositive pressure, `C=0` releases that wall contribution.
The previous velocity-direction clamp prevented opening from reducing wall
compression even while its positive pressure force remained active.

An independent work identity at zero gravity is

\[
 v_i\cdot f_i^w+
 \frac{p_i}{\rho_i^2\beta_i^2}\dot p_i^w=0.
\]

This checks the sign, density factors and active set jointly, including opening,
approach and zero pressure. It applies to the isolated pressure/wall exchange;
body-force work, viscosity, smoothing and real-time BDF terms are separate.

The existing affine clipping primitive computes the six live G/M moments.
It now returns the force integral and the active G together. The resident
consumer contracts both immediately in the same thread; no second integration,
new request column, physical field, retained intermediate or launch is needed.
The standalone pressure-rate consumer evaluates that same primitive directly.
The force-only wrapper remains available to its existing consumers.

Independent polar integration evaluates both the pressure integral and active
gradient. Its radial integrals are finite polynomials; angular quadrature is
validation-only. Tests cover corners, opposite walls, pressure-zero planes,
zero gravity, length scales .7/1/2, changed pressures and both precisions.
The old closest-face pressure-release prototype did not compute this exact
clipped-region susceptibility; its failed receipts remain historical evidence.

This repairs local self-affine pressure/continuity coupling. A contact-point
Shepard pressure would additionally couple neighboring pressure unknowns. Its
matching continuity operator would need the volume-weighted transpose of that
gather; changing only the pressure interpolation would not establish the work
identity above. No contact-point alternative is introduced by this repair.

## Local pressure-source stiffness

With velocity and geometry held fixed, the smooth part of the local source
Jacobian is `lambda_i=beta_i^2 rho_i mu v_i.C'_i`. Away from the query-pressure
switch at zero,

\[
 C'_i=\frac{1}{|a|}\int_{solid\cap\{p_i+a\cdot z=0\}}\nabla_iW\,dS.
\]

This is a line integral, not another area-moment pack. For C2, put
`n=a/|a|`, `e=(n_y,-n_x)`, `d=-p/(h|a|)`, and `z/h=d*n+t*e`.
On each solid interval of the support chord,

\[
 C'_i=\frac{140}{\pi h^2|a|}\left[d\,n\int(1-r)^3dt
                                      +e\int t(1-r)^3dt\right],\quad
 r=\sqrt{d^2+t^2}.
\]

The convex fluid loop clips one interval from the support chord. All bounds,
endpoint quantities and contractions are local scalars. At `a=0` or `|d|>=1`
the smooth chord contribution is zero. The jump of `H(p)` at zero is not assigned
a finite derivative; the force and continuity still re-evaluate their exact
active set at every stage.

The tangential antiderivative is
`-(1-r)^4[1/4-(1-r)/5]`. The normal antiderivative has the usual finite
polynomial-plus-log expression. Near the compact cap, evaluating those large
parts separately loses FP32 digits. Instead collect the complete cubic profile
in `w=1-r` and `v=tau^2`, with the half-angle coordinate
`tau=|t|/(r+|d|)`. For `d^2>=1/64`, support clipping guarantees `v<=7/9`.
The collected degree-four polynomial in `w` combines with just one elementary
log remainder,

\[
 R_4(\tau)=\operatorname{atanh}\tau-
       \tau(1+v/3+v^2/5+v^3/7)
       =\tau v^4\sum_{k\ge0}\frac{v^k}{9+2k}.
\]

A fixed Horner evaluation uses 64 FP32 or 128 FP64 coefficients, with tail bound
`|tau|^9 v^N/[(9+2N)(1-v)]` (less than `1.1e-9` / `5.9e-17` respectively).
These are exact elementary-log coefficients, computed as selected-type integer
ratios, not fitted integration profiles or quadrature. There is no nested
special-function loop or stored coefficient table. Outside this cap chart the
ordinary closed logarithmic expression is well conditioned in the checked
physical input domain.

## Implicit pressure source and zero-pressure switch

The raw `pressure_step=0` operator retains the representative `H(0)=0`.
For a pseudo-time stage, let `p_s` be its evaluation pressure, `p_b` the
iteration's RK base pressure, `theta=dtau*c/alpha_PI`, and

\[
 B=\beta^2\rho\mu\,v\cdot G,\qquad
 L=\min(\lambda,0),\qquad
 A=r_p(p_s)-B H(p_s)+L(p_b-p_s).
\]

At zero gravity the continued wall pressure equals `p_i`, so its active
gradient also jumps at zero. Use `B=2*beta^2*rho*mu*v.G` in that case.
There is no smooth chord derivative when `a=0`.

The pressure slope `r` solves the local graph equation

\[
 (1-\theta L)r=A+B\eta,\qquad
 p_* = p_b+\theta r,\qquad
 \eta\in H(p_*).
\]

For the decreasing jump `B<0`, define `D=1-theta*L`,
`N=D*p_b+theta*A`, and `P=N+theta*B`. The exact finite solution is

\[
 r=\begin{cases}
 A/D & N<0,\\
 (A+B)/D & P>0,\\
 -p_b/\theta & P\le0\le N.
 \end{cases}
\]

The third branch proposes zero pressure with the fractional active coefficient
required by the linearized graph. It needs the exact candidate check below.
It is not a smoothing approximation or a global
nonnegative-pressure projection: negative fluid pressures remain allowed.
An increasing jump can have two roots; continue the current pressure phase
when it has a consistent root, otherwise choose the unique other phase.
The smooth negative source remains point-implicit. The positive source is not
silently assigned extra damping.

### Verify the active region at a zero candidate

Extrapolating the smooth source from `p_s` can invent a sticking root when a
midpoint stage crosses the entire partially active pressure interval. Define
the smooth source at the candidate itself,

\[
 S_0=\beta^2\rho\left(\mu v\cdot G_{\mathrm{active}}(0)-d_{\mathrm{fluid}}\right)
       + k_2 D^p\,w.
\]

Accept `r_z=-p_b/theta` only if it belongs to the interval with endpoints
`S_0` and `S_0+B`. The same existing analytic positive-pressure primitive
evaluates `G_active(0)` locally, and only for a proposed sticking root with a
different stage pressure. Zero gravity needs no additional primitive call.

If that exact interval rejects the candidate, use one finite secant chart
anchored at zero. With `S_s=r_p(p_s)-B H(p_s)`, define

\[
 L_z=\min\left((S_s-S_0)/p_s,0\right),\qquad
 (1-\theta L_z)r=S_0+L_zp_b+B H(p_b+\theta r).
\]

Use `L_z=0` when `p_s=0`. The branch signs are determined by
`p_b+theta*S_0` and `p_b+theta*(S_0+B)`, so the accepted zero interval is
independent of extrapolation error. This is one bounded algebraic retry,
not an iterative integral or root search. The steady source and force stay
unchanged. No array, table, launch, cast or host readback is added.

The regression reduces the actual captured `p_s=-8.8022556`, `p_b=0`
failure to a straight bottom wall. A released midpoint has
`G_active(p_s)=0`, while `G_active(0)=G`. An imposed smooth source
`S_s=-B/2` makes the old linearization accept `r=0`; the exact interval
has endpoints `3B/2` and `B/2`, both negative for `B<0`, and rejects it.
The reference uses independent area moments and checks the finite secant
equation, unchanged force, changed inputs and allocation-free output reuse.

The explicit stage base matters: `p_b` is the pressure from the beginning of
the RK iteration, not `p_s`. Existing pressure and rate buffers supply both;
there is no diagonal, active-fraction array, neighbor gather or new launch.
The force, area/chord primitives, nonzero-pressure steady equations, stopping
target and iteration cap are unchanged. At zero pressure the steady equation
is explicitly the interval inclusion, replacing the previous single-valued
inactive convention. Pressure force is continuous there; the ambiguous work
term is multiplied by zero pressure.

The earlier source-only diagonal fixed the actual step-21 derivative near
`-22210.94/s`, but could not handle the zero-pressure discontinuity. At the
step-680 frozen failed state, the limiting pressure rates of the worst residual
row are +95439.57 just below zero and -47791.34 just above it (pressure units/s).
The explicit `H(0)=0` representative selects the positive rate and supplies no
stationary value between those limits. Completing the graph permits
`eta=0.66633` at zero. These limits were checked with independent polar wall
integration and full fluid sums. The most negative pressure row, near -102.7,
is a different row; its inactive wall source did not identify the stall.

Independent final-equation diagnostics retain the raw representative and also
report distance to the zero-pressure interval. They must not mistake a
nonzero selected representative at a valid interval root for the inclusion
residual. The benchmark performs this readback explicitly outside stepping.
`wallPressureImplicit=False` retains the explicit negative control. Wall-only
complete-solver entry remains guarded until the remaining qualification runs
are complete.
