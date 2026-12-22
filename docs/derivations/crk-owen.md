# B7 solid completion of the 1D Owen support solve

Let the gas-side query be $x$, with current trial support $H>0$. The
fixed endpoint at this stage is $e_b$. Its scalar unit normal $\sigma_b$
points from gas into solid, so the left and right walls of a box have
$\sigma_b=-1$ and $+1$, respectively. Let $d_b=\sigma_b(e_b-x)\ge0$
be the clearance and let the solid adjacent to that face have depth
$T_b>0$, possibly infinite. A source in that solid is
$y=e_b+\sigma_b t$, $0\le t\le T_b$, with Core displacement
$x-y=-\sigma_b(d_b+t)$. The continued gas has finite number density
$n_b\ge0$ per unit length and support $H_b>0$, each constant over the
solid associated with the face for this evaluation. A specified trace
may update them between faces or in time. The formulas below treat both
as given inputs at one stage. The gas-side model that supplies them
remains a separate dependency.

## Kernel value and gradient norm

Use the [B7 interval polynomial](crk-intervals.md) with
$C_1=823543/92160$, $t_j=(7-2j)/7$, $c_j=(-1)^j\binom{7}{j}$ and
$b_7(q)=\sum_{j=0}^3 c_j(t_j-q)_+^6$. At trial support $H$, set
$q_0=\min(1,d_b/H)$ and $q_1=\min(1,(d_b+T_b)/H)$. Let
$P(q)=\sum_{j=0}^3 c_j(t_j-q)_+^7/7$. The interval gives

$$
\lambda_b=C_1[P(q_0)-P(q_1)], \qquad
U_b=\frac{C_1}{H}[b_7(q_0)-b_7(q_1)], \qquad
\partial_x\lambda_b=\sigma_b U_b .
$$

Here $\lambda_b=\int_{E_b}W(x-y;H)\,dy$ is dimensionless and
$U_b=\int_{E_b}|\partial_x W(x-y;H)|\,dy$ has units $L^{-1}$. The signed
identity holds because $b_7$ decreases on the support and the interval
lies on one side of the query. Use $\sum_b n_b U_b$ to combine norm
contributions. Opposing walls can cancel their signed gradients while
both norms are positive. At half-line contact $\lambda_b=1/2$ and
$U_b=W(0;H)$. Reaching or passing the rim gives zero. For one exterior
solid interval, $0\le\lambda_b\le1/2$ and $0\le U_b\le W(0;H)$.
For disjoint solids with $n_b\le n_{\max}$, the sum of their physical
counts is at most $n_{\max}$ and the sum of their weighted norms is at
most $2n_{\max}W(0;H)$. These use normalization and monotonicity,
respectively. Finite endpoints both contribute when they lie in support.
Four layer deficits per radial endpoint suffice for both outputs.
Factoring differences of powers is available for near-coincident
radial limits. The exterior formula assumes the query is on the gas side.
A signed clearance through a wall requires the general split interval
formula for mathematical evaluation and a separate solver containment
decision.

On a half-line, the contribution grows continuously as $H$ starts
reaching the face. In the active interval the raw norm is
$n_b C_1 H b_7(d_b/H)$, with derivative
$n_b C_1[b_7(q_0)-q_0 b'_7(q_0)]\ge0$ at fixed $n_b$ and clearance.
That does not give a monotonicity or convergence proof for the full
gas-particle plus solid update. In particular, individual
$-b'_7(|x-y|/H)$ terms in the gas sum vary non-monotonically with $H$.

## Actual support iteration and thermodynamic count

The CRK stage enters warpSPH's shared compressible preparation before
its CRK factors, wall closure, and EOS refresh. Both eager list mode
and the capture-compatible support-grid mode enter
`evaluateOptimalSupportOwen`. The kernel properties for its statistics
are Gather, including when CRK momentum uses KernelMeanSymmetric.
For a resolved 1D query, the device sums before the dimension-th root
are $H\sum_j W_{ij}$ and $H^2\sum_j\|\nabla W_{ij}\|$. They use number
weights and the uncorrected Core kernel. Count and norm use the same
trial $H$, even when the continued source support $H_b$ varies by face
or stage. The analytic raw sums to add each time are

$$
\Delta\Psi_0=H\sum_b n_b\lambda_b,\qquad
\Delta\Psi_{0,H}=H^2\sum_b n_b U_b .
$$

Both are dimensionless. In 1D the root is the identity. In higher
dimension any solid sum belongs before that root, together with the
particle sum. The only statistic used by the present default lattice
lookup is $\Psi_{0,H}$. The suffix denotes the rescaled spatial
gradient norm. The solve passes this statistic through the existing
table, relaxes toward the target $n_h$ and clamps using the previous
iterate's global support extrema ($0.25 H_{\min}$ to $4 H_{\max}$).
The graph path imposes its existing grid-radius cap. The eager path
validates the list against peak query supports and repeats from its
incoming state when it rebuilds. An analytic completion needs endpoint
coverage throughout those iterates and retries. The table, relaxation,
convergence test, neighbour lists and grid already exist in warpSPH
and Core. Plotting supplies the existing diagnostic display and export. [Owen solve](../../../warpSPH/src/warpSPH/modules/adaptiveSupport/optimalSupportOwen.py) · [Raw statistic](../../../warpSPH/src/warpSPH/modules/adaptiveSupport/_warp_psi0.py) · [Stage dispatch](../../../warpSPH/src/warpSPH/modules/adaptiveSupport/stage.py)

For independent notation, the physical Gather number count and its
support derivative at fixed geometry and fixed $n_b$ are

$$
\Delta N=\sum_b n_b\lambda_b,\qquad
\partial_H\Delta N=\sum_b n_b\left[q_0 W(Hq_0;H)-q_1 W(Hq_1;H)\right].
$$

The derivative has units $L^{-2}$ and a clipped rim contributes zero.
It can be negative for a finite interval because sufficiently large
$H$ spreads the unit kernel beyond it. No sign test on this derivative
is appropriate for the Owen norm. The existing `numberDensitySums`
parameter is forwarded to the NumberDensity Newton constraint in list
mode. The CRK experiment passes a separate `owenContinuation`
through both list and grid calls. It completes the two unweighted
statistics before the existing lookup. The default
unweighted lattice statistics are the scope here. Material-weighted
and Hermite variants need a different continuation contract.

The sampled CRK stage then applies `clampSupportsToVolume` before its
CRK factors. The recorded configuration uses `supportVolumeClamp='walls'`.
The original mode required a sampled-wall object and used
the Gather mass-density sum at the current support. In 1D it imposes
$H_{\rm kept}=\min(H,\,n_h m_i/\rho_{\rm sum})$ for the gas. If the
analytic consumer takes the same bound, the missing density piece
for a face with uniform source particle mass $m_b$ is
$m_b n_b\lambda_b$. A geometry occupancy alone supplies neither
number nor mass weighting. The original sampled-object check would skip the clamp
in an analytic-only stage. The interval experiment supplies the solid
mass sum and enters the existing bound. Its decision and its
summation density must therefore be accounted for when comparing
accepted supports on matched configurations. [CRK stage](../../../warpSPH/src/warpSPH/schemes/compressible/crkSPH.py) · [Support volume clamp](../../../warpSPH/src/warpSPH/modules/compressibleWall/supportClamp.py)

Completing the legacy apparent-volume count uses
$V_i=[N_{{\rm gas},i}+\Delta N_i]^{-1}$ if the policy retains the
full Gather count. Closing the existing density also needs the
Scatter terms and their appropriate source weights evaluated at
$H_b$. Where the operator uses a kernel mean, both trial/final query
support and source support can contribute and the search must cover
their union. The Gather Owen formula alone establishes neither the
Scatter closure nor pressure, limiter, force and work. The [live experiment](crk-live.md)
combines those terms for two stationary interval bodies on the CRK
branch. [Boundary contract](../discretization-interface.md) · [CRK factors](../../../warpSPH/src/warpSPH/modules/crk/terms.py)

## Registered frozen closedBox control

The registered `closedBox` samples 200 centres across length 1,
including 16 layers at each wall. It initializes $\Delta x=0.005$,
$H=4\Delta x=0.02$ and $m=0.005$. The 168 gas rows lie between physical
faces at $\pm0.42$. The baseline $n_b=1/\Delta x=200$ fits the uniform
gas state $\rho=p=1$, $\gamma=5/3$ and specific internal energy 1.5.
The registration defaults to Monaghan and Gather for general solver
support. The matched sampled CRKSPH control uses KernelMeanSymmetric,
B7, one Owen iteration per stage, the lattice table, RK2 and CFL 0.3.
It starts with the configured uniform support. The Maple check uses
the same wall depth $16\Delta x$ and proves agreement with half-lines
on the initial support. Four rows at each side intersect the solid.
[Matched sampled run](../../results/crk-rest-cuda-20261221/README.md)

| Left row | $\Delta N$ | $\Delta\Psi_0$ | $\Delta\Psi_{0,H}$ |
| --- | ---: | ---: | ---: |
| 16 | 57.4331973203 | 1.1486639464 | 6.1517461015 |
| 17 | 8.5862383940 | 0.1717247679 | 1.7488529896 |
| 18 | 0.2661722381 | 0.0053234448 | 0.0992743873 |
| 19 | 0.0001217435 | 0.0000024349 | 0.0001363527 |
| 20 | 0 | 0 | 0 |

Maple compares the layer expressions with direct symbolic integration
of the original world-coordinate B7 bands. The support checks vary
$H$ through the support rim and all profile knots, test a finite wall
with both endpoints active and verify the support derivative of the
count independently. Reflection, contact, tangency, two-face
cancellation of oriented gradients and the continuous full-support
complement are checked. The probe also passes initialized binary FP32
and FP64 inputs to the exact Maple integral.

Replacing the missing lattice sites with a uniform continuum preserves
the full continuous count and gradient norm when the gas side is also
integrated continuously. The solver still sums discrete gas particles,
and the existing lookup is calibrated to a discrete lattice. The
difference at fixed $H/\Delta x$ and $d_b/\Delta x$ is dimensionless.
Shrinking all lengths at fixed lattice resolution per support leaves
this discrepancy in the scaled raw statistics. Frozen measurements
compare the actual Warp particle statistics with the same gas statistic
plus the exact face integral. The comparison applies one existing
lookup and relaxation to show the effect before the volume clamp.
It does not run an analytic wall trajectory.

On the first left FP64 CUDA row the full sampled gradient statistic is 12.77832362.
The mixed value is lower by 0.23741571, or 1.85796%. The existing update
moves $H$ from 0.02 to 0.02023458 before the clamp. On the second row the
statistic is higher by 0.19056499, or 1.49131%, and the update yields
0.01981408. The third-row residual is +0.04691493, or +0.36714%.
The fourth row has positive continuous overlap, while the first
sampled wall centre lies at the support rim and contributes zero.
Any positive face-constant density gives a norm on that row. Choosing
zero density makes the first three wall contributions vanish as well.
A face-constant rescaling therefore cannot recover the original target
statistic for all four wall-adjacent rows. The first-row discrepancy
appears in FP32 and FP64 on Warp CPU and CUDA before the support clamp. Qualification needs matched accepted supports,
pressure and wall impulse after the support clamp and the actual
thermodynamic and force closures.
[Exact Maple checks](../../maple/90_crk_owen.mpl) · [FP32 CUDA comparison](../../results/crk-continuation-20261221/owen-cuda-compare-float32.log) · [FP64 CUDA comparison](../../results/crk-continuation-20261221/owen-cuda-compare-float64.log)
