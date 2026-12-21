# Fixed δ-SPH pressure on the periodic flat floor

The unchanged positive-pressure fluid sum needs **0.98997423 Pa** of upward wall force per unit floor area to cancel the four supported rows at a uniform 1 Pa, using the captured stage masses and densities. Physical traction supplies 1 Pa. Even with free choice of the force on each supported row, at least one row has **0.160412 m/s²** pressure acceleration. The next fluid row has a separate **−0.009855 m/s²** residual and its support clears the wall. A weak wall formulation can conserve the applied physical traction and redistribute the near-wall error. Exact row balance exceeds what that wall term can supply.

## Matches to the captured case

The archived periodic tank driver at `80e009d:scripts/check_periodic_hydrostatic_tank.py` uses the registered `dambreak` setup with a stationary polygon floor, horizontal periodicity and an open top. The archived case has surface detection enabled, shifting and the no-penetration impulse off, and gravity as its sole applied forcing. It spans 4 m, has 256 particles across each row and 64 rows of water, has spacing $\Delta x=1/64$ m and Wendland C2 support $h=1/16$ m. The floor is at $-127/128$ m and the first row is $\Delta x/2$ above it. The remaining supported rows are at $1.5$, $2.5$ and $3.5\,\Delta x$. The ordinary pressure operation uses $p_i+p_j$ on these positive-pressure rows. Case setup admits the sampled case. Active hydrostatic pressure with element walls is rejected in the current interface, so all analytic comparisons below are read-only. Horizontal translation and the minimum-image chart make every column equivalent, including across the periodic seam.

The captured columns are `results/hydrostatic-wall-laws/cuda-float64/frozen-column.json` and `results/hydrostatic-wall-laws/cuda-float32/frozen-column.json`, written by the archived driver's `--pressure-balance` diagnostic. It reads `currentState` on return from the first `_deltaSPH_rhs` after the registered initializer sets the hydrostatic density and derives pressure using the linear EOS. The driver checks rest, the repeated equally spaced coordinates and identical state per row before exporting fluid mass, density, pressure and support and the actual stage gravity `dvdt_gravity`. Each mass equals the sampled $\rho_0\Delta x^2=1/4096$ kg/m span after initialization, and the initializer changes density while keeping that mass. The first four captured pressures are all positive (9.20–9.66 Pa), so the Antuono branch uses the pressure sum. Captured vertical gravity is negative, nominally −9.81 m/s². The equal-volume control uses the archived diagnostic's substitutions $p_0=1$ Pa and $\rho_i=\rho_0$.

Maple rounds each round-trip JSON decimal to its captured IEEE type at the exact rational midpoint and sums the fixed-fluid pair law on those values. The exact rational row-weighted density, pressure and mass checksums and gravity agree with an independent Python binary decode in both precisions. The exact affine slope test uses the intended initial field $p(z)=p_c+bz$ with $z$ above the floor, $b=\rho_0g_y$ and gauge zero at the top particle centre. The captured FP64 stage first-row fluid pressure acceleration is $-412.197004084792$ m/s², and the Maple sum from the exact captured pressure values differs from the recorded Warp acceleration by $2.8\times10^{-13}$ m/s². The FP32 difference is $3.1\times10^{-5}$ m/s². The affine continuation is an algebraic evaluation on the same support and fields. [FP64 capture](../../results/hydrostatic-wall-laws/cuda-float64/frozen-column.json) · [FP32 capture](../../results/hydrostatic-wall-laws/cuda-float32/frozen-column.json) · [FP64 force comparison](../../results/hydrostatic-wall-laws/cuda-float64/pressure-balance.json) · [Periodic validation](../validation.md#periodic-hydrostatic-tank)

## Uniform pressure and physical traction

Let $M_i=m_i/\Delta x$ and $e_i=V_i/\Delta x$ denote mass and volume per unit horizontal width, with $V_i=m_i/\rho_i$ and extruded unit span. Define $D_i=\sum_{j\in F}V_j\partial_{i,y}W_{ij}$, the fixed fluid gradient, and $G_i=-\int_{y=0}W\,d\ell$, the exact negative solid gradient. Both have units m⁻¹. Positive fluid wall force points upward and the floor body receives the opposite force. Let $r_i=2e_iD_i$ be the demand from the fluid sum and $u_i=-2e_iG_i$ be the raw analytic wall coefficient. For each row these multiply a uniform pressure $p_0$ to give force per unit floor area. The physical wall supplies $p_0$ once over the full horizontal period. The four rows' internal forces cancel exactly in their sum since each fluid edge force has $V_iV_j(p_i+p_j)$ times an antisymmetric gradient. Their net fluid demand $R=\sum_{i=1}^4r_i$ comes from the fluid interactions crossing the upper cut of this strip. This strip accounting leaves the distant free surface outside the conclusion.

| Volume weights | Required $R$ | Raw wall $U=\sum u_i$ | Physical traction | Raw defect $U-R$ | Defect at physical traction $1-R$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Equal | 0.999199279 | 0.999542337 | 1 | +0.000343058 | +0.000800721 |
| Captured FP64 | 0.989974229 | 0.994676439 | 1 | +0.004702209 | +0.010025771 |

The raw analytic use of the gradient moment is 0.0458% below physical traction for equal volumes and 0.5324% below for captured volumes. Normalizing the chord weights within a periodic strip, $t_i=u_i/U$, produces a force distribution $p_0t_i$ with exact total physical traction. The following acceleration comparison uses $p_0=1$ Pa and captured volumes.

| Floor row | Required weight $r_i$ | Normalized chord $t_i$ | Raw chord acceleration (m/s²) | Normalized chord acceleration (m/s²) | Demand-proportional acceleration (m/s²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.674806775 | 0.664265903 | −0.900936 | −0.674616 | +0.437374 |
| 2 | 0.277712063 | 0.288780404 | +0.609984 | +0.708374 | +0.179998 |
| 3 | 0.037301442 | 0.046478827 | +0.571517 | +0.587353 | +0.024177 |
| 4 | 0.000153950 | 0.000474866 | +0.020377 | +0.020539 | +0.000100 |
| 5 (no overlap) | 0.000153986 | 0 | −0.009855 | −0.009855 | −0.009855 |

For any distribution $f_i$ on the four supported rows satisfying $\sum f_i=p_0$ per unit floor area, the pressure residual obeys
$$
\sum_i |f_i-p_0r_i|\ \ge\ p_0|1-R|,\qquad
\max_i|a_i|\ \ge\ \frac{p_0|1-R|}{\sum_i M_i}.
$$
The first is attained by distributing traction in proportion to the four positive demands (the equal-volume fourth demand is zero). The second is attained on this lattice by adding the unavoidable force $p_0(1-R)$ to the demand distributed by mass, which puts the same acceleration on every supported row. The minimax acceleration is 0.0128115 m/s² for equal volumes and 0.1604123 m/s² for captured volumes. These are lower bounds on what can be claimed even with ideal redistribution. The demand-proportional numbers are diagnostics of available improvement, with no operator proposed to evaluate those weights on arbitrary clouds. At equal volume the fourth row's fluid gradient is exactly zero and its solid chord is nonzero. Row five has zero fluid gradient only in the equal-volume comparison. Stage density variation gives it a fluid term beyond wall support.

## Affine pressure and hydrostatic startup

For an independent fixed-trace slope $b$ define $C_{F,i}=\sum_{j\in F}V_j(z_j-z_i)\partial_{i,y}W_{ij}$. The fluid derivative before multiplication by $-1/\rho_i$ is
$$
2p_cD_i+b(2z_iD_i+C_{F,i}).
$$
The contact wall term is $(2p_c+bz_i)G_i$. Integration of the continued affine pressure in the solid adds $b\lambda_i$ for the flat floor, where $\lambda_i=\int_S W\,dA$. This follows from integration by parts, or directly from $C_{S,i}+z_iG_i=\lambda_i$. The remaining pressure offset term $2p_c(D_i+G_i)$ is unchanged. On the first captured row the contact slope coefficient is 0.67028749 and the continued slope coefficient is 0.99140484, against 1. The coefficient outside the wall support is 0.99531088 (0.99919928 at equal volume). Affine continuation resolves most of the missing slope response near the first row, with a separate defect in the unchanged fluid sum. [Maple 67](../../maple/67_hydrostatic_floor.mpl) · [Maple 70](../../maple/70_affine_field_reproduction.mpl)

A physical traction distribution computed from the trace uses $p_c t_i$, which has zero load derivative with respect to $b$ at fixed $p_c$. The slope sensitivity of the wall force needed to make the four rows exactly affine is $\sum e_i(2z_iD_i+C_{F,i}-1)=-0.000327281$ m on the captured volumes and $-0.000050045$ m at equal volume. The unprojected contact and integrated wall sensitivities on the captured volumes are $+0.006862977$ m and $+0.000511629$ m. An affine-exact row correction at fixed trace would therefore need a nonzero net slope force, another condition that conflicts with the physical traction. A local zero-sum redistribution can retain some of the integrated slope response while fixing its net load. On this strip, the read-only comparison adds $t_i[p_c-\sum_j f^A_j]$ to the integrated wall force $f^A_i$. It is the same partition-of-unity load correction applied to the combined affine response. The load is then exact for each constant offset and remains independent of slope when the floor trace is held fixed.

The initialized pressure profile has $p_c=9.733359375$ Pa and $b=-9.81$ Pa/m, giving 38.9334375 N/m span of physical floor load from its own trace. Retaining the stage density, the four rows need 38.5559423 N/m span to obtain the exact affine derivative, or 38.5676694 N/m span for zero acceleration against gravity. The latter leaves a sharp lower bound of 1.46307 m/s² on the maximum absolute startup acceleration across the four rows with physical traction. With the actual rounded pressures in the fluid sum and the same physical trace, the sharp bound is 1.46307226 m/s² on the FP64 stage and 1.46278994 m/s² on the FP32 stage. This is total excess physical load divided by the supported strip mass (0.25 kg/m span), attained by adding the excess to the required rowwise forces in proportion to their masses. The resulting diagnostic forces are nonnegative. True isothermal equilibrium at the captured mass and zero top gauge pressure gives a different floor pressure, 9.81 Pa, and load, 39.24 N/m span. The initializer sets its zero at the top centre and supplies the linear pressure and variable density, so exact differentiation still gives about −0.048 m/s² on the first row. This physical datum and EOS contribution is much smaller than the discrete startup error. [Maple 69](../../maple/69_pressure_compatibility.mpl) · [Mass and EOS compatibility](../derivations/compatible-pressure-traction.md#hydrostatic-equilibrium-and-scope-of-the-result)

| Stage-volume calculation | Upward force over 4 m (N/m span) | Row 1 (m/s²) | Row 2 (m/s²) | Row 3 (m/s²) | Row 4 (m/s²) | Row 5 outside support (m/s²) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Contact only | 38.45687 | −12.03582 | +4.90318 | +5.26344 | +0.09640 | −0.18672 |
| Integrated affine | 38.70610 | −8.90109 | +5.68807 | +5.33124 | +0.09662 | −0.18672 |
| Physical traction via normalized chord | 38.93344 | −8.21252 | +7.97424 | +5.98449 | +0.10609 | −0.18672 |
| Integrated affine with physical-load projection | 38.93344 | −6.48485 | +6.73849 | +5.50031 | +0.09835 | −0.18672 |
| Exact derivative of initialized pressure | — | −0.04805 | −0.04729 | −0.04653 | −0.04577 | −0.04501 |

These floor comparisons use the same numerical pressure law on the fluid pairs. The normalized distribution and the projected affine force measure force and row tradeoffs on the fixed periodic strip. They confer no time integration, stability or wall admission result.

## Local weak formulations and the remaining constraints

The fixed antisymmetric fluid **force** can already be tested weakly against velocity differences through $\sum_{i<j}(u_i-u_j)\cdot F_{ij}$. Adding a surface term $-\int_\Gamma t_i(s)p^*(s)n(s)\,d\ell$ with $\sum_i t_i(s)=1$ gives the exact opposite of that primitive's integrated reaction from the same pressure trace. Finite wetted patches with fixed polynomial weights have analytic face moments. Partition of unity and tangential first-moment reproduction can conserve force and planar torque on a flat patch. A separate pressure reconstruction can recover the affine *pressure* trace. Extrapolating the wall's normal coordinate from strictly interior samples with a linear trace requires some negative weights. Distinguish that pressure fit from any nonnegative force distribution. A normalized kernel ratio varying along the patch is generally nonpolynomial, so analytic moments of the original kernel do not establish an exact evaluator for it.

The projected affine comparison gives one local algebraic direction. Any added redistribution on a wall patch must have zero total force and appropriate moment conditions if it is to preserve the same primitive reaction. A scalar normalization enforces one force component on this planar strip. A curved patch, off-centre rigid wall or multiple bodies also require verifying torque and individual primitive ownership. Projection onto the physical floor force preserves the acceleration bound above, the errors outside support and any tangential error of the fixed fluid law on a disordered flat-wall stencil. A scalar contact pressure cannot cancel such a tangential error.

Pressure work requires the transpose of the actual wall action in the conjugate volume rate. In the frozen linear case write $F_W=-Kp$ and evaluate wall-relative velocity consistently at the chosen traction sites. Then $\dot V_W=-K^T(u-u_b)$ cancels the wall-relative pressure power against $-p^T\dot V_W$. External prescribed pressure or slope, moving patches, a free surface, and the Antuono switch require their actual flux/work terms. The same geometry must provide the physical body work $v_b\cdot F_b+\omega_b\tau_b$. The existing mirror law has its own matched continuity and work identity. Adopting an arbitrary new force while retaining that continuity would lack this identity.

Maple 67 isolates the exact cap and finite lattice gradients. Maple 70 isolates raw interpolation and differentiation of affine fields. Maple 69 constructs an entirely different SBP fluid stencil, demonstrating exact affine compatibility for the equal-volume geometry and an obstruction with the captured volume moments. The force-budget test here fixes the registered fluid stencil and shows a stronger limitation for that restricted choice, already on constant pressure. Core's kernel and CSR are existing infrastructure. Its meshless face-closure solve lacks an exposed prescribed surface-moment target and the current δ-SPH operation does not use its meshless face geometry. warpSPH already owns the pressure, continuity, load and replay paths. warpSPHPlotting supplies plotting and export, and has no pressure or force assembly to reuse for this derivation. [Core kernel](../../../warpSPHCore/src/warpSPHCore/kernels/kernelFunctions/wendland2.py) · [Core face closure](../../../warpSPHCore/src/warpSPHCore/mfm/backend.py) · [warpSPH pair law](../../../warpSPH/src/warpSPH/modules/pressure/_warp_surfaceAware.py) · [warpSPH element pressure](../../../warpSPH/src/warpSPH/modules/pressure/elementWall.py) · [Plotting](../../../warpSPHPlotting/src/warpSPHPlotting)

Both precision captures pass Maple's analytic cap, paired-force cancellation, lattice symmetry and force-bound checks. The calculation uses a finite sum over the existing lattice, plus exact wall moments and no quadrature. [FP64 output](../../results/crk-weak-20261221/floor-weak-balance-float64.log) · [FP32 output](../../results/crk-weak-20261221/floor-weak-balance-float32.log)

### Can the bound coexist with physical floor torque?

Yes, on the aligned tank. Let $q_i$ be the upward force per width
needed to hold row $i$ at the recorded stage, including gravity.
The four rows have common residual acceleration
$a=(p_c-\sum_i q_i)/\sum_i M_i$ if they receive shares
$w_i=(q_i+M_i a)/p_c$ of the floor pressure. The shares are nonnegative
in both captures. Between adjacent columns separated by $\Delta x$,
split each share into $w_i(1-s/\Delta x)$ and $w_i s/\Delta x$
at horizontal coordinate $s$ in that local chart. Even the fourth
row's farthest donor lies at most $\sqrt{3.5^2+1}\,\Delta x<h$
away. The same calculation uses lifted columns at the periodic seam.

These weights sum to one and reproduce the tangential coordinate.
For a normal pressure force they therefore reproduce the moment
about any origin and the normal component of any rigid velocity.
The two linear functions integrate to $\Delta x/2$ each. Under uniform
floor traction, assembly from the two adjacent segments gives exactly
the prescribed row shares. The argument uses the actual column
alignment and an independently specified pressure. It establishes
attainability of the lower bound on this state. It supplies neither
an equilibrium detector for a moving flow nor a pressure extension
on an arbitrary surface.

Run the following for each archived precision from the checkout root.

```sh
for p in float32 float64; do
  TANK_BALANCE="$PWD/results/hydrostatic-wall-laws/cuda-$p" \
    bash maple/verify_scripts.sh 86_floor_weak_balance
done
```

## Transfer from unit pressure to the hydrostatic profile

The sharp bound above uses the row force already required by the
recorded stage. A separate question is how well a split derived from
the **unit-pressure response** works without that information.
Let $\mu_i=M_i/\sum M_i$ on the four floor rows and define
$\beta_i=r_i+\mu_i(1-R)$. These shares use the fixed fluid stencil
and masses. They sum to one. For an affine continuation, let $k_i$
denote a trial wall response to the slope $b$ at fixed pressure $p_c$.
The wall contribution per unit width is

$$
 f_i=p_c\beta_i+b\left(k_i-\mu_i\sum_j k_j\right).
$$

Its resultant is $p_c$ for every slope. The second term is an internal
redistribution of force. At zero contact pressure it can still be
nonzero. It needs a conjugate work term and cannot be interpreted as
a nonnegative distribution of contact pressure over all input fields.

[Maple 86](../../maple/86_floor_weak_balance.mpl) holds the archived
FP64 masses and densities fixed and applies the initialized affine
profile. The table gives signed startup acceleration in m/s².

| Trial slope response | Row 1 | Row 2 | Row 3 | Row 4 |
|---|---:|---:|---:|---:|
| Zero | −0.08489 | 2.64073 | 1.82892 | 1.46753 |
| Integrated solid moment $-e_i(z_iG_i+\lambda_i)$ | 1.50970 | 1.39253 | 1.41012 | 1.53994 |
| Fixed-fluid affine demand $e_i(2z_iD_i+C_{F,i}-1)$ | 1.46193 | 1.46269 | 1.46345 | 1.46421 |

The last row of the table distributes the error relative to the
**exact derivative** equally in acceleration units. The exact derivative
still has a small density-dependent imbalance against gravity.
The peak 1.46421 is close to the 1.46307 rest bound. Even the 1.53994
peak using only the analytic solid slope is considerably smaller than
the 6.73849 from projecting the integrated load with chord weights.
All these comparisons hold the prescribed physical floor trace fixed.
The sign of these shares on this state gives no positivity guarantee
for other particle arrangements. None adjusts the density profile or moves the floor. They do not
modify the live δ-SPH wall continuity equation. For the energy
constraint that remains see [virtual work](weak-traction-review.md#work-and-dynamical-constraints).
