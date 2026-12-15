# Lobovský dam break — comparison of the equations

This comparison uses the 300 mm reservoir, 5 mm particle spacing and the
[corrected sampled-wall run](dualsphysics-dambreak.md#ablating-the-ghost-placement-spacing).
Both solvers use 2D Wendland C2 with a 20 mm cutoff, Tait water with
$\rho_0=1000$ kg/m³, $\gamma=7$, $c_0=24.2611$ m/s, gravity 9.81 m/s²,
no-slip mDBC, artificial viscosity $\alpha=0.01$, and density diffusion
$\delta=0.1$. Shifting and contact are disabled. The warpSPH scheme is
`DualSPHysics`, using the pressure sum selected by this benchmark.

## Inputs and time advance

| Quantity | DualSPHysics 5.4.355 CPU | warpSPH FP64 |
| --- | --- | --- |
| Initial fluid | 7,200 particles at rest | Same lattice sites and velocities. Initial density difference 0.0691 kg/m³ RMS |
| Sampled wall | 4,520 sites | All 4,520 sites present, with 463 additional sites |
| Timestep at release | 412.18 µs | 86.90 µs |
| Timestep at the recorded impact state | 38.80 µs | 86.90 µs |
| Steps through 0.70 s | 11,143 | 8,056 |

DualSPHysics chooses the smaller timestep allowed by its two force stages
for the following step. Its acoustic criterion includes maximum particle
speed and the pairwise velocity gradient. warpSPH uses separate acoustic,
viscous and acceleration bounds. Its accepted timestep stayed at 86.90 µs
throughout this run.

For a supplied $\Delta t$, both unshifted integrators use $\dot x=v$,
$\dot v=a$ and $R=\dot\rho$ at the start to predict the midpoint with a
half step. The corrector is

$$
v_{n+1}=v_n+\Delta t\,a_m,\qquad
x_{n+1}=x_n+\tfrac12\Delta t(v_n+v_{n+1}),\qquad
\rho_{n+1}=\rho_n\frac{1+q/2}{1-q/2},\quad q=\Delta t\,R_m/\rho_m .
$$

The earlier replay supplied the stock solver's two stage rates to the registered
warpSPH integrator at 0.444447 s. The accepted RMS errors were
$2.44\times10^{-8}$ m, $1.20\times10^{-9}$ m/s and $2.85\times10^{-6}$
kg/m³. The following test has warpSPH calculate the rates itself.
[Integrator replay](../results/dual-case-survey/symplectic/impact/integration-cuda-0.json)

## Density rate and acceleration

For $r=x_i-x_j$, $G=\nabla_iW_{ij}$ and support radius $H=2h$, both target

$$
R_i=\sum_j m_j\frac{\rho_i}{\rho_j}(v_i-v_j)\cdot G
+\delta H c_0 \sum_j m_j\left(\frac{\rho_i}{\rho_j}-1\right)
\frac{r\cdot G}{r^2+(0.05H)^2},
\qquad
a_i^p=-\sum_j m_j\frac{p_i+p_j}{\rho_i\rho_j}G .
$$

The first density term is continuity. The second smooths density differences
between particle pairs. A stationary wall has zero physical velocity in
continuity. The pressures entering the force follow
$p(\rho)=\rho_0c_0^2[(\rho/\rho_0)^7-1]/7$ after each solver reconstructs
its boundary density.

The artificial viscosity laws at warpSPH revision `fe594bcb` differ even for two fluid particles. With
$s=\min(0,(v_i-v_j)\cdot r)$ and $\bar\rho=(\rho_i+\rho_j)/2$, the pair
accelerations for this configuration are

$$
a^{\nu,\mathrm{Dual}}_{ij} =
\frac{m_j\alpha c_0 (H/2)}{\bar\rho}\,
\frac{sG}{r^2+0.0025H^2},
\qquad
a^{\nu,\mathrm{warp}}_{ij} =
\frac{m_j\alpha c_0 (H/\xi)}{\bar\rho}\,
\frac{\rho_0}{\rho_j}\frac{sG}{r^2+10^{-14}H^2}.
$$

For 2D Wendland C2 in warpSPH, $\xi=1.487\times1.897367\simeq2.82$.
The effective viscosity length is 7.09 mm in warpSPH and 10.00 mm in
DualSPHysics. The density weight and short-distance denominator also differ.

## Measured stage differences before correcting the viscosity length

DualSPHysics supplied the positions, velocities and densities of all 7,200
fluid particles at release and again during wall impact at 0.444447 s.
At each of the two times, the warpSPH replay starts each force evaluation
from the corresponding stock predictor or midpoint state. Both solvers
evaluate their own walls. RMS differences below are paired by particle ID,
with both Cartesian components included for acceleration. Percentages
divide the RMS difference by the RMS stock signal.

| Quantity at the impact midpoint | Stock RMS | warpSPH RMS | RMS difference | Relative difference |
| --- | ---: | ---: | ---: | ---: |
| Fluid pressure (Pa) | 1,149.4 | 1,149.4 | 0.0353 | 0.0031% |
| Continuity (kg/m³/s) | 2,936.6 | 2,931.2 | 10.47 | 0.36% |
| Density diffusion (kg/m³/s) | 664.27 | 650.41 | 98.84 | 14.88% |
| Total density rate (kg/m³/s) | 2,833.97 | 2,890.6 | 97.12 | 3.43% |
| Pressure acceleration (m/s²) | 34.79 | 34.93 | 6.750 | 19.40% |
| Artificial-viscosity acceleration (m/s²) | 1.532 | 1.110 | 0.424 | 27.68% |
| Total acceleration incl. gravity (m/s²) | 34.10 | 34.26 | 6.751 | 19.80% |

At the impact predictor, total density rate and acceleration differed by
3.35% and 20.37%. At the release predictor, the corresponding differences
were 2.42% and 0.154%. The fluid was stationary at release, so continuity
and viscosity were zero and density diffusion supplied the whole density rate.

### Wall reconstruction and pair forces

At the impact midpoint, 1,410 fluid particles lay within one kernel radius of
a wall. Their RMS pressure-acceleration difference was 15.25 m/s². For the
other 5,790 particles it was 0.000993 m/s². On the 1,918 matched wall
sites where the stock gauge pressure exceeded 1 Pa in magnitude, reconstructed
wall pressures differed by 2.30 kPa RMS.

| Substitution in warpSPH on the same impact midpoint | Pressure acceleration difference (m/s² RMS) | Density diffusion difference (kg/m³/s RMS) |
| --- | ---: | ---: |
| Each solver uses its own wall inputs | 6.7498 | 98.835 |
| Substitute stock wall density and pressure at the matched sites only | 0.00104 | 0.00994 |
| Substitute stock interacting wall masses only | 6.7498 | 98.835 |
| Substitute all stock physical pair inputs | 0.000143 | 0.00994 |

The masses-only replay disables the 463 extra warpSPH wall sites and the
stock solver's inactive mDBC sites. This barely changes the result at impact.
The wall density and pressure substitution removes over 99.9% of both
instantaneous discrepancies. With all stock pair inputs, the continuity
difference falls to 0.0119 kg/m³/s, while the viscosity acceleration
difference remains 0.424 m/s². The viscosity difference is present in the
interior too (27.36% relative RMS).

The wall reconstruction has several upstream differences. Stock uses the
ghost-point volume sum, a determinant floor of 0.001 and a scaled condition
number limit of 50 to select between the linear fit and the Shepard estimate.
Below a volume sum of 0.1 it clamps the estimate to at least the reference
density. warpSPH uses a scaled condition check and a neighbour-count ramp
for its Shepard fallback. The substitution measures their resulting wall
fields together with differences in ghost locations. The impact-stage controls below isolate the fit-selection rules and the ghost positions.

### Why the sampled walls give different densities

At 0.444447 s, the observation was repeated with the native mDBC ghost
position, volume sum, determinant and scaled condition number recorded.
All 14,400 native fluid/wall force-contribution records and all 4,520 wall
records at this midpoint reproduced the original run exactly when joined by ID.

For a ghost at $x_g$, write $S=\sum_j V_jW_{gj}$ and
$\rho_S=\sum_j V_jW_{gj}\rho_j/S$. This is the volume-weighted mean
of the neighbouring fluid densities (the Shepard estimate).
Both solvers also fit a local linear density field and take its value at $x_g$.
Once they choose a ghost density, both extend it to a stationary wall by
$\rho_b=\rho_g+\rho_0\,g\cdot(x_b-x_g)/c_0^2$ for these normal offsets,
and evaluate Tait pressure at $\rho_b$.

* On a submerged site with $S<0.1$, native DualSPHysics sets
  $\rho_g=\max(\rho_0,\rho_S)$. At $S\ge0.1$ it uses the linear fit only if
  $|\det A|\ge0.001$ and $\Delta x^2\|A\|_\infty\|A^{-1}\|_\infty\le50$.
  Otherwise it uses $\rho_S$. A site with no positive submergence is disabled.
* warpSPH accepts a finite invertible linear fit with at least one neighbour
  and scaled condition number at most 50. It checks neither $S\ge0.1$ nor
  the determinant floor. If it rejects the fit it uses $\rho_0$ for up to
  four neighbours and its regularized Shepard estimate for five or more.
* Of the 4,520 matched wall sites, 140 ghost positions differ by more than
  1 µm. All 140 wall sites lie within 32 mm of a corner. The native input
  prescribes a normal per wall plane. warpSPH places ghosts using the merged
  solid geometry. At wall position $(1.6125,-0.0025)$ m the native ghost
  is $(1.6125,0.0025)$ m and the warpSPH ghost is $(1.60823,0.00177)$ m.

At a flat downstream-wall site 27.5 mm above the bed, the ghosts coincide
within 1 nm. Both get $S=0.02975$, $\rho_S=958.48$ kg/m³, and a scaled
condition number of about 31. Native clamps the estimate to 1,000 kg/m³.
warpSPH accepts the six-neighbour linear fit and obtains 811.64 kg/m³.
The wall gauge pressures are 0 and −64.57 kPa. This site was excluded from
the earlier wall-pressure statistic that selected $|p_{\rm stock}|>1$ Pa.
[All wall sites, including zero native pressure](../results/lobovsky-reference/wall-reconstruction/wall-fit.csv)

The following replay keeps fluid positions, velocities and densities fixed.
Every row recomputes forces using warpSPH. Moving ghosts also rebuilds the
neighbour search and recomputes the wall fit. Rule substitutions operate on
warpSPH's own matrix and volume sums. All errors are paired RMS differences
over the 7,200 fluid particles against stock DualSPHysics.

| Wall input or rule substituted | Pressure acceleration (m/s²) | Density diffusion (kg/m³/s) |
| --- | ---: | ---: |
| Baseline | 6.750 | 98.84 |
| Native ghost positions only | 6.797 | 102.41 |
| Native clamped Shepard estimate below $S=0.1$ only | 4.792 | 76.37 |
| Native fit rejection and Shepard fallback at $S\ge0.1$ only | 2.702 | 29.78 |
| Both native fallback rules on warpSPH ghosts | 0.627 | 5.74 |
| Both native fallback rules on native ghosts | 0.00116 | 0.0134 |

These controls isolate instantaneous density and pressure effects at impact.
The independent trajectories below measure their influence from release through
0.70 s. The velocity supplied to artificial viscosity differs by
0.0798 m/s RMS on the earlier 1,918-site selection. Its contribution was
not isolated by these density controls.
[Impact-stage controls](../results/lobovsky-reference/wall-reconstruction/rates.csv)

### Accepted step and full run

Starting from the stock impact state and using the same 38.80 µs timestep,
warpSPH then evaluated both of its own force stages and accepted the step.
The paired RMS velocity-increment difference was 0.0002631 m/s (19.88%
of the stock increment). The density-increment difference was 0.003846
kg/m³ (3.50%). On independently advancing trajectories the pressure impulse
was 608 Pa·s for warpSPH and 644 Pa·s for DualSPHysics. The instantaneous
substitutions establish the origin of the stage errors. They do not
apportion that integrated impulse difference.

[All stage measurements and controls](../results/lobovsky-reference/equations/rates.csv)

## Kernel lengths and the viscosity correction

The measured case uses fixed support, sampled stationary walls and Wendland C2.
Here $H=20$ mm is the cutoff and $h=H/2=10$ mm is the DualSPHysics smoothing
length. Core's 2D kernel scale is $s_K=1.897367$ and its packing coefficient
gives $\xi=1.487s_K$. These quantities enter different operations.

| Operation | Length or coefficient actually used | Evidence at wall impact |
| --- | --- | --- |
| Particle search, kernel value and gradient | Same cutoff $H$ and same Wendland polynomial. With $q=r/H$, $W=A(1+4q)(1-q)^4/h^2$ and $\nabla_iW=-B(1-q)^3r_{ij}/h^4$. Stock uses $A=0.557$, $B=2.7852$. Core uses $7/(4\pi)$ and $35/(4\pi)$ respectively. | The coefficients differ by 0.00759% and 0.000413% respectively. |
| Initialization and equation of state | warpSPH initializes fluid density with $\rho_0(1+g\,\mathrm{depth}/c_0^2)$. Both evaluate Tait pressure with the same $c_0$, $\gamma$ and $\rho_0$. | Initial density differs by 0.0691 kg/m³ RMS. Fluid pressure on the same midpoint densities differs by 0.0353 Pa RMS. |
| Sampled mDBC density and pressure | Uses the kernel, its gradient and ghost geometry with the configured 5 mm particle spacing. Wall reconstruction and fallback rules differ as described above. | 2.30 kPa wall-pressure error on the 1,918 matched sites with $\lvert p_\mathrm{stock}\rvert>1$ Pa. |
| Continuity and pressure acceleration | The pair equations above use the kernel gradient without a separate smoothing-length multiplier. The case explicitly selects the pressure sum. | With common physical pair inputs, RMS errors are 0.0119 kg/m³/s and 0.000143 m/s² respectively. |
| Mode-1 density diffusion | Both use $\delta H c_0$ and $r^2+(0.05H)^2$. | 98.84 kg/m³/s RMS error with each solver's own walls, 0.00994 with common wall density and pressure. |
| Artificial viscosity | Corrected the length from $H/\xi$ to $H/2$ in the registered scheme's particle interactions, including sampled walls. warpSPH still multiplies by $\rho_0/\rho_j$ and uses $r^2+10^{-14}H^2$. | The paired RMS error fell from 0.424 to 0.0608 m/s². Supplying all stock pair inputs leaves 0.0605 m/s². |
| Gravity and stage integration | Constant gravity $(0,-9.81)$ m/s². The predictor, velocity kick, trapezoidal drift and Padé density update use the supplied rates and timestep. | The same-rate, same-step integrator residuals are given above. Total acceleration with independent walls still differs by 6.750 m/s² after the viscosity change. |
| Timestep selection | warpSPH's acoustic bound uses $H/s_K$. Its acceleration bound uses $0.25\sqrt{H/(a_{\max}+10^{-7})}/s_K$, and its viscosity bound uses $0.125H^2/(\nu s_K)$. Stock starts at $h/c_0$ and subsequently uses its acceleration and acoustic/pair-velocity criteria. | 86.90 µs versus 38.80 µs at impact. The viscosity-length correction changes the force coefficient only. |

On the same 1,918 wall sites, the paired density difference is 4.843 kg/m³ RMS.
The reconstructed wall velocity supplied to viscosity differs by 0.07981 m/s RMS
(8.28% of the stock signal). The gravity and external forcing differences
are both zero at every measured stage.

The stock timestep before limits is
$\mathrm{CFL}\min(\sqrt{h/a_{\max}},\ h/[\max(c_0,10v_{\max})+hD_{\max}])$,
where $D_{\max}$ is the nonnegative maximum of the pairwise
$(v_{ij}\cdot r_{ij})/(r_{ij}^2+(0.05H)^2)$.
The stock run excluded zero particles through 0.70 s. Shifting and optional
no-penetration were off, and the Wendland run exercises no cubic tensile term.
The analytic element-wall viscosity implementation also contains $H/\xi$;
the sampled mDBC result above does not qualify that separate discretization.
The optional shared delta shifting code also uses $H/s_K$ in its displacement
scale. This comparison supplies no measurement with shifting enabled.

### Pressure acceleration by particle

At the impact midpoint the two component RMS accelerations are 34.7948 and
34.9252 m/s². Their difference is 0.1304 m/s². Subtracting corresponding
vectors first gives 6.7498 m/s² RMS over the same 7,200 particles.
One particle 3.97 mm from the downstream wall and 8.76 mm above the bed
has $(a_x,a_z)=(1211.26,695.00)$ m/s² in stock and $(1573.55,38.49)$ m/s²
in warpSPH. It contributes 85.70% of the squared difference. The five largest
contributors account for 99.73%. Summing
$\|a-b\|^2=(\|a\|-\|b\|)^2+2(\|a\|\|b\|-a\cdot b)$ over particles
attributes 11.04% to magnitude differences and 88.96% to direction differences.
[Paired pressure accelerations and positions](../results/lobovsky-reference/equations/impact-pressure-acceleration.csv)

### Viscosity-length trajectories through 0.70 s

Only the artificial-viscosity length changed between the two FP64 warpSPH runs.
The same wall probe, kernel-coverage cutoff and 10 ms filter were applied throughout.

| Quantity | Stock DualSPHysics | warpSPH before | warpSPH after |
| --- | ---: | ---: | ---: |
| P1 pressure impulse (Pa·s) | 644.0 | 608.0 | 575.1 |
| P1 filtered peak (kPa) | 10.80 | 8.95 | 9.10 |
| Arrival at 1 kPa (s) | 0.44151 | 0.43665 | 0.44065 |
| Front-position RMS error against the experiment (mm) | 24.47 | 27.45 | 23.67 |

The pressure impulse discrepancy grew from 5.6% to 10.7%. Arrival and the
filtered peak moved closer to stock. The corrected run first placed a fluid
centre more than one spacing beyond the upstream face at 0.58733 s. Neither
earlier run crossed that threshold at the recorded output times.
[Before](../results/lobovsky-reference/spacing-ablation/comparison.csv) ·
[After](../results/lobovsky-reference/viscosity-length/comparison.csv) ·
[Corrected stage measurements](../results/lobovsky-reference/viscosity-length/rates.csv)

### Independent trajectories with the sampled-wall controls

The baseline is the FP64 DualSPHysics scheme with the corrected viscosity
length. Each experiment advanced all 7,200 fluid particles from release to
0.70003 s in 8,056 steps. Initial fluid position, velocity, density, mass
and support hashes agree across runs. The baseline repeat differed by less than 0.000001 Pa·s in impulse
and agreed to the displayed precision across the table. The combined trajectory code also reproduced the
same-state pressure-acceleration and density-diffusion replay errors,
0.00116 m/s² and 0.0134 kg/m³/s. Shifting and no-penetration were off.
[Run checks](../results/lobovsky-reference/wall-trajectories/run-checks.csv) ·
[Direct stage check](../results/lobovsky-reference/wall-trajectories/impact-check/rates.csv)

The impulse is the signed integral of P1 pressure from 0.40 to 0.60 s.
Peak and pressure-curve RMS use the same 10 ms Gaussian filter. Curve RMS
is relative to DualSPHysics over that interval with times measured from gate
release. Front error is relative to the laboratory measurements. Incursion
is the largest distance a fluid centre passed any tank face over the stored
frames through 0.70 s.

| Wall treatment | P1 impulse (Pa·s) | P1 peak (kPa) | 1 kPa arrival (s) | P1 curve RMS error (kPa) | Front RMS error (mm) | Max incursion (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DualSPHysics | 644.0 | 10.80 | 0.44151 | 0.000 | 24.47 | 3.28 |
| Baseline | 575.1 | 9.10 | 0.44065 | 1.327 | 23.67 | 5.12 |
| Low-volume rule | 545.4 | 10.36 | 0.44065 | 1.586 | 24.24 | 5.33 |
| Fit rejection | 525.2 | 9.78 | 0.44152 | 2.064 | 23.60 | 1.62 |
| Both rules | 606.0 | 8.86 | 0.44117 | 1.041 | 24.45 | 3.27 |
| Stock ghosts | 588.3 | 8.30 | 0.44065 | 1.288 | 23.67 | 5.12 |
| Both rules + stock ghosts | 610.3 | 9.14 | 0.44117 | 1.075 | 24.45 | 5.65 |

The two rules plus the reference ghosts close 51% of the baseline impulse
gap, from 68.9 to 33.7 Pa·s. Both rules on the original ghosts already
recover 30.9 Pa·s, and have a slightly lower pressure-curve RMS error against
DualSPHysics. Substituting the reference ghosts as well takes one fluid centre
more than 5 mm beyond the downstream face at 0.67631 s. The two-rule run
on the original ghosts stays within one spacing. In the 99 laboratory
trials the impulse median is 650.3 Pa·s (central 95% range 616.2–744.5);
the combined run gives 610.3 Pa·s. Its front-position error is 24.45 mm,
against 23.67 mm for the baseline and 24.47 mm for DualSPHysics.
[Pressure and front curves](../results/lobovsky-reference/wall-trajectories/impact.png) ·
[Trajectory measurements](../results/lobovsky-reference/wall-trajectories/comparison.csv) ·
[Laboratory trial statistics](../results/dual-case-survey/dambreak/dp5mm/experimental-p1.json)

### Independent trajectories on the recorded DualSPHysics timesteps

The only change relative to the 610.3 Pa·s run was the accepted step
schedule. Both warpSPH runs used the two wall-density rules, the same
static ghost geometry and identical initial fluid arrays. The CPU reference
observer reproduced all 1,207 output times and step counts of the original
reference. The first accepted step was 412.18 µs, the minimum 34.69 µs,
and the median 61.55 µs. warpSPH reproduced all 11,143 accepted times
exactly through 0.7000717543 s. This prescribes the recorded schedule
independently of warpSPH's own force estimates.

| Measurement | Stock DualSPHysics | warpSPH on its own steps | warpSPH on stock steps |
| --- | ---: | ---: | ---: |
| P1 signed impulse, 0.40–0.60 s (Pa·s) | 644.0 | 610.3 | 585.7 |
| P1 impulse at common stock output times (Pa·s) | 644.0 | 609.5 | 588.0 |
| Filtered P1 peak (kPa) | 10.80 | 9.14 | 8.98 |
| P1 arrival (s) | 0.44151 | 0.44117 | 0.44129 |
| Front RMS error against the experiment (mm) | 24.47 | 24.45 | 24.44 |
| Maximum incursion over saved frames (mm) | 3.28 | 5.65 | 2.71 |

Matching the timesteps increased the signed impulse discrepancy, including
when sampling all three pressure traces at the same times. The pressure-curve
RMS error changes little and its ranking depends on the observation cadence.
[Scores](../results/lobovsky-reference/timestep-replay/comparison.csv) ·
[Common-time control](../results/lobovsky-reference/timestep-replay/common-times/comparison.csv)

Pairing each fluid particle by its release lattice site and then preserving
its identity gives the following errors on the matched schedule. Position
and velocity here are RMS Euclidean vector differences. The bed band contains
particles within one kernel radius (20 mm) of the bed in the reference state.

| Time (s) | Position RMS (mm) | Velocity RMS (m/s) | Particles in bed band (of 7,200) | Bed-band share of squared velocity error |
| --- | ---: | ---: | ---: | ---: |
| 0.10004 | 0.0127 | 0.00134 | 549 | 5.2% |
| 0.20003 | 0.240 | 0.01258 | 724 | 98.2% |
| 0.30001 | 2.681 | 0.06344 | 956 | 99.1% |
| 0.40005 | 7.302 | 0.09869 | 1,153 | 98.6% |
| 0.44005 | 9.611 | 0.11626 | 1,243 | 98.0% |

The trajectories therefore separate along the bed before the downstream-wall
impact. Spatial concentration alone cannot identify which force caused it.
[Matched particle histories](../results/lobovsky-reference/timestep-replay/matched-fluid-history.csv)

Two further differences have direct measurements. First, evaluating the first
force-stage EOS on each solver's own initialized fluid densities gives
41.48 Pa RMS pressure difference. At the top fluid row ($z=0.2975$ m) the
native pressure is 0 Pa versus 24.53 Pa in warpSPH. At the bottom row
($z=0.0025$ m) it is 2,894.00 versus 2,962.25 Pa. Over all release sites,
the native pressures agree within 0.071 Pa with $\rho_0g(0.2975-z)$.
warpSPH initializes $\rho/\rho_0=1+g(0.3000-z)/c_0^2$ and evaluates the
Tait EOS during its first force call. Second, on the identical impact
fluid state, with matched walls, the viscosity acceleration still differs by
0.06048 m/s² (3.95% of the stock viscosity signal), compared with 0.00116 m/s²
for the pressure force. For a nonzero approaching pair with equal physical
inputs, the warpSPH to DualSPHysics viscosity-force ratio is
$(\rho_0/\rho_j)[r^2+0.0025H^2]/[r^2+10^{-14}H^2]$.
The following trajectories isolate the effects of initialization and viscosity.
[Initial pressure and matched-state force measurements](../results/lobovsky-reference/timestep-replay/impact-check/rates.csv)

## Isolating release density and artificial viscosity

Six FP64 trajectories used the same static ghost coordinates, both previously
tested mDBC reconstruction rules and all 11,143 accepted DualSPHysics timesteps.
At release the density control assigns the measured DualSPHysics density to
each of the 7,200 fluid lattice sites. The two viscosity controls independently
replace the denominator of the approaching-pair velocity gradient and remove
the multiplier in the neighbour mass. In terms of the cut-off radius
$H=0.020$ m, the factors in the warpSPH pair acceleration relative to the
DualSPHysics pair acceleration are

$$
\frac{a^{\nu}_{ij,\mathrm{warp}}}{a^{\nu}_{ij,\mathrm{Dual}}}
=\underbrace{\frac{r_{ij}^2+0.0025 H^2}{r_{ij}^2+10^{-14}H^2}}_{\text{denominator}}
 \underbrace{\frac{\rho_0}{\rho_j}}_{\text{density weight}} .
$$

This ratio applies componentwise to a nonzero approaching-pair force on
identical inputs. Each viscosity control sets its corresponding ratio to one.
The denominator has units of m². The weight is dimensionless. Every run uses
the same $h=H/2$ viscosity length and $\alpha=0.01$.

At 0.200028 s the reference places 724 fluid particles within 20 mm of the bed.
Velocity error is the RMS of the Euclidean velocity difference for those
particle IDs. The force comparison evaluates both implementations at the
DualSPHysics positions, velocities and densities and reconstructs the walls in
each solver. Acceleration error is RMS over both Cartesian components. The
DualSPHysics pressure and viscosity accelerations have RMS 7.7182 and
3.0601 m/s², respectively.

| DualSPHysics inputs or terms used in warpSPH | Bed velocity error (m/s) | Viscosity acceleration error on identical particles (m/s²) | Pressure acceleration error on evolved particles (m/s²) | P1 impulse (Pa·s) |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.039315 | 0.0490039 | 2.5624 | 585.7 |
| Stock release density | 0.036378 | 0.0490039 | 2.5135 | 574.7 |
| Viscosity denominator | 0.007617 | 0.0062593 | 0.5569 | 646.4 |
| Viscosity density weight | 0.042210 | 0.0540117 | 2.6193 | 636.6 |
| Both viscosity terms | 0.008502 | 0.0000144 | 0.6572 | 642.0 |
| All three | 0.000472 | 0.0000144 | 0.0338 | 657.8 |

The native P1 impulse over 0.40–0.60 s is 644.0 Pa·s. Matching just the
viscosity denominator accounts for the largest single reduction in the early
velocity discrepancy (80.6%). With both viscosity terms matched, changing
only the release density reduces the remaining velocity discrepancy by 94.4%.

The release-density substitution alone reduces the initial near-bed pressure
acceleration error from 0.59035 to 0.00444 m/s². On independently evolved
particles at 0.20 s, the baseline pressure and viscosity acceleration errors
are 2.5624 and 0.8478 m/s². With all three substitutions they are 0.03384 and
0.00818 m/s². The near-bed position error decreases from 0.7530 to 0.00540 mm.
The predictor replay was also advanced through a full step and checked against
the recorded warpSPH positions, velocities and densities.
[All six comparisons](../results/lobovsky-reference/bed-ablation/bed-comparison.csv) ·
[Near-bed velocity histories](../results/lobovsky-reference/bed-ablation/bed-velocity-history.png)

On the common fluid state at 0.20 s the continuity and density-diffusion rate
errors are respectively 0.00317 and 0.02576 kg/m³/s. The net density-rate error
is 0.02568 on a reference RMS of 70.30 kg/m³/s. Supplying the native wall
density and pressure reduces the diffusion error to 0.00999 kg/m³/s and the
pressure acceleration error from 0.00164 to 0.00103 m/s². Supplying the native
pair inputs including the fluid pressure reduces the latter to 0.000043 m/s².
[Force and density-rate controls at 0.20 s](../results/lobovsky-reference/bed-ablation/frozen/all-three/rates.csv)

At 0.30 s the near-bed velocity error with all three substitutions is
0.04666 m/s across 956 particles. On their independently evolved states the
pressure and viscosity accelerations differ by 2.860 and 0.9569 m/s².
On the native fluid inputs at that same instant the errors are 0.00146 and
0.0000163 m/s². At 0.44445 s these two comparisons give 9.931 and
3.058 m/s² on independently evolved states versus 0.00158 and 0.0000176 m/s²
on common inputs. For both pre-impact observations all 7,200 native observer
positions, velocities and densities reproduce the original stock particle
export at its printed precision. These sampled force evaluations leave the
source of the later trajectory divergence unresolved.
[0.30 s force measurements](../results/lobovsky-reference/bed-ablation/frozen-030/all-three/rates.csv) ·
[Impact force measurements](../results/lobovsky-reference/bed-ablation/frozen-impact/all-three/rates.csv)

At the downstream P1 gauge, the combined substitutions reduce the filtered
pressure-curve RMS difference from 1.095 to 0.278 kPa over 0.40–0.60 s.
At common stock output times this RMS difference falls from 1.069 to 0.297 kPa.
The 10 ms filtered peak at the original sampling cadence is 10.87 kPa in warpSPH and 10.80 kPa in DualSPHysics.
Both exceed the laboratory median peak of 6.70 kPa and its central 95% interval
of 6.19–7.27 kPa. The experimental front-position RMS errors are 24.47 mm for
both simulations.
[Gauge and front comparisons](../results/lobovsky-reference/bed-ablation/comparison.csv) ·
[Pressure and front histories](../results/lobovsky-reference/bed-ablation/impact.png) ·
[Common-time gauge comparison](../results/lobovsky-reference/bed-ablation/common-times/comparison.csv) ·
[Experimental comparison](dualsphysics-dambreak.md)

### Downstream P1 pressure through impact

With the release density and both viscosity terms matched, pair each of the
1,207 native gauge output times to its unique accepted warpSPH step (largest
printed-time difference 0.50 µs). At the 3 mm wall gauge the pressure estimate
is the kernel-weighted fluid pressure divided by $K=\sum_j (m_j/\rho_j)W_j$.
The established reporting rule assigns zero gauge pressure for $K<0.10$.
Use the same release clock and rule for both solvers.

| P1 on common steps | warpSPH | DualSPHysics | Laboratory median across 99 trials [central 95%] |
| --- | ---: | ---: | ---: |
| 1 kPa arrival (s) | 0.44151 | 0.44151 | 0.42785 [0.42324, 0.43245] |
| Sampled raw peak (kPa) | 59.96 | 60.20 | 9.11 [7.53, 12.60] |
| 10 ms filtered peak (kPa) | 10.96 | 10.80 | 6.70 [6.19, 7.27] |
| Signed impulse, 0.40–0.60 s (Pa·s) | 658.3 | 644.0 | 650.3 [616.2, 744.5] |

At 0.450751 s the underlying estimates are 15.09 and 17.53 kPa. The kernel
sums are respectively 0.09884 and 0.10635, so the recorded signals are 0 and
17.53 kPa. Over 0.40–0.60 s, opposite sides of the cutoff account for 4.50 ms
and 76.2% of the time-weighted squared raw pressure difference. The raw RMS
difference on jointly reporting samples is 0.712 kPa. The 10 ms filter gives
a 0.298 kPa RMS difference over the full interval, with a maximum difference
of 1.54 kPa at 0.46930 s (5.49 versus 3.96 kPa). Rescoring the same trajectories
at the previously used $K=0.05$ cutoff gives 1.76 kPa raw RMS and 0.253 kPa
filtered RMS, versus 1.23 and 0.298 kPa at 0.10.

The 10 ms filtered curves are within the pointwise laboratory 95% band for
24.9% (warpSPH) and 22.2% (DualSPHysics) of 0.445–0.595 s. Both reproduce the
laboratory impulse range and substantially overshoot the pressure peak.
The threshold comparison isolates an effect of measuring the evolved fluid
states. It leaves the origin of their different local states open.
[Pressure, kernel coverage and laboratory band](../results/lobovsky-reference/bed-ablation/p1/p1.png) ·
[Threshold comparison](../results/lobovsky-reference/bed-ablation/p1/p1-errors.csv) ·
[Accepted-step P1 samples](../results/lobovsky-reference/bed-ablation/p1/p1-samples.csv) ·
[Laboratory distributions](../results/dual-case-survey/dambreak/dp5mm/experimental-p1.json)

#### Position and density contributions at P1

The gauge weights are $w_i=(m_i/\rho_i)W(x_i-x_{P1})$ and the pressure
before the coverage cutoff is $\sum_i w_i p(\rho_i)/\sum_i w_i$.
Match all 7,200 fluid IDs by their release sites and exchange either $x$ or
$\rho$ in this expression on the saved steps. Both solvers' inputs pass through
the same offline gauge. With native inputs it reproduces the MeasureTool
pressures to within 1 Pa and kernel sums to within 0.0001.

| Positions | Densities | $K$ at 0.450751 s | Pressure before cutoff (kPa) | $K$ at 0.469284 s | Pressure before cutoff (kPa) |
| --- | --- | ---: | ---: | ---: | ---: |
| DualSPHysics | DualSPHysics | 0.10636 | 17.53 | 0.07669 | 5.43 |
| DualSPHysics | warpSPH | 0.10672 | 15.12 | 0.07651 | 6.97 |
| warpSPH | DualSPHysics | 0.09850 | 17.52 | 0.10504 | 6.07 |
| warpSPH | warpSPH | 0.09884 | 15.09 | 0.10477 | 7.74 |

At both instants the positions determine which side of $K=0.10$ the gauge
falls on. At the first instant each solver has eight fluid centres in support.
Swapping density alone accounts for 2.41 kPa of the 2.44 kPa underlying gap
when starting from native inputs. At the second instant warpSPH has eleven
centres in support and DualSPHysics has ten. Either the position swap or the
density swap changes the underlying pressure there.
[Matched particle input substitutions](../results/lobovsky-reference/wall-velocity-normalization/p1-inputs.csv)

To reproduce, export native parts 359 and 433 with the same fluid fields as
the particle history comparison. Pass that directory as the third argument.

```sh
out=results/lobovsky-reference/wall-velocity-normalization
dual=results/dual-case-survey/dambreak/dp5mm
mkdir -p "$out/native-states"
../DualSPHysics/bin/linux/PartVTK_linux64 -dirdata "$dual/run/data" -files:359,433 \
  -savecsv "$out/native-states/fluid" -onlytype:-all,fluid -vars:-all,+idp,+rhop,+vel
python scripts/experiments/compare_lobovsky_p1_inputs.py results/lobovsky-reference/bed-ablation/all-three/fp64 \
  "$dual" "$out/native-states" "$out/p1-inputs.csv"
```

#### Normalization of the sampled-wall velocity

For a fixed no-slip wall, write $S=\sum_j V_j W_{gj}$ for the ghost's kernel
sum and $d=x_g-x_b$ for its offset. For a supported ghost, DualSPHysics uses

$$
u_g=\frac{\sum_j V_j W_{gj}u_j}{S},\qquad n=\frac{d}{\lVert d\rVert},\qquad
u_b^\nu=-[u_g-(u_g\cdot n)n].
$$

The warpSPH velocity gather divides by $S+10^{-7}$ and its normal by
$\lVert d\rVert+10^{-7}\,{\rm m}$. In a disposable copy of the combined run,
use the positive denominators themselves and permit a zero output on empty
rows. The fluid mass, support, release positions, velocities and densities
have identical setup hashes. Both trajectories took the same 11,143 steps.

| Paired measurement against DualSPHysics | Combined run | Exact normalization |
| --- | ---: | ---: |
| Wall reference velocity RMS error at impact on common fluid inputs, 1,918 wall sites with absolute stock pressure above 1 Pa (m/s) | 0.000855 | 0.0000000276 |
| Near-bed viscous acceleration RMS error on the common impact inputs (m/s²) | 0.0000176 | 0.0000150 |
| Near-bed trajectory velocity RMS error at 0.30 s (m/s) | 0.04666 | 0.04589 |
| P1 signed impulse (Pa·s), native 643.99 | 658.32 | 656.42 |
| Filtered P1 curve RMS difference (kPa) | 0.298 | 0.312 |
| Filtered P1 peak (kPa), native 10.799 | 10.957 | 10.956 |

The P1 comparison uses common accepted steps and the $K=0.10$ reporting rule.
The worst raw discrepancy remains 0 versus 17.53 kPa at 0.450751 s.
This substitution explains the wall velocity residual on matched states and
has little leverage on the pressure peak. On the combined run there is also
a small discrepancy in the mDBC density reconstructed at the first force
evaluation. At the first bed row, 297.5 mm downstream of the upstream wall
and 2.5 mm below the nominal bed, the values are 1004.92932 kg/m³ in
DualSPHysics and 1004.92899 kg/m³ in warpSPH. Over the 945 native-active
wall sites the paired RMS difference is 0.000211 kg/m³. The replay exports
all 4,520 matched rows with their native activity flag and the native density
restored to its stored precision.

For the 480 fluid particles within 20 mm of the bed, the release-stage
diffusion-rate error is 0.06586 kg/m³/s. The native fluid-neighbour and
wall-neighbour contributions have RMS values of 28.25 and 29.29 kg/m³/s,
and their sum has RMS 1.3322 kg/m³/s. This cancellation accounts for the
small denominator in the 4.94% relative rate error. Supplying native wall
density reduces the rate error to 0.01966 kg/m³/s. The original rate error
corresponds to a predictor half-step density difference of 0.0000136 kg/m³.
It provides no measured attribution for the later P1 discrepancy.
[Wall densities at release](../results/lobovsky-reference/release-wall-density/release-walls.csv) ·
[Release-stage rates](../results/lobovsky-reference/release-wall-density/rates.csv)
[Same-state replay](../results/lobovsky-reference/wall-velocity-normalization/impact/rates.csv) ·
[Particle trajectory](../results/lobovsky-reference/wall-velocity-normalization/matched-fluid-history.csv) ·
[P1 trajectory](../results/lobovsky-reference/wall-velocity-normalization/p1/p1-errors.csv)

To reproduce, apply the `scripts/experiments/dualsphysics/lobovsky_wall_velocity_normalization.patch` from the archived source
on top of the combined three-substitution source, repeat its full trajectory
and common-state impact replay, then run the downstream P1 comparison on the
new trajectory. The [diaphragm comparison](dualsphysics-dambreak.md#p1-sensing-area)
measures an independent difference between the numerical gauge and the lab sensor.

### Which pre-impact differences reach P1?

At 0.200028 s, copy selected DualSPHysics fluid fields into the running
warpSPH scheme once. Advance with the same integrator, reconstructed walls
and accepted timestep schedule in every run. Match fluid IDs by release site.
The control imports warpSPH's own state. Its near-bed velocity differs from
the uninterrupted trajectory by at most $2.91\times10^{-7}$ m/s RMS through
0.62 s. The largest reported pressure difference between those controls is
$1.84\times10^{-6}$ kPa.

| Fluid fields copied from DualSPHysics at 0.20 s | Near-bed velocity RMS difference at 0.30 s (m/s) | P1 at 0.450751 s (kPa) |
| --- | ---: | ---: |
| None | 0.046664 | 0 |
| Densities only | 0.046674 | 0 |
| Positions only | 0.028030 | 16.70 |
| Velocities only | 0.026512 | 16.89 |
| Positions, velocities and densities of two particles | 0.025967 | 17.80 |
| Positions, velocities and densities of all particles | 0.000043 | 17.55 |
| DualSPHysics reference | 0 | 17.53 |

The velocity metric is $\sqrt{\sum_i |\mathbf v_i^{W}-\mathbf v_i^{D}|^2/N}$
over the 956 fluid particles within 20 mm of the bed in DualSPHysics at
0.30 s. The pressure column includes the gauge's $K=0.10$ reporting cutoff.
At release, substituting the native fluid positions gives the same
0.046664 m/s and the same zero pressure reading as the control.

The two particles were selected by velocity difference at 0.20 s, before
looking at the gauge. IDs 11303 and 11422 account for 53.24% of the squared
velocity difference across all 7,200 particles. Their native centres are
0.343 mm apart, about 3 mm above the bed and 0.78 m upstream of P1.
The initial spacing is 5 mm. At 0.15 s the pair is still 16.48 mm apart
in both solvers and its velocity discrepancy is already 0.000165 m/s RMS.
At 0.20 s the separation is 0.481 mm in warpSPH and 0.343 mm in DualSPHysics,
and the velocity discrepancy has grown to 0.00717 m/s. On those two particles the vector RMS
difference in predictor pressure acceleration is 0.509 m/s² on the
independently evolved states and 0.00268 m/s² on the same native state.
The corresponding viscosity acceleration differences are 0.181 and
0.000055 m/s².

Over the full 0.40–0.60 s impact window, the 10 ms filtered P1 curve
differs from DualSPHysics by 0.298 kPa RMS in the control, 0.112 kPa with
the two particles replaced, and 0.061 kPa with all particles replaced.
The eight native fluid particles within gauge support at 0.450751 s had a
velocity difference of only 0.000011 m/s RMS at 0.20 s. Their position
difference grows from 0.104 mm at 0.44005 s to 0.294 mm at 0.45004 s.
Restarting the entire fluid state at 0.444447 s reduces the filtered P1
curve difference over 0.465–0.490 s from 0.792 to 0.000011 kPa.

These controlled runs locate a contribution from a close particle passage
near the bed. Positions and velocities have already diverged there by
0.20 s, and subsequent evolution amplifies their differences. Which
earlier interaction first generated that difference remains open. The
shared overprediction of the laboratory peak also remains open.
[Field substitutions](../results/lobovsky-reference/state-restart/field-comparison.csv) ·
[Pressure curves and velocity history](../results/lobovsky-reference/state-restart/restarts.png) ·
[Filtered pressure scores](../results/lobovsky-reference/state-restart/p1-comparison.csv) ·
[Predictor accelerations](../results/lobovsky-reference/state-restart/forces-020/predictor-accelerations.csv) ·
[Two-particle trajectories](../results/lobovsky-reference/state-restart/pair-history.csv) ·
[P1 contributor history](../results/lobovsky-reference/state-restart/p1-contributor-history.csv)

## Reproduction

Use the curvatureBoundaries archive at `92ee7b872832958fc1ebee94af3f30265dd1fba0`
for the commands and observer patches below. Keep the result directories
from this checkout available to that worktree, and use the stated solver
revisions for the individual experiments.

```sh
git worktree add --detach ../lobovsky-equation-archive 92ee7b872832958fc1ebee94af3f30265dd1fba0
```

Apply the [read-only observer](validation.md#historical-experiment-sources) (`observe_dambreak_equations.patch`)
to the source directory of a disposable stock CPU build at revision
`ef3721a`. Run the original 5 mm Lobovský input with four OpenMP threads
through at least 0.44450 s, directing stdout to `dual.log` and the solver
output to `run/` under the same output directory. The recorded positions,
velocities, densities, total accelerations and density rates at step 6,800
matched all 21,600 stage records from the earlier integrator-only observer.

With warpSPH revision `fe594bcb` installed, run the replay in FP64 using the
saved corrected case configuration.

```sh
out=results/lobovsky-reference/equations
export PYTHONPATH="scripts/experiments:scripts${PYTHONPATH:+:$PYTHONPATH}"
warpSPHCore_PRECISION=float64 python scripts/experiments/replay_lobovsky_equations.py \
  "$out" results/lobovsky-reference/spacing-ablation/fp64/caseSpec.json
```

For the corrected comparison use warpSPH revision `9e286c2c`. In a fresh
output directory link the same stock `dual.log` and `run/` and execute the
replay above with that directory as its first argument. Run and score the
corresponding independent trajectory in the same environment.

```sh
out=results/lobovsky-reference/viscosity-length
export warpSPHCore_PRECISION=float64
python scripts/experiments/run_lobovsky_impact.py "$out/fp64" sampled --dualsphysics --record --progress
python scripts/experiments/compare_lobovsky_reference.py "$out" results/dual-case-survey/dambreak/dp5mm --precisions fp64
```

For the wall controls, also apply the
archived wall-fit observer (`scripts/experiments/dualsphysics/observe_lobovsky_wall_fit.patch`)
to the same disposable native build and repeat the 5 mm stock run. Pass
`--wall-fit` to the replay using the new output directory. The replay writes
`wall-fit.csv` and the force and diffusion controls in `rates.csv`.

### Reproducing the independent wall trajectories

Use the 5 mm sampled-wall driver, warpSPH revision `9e286c2c`, FP64,
the same reference pressure files and a fresh output directory per trajectory.
In disposable copies of that warpSPH revision, apply the
[low-volume patch](validation.md#historical-experiment-sources) (`lobovsky_low_volume.patch`)
or the [fit-rejection patch](validation.md#historical-experiment-sources) (`lobovsky_fit_rejection.patch`)
individually, or apply both. Each patch changes the ghost density selected
inside the existing wall reconstruction at every force evaluation.
For a geometry-only run, use the original source. Run each command with its
corresponding copy of warpSPH on the Python import path.

```sh
export warpSPHCore_PRECISION=float64
# Example for both patches and reference ghost geometry
out=results/lobovsky-reference/wall-trajectories/combined
ghosts=results/lobovsky-reference/wall-reconstruction/wall-fit.csv
python scripts/experiments/run_lobovsky_impact.py "$out/fp64" sampled \
  --dualsphysics --record --progress --stock-ghosts "$ghosts"
python scripts/experiments/compare_lobovsky_reference.py "$out" \
  results/dual-case-survey/dambreak/dp5mm --precisions fp64
```

Omitting `--stock-ghosts` selects the original warpSPH geometry. The
geometry input supplies the coordinates of the 4,520 matched static wall
and ghost sites. All fluid and wall densities and pressures are calculated
by the advancing solver. The 463 additional warpSPH wall sites stay active
under their existing rules. The scorer's repeatable `--run LABEL DIRECTORY`
argument plots named trajectories together.

### Reproducing the timestep control

Apply the [accepted-step observer](../scripts/experiments/dualsphysics/observe_accepted_dt.patch)
in a disposable native CPU build and run the original tank through 0.70 s.
The observer records the step actually taken and both candidate steps computed
for the next advance. Extract its records from stdout.

```sh
out=results/lobovsky-reference/timestep-replay
awk -F, 'BEGIN {print "step,time_s,dt_s,predictor_limit_s,corrector_limit_s"}
  /^ACCEPTED_DT,/ {print substr($0,index($0,",")+1)}' "$out/dual.log" > "$out/accepted-dt.csv"
```

Use the same FP64 warpSPH source with both wall-rule patches as in the combined
wall experiment. Supply the additional schedule to the existing benchmark driver.

```sh
walls=results/lobovsky-reference/wall-trajectories/combined/fp64
ghosts=results/lobovsky-reference/wall-reconstruction/wall-fit.csv
python scripts/experiments/run_lobovsky_impact.py "$out/fp64" sampled --dualsphysics \
  --record --progress --stock-ghosts "$ghosts" --stock-timesteps "$out/accepted-dt.csv"
python scripts/experiments/compare_lobovsky_reference.py "$out" \
  results/dual-case-survey/dambreak/dp5mm --run 'warpSPH steps' "$walls" \
  --run 'DualSPHysics steps' "$out/fp64"
```

The driver checks every accepted time. To compare P1 at common observation
times, supply `--stock-output-times` to the scorer and use a second output
directory. The scorer linearly interpolates each coverage-filtered pressure
trace onto the stock output timestamps before integration and filtering.

Run `python scripts/experiments/check_lobovsky_matched_steps.py "$out" results/dual-case-survey/dambreak/dp5mm`
to reproduce the per-particle trajectory comparison. The script validates
the saved warpSPH times against the times in the stock particle snapshots.

### Reproducing the release-density and viscosity measurements

Use the timestep-control setup above for every trajectory. In disposable copies
of its warpSPH source, apply the [denominator patch](validation.md#historical-experiment-sources) (`lobovsky_viscosity_denominator.patch`)
and the [density-weight patch](validation.md#historical-experiment-sources) (`lobovsky_viscosity_density_weight.patch`)
individually and together. For the release-density and all-three runs also
pass the recorded release file to the driver. Use the directory names
`initial-density`, `denominator`, `density-weight`, `both-viscosity` and
`all-three` for the five variants. The original timestep control supplies the
baseline. For example, run the following with both viscosity patches applied.

```sh
root=results/lobovsky-reference
out="$root/bed-ablation/all-three"
mkdir -p "$out"
ln -s "$(realpath "$root/timestep-replay/accepted-dt.csv")" "$out/accepted-dt.csv"
python scripts/experiments/run_lobovsky_impact.py "$out/fp64" sampled --dualsphysics \
  --record --stock-ghosts "$root/wall-reconstruction/wall-fit.csv" \
  --stock-timesteps "$out/accepted-dt.csv" --stock-initial-densities "$root/equations/dual.log"
python scripts/experiments/check_lobovsky_matched_steps.py "$out" results/dual-case-survey/dambreak/dp5mm
```

For the 0.20 s and 0.30 s force records, change the observation step in both
source files in the read-only observer patch from 6800 to 2676 and 4270,
respectively. Run the original native simulation through the corresponding
step. For each variant link its observation directory's `dual.log` and `run/`
into a fresh replay output directory and use the same warpSPH source as its
trajectory. For example, after creating those links for the 0.20 s measurement,
run the following. Omit `--stock-release` for the four variants with warpSPH's
original release densities. Use the original impact observer for step 6800.

```sh
python scripts/experiments/replay_lobovsky_equations.py "$root/bed-ablation/frozen/all-three" \
  "$root/timestep-replay/fp64/caseSpec.json" --stock-ghosts "$root/wall-reconstruction/wall-fit.csv" \
  --trajectory "$out"/fp64/*/trajectory.h5 --stock-release
python scripts/experiments/compare_lobovsky_bed_ablation.py "$root/bed-ablation" \
  results/dual-case-survey/dambreak/dp5mm
```

To reproduce the downstream P1 comparison, pass the combined FP64 trajectory,
the stock output directory and a fresh report directory.

```sh
python scripts/experiments/compare_lobovsky_p1.py "$root/bed-ablation/all-three/fp64" \
  results/dual-case-survey/dambreak/dp5mm "$root/bed-ablation/p1"
```

### Reproducing the fluid-state restarts

Use the same experimental warpSPH source and environment as the combined
release-density and viscosity trajectory above. The restart reads that
trajectory, the native predictor records and the accepted timestep schedule.
For the contributor history, export the native fluid snapshot for part 359
into `wall-velocity-normalization/native-states/fluid_0359.csv` using the
same PartVTK particle fields as the other snapshots.

```sh
root=results/lobovsky-reference
dual=results/dual-case-survey/dambreak/dp5mm
out="$root/state-restart"
observer="$root/bed-ablation/reference/dual.log"
restart=scripts/experiments/restart_lobovsky_trajectory.py
python "$restart" "$root" "$dual" "$observer" warp .62 "$out/from-warp-020"
python "$restart" "$root" "$dual" "$observer" dual .62 "$out/from-dual-020"
python "$restart" "$root" "$dual" "$observer" pair .62 "$out/pair-020"
for field in positions velocities densities; do
  python "$restart" "$root" "$dual" "$observer" "$field" .475 "$out/$field"
done
python "$restart" "$root" "$dual" "$observer" positions .475 "$out/positions-release" --at-release
python "$restart" "$root" "$dual" "$root/equations/dual.log" dual .51 "$out/from-dual-impact"
python scripts/experiments/score_lobovsky_restarts.py "$root" "$dual"
```

The 0.20 s replay command above also exports the two acceleration components
from each solver for every native fluid ID in `predictor-accelerations.csv`.
