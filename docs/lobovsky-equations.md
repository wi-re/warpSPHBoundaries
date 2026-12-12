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

The artificial viscosity laws differ even for two fluid particles. With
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

## Measured stage differences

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
fields together with differences in ghost locations. It does not identify
which of these inputs or branches produces the largest wall-field error.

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

## Reproduction

Apply the [read-only observer](../scripts/experiments/dualsphysics/observe_dambreak_equations.patch)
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
