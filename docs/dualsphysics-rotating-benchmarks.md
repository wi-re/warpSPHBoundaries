# DualSPHysics rotating-flow benchmarks

All runs use DualSPHysics 5.4.355 CPU, Wendland C2, Symplectic stepping,
DensityDT=3 with $\delta=0.1$, and standard full shifting. The warpSPH
benchmarks use Wendland C4 and their own shifting. The physical geometry,
spacing, compact support, nominal timestep, and continuum equations are
matched. Each run exports the original fluid particle IDs and accounts for
any particle exclusion. [Benchmark references](benchmark-references.md)

## Walled Taylor–Green

This is the stationary incompressible Euler cell on
$[-0.5,0.5]^2$, at $U=1$ m/s and $\rho_0=1$ kg/m³. The
initial velocity is $(\cos(\pi x)\sin(\pi z),-\sin(\pi x)\cos(\pi z))$
in m/s. The pressure is $-[\cos(2\pi x)+\cos(2\pi z)]/4$ Pa, up to
a constant. The normal velocity vanishes on all four walls and the
exact kinetic energy is 0.25 J/m of span. The reference uses the same
planar solution as the inviscid limit of Taylor's periodic vortex.
[Taylor (1923)](https://doi.org/10.1080/14786442308634295)

The Dual case has 64² fluid particles, free-slip mDBC and no-penetration,
zero viscosity, $c_0=20$ m/s, compact support $4\,dp$, and a fixed
0.4 ms timestep. A standalone fixture writes initial velocity and the
inverse Tait density into the GenCase particle file. At $t=0$ the
mean vector velocity errors are below $2\times10^{-8}$ m/s and the
pressure errors are below $1.3\times10^{-5}$ Pa.

At 5 s the run retains all 4,096 fluid IDs. No sampled centre crosses
the square. Kinetic energy is **0.2125 J/m**, or **85.0%** of the exact
value. The wall band and interior have mean vector velocity errors
of 0.0806 and 0.0647 m/s. Their pressure MAEs after removal of
the mean pressure offset are 0.196 and 0.115 Pa. The mean pressure
offset itself is +4.036 Pa. The earlier sampled warpSPH run at the same
nominal setup retained 0.1992 J/m and had corresponding velocity errors
of 0.0957 and 0.0858 m/s.
[DualSPHysics fields](../results/dual-case-survey/rotating/green/accuracy.json) · [Energy and velocity errors](../results/dual-case-survey/rotating/green/accuracy.png) · [Prior sampled run](../results/walled-taylor-green/c4/sampled/summary.json)

## Circular Taylor–Couette spin-up

The inner radius $a=0.20$ m rotates at $\Omega=1$ rad/s from rest.
The outer radius $b=0.50$ m is stationary. The fluid has
$\nu=0.0185$ m²/s and $\rho_0=1$ kg/m³. The Dual case uses
no-slip mDBC, no-penetration, laminar viscosity, $c_0=10$ m/s,
20 mm spacing, 80 mm support and a 0.96 ms timestep. GenCase places the
particles on a Cartesian lattice. The earlier warpSPH case sampled
concentric rings with shell-dependent particle masses.
[Taylor (1923)](https://doi.org/10.1098/rsta.1923.0008) · [Prior sampled inputs](../results/taylor-couette/concentric-c4/sampled/setup.json)

For the exact axisymmetric spin-up, write $u_\theta=u_s+u'$, where
$u_s=\Omega a^2b^2(1/r-r/b^2)/(b^2-a^2)$. The homogeneous perturbation
satisfies

$$
u'_t=\nu\left(u'_{rr}+u'_r/r-u'/r^2\right),\qquad
u'(a,t)=u'(b,t)=0,\qquad u'(r,0)=-u_s(r).
$$

For $f_k(r)=J_1(kr)Y_1(ka)-Y_1(kr)J_1(ka)$, the modes use the roots
of $f_k(b)=0$. Projection of $-u_s$ gives

$$
u'(r,t)=\sum_k c_k f_k(r)e^{-\nu k^2t},\qquad
c_k=-\frac{2\Omega a^2 f'_k(a)}{b^2 f'_k(b)^2-a^2 f'_k(a)^2}.
$$

All 1,660 fluid particles remain within the annulus through 25 s.
The final azimuthal mean absolute error is **4.64 mm/s**, with
**1.98 mm/s** RMS radial speed and **10.73 mm/s** peak radial speed
at that time. The exact radial velocity is zero. The pressure-driven
radial balance and wall torque are separate observables. This comparison
uses the velocity field.
[Transient profiles and errors](../results/dual-case-survey/rotating/couette/accuracy.png) · [Numerical values](../results/dual-case-survey/rotating/couette/accuracy.json)

## Historical periodic viscous Taylor–Green

The registered 'tgv-wc' example uses a $2\pi$ m periodic square,
256² fluid particles, $\nu=0.01$ m²/s,
$U=1$ m/s, phase $\pi/2$, uniform reference density, and a fixed
1 ms timestep. The Dual case uses a regular lattice, which differs
from the particle relaxation in the original registered example.
The legacy warpSPH acoustic timestep rule gives $c_0=13.5648$ m/s
for this spacing. The kinetic energy decays as
$K(t)=\pi^2e^{-4\nu t}$ J/m. Sun et al. use the same periodic solution
but report different settings, including analytic initial pressure. Here,
uniform initial density allows an acoustic adjustment transient.
[Historical case settings](../../warpSPH/src/warpSPH/cases/periodic/tgvWeaklyCompressible.py) · [Sun et al. (2019), §3.1](https://iris.cnr.it/handle/20.500.14243/387033?mode=complete)

Both Dual runs retain all 65,536 particles through 2 s. Energy decay
exceeds the analytical rate with and without standard shifting. The
fit below uses 0.26–2.00 s. The reconstructed volume is
`sum(m_i/rho_i)` evaluated on the saved particles.

| Run | Kinetic energy at 2 s (J/m) | Effective viscosity (m²/s) | Final relative volume error | Final mean pressure offset (Pa) |
| --- | ---: | ---: | ---: | ---: |
| Analytic | 9.1104 | 0.0100 | 0 | Pressure gauge |
| DualSPHysics full shifting | 8.6486 | 0.0203 | −0.532% | +1.001 |
| DualSPHysics shifting off | 8.1332 | 0.0311 | −0.237% | +0.446 |

Switching off shifting reduces the volume and mean-pressure drift
while increasing the excess kinetic-energy decay. This illustrates the
pressure and volume drift discussed by Sun et al. Their Fig. 6 uses
400² particles at Reynolds numbers 100 and 1,000, whereas this
registered input has $UL/\nu\simeq 628$ with 256² particles.
[Shifted decay](../results/dual-case-survey/rotating/periodic/accuracy.png) · [Shifted metrics](../results/dual-case-survey/rotating/periodic/accuracy.json) · [Unshifted metrics](../results/dual-case-survey/rotating/periodic-no-shift/accuracy.json)

## Reproduction

Compile the input fixture against the copy of the DualSPHysics source used
for the solver. This utility edits only the initial GenCase file.

```bash
root=results/dual-case-survey/rotating
mkdir -p "$root"
g++ -std=c++11 -include cstdint -O2 -I "$dual_source" \
    scripts/experiments/dualsphysics/initialize_taylor_green.cpp \
    "$dual_source"/{JBinaryData,Functions,JObject,JException}.cpp -fopenmp \
    -o "$root/initialize-taylor-green"
for case in green couette periodic; do
    python scripts/experiments/dualsphysics/run_rotating_flows.py "$case" "$root/$case" \
        --solver "$solver" --initializer "$root/initialize-taylor-green"
    python scripts/experiments/dualsphysics/compare_rotating_flows.py "$root/$case"
done
python scripts/experiments/dualsphysics/run_rotating_flows.py periodic "$root/periodic-no-shift" \
    --solver "$solver" --initializer "$root/initialize-taylor-green" --shifting 0
python scripts/experiments/dualsphysics/compare_rotating_flows.py "$root/periodic-no-shift"
```

## Archived force-stage investigations

The one-off bounded-vortex release probes used the initial particles or
saved force-stage states. The comparison scripts, native mDBC2 logging
patch and Warp observers are in curvatureBoundaries revision
`92ee7b872832958fc1ebee94af3f30265dd1fba0` under
`scripts/experiments/dualsphysics/`:

- `measure_bounded_tgv_wall_continuity.py` and
  `measure_bounded_tgv_wall_diffusion.py` isolated the density-rate
  contributions at release.
- `observe_mdbc2_free_slip.patch`, `observe_warp_mdbc2_velocities.py` and
  `compare_mdbc2_force_inputs.py` supplied the frozen-state wall
  comparison. [Equation audit and measured values](dualsphysics-wall-equation-audit.md#free-slip-wall-velocities)
- `plot_bounded_taylor_green_velocity.py` interpolated onto the common
  release lattice for the saved-trajectory comparison. [Fixed-site values](../results/free-slip-velocity/rotating/bounded-taylor-green/fixed-site-velocity.json) · [Velocity plots](../results/free-slip-velocity/rotating/bounded-taylor-green/velocity-fields.png)
- `couette_prescribed_wall_timing.patch` tested carrying wall
  displacements and accelerations between force stages. [Prescribed-motion replay](../results/dual-refit-survey/rotating/couette/held-stages.json)
