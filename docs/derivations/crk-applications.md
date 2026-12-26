# Compression and shock loading with reflected gas walls

[Synchronized shock](../../results/meshless-dynamics-20261226/shock-sync/output.mp4) ·
[Synchronized disc](../../results/meshless-dynamics-20261226/disc-sync/output.mp4) ·
[Wall-free comparison](../../results/meshless-dynamics-20261226/shock/dynamics.png) ·
[Dynamics measurements](../../results/meshless-dynamics-20261226/comparison.md)

[Periodic gas force split](../../results/meshless-gas-20261226/comparison.md) ·
[MFM impulse](../../results/meshless-gas-20261226/checked/MFM.png) ·
[MFV impulse](../../results/meshless-gas-20261226/checked/MFV.png) ·
[Effect of reconstruction](../../results/meshless-gas-20261226/budget/reverse.png)

[Meshless MFM and MFV](#meshless-finite-mass-and-finite-volume) ·
[Additional SPH schemes](#additional-sph-consumers) ·
[Reproduction](#reproduction)

[Axial compression](../../results/crk-applications-20261226/compression/compression.png) ·
[Shock impact](../../results/crk-applications-20261226/shock-report/sod-cylinder-impact.png) ·
[Disc approaching a wall](../../results/crk-applications-20261226/squeeze/output.mp4) ·
[Paired measurements](../../results/crk-applications-20261226/comparison.md)

These exercises use the same ideal-gas CRKSPH scheme, B7 kernel, Owen
support update, symmetric kernel mean and explicit midpoint integration.
Only the boundary representation changes within each pair. Sampled walls
are controls with their own errors. The experiments add no wall-specific
gas law. [Maple 127](../../maple/127_crk_applications.mpl) checks the
Euler balances and evaluates the incident shock independently.

## Additional SPH consumers

[Compression by scheme](../../results/compressible-walls-20261226/compression-fine/compression.png) ·
[Disc and outer wall crossings](../../results/compressible-walls-20261226/shock-comparison/reflected-sod-cylinder.png) ·
[Moving disc](../../results/compressible-walls-20261226/squeeze-pesph-compsph/squeeze.png) ·
[Measurements and timings](../../results/compressible-walls-20261226/comparison.md)

The same cases support CompSPH, Monaghan, pressure-energy PESPH and
standard Godunov SPH on the paired experimental branch. The common input
is the gas lattice and the prescribed motion. The support, startup
thermodynamics, gas rates and timestep can differ. In particular, PESPH
matches the initial pressure using its number-density volume. Its measured
initial energy is the baseline for work, and its archived pressure is the
quantity to compare with the Euler solution. Reconstructing pressure from
mass density and thermal energy would test a different volume definition.
The solver's `docs/crk-analytic-wall-model.md` and `docs/pesph.md` derive
the stage sums and work identities.

For these comparisons use the [reproduction flags](#reproduction) with
`--scheme CompSPH`, `Monaghan`, `PESPH` or `GSPH` and reflected walls.
Use the solver's `scripts/probe_crkWallControl.py` for all three cases.
For `sodCylinder` use the registered resolution and `--exportInterval 0.003`.
Its `accepted.csv` contains a row at startup and at each accepted step.
Compare like resolutions, precisions and physical inputs.

```sh
python scripts/report_crk_compression.py --schemes RUN1 RUN2 RUN3 RUN4 --output RESULTS
python scripts/report_reflected_sod_cylinder.py RUN1 RUN2 RUN3 RUN4 --output RESULTS
python scripts/report_crk_squeeze.py RUN1 RUN2 --output RESULTS
```

## Meshless finite mass and finite volume

[Compression](../../results/meshless-walls-20261226/compression-fine/compression.png) ·
[Shock and outer walls](../../results/meshless-walls-20261226/shock-O2/reflected-sod-cylinder.png) ·
[Translating disc](../../results/meshless-walls-20261226/squeeze-O2/squeeze.png) ·
[Measurements](../../results/meshless-walls-20261226/comparison.md)

A pressure load alone leaves the first cell of the registered resting column
38.2% too large. The incomplete domain changes the number partition before
the fluid evaluates any flux. For a reflected donor at $x_{j'}$, define
$d=x_{j'}-x_i$ and $w=J W(d,h_i)$ with the existing image Jacobian $J$.
Include real particles and self as usual. Each image adds

$$
 \Delta\omega_i=w,\qquad \Delta E_i=w\,d d^T,\qquad
 \Delta N_i=\mathbf 1_{w>0}.
$$

Inside `MeshlessWarp.build`, Core calls `complete_moments` after the gas
sum and before the common normalization, rank test and inverse. The solver
adds these three contributions in place. Thus $V_i=1/\omega_i$,
$\rho_i=m_i/V_i$, and the existing gas support update uses this same
partition. No image carries a conserved state or gets its own gas face.
The effective area of a real gas face still uses both real moment inverses.

Following the matrix gradient in
[Hopkins (2015), equations 12–14](https://arxiv.org/pdf/1409.7395#page=6),
include $w(f_{j'}-f_i)d$ in the second-order gas reconstruction's
least-squares right-hand side. Scalars are even. The normal velocity is
odd in the wall frame and the tangential velocity is even. For an affine
field compatible with a flat reflection, the difference is $a^T d$, so
the complete right-hand side is $E_i a$. Completing the matrix alone
would leave a missing term $-\sum_{j'}w\,d d^T a$ before inversion.
Core's rank guard and the gas-pair limiter still apply. This identity
concerns the raw fit only. It gives no guarantee of affine force balance
or exact curved-wall reconstruction.

The zero-penetration condition on the *flux* is
$(v_* - U_b)\cdot n=0$. The advective terms of the moving-face Euler
flux vanish. Pressure gives the integrated gas source
$(0,F_{ib},U_b\cdot F_{ib})$ and body reaction $-F_{ib}$. In 1D the
unit-pressure residual of the real gas faces supplies the demand for the
existing interval projection. In 2D the existing B7 surface integral
$G_{ib}$ points into the solid and $F_{ib}=-2V_i p^*_{ib}G_{ib}$.
Pressure uses the incident gas at the stage, including for Hancock.
This is an experimental wall prescription with a particle-state trace.
The second-order setting applies to reconstruction on real gas faces.
MFV still transfers mass across those faces. No mass crosses the numerical
wall flux even when a gas centre acquires negative signed clearance.

Use the three paired worktrees, Warp and the same flags as the SPH
comparisons, with `--scheme MFM` or `--scheme MFV` and
`--wallRepresentation reflected`. MFM uses SSPRK and MFV uses Hancock.
Gas order defaults to 2. Set `schemeOverrides={'order': 1}` in `CaseSpec`
for the first-order control. The solver guide `docs/meshless.md` describes
the supported roster and accepted-step budgets. The initial-state check
`python scripts/report_meshless_closed_box_geometry.py --precision float64`
compares both registered solvers and a gas-only build with the
[exact B7 lattice](../../results/meshless-walls-20261226/initial/closedBox-geometry.md).
The shock and moving-disc reports use the saved MFV cell masses. Following
an MFV cell identifier does not track a fixed parcel of gas.

## A piston in a constant-area cylinder

The 1D case resolves distance along a cylinder of unit cross section.
The piston starts at \(b-L_0\) and advances at constant speed \(U\)
toward the fixed end at \(b\). Take a parcel at \(x_0\) to
\(x=b+(x_0-b)a\), where \(a=1-Ut/L_0>0\). Its velocity is constant,
the Jacobian is \(a\), and both wall velocities match the gas from the
start. Mass conservation and adiabatic compression give

\[
 v=U\frac{b-x}{aL_0},\qquad \rho=\frac{\rho_0}{a},\qquad
 p=\frac{p_0}{a^\gamma},\qquad e=\frac{p}{(\gamma-1)\rho}.
\]

Uniform pressure makes the parcel acceleration zero, as required by
momentum balance. The total gas momentum per unit area is
\(\rho_0 L_0 U/2\) and the kinetic energy is \(\rho_0 L_0 U^2/6\).
The individual wall forces are nonzero and cancel. Only the piston
supplies work per unit area,

\[
 W(t)=\int_0^t p(s)U\,ds=
 \frac{p_0L_0}{\gamma-1}\left(a^{1-\gamma}-1\right).
\]

At the nominal end of the default stroke, \(U=3/8, L_0=3/2,t=2\),
\(\rho_0=p_0=1, \gamma=7/5\), the compression ratio is 2 and the pressure
is 2.63901582. Use each accepted time because the adaptive step can pass
the requested end. Compare the energy change from the initial particle
kinetic energy and nominal thermal energy both to this work and to
\(-\sum_n U F_{\mathrm{piston},n+1/2}\Delta t_n\) using the recorded
reaction on the piston. These comparisons measure continuum error and
discrete work closure separately. Evaluate gas pressure from the saved
density and internal energy. The last RHS pressure can be out of date.

The ideal first-centre gap is \(a\Delta x_0/2\). Report the actual
signed clearance to the moving face in units of \(a\Delta x_0\). Predict
midpoint clearances from the preceding accepted positions and velocities,
using the recorded time increment. These predictions inherit rounding of
the clock. A negative signed gap means a centre inside the solid. A small
positive gap after compression can be the expected motion.

## Shock diffraction around a stationary cylinder

The channel is \([0,2]\times[-0.5,0.5]\), with a disc of radius 0.15
at \((1.25,0)\). A diaphragm at 0.6 separates two stationary states
\((\rho,p)=(1,1)\) and \((1/8,1/10)\). For the incident planar wave,
match the velocity in the left simple wave to the right shock jump,

\[
 \frac{2c_L}{\gamma-1}
 \left[1-(p_*/p_L)^{(\gamma-1)/(2\gamma)}\right]
 = (p_*-p_R)\sqrt{\frac{2}{\rho_R[(\gamma+1)p_*+(\gamma-1)p_R]}}
 = u_* .
\]

The shock momentum jump gives \(D=(p_*-p_R)/(\rho_R u_*)\).
For \(\gamma=1.4\), \(p_*=0.30313018\), \(D=1.75215573\) and
the expected nose arrival is \(0.5/D=0.285363\). Check the first
half-pressure threshold at two upstream stations. A finite probe has a
spatial uncertainty as well as the bracket between saved times. Once
the shock meets the cylinder the planar reference ceases to apply.
Compare nose pressure, gas energy and signed clearance at the side walls
and cylinder separately. The two pressure probe radii are four initial
spacings and 0.04 in the default physical domain. The latter stays fixed
during refinement. Both wall sets are stationary and should do zero work.

### Separating the incident wave from wall motion

Before impact, the exact flow is planar. Write \(\xi=(x-0.6)/t\).
In the rarefaction fan,

\[
 u_f=\frac{2(c_L+\xi)}{\gamma+1},\qquad
 \rho_f=\rho_L\left(1-\frac{(\gamma-1)u_f}{2c_L}\right)^{2/(\gamma-1)}.
\]

The densities on the two sides of the contact are
\(\rho_3=\rho_L(p_*/p_L)^{1/\gamma}\) and
\(\rho_4=\rho_R D/(D-u_*)\). The tail of the fan moves at
\(s=u_*-\sqrt{\gamma p_*/\rho_3}\). Both constant regions move at
\(u_*=0.92745262005\). Outside the fan and the two regions the gas is
stationary. Substitution of \(dx=t\,d\xi\) gives, for height \(H\),

\[
 \frac{1}{Ht}\int \rho u^n\,dA =
 \int_{-c_L}^{s}\rho_f u_f^n\,d\xi+
 u_*^n[\rho_3(u_*-s)+\rho_4(D-u_*)].
\]

Maple 127 checks the first moment against \(p_L-p_R=0.9\).
Half the second moment gives \(K/(Ht)=0.36354247294003577\).
The cylinder occupies initially stationary gas. This formula stops at
the first interaction with the nose or an end wall. The periodic strip
has two mirrored waves, so its kinetic energy doubles and its net
momentum vanishes. The two shocks meet after \(L/(4D)\), before the
rarefactions meet. Stay below both interaction times.

Use current cell masses, including MFV mass exchange, and both velocity
components for kinetic energy. Keep exterior centres in the total.
For the central half of the channel, use the fixed window \(|y|<H/4\)
and halve the exact energy. This is a spatial diagnostic. Mass can pass
through the edges of the window. For the pressure and velocity checks,
trim one initial support from the diaphragm and incident shock. Both
sides of the contact in this interval have the same exact velocity and
pressure. A negative clearance means that the centre has passed a physical
face. It says nothing by itself about an energy deficit.

### Initial transverse force

Let \(R_i\) be the outward component of the sum of the oriented gas
faces, \(F_g\) the outward gas force, and \(F_w\) the wall force in
that direction. For initially stationary gas with \(p_i>0\) define
\(A_w=-F_w/p_i\). Then

\[
 m_i a_{n,i}=-p_i(R_i+A_w)+(F_g+p_iR_i).
\]

The second term vanishes when all gas faces see constant pressure.
The first measures whether the analytic wall area balances the discrete
gas faces on this cell. A sum over the whole strip can conceal opposing
accelerations. At the diaphragm the second term also includes the
nonuniform Riemann flux. The split describes the initial momentum
rate, including for MFV since the initial velocity is zero. It cannot
predict a later crossing time. The [stage report](../../results/meshless-dynamics-20261226/forces/README.md)
compares the summed rates and pressure loads to the actual stage.

### Why the undisturbed gas can move backwards

The periodic strip is a gas-only control. Fold it about the centre, using
\(|x|-L/4\) for distance from each diaphragm and \(\mathrm{sign}(x)v_x\)
for outward velocity. The exact gas ahead of the incident shock is at rest.
Only the right-moving wave is needed for the force calculation.

For a particular cell let \(R_x=\sum_j A_{ij,x}\) denote the signed
sum of its effective gas faces, and \(F_s,M_s\) its momentum and mass
rates at stage \(s\). In a uniform stationary gas the Riemann solver
sees pressure \(p\) on every face and zero mass flux. The residual
force is then \(-pR_x\). Symmetric pairs conserve momentum across the
domain even when \(R_x\) is nonzero locally. The initial lattice has
opposing pairs. Once nearby points move, each face depends on two
different volumes, moment inverses and supports, so that cancellation
is no longer guaranteed.

Subtract \(v^n_x m^{n+1}\) from the updated cell momentum. The exact
finite-step velocity change is

\[
 v_x^{n+1}-v_x^n =
 \frac{\Delta t}{m^{n+1}}\sum_s b_s (F_s-v_x^n M_s).
\]

The starting velocity and final mass in this expression matter for MFV.
MFM has no mass transfer and uses the two equal SSPRK weights. MFV has
one Hancock stage. For each actual stage write \(B=F-v_x^n M\).
On those same faces evaluate \(B_1\) at first order, \(B_2\) with
spatial reconstruction, and \(B_H\) with the time predictor and frame
prediction. Leave the mass limit out of these three evaluations.
With \(G=-p_iR_x\) the signed contributions are

\[
 B=G+(B_1-G)+(B_2-B_1)+(B_H-B_2)+(B-B_H).
\]

The last two differences vanish for this MFM integrator. The split
depends on the specified order of comparisons. Only the original
production rates advance the recorded state. As an independent check
on the meaning of \(G\), replay the complete flux at zero velocity
with uniform right-state pressure and density, keeping the faces
unchanged. Compare that force to \(-p_R R_x\). Accumulating it along the
measured trajectory tests the magnitude of the geometric response.
A different trajectory could change the geometry and all the other terms.
Subtracting \(G\) from the actual update would generally break pair
conservation since the pressures on the two ends of a face can differ.

For the energy budget integrate the fan and both plateaus using the
primitive of the second moment above. For \(\gamma=7/5\), substitute
\(u=a(\xi+c_L)\), \(a=2/(\gamma+1)\), and \(b=(\gamma-1)/(2c_L)\).
The fan primitive starting at its head, per unit height and time, is

\[
 \frac{\rho_L}{2a}\sum_{k=0}^5 {5\choose k}(-b)^k\frac{u^{k+3}}{k+3}.
\]

Use the same spatial cuts for measured and exact energy. The sum of the
regions must give the full Maple 127 integral. Moving a cut by a spacing
can move a complete particle column between regions. Check the combined
fan and plateau signal as well as the individual partitions. Report the
negative-velocity cells' own energy separately. It is positive and cannot
be counted as missing energy.

## Squeeze flow with lateral escape

The registered bowShock geometry admits a rigid disc moving toward an
end wall. In this subsonic application the disc moves at \(U=0.6\)
through gas initially at rest, with \(p_0=1,\rho_0=1.4,\gamma=1.4\).
The nominal end clearance is \(1.2-(0.32+0.6t)-0.16\).
The cylinder radius stays fixed. The total gas volume stays fixed too.
Gas can pass above and below the cylinder. Neither a sealed piston law
nor the case's supersonic pitot and stand-off diagnostics apply.

For an ahead-of-nose strip of half-width \(R\), measure the mass-weighted
mean of \(v_y\,\mathrm{sign}(y-y_c)\). Also follow the gas initially
in that strip and report the fraction outside its transverse extent at
the end. Probe median pressure in gas within \(2.5\Delta x_0\) of the
front and rear extremities, repeating the rear measurement at twice the
radius. Check gas energy against the signed disc work per unit depth.
The fixed box transfers impulse without doing work. Separate the
accepted-step disc history from box clearances at saved frames. These
2D data do not directly observe trial-stage crossings.

## Reproduction

Use the paired warpSPH branch. The new example entry points are
`examples/compressibleWalls/08-cylinderCompression.py` and
`examples/compressibleWalls/sodCylinder.py`. Both default to sampled
walls. Pass `--wallRepresentation reflected` for reflection.
For the pressure and load reports use the following cases and flags,
once per representation, with a fresh export root. Use the existing
viewer registration and logging procedures in warpSPH. The standard
flags here are shared by all the runs.

```text
--device cuda:0 --precision float32 --scheme CRKSPH --supportMode KernelMeanSymmetric
--execution eager --plot --video --plotBackend vispy --no-asyncPlot --no-show
--progress --velocityAlarmPlotInterval 1 --stallProgress 0.001 --stallDtSteps 200
--store --storeMode trajectory --exportRoot RUN --saveResolvedConfig RUN/resolved.json
```

| Entry in warpSPH | Case arguments |
|---|---|
| scripts/probe_crkWallControl.py | cylinderCompression --exportInterval 1e-8 --plotInterval 10 |
| scripts/probe_crkWallControl.py | cylinderCompression --nx 64 --wallLayers 8 --exportInterval 1e-8 --plotInterval 5 |
| warpsph-run | sodCylinder --exportInterval 0.002 --plotInterval 6 |
| warpsph-run | sodCylinder --nx 400 --exportInterval 0.001 --plotInterval 12 |
| scripts/probe_crkWallControl.py | bowShock --nx 120 --L 1.2 --height 0.6 --startX 0.32 --radius 0.16 --mach 0.6 --tLimit 1.08 --exportInterval 0.005 --plotInterval 8 |

Keep each streamed progress log as `RUN/run.log`. The archived launcher
also saved the case diagnostics for every accepted step. Use
`--exportInterval 1e-8` for per-step trajectory checks if those logs
are unavailable. For each pair from this checkout use the relevant command.

```sh
bash maple/verify_scripts.sh 127_crk_applications
python scripts/report_crk_compression.py SAMPLED REFLECTED --output results/compression
python scripts/report_crk_sod_cylinder.py SAMPLED REFLECTED --output results/impact
python scripts/report_crk_squeeze.py SAMPLED REFLECTED --output results/squeeze
python scripts/render_crk_contact.py squeeze results/squeeze-video REFLECTED
```

### Matched meshless controls

Use the solver's `scripts/probe_crkWallControl.py` and the shared flags
above. Repeat for MFM and MFV with the default second-order reconstruction.
Use `sodCylinder --wallRepresentation reflected --nx 400 --tLimit 0.24
--exportInterval 0.003 --plotInterval 24` for the finer walled comparison.
For the periodic control use the following flags instead of any wall arguments.

```text
sod2d --gamma 1.4 --right_rho 0.125 --right_pressure 0.1 --no-equalMass
--adaptiveSupportScheme NoScheme --nx 100 --tLimit 0.24 --exportInterval 0.003 --plotInterval 10
```

Repeat with `--nx 200 --plotInterval 20`. In this strip the initial spacing
is `L/(2 nx)`, with 20 transverse rows. Both sides have equal spacing
and the density jump is carried by mass. The strip width halves on
refinement. The case option controls initial sampling. The meshless
solver still evolves support in both geometries. Compare the full
resolved solver configuration before using these as controls.

From the boundary checkout use `report_reflected_sod_cylinder.py` for the
seven baseline folders and again for the two refined runs. Keep the
original folders accessible by the paths recorded in the reports.

```sh
python scripts/report_sod_dynamics.py BASE/reflected-sod-cylinder.json FINE/reflected-sod-cylinder.json PERIODIC1 PERIODIC2 PERIODIC3 PERIODIC4 --output RESULTS
python scripts/report_sod_cylinder_transverse.py --scheme MFM --output RESULTS
python scripts/report_sod_cylinder_impact.py RUN1 RUN2 RUN3 RUN4 RUN5 RUN6 RUN7 --times 0.36 0.45 --output RESULTS
python scripts/render_wall_dynamics.py shock CRK_RUN GSPH_RUN MFM_RUN MFV_RUN --output NEW_DIRECTORY
```

Repeat the transverse probe for MFV and CRKSPH. It measures the initial
stage in FP64 on CPU. Use `squeeze` and four moving-disc recordings for
the other movie. Each panel uses the nearest saved state and displays
its own time. Only the scalar comparison interpolates between frames.
The minimum incident velocity uses centres up to six initial spacings
ahead of the shock at saved times from 0.10 through the export near 0.24.
Use the whole periodic strip and `0.25 < |y| < 0.35` in the channel to
avoid both the obstacle and the outer walls. Report the median of these
per-frame minima alongside their range. A pointwise extremum does not
measure the amount of gas involved.

### Periodic gas-only diagnosis

Use the periodic controls above at both resolutions and both orders.
Select first order by passing a JSON file containing
`{"schemeOverrides":{"order":1}}` to the probe's `--config` argument.
For the two additional coarse timestep controls, change only the meshless
solver CFL factor to 0.05 with `{"schemeOverrides":{"cfl":0.05}}`.
For replay, record the two coarse second-order cases with
`--tLimit 0.14 --exportInterval 1e-8` so every accepted endpoint is saved.
MFV needs the current masses stored by the solver probe.

```sh
python scripts/report_sod_wave_budget.py RUN1 RUN2 RUN3 RUN4 RUN5 RUN6 RUN7 RUN8 --half-cfl HALF_MFM HALF_MFV --output RESULTS
python scripts/report_sod_gas_stages.py --manifest COARSE/resolved.json --output RESULTS/onset
python scripts/replay_sod_precursor.py DENSE --output RESULTS/replay.json
```

Run the last two commands separately for each method with distinct output
paths. The startup check uses FP64 CPU stages. The FP32 replay starts
each interval afresh from the archived fields and checks against the next
accepted CUDA state. The timestep comes from consecutive rounded clocks.
The replay follows seven columns initially 16.5 through 22.5 spacings
downstream, averaging all 20 cells per column. Integrate from eight
spacings ahead to each column's most negative mean velocity before shock
arrival. The identifiers label cells in MFV, not fixed parcels of gas.

### Diagnosing a failed control

A shock trajectory that stops early or develops a nonpositive internal
energy cannot qualify a comparison. The shock report writes its failure
status and prefix measurements, omits the paired plots and exits with
an error. For the fine sampled velocity failure, run

```sh
python scripts/report_crk_sod_failure.py SAMPLED REFLECTED --output results/failure
```

The two witnesses are selected from the sampled gas by minimum support
at the last saved frame and first observed nonpositive specific internal
energy. Match their counterparts by initial position, density, mass,
support and velocity. Row IDs differ because the sampled archive includes
wall particles. The step controller uses the global minimum support divided
by the global maximum sound speed, times the case CFL factor divided by
the kernel length factor. A single collapsing support can reduce the
step for all the gas. A failed update is absent from the trajectory, so
these histories cannot identify the first non-finite operation.

[Tracked particles](../../results/crk-applications-20261226/failure/sod-cylinder-failure.png) ·
[Failed and completed records](../../results/crk-applications-20261226/shock-fine/sod-cylinder.json)
