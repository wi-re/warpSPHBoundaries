# Stationary analytic endpoints in the live CRKSPH step

**Verdict.** Keep the interval model experimental and the sampled walls
as the default. Both registered columns contained the gas with positive
density and internal energy. Force and accepted work close on the
measured trajectories. The stationary gas develops velocities many
orders of magnitude above the sampled control. The reflected plateau
is accurate but the local pressure overshoot persists. Halving the
timestep leaves the initial rest transient essentially unchanged.

This is a controlled Warp primal comparison on `codex/crk-analytic-walls`
in curvatureBoundaries and warpSPH. The [measurements](../../results/crk-live-20261221/README.md)
compare both CUDA precisions with the [sampled box](../../results/crk-rest-cuda-20261221/README.md)
and [sampled shock](../../results/crk-cuda-20261221/README.md). See
`docs/crk-analytic-wall-model.md` on the matching solver branch for
the derivation, source links and exact run commands.

## Separating geometry from gas dynamics

The [interval contract](../discretization-interface.md#interval-terms-for-1d-crksph)
takes a finite directed interval, a query and a support. Core uses
$r=x-y$. The [B7 primitives](crk-intervals.md) integrate $r^k W$
and its full query derivative at fixed endpoints and radius. The
absolute kernel gradient is a separate moment. This is the only
geometry needed for the two fixed endpoint controls.

For the [local gas count](crk-adaptive-replay.md) the solver freezes
the source radius $H_b$, reflected mean velocity, mean mass and
$n_b=2\sum_j W(b-x_j,H_b)$ for each RHS. The factor two assumes a
resolved, isolated gas half-kernel at the face. The [Owen terms](crk-owen.md)
use the trial gather radius, the mass bound uses the updated radius,
and volume uses the retained radius. [Fit and density](crk-continuation.md)
use the independent source radius. An inactive gather can have a
nonzero scatter. Search covers the maximum incoming radius times the
existing one-update growth bound of four. The source radius is a
convex mean of incoming radii. Each operator clips to its own radius
within this same candidate list.

The solid supplies missing measure to the gas estimates. The wall
pressure acts separately, once per physical endpoint of unit area.
For outward normal $n$, let $d_i=n m_i a_i^{(1)}$ be the gas force
response at uniform unit pressure with zero velocity. Project the
demands of particles reaching the endpoint onto the [nonnegative unit
simplex](crk-shock-weights.md) to obtain $b_i$. The reflected pressure
solve uses the approach $\sum_i b_i n v_i$ and positive kernel means
of the updated gas pressure and density. Its pressure $p^*$ gives
gas forces $-n p^* b_i$ and reaction $n p^*$. The [work argument](crk-reflection-trace.md)
explains why the approach and traction share weights. For mean
wall acceleration $\bar a_{i,w}$ over RK stages, the thermal change is
$-\Delta t\,\bar a_{i,w}(v_i^n+v_i^{n+1})/2$ per unit mass. Multiplying
by the mean **total** gas velocity includes the kinetic cross term
between wall and gas impulses.

Force normalization fixes the sum on the endpoint patch. It cannot
correct a density bias, a mismatched interior cut force or a particle
outside the patch. At rest the incident estimates change the Owen
statistic, then the density and pressure. The first accepted face load
already exceeds the intended unit pressure. The [frozen control](crk-adaptive-replay.md)
also has a residual when the applied pressure is prescribed exactly.
These are distinct sources of rest error. The live comparison does
not isolate a unique cause or imply an impossibility theorem for
other spatial discretizations.

## Checking the measurements

Use the registered `closedBox` and `shockReflection` with
`--scheme CRKSPH --supportMode KernelMeanSymmetric --wallRepresentation intervals`.
Keep B7, one unweighted lattice Owen update, legacy summation, the
volume bound and midpoint compatible energy. Both ends are fixed and
nonperiodic. Keep the existing gas viscosity and equation of state.
Run the [Maple and CUDA checks](../validation.md#one-dimensional-crk-intervals)
before interpreting the coupled comparison.

For each dense trajectory from warpSPH's `scripts/probe_crkWallControl.py`,
run the following from the boundary checkout with `folder` pointing to
the directory containing `run.log` and `resolved.json`.

```bash
python scripts/report_crk_live.py "$folder" > "$folder/measure.json"
```

The [report](../../scripts/report_crk_live.py) requires one frame per
accepted step. Its origin is the first accepted export. It uses the
gas mass recorded at solver precision, $p=(\gamma-1)\rho u$, total
gas energy and $\sum m_i\log(p_i/\rho_i^\gamma)$ for entropy changes
in units of $c_v$. Compare each face's signed force with its own
gas sum. Normalize the absolute residual by the larger face load.
Both columns have disjoint patches on opposite sides of the origin.
The last-stage reaction represents the accepted load for midpoint
weights $(0,1)$. Integrate against successive saved times and add the
signed result to the gas momentum change. Clock rounding enters this
residual, particularly in FP32.

For the registered Mach-two shock the initial front is at $0.2$,
the right wall at $b=0.92$ and the ambient sound speed is $\sqrt{1.4}$.
The incident wave travels at twice that speed. The reflected wave
travels left at $\sqrt{1.4}$, so its distance from the wall at time
$t$ is $D=\sqrt{1.4}\,t-(b-0.2)/2$. Use medians on
$b-D/2<x<b-0.03$ to compare with $(p,\rho,v)=(15,6,0)$.
Report the peak gas pressure and the physical face pressure separately.

## Scope of the result

The solver uses the existing Owen table with internal FP64 interpolation
even in FP32. The FP32 coupled results are diagnostics. The geometry
operators use Core's scalar type throughout. Each projection pass scans
the particle CSR once per face and a unit-pressure gas evaluation is
required. No many-face scaling, alternative RK tableaus, vacuum gaps,
moving walls, higher dimensions, native kernels or derivatives are
qualified by these runs.
