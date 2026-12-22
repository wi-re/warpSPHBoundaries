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

## Why the first stationary evaluation accelerates the gas

The [initial RHS diagnostic](../../scripts/report_crk_rest.py) observes
the registered box before any particle has moved. It repeats the same
evaluation without observation and checks the returned acceleration,
density, pressure and body reactions for equality. No stage input is
changed. This is earlier than the first accepted export used above.

Let $G_i(f)$ denote Core's corrected scatter interpolation over gas
sources, including their apparent volumes. The solid has corrected
partition $Q_i=1-G_i(1)$ at this nonsingular fit. With
$D_i=G_i(V)+Q_i/n_b$, the legacy density therefore satisfies

$$
 \rho_i-\rho_0 =
 \frac{G_i(m-\rho_0 V)}{D_i}
 +\frac{Q_i(m_b-\rho_0/n_b)}{D_i}.
$$

In the box the first term accounts for almost the whole density bias.
It includes the effect of the analytic solid on the gas volumes and
fit. The second term measures only the direct solid mass discrepancy.
At the initial uniform specific energy the ideal-gas law passes the
relative density error directly into pressure.

For retained radius $H_i$, the gather uses
$1/V_i=N_i^g+n_b I_{0i}$. A necessary count for $V_i=m_i/\rho_0$ is
$n_{b,i}=(\rho_0/m_i-N_i^g)/I_{0i}$ wherever $I_{0i}>0$.
The first three rows require different counts on each face. Changing
one common count at these radii cannot recover all three volumes.
Changing the count earlier would also change the supports. This
calculation leaves that coupled problem open.

For the outward gas force $g_i$ after the EOS, the gas response $d_i$
at unit pressure and the actual inward load fraction $b_i$, split the
signed residual into

$$
 g_i-b_i p^* = p_0(d_i-b_i)+(g_i-p_0d_i)-b_i(p^*-p_0).
$$

The three terms measure unit-pressure imbalance, change in the gas
pressure force and change in the face pressure. On the fourth row
$g_i<0$ even before the endpoint load. A repulsive wall only increases
the magnitude there. A fifth row outside the wall patch also has a
nonzero force.

[Maple 95](../../maple/95_crk_rest_budget.mpl) uses binary-rational
observations to bound the maximum absolute row force at each end.
Let $E$ be the peak outside the patch. For fixed positive shares a
common pressure $P\ge0$ can reach tolerance $t$ only if every interval
$[(g_i-t)/b_i,(g_i+t)/b_i]$ has a common point in $[0,\infty)$.
Comparing every lower endpoint to every upper endpoint gives the
sharp minimum

$$
 t_{\min}=\max\left(E,\max_i(-g_i),
       \max_{i,j}\frac{g_i b_j-g_j b_i}{b_i+b_j}\right).
$$

For free shares at fixed total load $p^*$, the sum constraint additionally
requires $t\ge|\sum_i g_i-p^*|/k$ on $k$ donors. Maple verifies that the
[nonnegative projection](crk-shock-weights.md) attains the larger of
this bound, $E$ and $\max_i(-g_i)$ on these inputs. With the total
also free, loads $\max(g_i,0)$ attain the last two bounds jointly.
These optimizations are diagnostics only. The [results](../../results/crk-rest-20261222/README.md)
rule out repairing this initial state by pressure redistribution alone.

Run from the boundary checkout with both experiment branches on the
Python path, Warp selected and Maple available.

```bash
out="$PWD/results/crk-rest-20261222"
mkdir -p "$out"
export WARPSPHCORE_BACKEND=warp WARPSPHCORE_OPERATORS=warp
for device in cpu cuda:0; do
    for precision in float32 float64; do
        base="$out/${device%:0}-$precision"
        python scripts/report_crk_rest.py --device "$device" --precision "$precision" "$base.csv" > "$base.log"
        CRK_REST="$base.json" bash maple/verify_scripts.sh 95_crk_rest_budget > "$base-maple.log"
    done
done
```

## Can a signed reference subtraction balance the live box?

On either half of the gas column let $g_i$ be the observed outward
gas force, with rows numbered from one at the wall. For arbitrary
signed inward forces on the first $k$ rows and fixed total load $P$,
the sharp maximum residual is

$$
 \max\left(\max_{i>k}|g_i|,\frac{|\sum_{i=1}^{k} g_i-P|}{k}\right).
$$

The outside force is untouched. Inside the patch, the average
signed residual is fixed. Subtract it from each $g_i$ to obtain
a distribution attaining the bound. [Maple 104](../../maple/104_crk_signed_cut.mpl)
checks all prefix lengths at both the measured pressure and the
prescribed physical load on the same first-RHS observations.

On CUDA FP64 the outward gas force on each half sums to one within
$5\times10^{-15}$. Each Riemann load is higher by 0.00692088.
Subtracting the raw reference residual changes the body reaction by
that amount on each side. Global momentum cancellation would hide it.
Even with signed loads spread over ten rows, keeping that measured
reaction leaves at least 0.000692088 error per peak row. Prescribing
unit pressure instead would allow a residual below $7\times10^{-15}$
on those ten rows, but rows 4 through 8 require a pull toward the
wall. The bulk FP32 error beyond row 10 reaches $2.37\times10^{-6}$.

Any signed redistribution must include its actual row impulses in the
[compatible work](crk-reflection-trace.md) and their opposite resultant
on the body. A fixed subtraction leaves the pressure derivative and
the original density bias unchanged. It also risks a tensile force
on recession. These are reasons to investigate the [missing measure](crk-measure-transfer.md)
before changing the traction law. The [continuous profile constraints](crk-profile-bound.md),
[volume-only result](crk-volume-only.md), [moving comparison](crk-moving-measure.md)
and [planar reflection analysis](crk-reflected-geometry.md) separate
the relevant limits.

```bash
for file in "$out"/{cpu,cuda}-float{32,64}.json; do
    CRK_REST="$file" bash maple/verify_scripts.sh 104_crk_signed_cut
done
```
