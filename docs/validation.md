# Validation and external evidence

## Current checks

The active tests cover world-space placement, particle-to-element adjacency
and the shared element stage on registered warpSPH cases. Run in the
warp environment with CUDA available to exercise the replay check
alongside the CPU and CUDA overlap tests.

```bash
python -m pip install -e '.[test]'
warpSPHCore_PRECISION=float32 python -m pytest -q -p no:cacheprovider
warpSPHCore_PRECISION=float64 python -m pytest -q -p no:cacheprovider
maple -q maple/25_element_adjacency.mpl
```

CPU runs of registered cases take minutes each, single-threaded on Warp's
CPU backend, and are marked `slow` (modules marked `registered_case`). During a
step, run the rest in both precisions in parallel, plus the test files that
touch the change in full; at a review gate, run everything:

```bash
# per step
warpSPHCore_PRECISION=float32 python -m pytest -q -p no:cacheprovider -n 4 -m "not slow" &
warpSPHCore_PRECISION=float64 python -m pytest -q -p no:cacheprovider -n 4 -m "not slow" &
wait
# review gate: drop -m "not slow"
```

Maple-referenced tests skip without Maple, as in CI.

The Maple script evaluates the exact rational overlap expectations in
`tests/test_adjacency.py`. The integral and wall-law suites remain under
[parked/](../parked/).

The registered-case checks also require the sibling warpSPH checkout on
the Python path and Maple on `PATH` or at `MAPLE_BIN`. They run at the cases'
configured resolutions and compare world placements, live overlaps,
owning bodies and periodic levers on selected particle rows against
`maple/26_registered_geometry.mpl`. The channel has multiple triangle or
polygon bodies alongside its fixed disc. The moving-obstacle and driven
square cases use their existing box or circle options to check rotation,
periodic seams and translation. These short probes retain the cases'
sampled walls for the fluid equations. The multi-disc group has an exact
library test and a registered flow case.

`obstaclePair` drives streamwise flow through a periodic box with two fixed
obstacles side by side. At `nx=128` the gap is six particle spacings wide.
The default uses two circles. Run `warpsph-run obstaclePair --upperObstacle box`
for the circle and square, also available as the `circleBox` configuration
variant. The geometry checks compare two discs, a disc with directed edges,
and a disc with an area mesh against Maple. They check the sum from all
geometry dispatches on the same fluid particles in the gap.

`tests/test_continuity_wall.py` qualifies the first boundary operation, the
δ⁺-SPH continuity wall term, on triangle, directed-edge and disc probe bodies.
It evaluates the term read-only at the scheme's region-13 call in `openFlow`,
`movingObstacle`, `drivenSquare` and `obstaclePair`, and compares it against
`maple/27_continuity_wall.mpl` on the same inputs.
`tests/test_wall_laplacian.py` checks the kernel Laplacian `L_0` on the same
stages' boundary adjacencies for triangles and directed edges in
`openFlow`, `movingObstacle` and `obstaclePair`, and for discs in
`obstaclePair`. Its reference is
`maple/54_wall_laplacian.mpl`, which forms `L_0` from the separate area
moments `I_0[W_rr]` and `I_0[K_1]`. `tests/test_wall_viscosity.py` uses
those area moments to check the returned mirror acceleration, each
element's reaction and the reductions by body in both `obstaclePair`
variants, including the square as directed edges and as a triangle mesh.
`tests/test_affine_trace.py` checks
`C − λI` the same way against `maple/62_affine_trace.mpl`: triangles from
the area moments `I_{e_j+e_k}[K_1]` and `I_0[W]`, directed edges from their
exact line share. `tests/test_pressure_wall.py` qualifies the read-only δ⁺
pressure wall against `maple/61_pressure_wall.mpl`. `tests/test_wall_shift.py`
uses `maple/65_element_wall_shift.mpl` to check the read-only exterior
projection at the unshifted accepted positions of both `obstaclePair`
variants. It checks that the inward component is removed and the remaining
shift agrees with Maple, and compares the step with a sampled-only run.
A moving `drivenSquare` element checks the projection on accepted CUDA
replays. For Warp throughput, run
`scripts/bench_continuity_wall.py --device cuda:0` in FP32 and FP64, sweeping
`--levels` through large batches, with `--term laplacian` for `L_0`,
`--term viscosity` for mirror acceleration and reaction reduction, and
`--term pressure` for the pressure caller and its element-to-body load
reduction. `--renormalized` measures the opt-in acceleration with its
reaction channel unmeasured. The pressure timings reuse prepared element
adjacencies. `--term shift` measures the contact-normal projection,
including placement, eager validity checks and the read-only output copy.
Set `WARPSPH_DEVELOPMENT_ROOT` to
the checkout root to write new results under `results/continuity-wall/`,
`results/wall-laplacian/`, `results/mirror-wall-viscosity/`,
`results/pressure-wall/` or `results/normal-wall-shift/`.
For viscosity, `--allocation` records the compiled CUDA function attributes
and offline spill counts when `ptxas` is available.
[Benchmark policy](../AGENTS.md)
[Viscosity measurements](../results/step13-normal-shift/tuned/results/mirror-wall-viscosity/)

The sampled-wall and ghost-particle tests live in [warpSPH](../../warpSPH).
Run those from the warpSPH checkout to check the consumer after parking.

## Planar first moments and C2 occupancy

`tests/test_first_wall_moments.py` checks the first kernel moment $m_1$
and first Laplacian moment $L_j$ on the registered `obstaclePair` discs
and square for all seven layered kernels. Maple evaluates the area
moments per disc and triangle, the independent integral per directed
edge, and the closed polygon total. Both requests pass the same setup
check on the mixed rosters. The comparison uses the same representable
inputs and the dimensionless outputs $m_1/h$ and $h L_j$.
[FP32 first moments](../results/step14/audit/first-wall-moments-current-float32.log)
· [FP64 first moments](../results/step14/audit/first-wall-moments-current-float64.log)

`tests/test_wall_occupancy.py` evaluates C2 occupancy on the geometry,
particle positions and supports from registered `obstaclePair` runs.
These checks cover the public C2 request on filled triangles and discs.
The running case
uses its configured Wendland4 kernel and continuity density. Controls
cover support tangency, exact wall contact, interior points, the triangle
partition and a disc smaller than the support. The same CUDA test runs
also exercise the existing read-only impulse and moving-wall replay.
[FP32](../results/step14/planar-float32.log) · [FP64](../results/step14/planar-float64.log)

Run `scripts/bench_continuity_wall.py` with `--device cuda:0 --levels 5 6 7
8 9 --allocation`. Use `--term first-mass` or `--term first-laplacian`
with `--geometry triangles`, `--geometry polygons` or `--geometry discs`, and
`--term occupancy --kernel Wendland2` with `--geometry triangles`
or `--geometry discs`. The prepared CSR, live overlap checks, evaluator
and row accumulation are included in the measurements. Solver assembly
for these requests remains open. At approximately 2.1 million queries,
the RTX PRO 6000 Blackwell measured these rates in millions of live
query–element interactions per second.

| Term | Geometry | FP32 | FP64 |
| --- | --- | ---: | ---: |
| First kernel moment | Triangles | 99.6 | 13.0 |
| First kernel moment | Directed polygons | 224.3 | 32.3 |
| First kernel moment | Discs | 29.5 | 1.6 |
| First Laplacian moment | Triangles | 112.9 | 15.2 |
| First Laplacian moment | Directed polygons | 231.3 | 37.0 |
| First Laplacian moment | Discs | 37.1 | 1.9 |
| C2 occupancy | Triangles | 677.7 | 51.1 |
| C2 occupancy | Discs | 163.9 | 7.8 |

The smallest FP64 disc batch reached 0.95 million live interactions/s.
The CUDA kernel took 0.944 ms of the 0.953 ms complete call, for 904
active pairs. Its compiled resource report shows 162 registers and 448
local bytes per thread at 256 threads per block. Hardware counters for
actual occupancy and spill traffic were unavailable. All three
operators use zero retained scratch per interaction.

The combined first-moment kernels reserve registers for the disc
branches on straight-sided launches too. For the FP32 first kernel
moment, the compiled kernel went from 91 to 234 registers per thread.
At the largest batch, triangle throughput went from 363 to 100 million
live interactions/s. Small FP64 disc batches reached 0.39 and 0.46 million
live interactions/s for the first kernel and Laplacian moments,
respectively. At 904 live pairs, the kernels took 2.315 and 1.940 ms of
the complete 2.332 and 1.954 ms calls. The two kernels use 255 registers
and 776 or 800 bytes of local memory per thread. Hardware counters for
actual occupancy and spill traffic were unavailable. These timings
characterize the public moment evaluator. The Step 13 pressure and
artificial mirror-viscosity callers request `G` and `L_0`, respectively.
[First kernel moment sweep](../results/wall-first-mass/)
· [First Laplacian moment sweep](../results/wall-first-laplacian/)
· [Occupancy sweep](../results/wall-occupancy/)
· [Small-batch occupancy kernel timing](../results/step14/disc-occupancy-float64-kernel-time.txt)
· [Small-batch first-moment kernel timings](../results/step14/audit/disc-first-moments-kernel-time.txt)
· [Straight-sided benchmark before disc coverage](../results/step14/audit/straight-only/)

## Steps 13 and 14 shared-path audit

The element operations traverse the same CSR and use the same placement,
periodic arithmetic and load reduction. The first-moment disc evaluator
uses the existing exact radial reduction and restores world components
and units in the same request used by triangles and directed edges.
Pressure, viscosity, transport shifting and the impulse retain their
coefficients and physical assembly in warpSPH. The case hooks choose
sampled wake geometry, wall sampling and the prescribed streamwise seam
velocity. Solver admission is checked at setup for the installed
read-only delta-SPH callers.

The pressure, continuity and artificial mirror-viscosity callers use
Wendland C4 on the registered target. Their analytic requests are $G$
for pressure and continuity and $L_0$ for mirror viscosity. The registered
density update uses continuity. The read-only transport and fallback
returns use ordered contact projection and local signed surface contact,
respectively.
[Pressure equation and verification scope](discretization-interface.md#δ-pressure-force-plan-step-13)

The local occupied-set contact now gives zero displacement for interior
queries in all three representations when the boundary is in reach.
Polygon contact uses the existing oriented contour reduction. The
impulse's spacing constant is prepared at setup.
[FP32 contact and replay](../results/step14/audit/contact-and-replay-float32.log)
· [FP64 contact and replay](../results/step14/audit/contact-and-replay-float64.log)
· [First-target wall caller runs](../results/step14/first-target/)

The read-only shift still depends on the order of overlapping bodies.
Each projection can reintroduce a component toward a wall processed
earlier. The step-40 audit on the registered cases found 6 violations
among 16 two-contact rows with two discs, and 4 among 24 with a disc and a
square. Maple confirmed inward normal components of $1.24\times10^{-9}$
and $6.53\times10^{-10}$ length units on the worst rows, respectively.
At $\Delta x=0.015625$, these are $7.93\times10^{-8}\Delta x$ and
$4.18\times10^{-8}\Delta x$. Both were read-only diagnostics with the
sampled wall active. The tests verify the declared ordered projection.
Containment is assessed when the element walls are used in the solver.
[Audit rows](../results/step14/audit/shift-order.json)
· [FP32 ordered shift and replay](../results/step14/audit/ordered-wall-shift-float32.log)
· [FP64 ordered shift and replay](../results/step14/audit/ordered-wall-shift-float64.log)

### First-target fluid-only stencil checks

`tests/test_pressure_wall.py` freezes the initial lattice and body poses
from both registered `obstaclePair` variants at $\Delta x=0.015625$.
It removes the sampled rows from the evaluation, builds the particle
stencil with Core and prescribes $P(x,y)=1/8+x+2y$ on the frozen fluid.
On CUDA the existing pressure gradient recovers $(1,2)$ with maximum norm
error $4.81\times10^{-7}$ in FP32 and $9.16\times10^{-16}$ in FP64 in the
chosen pressure and length units. The contact checks exercise both signs of the
Antuono switch away from the periodic seam. Maple uses the prescribed
affine gradient, the exact geometric contact and $G$ to check the existing
constant-contact acceleration for discs, directed edges and triangles.
The pressure checks also pass on Warp CPU in each precision.
[FP32 CPU pressure](../results/step14/first-target/pressure-stencil-cpu-float32.log)
· [FP64 CPU pressure](../results/step14/first-target/pressure-stencil-cpu-float64.log)

`tests/test_wall_shift.py` freezes the accepted state just before transport
at step 40. Recomputing the same δ⁺ shift with only fluid neighbours changes
the displacement on checked contact rows by up to $8.5\times10^{-4}\Delta x$
before projection and $2.3\times10^{-4}\Delta x$ after projection across
both precisions. The projected result matches the independent ordered
projection on both stencils. These are matched-state operator checks.
The sample runs retain their original wall evolution. Pressure accuracy
for the evolving element-only wake, near-wall spacing and containment
are assessed in the active comparison below.
[FP32 frozen checks and shift replay](../results/step14/first-target/fluid-wall-stencil-float32.log)
· [FP64 frozen checks and shift replay](../results/step14/first-target/fluid-wall-stencil-float64.log)

## Active obstacle pair

### Obstacle pair setup and scope

The registered `obstaclePair` uses a $2\times2$ box periodic in both
directions. Each obstacle is $D=0.5$ across. At the obstacle station,
the pair blocks 50% of the transverse span. The gap is $0.1875D$,
or six particle spacings. The upstream face and downstream face each
have $1.5D$ of clearance to their corresponding streamwise seam. A
wake leaving an obstacle's trailing face has $3D$ before it reaches the
leading face of the next periodic image.

Both the sampled and element runs start the fluid at rest and use the
same uniform fluid acceleration, which relaxes the domain-mean velocity
toward $(1,0)$ over $\tau=0.5$. That drive acts throughout the fluid at
each stage. The separate registered `cylinderWake` uses a $30D\times15D$
domain, a freestream startup, streamwise Dirichlet seam buffers and a
freely periodic transverse seam. The earlier compact-wake review already
identified blockage, startup and the flow drive as limitations, and the
larger case was built to give the wake room to develop.
[Obstacle-pair case](../../warpSPH/src/warpSPH/cases/wallBounded/obstaclePair.py)
· [Earlier compact-wake review](step13-delta-sph-survey.md#freestream-and-stationary-no-slip-disc)
· [Registered low-blockage wake](step13-delta-sph-survey.md#low-blockage-sampled-cylinder-wake)

The results below compare wall representations and test containment in
the compact box. The gap jet, bulk forcing and short periodic repeat all
affect its velocity, density and drag histories. The large element-wall
penetrations are failures in this tested configuration. The separate
[freestream cylinder comparison](#freestream-cylinder-wake) tests
whether they recur in the larger box.

`obstaclePair` registers `elementDiscs` and `elementCircleBox`. The case
clips the same fluid lattice as `default` and `circleBox` and places the
obstacles in the existing rigid-body roster. The active integration test
checks a bitwise match of initial fluid rows, stage assembly of all three
wall terms, continuity at the symplectic drift, use of the projected shift,
and an applied impulse when enabled. The sampled and mixed-probe
regressions still pass. The registered mean-flow forcing uses the existing
eager route. A four-step checkpoint resumed to step eight with a maximum
velocity difference of $9.31\times10^{-10}$ from the uninterrupted FP32
run. Positions, densities and body poses matched bitwise.
[Activation tests](../tests/test_active_obstacle_pair.py)
· [Checkpoint check](../results/step15/smoke/checkpoint-verified.log)

The matched FP32 runs used the registered `nx=128`, `L=2`, Wendland C4,
RK2, `Δx=0.015625`, `dt=0.0005`, and `c0=17.2712446672`. All six used
4,000 steps (device time `1.999946`) and completed with finite velocities.
Depth is the deepest signed contour crossing over the run. Density drift
is the change in the mean fluid density at the final step. The impulse
figures measure velocity corrections applied to the accepted fluid state.

| Geometry and wall | Impulse | First crossing time | Max. depth / Δx | Max. inside at once | Mean density change | Steps with correction |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Two discs, sampled | Off | 0.1060 | 0.132 | 4 | +1.42% | — |
| Two discs, elements | Off | 0.0920 | 6.412 | 24 | +11.02% | — |
| Two discs, elements | On | None observed | 0 | 0 | +1.09% | 4,000 |
| Disc and square, sampled | Off | 0.1075 | 0.313 | 4 | +1.42% | — |
| Disc and square, elements | Off | 0.0905 | 13.569 | 34 | +8.37% | — |
| Disc and square, elements | On | 0.7240 | 0.051 | 2 | +1.34% | 4,000 |

The largest impulse magnitudes were 4.69 and 4.14 velocity units for the
two-disc and disc–square variants respectively. Peak fluid speeds with
the impulse off were 11.22 and 10.90 for element walls and 2.68 and 2.56
for the sampled walls. The plot shows the pressure plus viscous reaction
from the last RK stage, summed over the bodies.
[Density, penetration and wall force](../results/step15/float32/wake-comparison.png)
· [First crossing locations](../results/step15/float32/first-crossings.png)

The first element crossings occur on the discs at RK2 midpoint, before
position shifting. They recur on the same particle IDs and at the same
steps in FP64. At midpoint the wall pressure acceleration is outward
by about 39–45, but the total pressure acceleration is outward by only
3–4.3 because the fluid pressure contribution opposes it. The affected
particles still have inward normal speeds of about 0.040–0.079 when
the midpoint update is used. At half the timestep with the same `c0`,
the element-only runs still cross at `t=0.09475` (two discs) and
`t=0.08225` (disc and square). The agreed closure fails the containment
check, and the impulse is repeatedly active when enabled.
[FP64 two-disc midpoint trace](../results/step15/crossing/float64/elementDiscs/summary.json)
· [FP64 disc–square midpoint trace](../results/step15/crossing/float64/elementCircleBox/summary.json)

Reproduce with `scripts/check_active_obstacle_pair.py` in the Warp
environment. Run each variant with `--impulse off` and the two element
variants with `--impulse impulse`, each with its own `--output` directory.
`scripts/plot_obstacle_pair_comparison.py` reads the six directories named
`<variant>-<mode>` from their common results root.

### Wall-model diagnosis

Turning transport shifting off while keeping the impulse off reproduces
the accepted crossings in FP64. The two-disc run crosses at $t=0.0860$;
the disc–square run crosses at $t=0.0850$. With shifting enabled they
cross at $t=0.0920$ and $t=0.0905$. These runs use the same registered
geometry, timestep and sound speed.
[Two discs, shifting off](../results/step15/wall-model/elementDiscs-no-shift/summary.json)
· [Disc and square, shifting off](../results/step15/wall-model/elementCircleBox-no-shift/summary.json)

At the first crossing, the midpoint's element wall continuity term is
compressive. In the two-disc run it supplies approximately $+2.03$ in
density-rate units, while the fluid pairs supply $-2.08$. The net
continuity rate is $-0.048$, with a diffusion contribution of about
$+0.00014$. The crossing rows are approaching the wall while their
integrated density and EOS pressure are falling.

The pressure audit freezes positions and density weights and evaluates
the existing pressure force with a spatially uniform unit pressure and a
zero extrapolation gradient. The filled continuum support would yield
zero constant-pressure force. On the live element stencil, multiplying
this residual by the particle's pressure accounts for $+3.64$ out of the
$+4.07$ outward midpoint pressure acceleration in the two-disc run. The
remaining pressure variation supplies about $+0.43$. On the disc–square
crossing rows the constant component is $+3.58$ and $+4.12$; the variation
supplies $-0.62$ and $+0.15$. The residual is consistent with incomplete
cancellation between the discrete fluid gradient and the integrated wall
gradient. Its outward sign helps retard the approaching rows in these
traces. The corresponding sampled crossing stencils have smaller outward
constant-pressure residuals, about $+0.90$–$+0.92$.
[Two-disc midpoint balance](../results/step15/wall-model/elementDiscs-shift/summary.json)
· [Disc–square midpoint balance](../results/step15/wall-model/elementCircleBox-shift/summary.json)

The direct mirror viscosity is also antidissipative in a thin fluid-side
band at the disc. With a fixed wall its specific power is
$-(2\rho_0\nu_\alpha/\rho_i)L_0|v_i|^2$. For a query $x$ at the
surface, a disc boundary point $y$ with outward normal $n(y)$ satisfies
$(y-x)\cdot n(y)=|y-x|^2/(2R)$. The outward source derivative of the
decreasing kernel therefore integrates to a negative $L_0$.
The independent area moments give $h^2L_0=-0.21248$ at contact and
$-0.09300$ at the exterior gap $h/256$, using Wendland C4, $R=1/4$ and
$h=1/16$. At the crossing midpoint the normal wall-viscosity
acceleration is only about $0.002$–$0.003$ inward, small beside the unit-scale
pressure and drive balance. [Exact signed Maple calculation](../maple/66_disc_wall_viscous_power.mpl)
· [Numerical values](../results/step15/wall-model/signed-disc-laplacian.txt)

### Continuity budget and failure videos

Both `obstaclePair` representations use stationary physical wall velocity
in continuity. The earlier cylinder-wake correction removed a reconstructed
sampled-wall velocity from this equation. Here the mismatch occurs even
with zero wall velocity and the fallback impulse off.

On the first entering particle in the two-disc run, the RK2 wall rate
is $+2.0304$, the fluid-pair rate is $-2.0787$, and density diffusion
adds $+0.0001$. The total is $-0.0481$ in density per time. On the first
disc–square crossing row the corresponding values are $+1.0783$,
$-1.1272$, $+0.0117$ and $-0.0372$. The pressure-supporting compression
is outweighed by the fluid-pair term as the particles enter.
[Rates, density and signed clearance near entry](../results/step15/continuity/crossing-continuity.png)

A frozen control at step 184 of the sampled two-disc run evaluates
both wall quadratures on the same fluid field. Particle 5884 receives
$+0.0108$ from sampled walls and $-0.1539$ from the element wall. When
the query keeps only its component normal to the disc, the values are
$-0.1545$ and $-0.1539$. The corresponding shoulder particle 5884 in
the disc–square case shows the same pattern at step 181. Its sampled
term changes from $+0.0151$ to $-0.1545$ when the tangent velocity is
removed, while the element term stays at $-0.1539$. Measured sampled
wall velocity is zero in both controls. Discrete wall sampling couples
tangential fluid motion to the density rate at these locations.
[Frozen sampled–element controls](../results/step15/continuity/frozen-default/trajectory.json)

The mean density is down $0.016\%$ and $0.010\%$ at the first two-disc
and disc–square crossings respectively. Over 4,000 steps, the integrated
midpoint rates give the following changes as percentages of $\rho_0$.
Their sum matches the observed change in mean density to less than
$4\times10^{-8}\rho_0$ in the four runs.

| Geometry and wall | Fluid pairs | Wall | Density diffusion | Total |
| --- | ---: | ---: | ---: | ---: |
| Two discs, sampled | +1.924 | −0.493 | −0.012 | +1.418 |
| Two discs, elements | +14.256 | −1.779 | −1.452 | +11.024 |
| Disc and square, sampled | +1.793 | −0.364 | −0.011 | +1.418 |
| Disc and square, elements | +10.652 | −1.349 | −0.930 | +8.373 |

Most of the density rise accumulates in the fluid-pair term after the
first crossings. The explicit wall term and density diffusion reduce
that rise on the measured trajectories.
[Mean density and integrated rates](../results/step15/continuity/mean-continuity.png)

Both MP4s cover the complete impulse-off trajectories. The left panel
shows speed over the full domain. The close-up shows density relative
to the contemporaneous fluid mean. Red markers identify fluid centres
inside the shapes. Every step around first entry is recorded, followed
by frames at every sixteenth step.
[Two-disc failure (MP4)](../results/step15/continuity/elementDiscs/elementDiscs-failure.mp4)
· [Disc and square failure (MP4)](../results/step15/continuity/elementCircleBox/elementCircleBox-failure.mp4)

`scripts/check_active_obstacle_pair.py` records the midpoint budget with
`--continuity-uids`. Use `--wall-probe-steps` for frozen sampled-wall
comparisons or add `--frame-stride 16` for the element videos. The
plots and videos use `scripts/plot_obstacle_continuity.py`.

## Freestream cylinder wake

The registered `cylinderWake` uses one stationary no-slip disc in a
$30D\times15D$ domain. The disc centre is $10D$ from the upstream seam and
$20D$ from the downstream seam. Only the streamwise velocity is prescribed,
in the one-support-wide streamwise Dirichlet buffer. The transverse
seam is periodic, and there is no domain-wide momentum forcing.
`elementDisc` uses the same fluid lattice and freestream initialization
as the sampled `default` variant.
[Registered case](../../warpSPH/src/warpSPH/cases/wallBounded/cylinderWake.py)

Use FP32 Warp δ⁺-SPH, Wendland C4, symplectic Euler, 32 particle spacings
per diameter, $U_\infty=1$, $c_0=26$, and $\Delta t=0.00025$.
The acoustic CFL is 0.226 in the runner's kernel-scale convention. Both
runs use the case's artificial viscosity ($\alpha=0.01$), the configured
δ⁺ shifting, and a disabled no-penetration impulse. This compares
wake dynamics and containment under matched solver settings.

The initial positions, velocities, masses, supports and densities of all
459,988 fluid particles match bit for bit. The sampled case has 1,624
additional wall and ghost particles. The element case uses one disc
in the rigid-body roster.

The element wake develops a high-speed band outside the disc as well as
penetration. Both runs completed 8,001 steps through $t=2.000151$ with
finite velocities. The sampled disc maintained at least $0.01184\Delta x$
of clearance. [Exterior speed and energy audit](#exterior-acceleration-and-energy-audit)

| Wall | First accepted entry | Deepest entry / Δx | Most inside at once | Steps with entry | Peak speed / $U_\infty$ | Mean density change at $t=2$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Element disc | 0.07575 | 10.71 | 16 | 3,348 | 19.68 | +1.029% |
| Sampled disc | None observed | 0 | 0 | 0 | 2.584 | +0.0581% |

The first accepted element crossing occurs at completed step 303. The two
entering particles are only $0.005\Delta x$ inside while the mean
density has changed by $0.00019\%$, the density extrema are
$0.996\rho_0$ and $1.002\rho_0$, and the peak speed is $2.573U_\infty$.
At $t=0.5170$, the deepest particle is $10.71\Delta x$ inside the
contour, more than two kernel supports. The element run reaches density
extrema of $0.715\rho_0$ and $1.569\rho_0$, versus $0.991\rho_0$ and
$1.007\rho_0$ with the sampled wall. The leakage recurs in the larger box
with seam-only drive and begins before those density excursions.
[Paired close-up](../results/step15-cylinder-wake/containment-comparison.mp4)
· [Containment, density and speed](../results/step15-cylinder-wake/wake-stability.png)
· [Element full-domain video](../results/step15-cylinder-wake/elementDisc/cylinderWake_2026-12-06_12-22-10/output.mp4)
· [Sampled full-domain video](../results/step15-cylinder-wake/default/cylinderWake_2026-12-06_12-29-38/output.mp4)

With diagnostics and both videos, the element run took 234.3 seconds
($29.3$ ms per completed step including setup and video encoding), and
the sampled run took 205.5 seconds ($25.7$ ms per step). The earlier
sampled, freely decaying control took 200.4 seconds ($25.1$ ms per step)
with close-up video.
[Element receipt](../results/step15-cylinder-wake/elementDisc/summary.json)
· [Sampled receipt](../results/step15-cylinder-wake/default/summary.json)
· [Earlier freely decaying control](step13-delta-sph-survey.md#generic--sph-solver-correction)

```sh
python scripts/check_cylinder_element_wake.py elementDisc results/step15-cylinder-wake/elementDisc
python scripts/check_cylinder_element_wake.py default results/step15-cylinder-wake/default
python scripts/plot_wake_operator_controls.py --element-wake results/step15-cylinder-wake
```

### Exterior acceleration and energy audit

The element wake fails as a velocity field. At $t=0.49826$ the peak speed
is $19.68U_\infty$, equivalent to 387 times the freestream kinetic
energy per unit mass. That particle is $0.059\Delta x$ inside in the
accepted state. In the exterior band extending one support from the
disc, 113 of 267 centres exceed $3U_\infty$, 52 exceed $5U_\infty$,
and six exceed $10U_\infty$. The band RMS speed is $4.04U_\infty$ with
the element disc and $0.856U_\infty$ with sampled walls. The sampled
run's whole-fluid peak at the same time is $2.52U_\infty$.
[Velocity fields on a shared scale](../results/step15-cylinder-wake-energy/near-wall-speed.png)

The read-only audit repeats both trajectories through $t=0.600002$.
Every recorded containment, density and peak-speed sample matches the
original run exactly through the audit interval. Symplectic Euler applies
the midpoint RHS in the full velocity kick. The kinetic work of each
acceleration uses $\Delta t\sum_i m_i\overline{v}_i\mathbin{\cdot}a_i$,
with $\overline{v}_i$ the exact kick's average of the old and new fluid
velocities. The final seam reset is measured separately from its before
and after velocities. The cumulative work closes the kinetic-energy
change to within $1.1\times10^{-5}$ in simulation energy units.

| Cumulative contribution at $t=0.6$ | Element disc | Sampled disc |
| --- | ---: | ---: |
| Element pressure | +7.332 | — |
| Element viscosity | −0.104 | — |
| SPH pair pressure | −5.373 | −0.017 |
| SPH pair viscosity | −1.117 | −0.045 |
| Streamwise seam reset | +1.196 | +0.499 |
| Fluid kinetic energy change | +1.933 | +0.437 |

The sampled pair terms include interactions with sampled walls. In the
element run, $7.040$ of the $7.332$ units of element pressure work is
applied on the exterior side within one support. At $t=0.175$ the element
pressure has already done $+0.0327$ units of work, and the seam reset has
done $+0.000178$. The element-pressure term is the dominant measured
positive contribution over this interval. Element viscosity is net
dissipative during the audit.

The percentage change in total fluid kinetic energy averages over the
whole box. It is $+3.40\%$ with elements and $+0.77\%$ with sampled
walls at $t=0.6$. The compression energy for this linear barotropic EOS
is $\sum_i m_i c_0^2(\log q_i + 1/q_i - 1)$, with $q_i=\rho_i/\rho_0$.
Adding that energy to the kinetic change and subtracting the measured seam
work leaves a gain of $+1.250$ units with elements and a loss of $0.058$
units with sampled walls. These measurements establish the energetic
failure of the current coupled wall model.
[Energy and work histories](../results/step15-cylinder-wake-energy/energy-budget.png)
· [Element audit receipt](../results/step15-cylinder-wake-energy/elementDisc/summary.json)
· [Sampled audit receipt](../results/step15-cylinder-wake-energy/default/summary.json)

The audits took 84.9 and 79.5 seconds with recording (35.4 and 33.1
ms per completed step). To repeat the audit, pass `--end-time 0.6
--energy-audit` to the cylinder wake driver for each variant and run
`scripts/plot_cylinder_wake_energy.py` on their common output directory.

## Periodic hydrostatic tank setup

Use the registered weakly compressible tank in its half-filled hydrostatic
configuration, with periodic (x) and gravity in the nonperiodic vertical
direction. The water has an open free surface. Its only wetted solid is the
floor. The earlier fully filled attempt placed a roof at the water surface
and is outside this comparison.

The sampled floor has six physical boundary rows and six reflected mDBC
ghost rows, each with 256 entries. The earlier filled setup also had six
physical rows and six ghost rows at its roof. The standard VisPy run
draws the fluid and the sampled wall rows. The labelled close-up also draws
the ghost positions from the actual initialized state.
[Sampling close-up](../results/step15-periodic-hydrostatic-tank/wall-sampling.png)
· [Row counts and setup result](../results/step15-periodic-hydrostatic-tank/sampling.json)

The open-top element floor reaches the regular runner setup and is
rejected before a step because free-surface detection has no active
element-wall coverage. Directional gravity is independently rejected
for active element walls.
[Setup check](../scripts/check_periodic_hydrostatic_tank.py)

### Sampled-wall trajectory

The corrected open tank completed 8,964 steps through (t=2.000137)
with 16,384 fluid particles. It used the hydrostatic density initialization,
Wendland C2, symplectic Euler, (c_0=44.2945), and an initial timestep of
(2.2310\times10^{-4}), with shifting and the no-penetration impulse off.

The startup pressure oscillation produced a peak speed of (0.004783)
at (t=0.02409). Its amplitude decreased, then the spatial peak speed
rose again late in the run. At the final step the peak was (0.003365)
and the RMS speed was (0.000841). The pressure slope in the bulk was
(-9.917), 1.09% steeper than the nominal hydrostatic slope (-9.81).
The final pressure RMSE against the initial hydrostatic line was 1.21%
of the hydrostatic pressure drop. The mean top-row height dropped by
(0.0278\Delta x), and its maximum horizontal height spread was
(0.0119\Delta x). The floor stayed clear, with a minimum particle-centre
clearance of (0.493\Delta x).
[Pressure, speed and surface motion](../results/step15-periodic-hydrostatic-tank/open-top-sampled/hydrostatic-response.png)
· [Sampled-wall video](../results/step15-periodic-hydrostatic-tank/open-top-sampled/3-dambreak_2026-12-06_13-09-10/output.mp4)

This CUDA run took 120.5 seconds (13.4 ms per completed step including
setup and video). Reproduce it with `scripts/check_periodic_hydrostatic_tank.py
<output> --sampled-until 2` and plot it with
`scripts/plot_periodic_hydrostatic_tank.py <output>`.
[Run receipt](../results/step15-periodic-hydrostatic-tank/open-top-sampled/summary.json)

### Element-floor diagnostic

The open-tank driver can run this unsupported combination as a diagnostic.
It calls the usual admission check on a copy of the setup configuration
with only the free-surface and gravity coverage gates omitted. The active
solver uses the original flags, with gravity and free-surface detection
enabled, and the same pressure, diffusion and integration operators. The
ordinary runner still rejects the combination.

Both versions completed 8,964 steps through $t=2.000137$. Neither had a
floor crossing. The element diagnostic has sustained oscillations in
speed, pressure and free-surface height. Its largest speed occurs during
startup at $t=0.00335$. The sampled control's initial oscillation damps
substantially over the same interval.

| Measurement | Element floor | Sampled control |
| --- | ---: | ---: |
| Peak speed over the run | 0.02570 | 0.004783 |
| RMS speed at $t=2$ | 0.006929 | 0.000841 |
| Pressure RMSE at $t=2$ / nominal pressure drop | 5.71% | 1.21% |
| Final bulk pressure slope relative to hydrostatic | +7.95% steeper | +1.09% steeper |
| Largest top-row displacement / Δx | 0.0572 | 0.0347 |
| Minimum floor clearance / Δx | 0.427 | 0.493 |

The element diagnostic took 114.8 seconds on CUDA (12.8 ms per
completed step including setup and video). Reproduce it with
`scripts/check_periodic_hydrostatic_tank.py <element-output>
--element-diagnostic-until 2`. Overlay the trajectories with
`scripts/plot_periodic_hydrostatic_tank.py <sampled-output> --element
<element-output>`.
[Element video](../results/step15-periodic-hydrostatic-tank/open-top-element/3-dambreak_2026-12-06_13-32-12/output.mp4)
· [Matched comparison](../results/step15-periodic-hydrostatic-tank/open-top-element/hydrostatic-comparison.png)
· [Diagnostic receipt](../results/step15-periodic-hydrostatic-tank/open-top-element/summary.json)

### Free-surface render and first force balance

The top row has 256 fluid centres, all present at startup and at $t=2$.
The full-domain video draws that row across about 296 pixels, so the
subpixel raster merges dots into a scalloped edge. The close-up uses
the saved particle positions at both times.

A one-step CUDA replay records both actual solver stages and reproduces
the first accepted update in each trajectory. On the nearest floor row
at rest, mean element acceleration is $-12.03271$ vertically. The fluid
pressure contributes about $-412.198$, element pressure contributes
$+409.975$, and gravity contributes $-9.810$. Viscosity and continuity
are zero on this row at startup. The corresponding sampled row has
$-0.19733$ vertical acceleration.

With positions and density weights frozen, uniform positive pressure
produces a nonzero pressure force on the element stencil. Scaling that
unit-pressure residual by the actual query pressure gives $-8.70016$
on the first row. This measures the failed cancellation between the
discrete fluid stencil and the integrated wall gradient.

The pressure caller extrapolates to the floor and uses that value
throughout the wall integral. The affine continuation into the solid
contributes another $+3.13473$ upward in the independent flat-floor
reference. With $y_c$ the floor height, integration by parts of
$\int_S (y-y_c)\,\partial_{x_y} W\,dS$ gives the kernel occupancy
$\lambda$. The physical floor term has $y-y_c=0$ and the support rim
has $W=0$. This gives the missing upward term
$\rho_0 g\lambda/\rho_i$ at the measured floor clearance of $h/8$.
Removing the constant residual and accounting for the missing affine
term in this arithmetic leaves $-0.19781$, close to the sampled result.

The surface detector also flags all 1,024 fluid centres within one
support of the element floor as free surface. The sampled floor has
zero such flags. At the first floor row, the positive pressure selects
the sum form of the Antuono pressure independently of the surface flag.
[Surface positions and first force balance](../results/step15-periodic-hydrostatic-tank/first-kick/surface-and-first-kick.png)
· [Independent Maple calculation](../maple/67_hydrostatic_floor.mpl)

Pass `--kick-audit` to the sampled and element driver commands to save
the two recorded stage right-hand sides. The sampled and element CUDA
replays took 3.22 and 3.12 seconds respectively, including setup and
video.

### Analytic floor offset

The CUDA FP32 comparison lowers the analytic plane by $0.01984\,\Delta x$
from the original plane, giving the first row a clearance of
$0.51984\,\Delta x$. The two analytic-floor runs start with identical fluid
positions, pressures and densities. They use the same pressure and
continuity operators and the same gravity. Shifting and the no-penetration
impulse stay off. Both use the diagnostic admission described above.

At the first row, the independently calculated wall contribution to the
density sum divided by $\rho_0$ is $0.31455947$ for the sampled lattice,
$0.32111735$ for the original plane and $0.31455935$ for the lowered
plane. The lowered plane still contributes $0.07756801$ on the second
row, where the sampled lattice contributes $0.07269235$.

The initial vertical acceleration on the first row changes from $-12.03$
to $-15.57\,\mathrm{m/s^2}$. The sampled control gives
$-0.197\,\mathrm{m/s^2}$. The lower plane weakens the upward pressure
force from the wall while the fluid pressure force stays the same. With
unit pressure everywhere, the first-row acceleration changes by $-0.37123$
in the solver and in the separate Maple calculation. The offset reduces
the upward acceleration on rows two and three. All four near-floor rows
are still flagged as free surface with either analytic floor position.

All three runs complete at $t=2.000137$ with zero floor crossings. The
lowered plane slightly reduces the motion over the run. The RMS speed
remains 6.6 times the sampled control, and the pressure oscillations persist.

| Measurement | Sampled wall | Original analytic floor | Lowered analytic floor |
| --- | ---: | ---: | ---: |
| Peak speed (m/s) | 0.00478 | 0.02570 | 0.02482 |
| RMS speed over the run (m/s) | 0.00112 | 0.00764 | 0.00734 |
| RMS pressure error over the run / nominal pressure drop | 1.29% | 3.58% | 3.46% |
| RMS pressure error at $t=2$ / nominal pressure drop | 1.21% | 5.71% | 5.91% |

[Maple calculation](../maple/67_hydrostatic_floor.mpl)
· [Comparison figure](../results/step15-periodic-hydrostatic-tank/floor-offset/comparison.png)
· [Lowered-floor video](../results/step15-periodic-hydrostatic-tank/floor-offset/inset-t2/3-dambreak_2026-12-06_14-40-25/output.mp4)

To reproduce the offset comparison, run the existing driver twice and
plot it with the sampled and original-floor results described above.

```sh
tank=results/step15-periodic-hydrostatic-tank
python scripts/check_periodic_hydrostatic_tank.py "$tank/floor-offset/inset-first-step" \
    --element-diagnostic-until 2 --element-floor-offset-dx=-0.01983986702 --kick-audit --local-only
python scripts/check_periodic_hydrostatic_tank.py "$tank/floor-offset/inset-t2" \
    --element-diagnostic-until 2 --element-floor-offset-dx=-0.01983986702 --local-only
python scripts/plot_periodic_hydrostatic_tank.py "$tank" --floor-offset
bash maple/verify_scripts.sh 67_hydrostatic_floor
```

### Free-surface cutoff at startup

Two one-step CUDA FP32 runs use the original analytic floor position. In
one run the diagnostic clears the surface flags for particles with
$y < -0.5$ after detection and before each stage consumes the flags.
The counts below apply to both stages. The upper flagged rows include all
256 particles in the top row in both runs.

| Region | Default detector | With cutoff |
| --- | ---: | ---: |
| Floor rows below $y=-0.5$ | 1,024 flags | 0 flags |
| Upper rows at or above $y=-0.5$ | 1,024 flags | 1,024 flags |

The two runs produce bit-for-bit identical fluid and wall pressure
accelerations, continuity rates and density diffusion rates at both
stages. The nearest floor row starts at $-12.03\,\mathrm{m/s^2}$ in
both runs. Their accepted positions and velocities also agree exactly.
The Antuono pressure force uses the sum of the pair pressures for
nonnegative pressure regardless of the flag. The cutoff therefore rules
out the floor's false flags as the cause of this startup force imbalance.

```sh
probe=results/step15-periodic-hydrostatic-tank/surface-cutoff
python scripts/check_periodic_hydrostatic_tank.py "$probe/control" \
    --element-diagnostic-until 0.001 --kick-audit --local-only
python scripts/check_periodic_hydrostatic_tank.py "$probe/cutoff" \
    --element-diagnostic-until 0.001 --kick-audit --surface-cutoff-y=-0.5 --local-only
```

### Pressure extrapolated to the floor at startup

Compare the two evaluations of the same first step in the sampled tank
and the analytic tank with the surface cutoff. The linear pressure used
to initialize this tank gives $p_{\mathrm{ref}}(y)=-\rho_0 g y$ and
$p_{\mathrm{ref}}(-0.9921875)=9.733359375$. The exact equilibrium of the
isothermal equation of state gives $9.75754$ at the same plane with the
same $p(0)=0$. The comparison below tests extrapolation of the pressure
field actually initialized in the solver.

| Pressure measurement | Height relative to floor | Mean pressure |
| --- | ---: | ---: |
| Fluid particles in the nearest row, either run | $+0.5\,\Delta x$ | 9.65679359 |
| Analytic pressure extrapolated from that row | Floor | 9.73347146 |
| Midpoint of the nearest fluid and mDBC particle pressures | Floor | 9.73342002 |
| Nearest mDBC wall particles | $-0.5\,\Delta x$ | 9.81004644 |

On the four fluid rows near the floor, the analytic pressure at the
plane is between 9.733268 and 9.733475 in both evaluations. The largest
absolute error is $1.16\times10^{-4}$ in pressure, or about 0.0012%.
At the first row, the exact initialized floor pressure would change the
vertical acceleration by only $-0.00237\,\mathrm{m/s^2}$ with the same
wall integration. The measured downward acceleration is
$12.03\,\mathrm{m/s^2}$.

Recover the pressure used by the wall operator from its measured vertical
acceleration $a_y$ and a replay $a_y^{(1)}$ with uniform unit pressure
and zero pressure gradient. With the positive-pressure Antuono sum on
this flat floor, $p_c=2a_y/a_y^{(1)}-p_i$. The result agrees within
$3\times10^{-6}$ in pressure with the solver's recorded gradient evaluated
at the floor from the actual fluid position. For the sampled wall, use
the pressures in the solver immediately after mDBC and the equation of
state. [Maple pressure reference](../maple/67_hydrostatic_floor.mpl)
· [Pressure profile and floor errors](../results/step15-periodic-hydrostatic-tank/floor-pressure/comparison.png)

```sh
probe=results/step15-periodic-hydrostatic-tank/floor-pressure
python scripts/check_periodic_hydrostatic_tank.py "$probe/element" \
    --element-diagnostic-until 0.001 --kick-audit --surface-cutoff-y=-0.5 --local-only
python scripts/check_periodic_hydrostatic_tank.py "$probe/sampled" \
    --sampled-until 0.001 --kick-audit --local-only
python scripts/plot_periodic_hydrostatic_tank.py "$probe" --floor-pressure
bash maple/verify_scripts.sh 67_hydrostatic_floor
```

### Affine wall pressure force at startup

The one-step CUDA FP32 audit uses the original directed-edge floor, the
same fluid particles and the $y=-0.5$ surface cutoff. At each of the two
recorded stages it adds the integral of the linear pressure variation
from the already reconstructed contact pressure. The audit uses the
stage's own pressure gradient $g_p$ and the existing FluxBridge gradient,
affine trace and compact occupancy flux on the existing adjacency.
With $B=C-\lambda I$ returned in position-by-normal order and
$\delta_c=x_c-x_i$, the added acceleration is
$-[B^Tg_p+\lambda g_p-(g_p\cdot\delta_c)G]/\rho_i$.
The compact occupancy flux supplies $\lambda$ here because all fluid
queries are strictly exterior to the solid. This audit evaluates the
force on the recorded states. Solver updates and body loads use the
existing constant-contact pressure.

| Fluid row above floor / Δx | Sampled wall | Constant-contact pressure | Affine pressure |
| ---: | ---: | ---: | ---: |
| 0.5 | −0.197 | −12.033 | −8.896 |
| 1.5 | −0.195 | +4.903 | +5.687 |
| 2.5 | −0.194 | +5.262 | +5.330 |
| 3.5 | −0.190 | +0.096 | +0.097 |

The table reports vertical acceleration in $\mathrm{m/s^2}$ at the first
stage. The affine increment at the first row is $+3.1363\,\mathrm{m/s^2}$.
Using the recorded gradients and densities with the independently
integrated Maple moments reproduces the normal increments within
$4.86\times10^{-7}\,\mathrm{m/s^2}$ over the four rows, including the
periodic seam. The second stage gives the same pattern.

The force from spatially constant pressure, scaled to the first row's
actual pressure, accounts for $-8.7002\,\mathrm{m/s^2}$ of the remaining
acceleration. Subtracting that contribution in the diagnostic arithmetic
leaves $-0.1963\,\mathrm{m/s^2}$, close to the sampled first row. The
affine correction alone leaves the constant-pressure imbalance.
[Force comparison by row](../results/step15-periodic-hydrostatic-tank/affine-pressure/comparison.png)
· [Independent Maple integrals](../maple/67_hydrostatic_floor.mpl)

Use the sampled first step from the floor pressure check above.

```sh
tank=results/step15-periodic-hydrostatic-tank
python scripts/check_periodic_hydrostatic_tank.py "$tank/affine-pressure/element" \
    --element-diagnostic-until 0.001 --kick-audit --surface-cutoff-y=-0.5 \
    --affine-pressure-audit --local-only
python scripts/plot_periodic_hydrostatic_tank.py "$tank" --affine-pressure
bash maple/verify_scripts.sh 67_hydrostatic_floor
```

### Source of the constant-pressure imbalance

For positive uniform pressure $p$, the vertical acceleration is
$-2p(G_{\rm fluid}+G_{\rm wall})/\rho_i$. The fluid term sums
$(m_j/\rho_j)\partial_{x_y}W_{ij}$ over the actual fluid particles. The
wall term integrates $\partial_{x_y}W$ over the solid. The continuum
integrals over fluid and solid cancel because together they cover the
whole kernel disk. On the tank's finite lattice, the discrete fluid sum
differs from the continuum fluid integral.

| Height above floor / Δx | Analytic wall | Discrete fluid | Sum | Sum with equal particle volumes |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | −21.247413 | +21.700098 | +0.452686 | +0.557004 |
| 1.5 | −9.236301 | +8.929831 | −0.306470 | −0.266700 |
| 2.5 | −1.486458 | +1.199334 | −0.287124 | −0.286097 |
| 3.5 | −0.015182 | +0.004950 | −0.010233 | −0.015186 |

The entries are normal kernel gradients in inverse length. The independent
Maple wall integral and finite lattice sum with the stored FP32 densities
agree with the respective CUDA measurements within $3.5\times10^{-6}$
at every particle in those rows, including at the periodic seam. Giving
every fluid particle one cell area produces the same sign pattern.
The hydrostatic density weights change the size of the mismatch.

On the fourth fluid row, the continuous solid begins at $3.5\,\Delta x$,
inside the kernel radius of $4\,\Delta x$. The nearest sampled wall
particles are at least $4\,\Delta x$ away and contribute zero gradient.
The equal-volume fluid lattice already cancels pair by pair at that row,
so the analytic wall integral adds a force to a balanced particle sum.
At the first and second rows the residuals have opposite signs. Moving the
plane changes the magnitude of both wall contributions in the same
direction, so a single offset cannot cancel both.
[Independent area integral and lattice sums](../maple/67_hydrostatic_floor.mpl)

## Local signed contact and impulse

`tests/test_wall_impulse.py` checks the read-only impulse on both
`obstaclePair` variants, using the registered radius, spacing, support and
body poses. It queries the face, the interior, the cutoff, the square corner
and a point closer to the triangle partition than to the exposed wall.
The separate validation queries include a wall translation and rotation.
[Maple](../maple/63_signed_wall_contact.mpl) evaluates the corresponding
exact circle or square, rigid contact velocity and impulse on the same
representable inputs. The moving `drivenSquare` replay compares the
read-only result with eager execution. The sampled-state comparison uses
the original sampled case and the same case with read-only element probes.
[FP32 checks](../results/step13-signed-contact/impulse-and-replay-float32.log)
· [FP64 checks](../results/step13-signed-contact/impulse-and-replay-float64.log)
· [Registered geometry and continuity regressions](../results/step13-signed-contact/impulse-geometry-regression.log)

Run `scripts/bench_continuity_wall.py --device cuda:0 --term impulse
--geometry triangles --levels 5 6 7 8 9` in each precision, substituting
`polygons` and `discs` for the other discretizations. Set
`WARPSPH_DEVELOPMENT_ROOT` to the checkout root to write under
`results/wall-impulse/`. The benchmark times placement, the existing eager
validity check and the read-only output on a prepared list. It counts both
CSR candidates and pairs within live support. The largest batches on the
RTX PRO 6000 Blackwell contained about 2.1 million query rows.

| Geometry | FP32 million active interactions/s | FP64 million active interactions/s |
| --- | ---: | ---: |
| Triangles | 224.7 | 91.8 |
| Polygons | 120.2 | 100.9 |
| Discs | 9.5 | 9.2 |

The disc layout has fewer active pairs per query row and more poses to
place. The reported rates include that cost.
[Full scaling sweep](../results/wall-impulse/)

At 256 threads per block the shared CUDA kernel uses 89 registers per
thread in FP32 and 132 in FP64. Driver-reported local memory is 48 and
88 bytes per thread, respectively. The theoretical
occupancies are 33% and 17%. The kernel retains no global scratch per
interaction. Actual occupancy and local-memory traffic were unmeasured.
[FP32 kernel resources](../results/wall-impulse/triangles-float32-cuda0-Wendland4-8/inventory-resources.json)
· [FP64 kernel resources](../results/wall-impulse/triangles-float64-cuda0-Wendland4-8/inventory-resources.json)

## Signed-distance grid and one-sided wall normals

[`check_wall_sdf.py`](../scripts/check_wall_sdf.py) measures a standalone
Warp grid built from a single closed 2D contour in body coordinates. The
grid stores signed distance to the nearest segment, with winding giving
the sign. The query bilinearly interpolates the gap and the forward
differences, normalizes the gradient, and evaluates the agreed impulse for
a stationary wall. The bake checks every segment once per grid node. It
uses the existing segment projection, and the query retains only the scalar
grid. The off-node grid origin makes interpolation part of the test.

```bash
warpSPHCore_PRECISION=float32 python scripts/check_wall_sdf.py --divisors 2 4 8 16 32 64
warpSPHCore_PRECISION=float64 python scripts/check_wall_sdf.py --divisors 2 4 8 16 32 64
```

[Maple](../maple/64_polygon_wall_contact.mpl) uses exact crossings and
segment projections on the same representable contour and queries. The
box uses fluid positions and velocities from the configured `obstaclePair`
`circleBox` run, plus controls at faces, corners and in the interior. The
registered rows had zero exact impulse at the measured step. The controls
provide the resolved impulse checks. NACA 2412 uses the existing authored
contour scaled to the box width, with separate leading-edge, mid-chord and
trailing-edge controls. It is a geometry diagnostic. The output records
zero normals, directions at unique contacts, cutoff changes and their
distance from the threshold, impulse errors, scalar-grid storage, CUDA bake
times, and warm query-and-impulse throughput through 1,048,576 queries.
The timings exclude solver search and pose placement.

At `Δx/64` the airfoil's largest gap error was `0.000827 Δx` in both
precisions. At one interior trailing-edge query, the computed normal
differed by 169° and suppressed the exact impulse of 1.5 times the probe's
incident speed. The finer grid resolved the gap around the cutoff much
sooner than it resolved the normal.
At that query, the forward `y` sample switched from the lower airfoil
surface to the upper one. Forward differences of the exact Maple samples
also gave a normal error of 171° at the same spacing.
The forward-difference stencil remains an offline experiment.
The [exterior/interior plot](../results/step13-sdf-grid/sdf-contact-sides.png)
separates the samples relevant to ordinary shifting from those relevant to
penetration recovery. At `Δx/64`, the maximum exterior airfoil error was
about 11° in FP64 very close to the contour, and below 0.29° in both
precisions for the exterior probes at least `Δx/32` from the wall.
The [regional plot](../results/step13-sdf-grid/sdf-airfoil-regions.png)
also shows the 95th percentile of the targeted probes. The trailing edge
supplied the worst exterior error at all six spacings. At `Δx/64` in FP64,
its exterior maximum was 11° and its 95th percentile was 0.011°. Exterior
maxima at the leading edge and mid-chord were 0.003° and 0.00072°.
The [spatial plot](../results/step13-sdf-grid/sdf-airfoil-spatial.png)
places individual probes on the same represented contour, at equal x and
y scales and with separate trailing-edge zooms for `Δx/8` and `Δx/64`.
The nominal chord is `32 Δx` and the contour's vertical span is `3.89 Δx`.
[`check_wall_shift_sdf.py`](../scripts/check_wall_shift_sdf.py) compares the
sampled SDF with an exact box projection on the stock case's actual
pre-shift positions and shifts. At `Δx/8` the maximum displacement error
was 0.42% of the largest removed component in FP32 and 0.37% in FP64.
All four tested spacings agreed with Maple on which rows touched the box
support. The nearest captured contacting row had a `0.400 Δx` gap, so these
rows measure exterior shifting beyond the no-penetration cutoff.
[Registered SDF comparison](../results/step13-normal-shift/sdf/)
[`check_wall_impulse_band.py`](../scripts/check_wall_impulse_band.py)
reports approaching fluid in the impulse band, actual velocity corrections,
and crossings of the analytic surface separately. In the sampled
`obstaclePair` variant with a lower circle and an upper square
(`circleBox`, `nx=128`), the stock correction fired on all 2,000 steps of
the first second. The square still had a fluid particle inside on 11 steps.
With `--mode off`, crossings began at steps 181 and 220 for the circle
and square, respectively. At each first crossing, a particle was already
inside at the end of momentum integration and before shifting. The trace
uses the configured solver and wall geometry. At the first square crossing
in FP32, the sampled-wall pressure contributed about 7.1 units of outward
acceleration. The pressure from fluid neighbors outweighed it, leaving
about 5.0 units of inward pressure acceleration at the first Runge–Kutta
stage.
[Stock run](../results/step13-normal-shift/impulse-band-circleBox-impulse-2000-float32.json)
[Fallback disabled](../results/step13-normal-shift/impulse-band-circleBox-off-2000-float32.json)
[First crossings](../results/step13-normal-shift/impulse-band-circleBox-off-250-float32.json)
[FP64 first crossings](../results/step13-normal-shift/impulse-band-circleBox-off-250-float64.json)

The sampled case uses warpSPH's `english2025` mDBC option and
the isothermal EOS. At the first crossings, each sampled wall candidate
had a derived density above `ρ₀`. Stored wall density agreed with the
inverse EOS applied to wall pressure to within the rounding of density.
The reconstructed wall pressure equalled the ghost pressure at those
rows. The ghost-to-wall correction uses gravity and wall acceleration,
and the case's mean-flow forcing enters the momentum equation separately.
In a frozen-stage evaluation, replacing only the wall reference density
in the volume weight `m_b/ρ_b` changed the outward pressure acceleration
from the sampled wall by about 0.27% at the circle and 0.07% at the square.
At the first Runge–Kutta stage of the circle crossing, the full outward
normal acceleration was about 0.32 with mDBC densities and 0.45 with the
rest-density weight. At the square it was about 6.64 inward with either
weight.

Recomputing the existing ramped mDBC reconstruction on the same stages
changed the wall pressure acceleration from about 46.7 to 49.4 outward at
the circle and from 7.1 to 4.9 outward at the square. With the fallback
disabled in both precisions, the ramped reconstruction delayed the first
circle crossing from step 181 to 875 and advanced the square crossing from
220 to 212. The density scheme influences containment through the boundary
pressure field, with a larger effect on the wall pressure force than the
change to the volume weight at these crossings.
[Density and pressure measurements](../results/step13-wall-density/)

English et al. (2025), §2.1, reconstructs ghost density from the first
component of the matrix solve in Eq. (8). Shepard averaging is the fallback
for an ill-conditioned fit. The previous warpSPH option used Shepard
averaging for the ghost density and gathered the matrix system for its
neighbour count. At the two first crossings of that baseline, all sampled
wall candidates passed the paper's scaled condition-number criterion on
both RK stages.
Using the recorded matrices changed individual ghost pressures by up to
0.044 at the circle and 0.059 at the square. At the first RK stage of
each crossing, the wall pressure acceleration changed from 46.74 to
47.09 outward at the circle and from 7.10 to 6.61 outward at the square.
The combined pressure acceleration at the square was about 5.50 inward.
These evaluations use the frozen stock stages.
[Paper](https://doi.org/10.1016/j.compfluid.2025.106870)
[DualSPHysics mDBC2](https://github.com/DualSPHysics/DualSPHysics/blob/ef3721a861fda961f0e2f9ec4cd317b19de99086/src/source/JSphCpu_mdbc.cpp#L338-L362)
[Equation 8 trace](../results/step13-english2025/final/)

The restored `english2025` path evaluates the `ρ−ρ₀` value component
from the existing Liu system for `Δx²‖A_g‖∞‖A_g⁻¹‖∞ ≤ 50`. It keeps the
centred Shepard estimate and neighbour-count ramp for rejected matrices,
the rest-density fallback for unsupported ghost rows, and the existing
wall extension in Eqs. (9)–(11).
The fit uses the underlying CSR order of the existing ghost rows. Both
driven-body CUDA replay checks passed in FP32 and FP64.
With the fallback disabled, the restored case crossed the circle at step
215 and the square at step 220 in FP32 and FP64. The first-circle crossing
of the Shepard baseline was step 181. Over 2,000 FP32 steps, restoring the
fit reduced the number of steps with fluid inside the circle from 438 to
278. At the square it increased that count from 826 to 1038 and the maximum
depth from `0.294 Δx` to `0.313 Δx`. The restored reconstruction remains
unqualified for primary wall containment.
The full runs with video took about 37 s in FP32 and 48 s in FP64. For the
timing comparison, warm both versions and run this probe with `--mode off
--steps 160` at each revision without the tracing and video options.
The median wall time was 16.08 to 16.61 ms/step in FP32 and 21.61 to
22.17 ms/step in FP64, including the probe's measurements.
[Restored solver runs and videos](../results/step13-english2025/restored/csr/)
[Timing records](../results/step13-english2025/restored/)

The same probe's `--single-disc` option uses the registered `movingObstacle`
case with zero rotation, the lower `circleBox` disc's radius and centre,
and the pair's RK2 integrator. With English 2025 reconstruction at `nx=128`,
the uncorrected single disc first crossed at step 182, versus step 215 for
the lower disc in the pair. Over 2,000 FP32 steps it had fluid inside on 263
steps and a maximum depth of `0.0683 Δx`. With the fallback enabled, the
minimum clearance was `0.127 Δx` and the impulse applied on 1,806 steps,
starting at step 1. The probe checks the exact disc gap after every step.
The impulse uses sampled-wall proximity and inward relative velocity, so
it can act while the exact gap is positive.
The runs with video took 34.1 s with the fallback off and 34.8 s with it on.
[Single-disc runs and videos](../results/step13-single-disc/)
[Impulse onset rerun](../results/step13-single-disc/onset/)

On the same single disc, `--no-shifting` disables the existing δ⁺ particle
displacement and its transport corrections. With both shifting and the
impulse off, fluid first entered at step 169, spent 763 steps inside, and
reached `0.1035 Δx` depth. With shifting off and the impulse on, the
minimum clearance was `0.139 Δx` and the impulse applied on 1,546 steps,
starting at step 1. The peak velocity correction was 0.1372 with shifting
off and 0.01585 with shifting on, in the case's velocity units.
The no-shifting runs with video took 31.7 s with the impulse off and
32.7 s with it on.
[No-shifting runs and videos](../results/step13-single-disc/no-shifting/)

Run [`python scripts/plot_wall_sdf.py`](../scripts/plot_wall_sdf.py) after
the sweep to regenerate the contact, stencil and CUDA cost plots.
[Measurements and plots](../results/step13-sdf-grid/)

## Maple reference for 2D wall integrals

Use the same physical query, support, world geometry and kernel as the implementation. Supply coordinates as integers or exact fractions, including the exact binary fractions represented by FP32/FP64 inputs. The Maple reference returns an analytic expression. Apply `evalf[80]` to the assembled result for comparison and increase the precision to check convergence on a poorly conditioned input. [Callable reference](../maple/moment_reference.mpl) · [Worked checks](../maple/32_moment_reference.mpl)

From a Maple session at the repository root:

```maple
read "maple/moment_reference.mpl":
disc := ["disc", [1/2,0], 1/2]:
mass := MomentReference:-Moment(disc, [0,0], 1, "CubicSpline", "W", [0,0]):
evalf[80](mass);

vertices := [[-3,-1],[5,-1],[1,3]]:
tri := ["triangle", vertices]:
poly := ["polygon", [vertices]]:
MomentReference:-EdgeGradient(vertices[1], vertices[2], [1,-1], 2, "Wendland2");
MomentReference:-Gradient(poly, [1,-1], 2, "Wendland2");
MomentReference:-Laplacian(tri, [1,-1], 2, "Wendland2");
```

The first query lies on the disc contour and crosses the cubic knot. Its occupancy is about $0.381143008861806565$. The straight-sided example covers the upper half of the support. The directed bottom edge contributes the entire gradient $(0,7/(3\pi))$ in inverse length units. The direct Laplacian is zero by symmetry.

| Call | Returned quantity |
| --- | --- |
| `Moment(geometry, query, h, kernel, profile, [i,j])` | $\int_S y_1^i y_2^j K(r)\,dA$ in world axes, with $y=s-x$. Profiles are `W`, `K1` ($-W_r/r$), `Wrr`, `Wr/r^3`, `Wrr/r^2`, `unit` (area) and `coneK1` ($3/(\pi h^3r)$). Tensor indices include both coordinate factors. |
| `Gradient(geometry, query, h, kernel)`, `Laplacian(...)`, `HessianComponent(..., j, k)` | Integrated query gradient, direct Laplacian or Hessian component. An optional final spatial index weights the kernel derivative. Hessian axes are 1 and 2. |
| `EdgeGradient(a, b, query, h, kernel)` | One directed edge's physical contribution $-\int Wn\,d\ell$ with solid on the left. Summing these vectors around a contour gives its integrated gradient. |

The seven simulation kernels share one set of [exact radial profiles](../maple/kernel_profiles.mpl). Triangles accept either vertex order. Polygon input is a list of closed loops, each given by its vertices with an implicit closing edge. Orient outer loops counterclockwise and holes clockwise. The bulk moment uses the full oriented contour, including edges outside support when the support lies wholly inside the solid. Disc moments assemble elementary terms and Maple's Legendre elliptic endpoint values. The exact geometry includes concentric discs, tangencies, and queries on the contour. [Straight-edge derivation](derivations/triangle-polygon-moments.md) · [Disc derivation](derivations/disc-moments.md)

Run `bash maple/verify_scripts.sh 32_moment_reference` to check assembled values against independent analytic calculations. The registered continuity tests call the same directed-edge reference and compare the approved disc model with the analytic disc gradient on observed geometry. The current reference covers the ungated bulk families and directed-edge gradient. Field-dependent clipping, wedge-restricted counts and separately prescribed surface loads remain to be added.

## Sweeping straight-sided moment candidates

The [comparison driver](../scripts/check_straight_moments.py) evaluates occupancy $\lambda$, the signed affine boundary matrix $B$, its assembly $C=B+\lambda I$, and the constant direct Laplacian $L$. Generate the reference once per precision. Reuse it when comparing successive formulations. Each case supplies world coordinates rounded to that precision. Maple then uses their exact rational differences to centre the query at the origin and set support to one. A candidate receives the original world coordinates, so the comparison exercises its own normalization. The reference quantities are dimensionless, including $h^2 L$.

The deterministic cases cover both sides of every spline knot, the representable neighbours of tangency, full and partial chords, short edges, thin and degenerate triangles, both triangle windings, polygons with holes, queries on edges and vertices, and changes of scale and translation. Vary `--seed` and `--samples` for additional oblique triangles. Use repeated `--input` arguments to add captured consumer rows. Each capture is JSON with `precision`, `q`, `h`, and `triangles`. An optional directed `polygon` and its `polygon_base` add the same body's boundary-mesh evaluation. The base is the local occupied angle divided by $2\pi$.

```bash
work=results/straight-moments/sweep-float32
mkdir -p "$work"
driver=scripts/check_straight_moments.py
python "$driver" reference --precision float32 --seed 2503 --samples 32 \
    --output "$work/ref.json"
python "$driver" measure --reference "$work/ref.json" --family occupancy \
    --adapter "$occupancy_adapter" --output "$work/mass.json"
python "$driver" measure --reference "$work/ref.json" --family affine \
    --adapter "$affine_adapter" --output "$work/trace.json"
python "$driver" measure --reference "$work/ref.json" --family laplacian \
    --adapter "$laplacian_adapter" --output "$work/lap.json"
python "$driver" compare --reference "$work/ref.json" --occupancy "$work/mass.json" \
    --affine "$work/trace.json" --laplacian "$work/lap.json" --output "$work/errors.csv"
```

Set the three adapter variables to the Python files for the candidates under test. Each runs in its own process at Core's scalar type. Its `evaluate(cases, kernels)` handles triangles and `evaluate_polygons(cases, kernels)` handles directed loops. Both return a mapping from `(case_id, kernel_name)` to one physical scalar or the four row-major entries of $B$. Each case has `id`, `query`, `h` and either `triangle` or `loops` and `base`. An individual family can be measured and compared alone. Providing both occupancy and affine measurements also checks each entry of $C$ with the diagonal addition rounded to the target type.

Maple computes $C$ from bulk $K_1$ moments independently of the candidate's boundary traces. It evaluates $B_{jj}=C_{jj}-\lambda$ before printing. The CSV preserves every component, its absolute error and the change in its reference at two working precisions (180 and 220 digits by default, printed to 41 significant figures). Relative error is reported for nonzero references exceeding ten times that change. A separate classification identifies nonfinite values, out-of-range mass and resolved reference values that would round to zero in the target type. The precision difference is a convergence diagnostic. Report both absolute and relative errors, and distinguish registered cases from conditioning probes when interpreting the maxima.

The short-edge triangle and the sliver also run as directed loops with identical vertices. A thin strip is represented by two triangles, by a four-edge contour and by the same contour with one edge split. Each representation has its own Maple evaluation.

Pass `--device cuda:0` to `measure` to run an adapter on the active Warp GPU. The driver checks for kernel launches on that device for each geometry. The default is CPU. Compare measurements from the same device and reference.

For a matched timing sweep, point the [benchmark driver](../scripts/bench_straight_moments.py) at the same adapter and reference. The adapter's `prepare_benchmark(cases, kernel)` prepares one row per query on the active device and returns the kernel, launch dimension, inputs and outputs. For example, with registered `drivenSquare` captures included in the reference:

```bash
python scripts/bench_straight_moments.py --reference "$work/ref.json" --adapter "$affine_adapter" \
    --device cuda:0 --sizes 1 2048 32768 131072 --output "$work/affine-rates.csv"
```

The CSV reports warmed standalone launch times including synchronization, CUDA event times, compiler registers and local bytes per thread. One triangle counts as one query–element interaction. A directed loop counts each edge visited, including edges outside support. Select `--workload short-edge` to exercise the near-cancelling geometry independently of the registered workload. Kernel timing excludes allocation, adjacency search and physical assembly.

## Checking the ported elementary edge fragments

Run the [fragment checker](../scripts/check_straight_edge_fragments.py) from the checkout in the Warp environment. It evaluates normalized line inputs on the requested device and compares each returned value with the [Maple line reference](../maple/40_straight_edge_fragments.mpl). The Maple input is generated from the exact binary input values. Results go to `results/straight-moments/<device>-<precision>/`. The errors CSV records the input interval, the independent reference and both errors where defined.

```bash
python scripts/check_straight_edge_fragments.py --precision float32 --device cpu
python scripts/check_straight_edge_fragments.py --precision float64 --device cuda:0
```

| Tracked Warp fragment | Output before physical kernel normalization |
| --- | --- |
| [Occupancy angle](../src/warpSPHBoundaries/fluxbridge/edges/occupancy.py) | $\int_a^b d/(d^2+s^2)\,ds$ for a directed interval, with the contour case defined separately |
| [Affine tangential trace](../src/warpSPHBoundaries/fluxbridge/edges/affine_trace.py) | $\int_a^b s\,w(\sqrt{d^2+s^2})\,ds$ summed over the kernel layers |
| [Inner spline Laplacian flux](../scripts/straight_moments/laplacian.py) | $d\int_a^b w'(r)/r\,ds$ on an interval supplied inside the innermost spline knot |

The checker also records the normalized compact occupancy flux in `occupancy_flux`. Maple obtains it independently from the original kernel profiles with `MomentReference:-OccupancyFlux`. In the `grazing-0.875` case, the chord contains the same nonzero contribution as the configured `drivenSquare` query 13491. The geometry sweep uses `scripts/straight_moments/occupancy_adapter.py` with the existing `sweep-32.json` and `sweep-64.json` in the occupancy archive. The adapter calls the same edge evaluator as the fragment checker.

The source reuses Core's scalar type and kernel IDs, and the library's kernel layers and signed asinh primitive. Core, warpSPH and warpSPHPlotting provide no corresponding straight-edge integrations. The fragments are numerical preparation for step 13. The checker measures each primitive independently of geometry dispatch. In particular, forming a grazing clipped interval at a rational knot needs separate verification. The first port trial that also rounded the clipping radius produced about 22% FP32 error in the isolated QuinticSpline inner contribution near $1/3$. That result is under `results/straight-moments/clipping-diagnostic/` in this checkout.

Run `bash maple/verify_scripts.sh 47_laplacian_log_seed` to check the constant Laplacian's line primitives, identify the knot pieces that reduce to polynomials in the tangent coordinate, and measure sensitivity to the asinh seed. The direct boundary calculation is checked against the independent area moment on a wall rectangle and a short partial-chord triangle.

### Baseline inventory of straight-edge terms

The inventory evaluates a directed segment in query-centred support units. It shares the exact FP32-representable signed heights and tangent endpoints across both precisions and Maple. The 769 by 513 grid includes the edge, both endpoints for length one, and the support boundary. Each kernel page shows the signed FP64 field, the absolute FP32–FP64 difference divided by the field peak, the pointwise relative difference wherever FP64 is nonzero, and the largest neighboring change in the difference divided by the field peak. Each field has four independent Maple checks at a peak disagreement, a resolved partial chord, the edge line, and a grazing chord.

```bash
driver=scripts/plot_straight_edge_fields.py
for device in cpu cuda:0; do
    for precision in float32 float64; do
        python "$driver" measure --inventory --device "$device" --precision "$precision" \
            --length 1 --nx 769 --ny 513 --repeats 5
    done
    python "$driver" plot --inventory --device "$device" --length 1 --maple "$HOME/maple2026/bin/maple"
done
```

Open the [interactive CPU and CUDA report](../results/straight-moments/inventory/edge-report-length-1-portable.html) in a browser. Choose the device, precision and metric, then select a term and kernel. For remote previews the portable HTML contains all full-resolution fields inline and decodes the selected field. The [Wendland6 edition](../results/straight-moments/inventory/edge-report-length-1-Wendland6-portable.html) and corresponding per-kernel files reduce the transfer size. For local on-demand loading, extract the [complete ZIP](../results/straight-moments/inventory/edge-report-length-1.zip) and open its index.html beside the fields directory. Selecting a cell keeps the viewport in place and marks the Maple sample that determines its reported error, or the peak grid disagreement for the precision comparison. The spatial selector includes two views normalized by the FP64 grid peak. The dense view shows the FP32–FP64 difference at every query. The Maple view shows the selected precision’s reference error at the checked coordinates, with unmeasured space in gray. The colorbar uses the units of the selected view. Hover or use the arrow keys to read the coordinates, both field values and the percentage at a query. To rebuild the report from saved arrays and CSVs, run `python scripts/plot_straight_edge_fields.py overview --inventory --device cuda:0 --length 1` and repeat with `--device cpu`.

The local percentage is $100|f-r|/|r|$ for Maple value $r$ on the same representable input. The grid-peak percentage uses $100|f-r|/\max_{x,y}|f_{64}|$ at the same sampled point. The accuracy overview selects the largest **absolute** error among the checked points for the chosen precision. A zero reference has no local percentage. Dense FP32–FP64 disagreement can locate conditioning problems. A decision on ordinary FP32 uses the physical output of a registered consumer and its physical scale. These figures supply no accuracy tolerance or authorization to change arithmetic.

The performance views compare median warmed wall-time rates, count support misses, and include per-field CUDA event times. Repeat measurement with `--timings-only` at 129 × 129 and 1025 × 1025 for the CUDA scaling sweep. The driver records kernel-wide allocation and theoretical occupancy using warpSPH’s `chain_resources` and reads the offline assembler log using Core’s `parse_ptxas`. The dense field and grid-size timing sweep share one runtime-dispatched forward entry per precision. The registers heatmap instead uses a separately compiled and launched entry for each term/profile pair. Its table records the isolated timing and its maximum absolute output change from the shared field on identical coordinates. With the sibling checkouts available, run the following before regenerating the HTML:

```bash
for precision in float32 float64; do
    python scripts/plot_straight_edge_fields.py resources --inventory --device cuda:0 \
        --precision "$precision" --length 1 --nx 769 --ny 513 --ptxas "$(command -v ptxas)"
done
```

Repeat the command with `field-resources` in place of `resources` to collect isolated entries in `field-resources/<field>/`. The driver saves `inventory-resources.json` and, when an assembler and cached PTX are available, `ptxas.log` beside each precision’s timing CSV. Hardware counter access is reported separately. The HTML reads a capture failure from `cuda-0-float32/nsight-counters.log` when present.

All values use unit support. Occupancy includes Core's planar normalization and uses the positive-deficit sign for positive height. Other radial bulk fields show the **additive compact edge share** before kernel normalization. Completing an area moment requires the occupied-direction moment at the query. Surface fields use supplied exposed intervals, and the plot clips them to support. The example approach gate and half-disk sector use the half-plane $s>0$. A translated pressure cutoff can introduce new edges, and a general affine approach gate can introduce a conic arc. Those domain constructions belong to a separate comparison.

### Closed planar component matrix

The original [component matrix](../results/planar-moment-matrix/matrix.png) covers the 15 scalar components of the named ordinary wall requests and three components of the full kernel Hessian. The [notebook](../notebooks/triangle_polygon_fields.ipynb) exposes each component independently. Both contour presets use the same 129 × 129 representable inputs in CPU and CUDA FP32/FP64 with unit support. Each cell reports the largest sampled absolute FP32 error against Maple on either device as a percentage of that component’s FP64 grid peak. The three probes per device use maximum FP32–FP64 disagreement, maximum FP64 magnitude and the grid point nearest $(-1/2,1/8)$. These are sampled errors. The full grid checks finiteness and locates the first two probes. [Cell values](../results/planar-moment-matrix/matrix.csv) · [Probe coordinates and values](../results/planar-moment-matrix/samples.csv)

In that baseline, 250 of 252 cells fell below 0.1% of peak. The two flagged cells on the oblique triangle were Wendland6 $L_{xx}$ (0.126%) and $L_{xy}$ (0.184%). The concave polygon reaches 0.0552%. The largest sampled FP64 error across the matrix is $2.66\times10^{-10}$% of peak. In the [normalized edge viewer](../results/planar-moment-matrix/edge/edge-report-length-1-portable.html), the four added rows are the first mass moment’s normal flux and the three quadratic Laplacian fluxes in the tangent–normal frame. The original Wendland6 normal–normal flux reached 0.150%. The [revised field](../results/planar-w6-final/edge-nn-before-after.png) reaches 0.0488% on CPU and 0.0425% on CUDA on the same $385 \times 257$ grid. The Hessian and affine gradient reuse the existing line traces. [Edge and volume identities](derivations/triangle-polygon-moments.md#component-formulas-in-the-unit-support-chart)

| Throughput for one requested component, M query–closed-element interactions/s | FP32 | FP64 |
| --- | ---: | ---: |
| CPU, 129 × 129 | 1.12–16.4 | 1.01–13.5 |
| CUDA, 1025 × 1025 | 1,288–21,507 | 161–2,034 |

Rates include every edge of the element and support misses. The timed contour launch writes one scalar per query. CUDA scaling uses sides 129, 513 and 1025. The shared notebook entry allocates 71/120 registers and 320/640 local bytes per thread in FP32/FP64, with zero offline spill bytes. These allocations apply to the whole compiled entry. Separate edge-entry allocations are in the edge viewer. The measurements cover ordinary, uncut domains and element outputs.

```bash
for precision in float32 float64; do
    warpSPHCore_PRECISION="$precision" python scripts/check_polygon_moment_matrix.py measure --device cpu
    warpSPHCore_PRECISION="$precision" python scripts/check_polygon_moment_matrix.py measure --device cuda:0 --sizes 129 513 1025
done
python scripts/check_polygon_moment_matrix.py compare
```

### Closed planar two-sided viscosity

The earlier complete-contour sweep used an oblique triangle and concave polygon and added 56 cells for $P_{xx},P_{xy},P_{yy}$ and scalar Morris across the seven kernels. All 336 Maple probes fall below 0.1% of field peak. The largest error on the triangle is 0.03045% (CUDA FP32, Wendland6 $P_{xy}$) and on the polygon 0.00670% (CPU FP32, Wendland6 $P_{yy}$). Across both dense grids the largest FP32 residual in $P_{xx}+P_{yy}+M$ is 0.00418% of the scalar Morris peak. At $2049^2$ queries, one requested component on CUDA measures 693–4,839 M closed elements/s in FP32 and 199–1,146 M/s in FP64. Each query traverses every directed edge. [Matrix and reproduction](../results/planar-viscosity-final/README.md) · [Independent reflected-quadrant check](#independent-controls-for-closed-geometries)

### Quadratic Laplacian trace for planar rigid rotation

Select **Quadratic Laplacian trace, boundary flux** in the [edge report](../results/straight-moments/rigid-rotation/edge-report-length-1-portable.html). The field is the signed edge integral before kernel normalization. Select **Quadratic Laplacian trace · rigid rotation** in the [polygon notebook](../notebooks/triangle_polygon_fields.ipynb) for the dimensionless closed result, including $4\lambda$. [Derivation](derivations/triangle-polygon-moments.md#quadratic-trace-for-planar-rigid-rotation)

The 385 × 257 unit-edge grids were finite across seven kernels on CPU and CUDA in both precisions. At the largest sampled CUDA FP32 error, a partial Wendland6 chord with $d=-0.984375$ and $s_0=0.0546875$, Maple gives $1.32\times10^{-12}$ and Warp gives $3.01\times10^{-4}$. The absolute error is 0.104% of the peak magnitude of this edge field. The grazing probe at $d=0.875$ also loses the local Wendland6 signal. The largest sampled CUDA FP64 error was $2.87\times10^{-11}\%$ of peak.

| Edge measurements across the seven kernels | FP32 | FP64 |
| --- | ---: | ---: |
| CPU throughput, 98,945 queries (M edge interactions/s) | 10.8–18.8 | 8.26–14.9 |
| CUDA throughput, 1,575,425 queries (M edge interactions/s) | 12,262–20,272 | 1,595–3,380 |
| CUDA registers/thread, separately compiled trace entries | 37–40 | 46–56 |

The shared grid timings include support misses and exclude transfer and closed-loop assembly. CUDA was measured at 98,945, 394,497 and 1,575,425 queries. The isolated entries used zero driver-reported local bytes per thread and zero offline spill loads/stores. Repeat the inventory commands above with `--output results/straight-moments/rigid-rotation --nx 385 --ny 257`. For scaling use `measure --timings-only --term rotation` with 769 × 513 and 1537 × 1025. Use `field-resources --term rotation` at the stored field dimensions for the isolated entries.

The independent closed-domain reference sums the $xx$ and $yy$ Cartesian Laplacian moments. At unit support the nine notebook probes were the oblique-28 triangle at $(-1/2,1/8)$ and $(-3/4,7/8)$, the square at $(0,0),(1,0),(1,1),(3,3),(7/8,5/8)$, and the concave loop at $(0,0),(1/8,1/4)$. Over all 63 kernel–query pairs the largest absolute error was $2.85\times10^{-4}$ in CPU FP32 and $2.79\times10^{-4}$ in CUDA FP32, both at $(1/8,1/4)$ on the concave loop against $2.6859559644$ in Maple. The CPU and CUDA FP64 maxima were $1.52\times10^{-13}$ and $1.69\times10^{-13}$. Whole support, half support, the square corner and the reentrant corner returned 4, 2, 1 and 3. Physical viscous loads remain unmeasured.

On the notebook's 257 × 257 Wendland6 CUDA grids, the largest precision discrepancy on the [oblique triangle](../results/straight-moments/rigid-rotation/rotation-triangle.png) occurred at a grazing query. FP32 gave $1.3173\times10^{-3}$ against $3.38\times10^{-15}$ in Maple, or 0.0887% absolute error relative to the assembled field peak. On the [concave polygon](../results/straight-moments/rigid-rotation/rotation-concave.png), the largest discrepancy occurred at $(-1/32,-1/32)$. FP32 gave $3.06055$ against $3.05901$ in Maple, an error of 0.0421% of peak and 0.0505% of the local value. Both grids were finite in both precisions.

### Interactive triangle and polygon fields

Open the [triangle and polygon notebook](../notebooks/triangle_polygon_fields.ipynb) in a live Jupyter session using the Warp environment with `ipympl` and `ipywidgets`. Drag a vertex or enter its coordinates to recompute the closed-element fields. The notebook compares occupancy, gradient components, the scalar Laplacian and the first spatial moments of the Laplacian. The two first-moment formulas can be compared at a fixed probe. Seven presets include the archived oblique triangle and a concave polygon. The triangle readout gives the minimum angle and longest-edge to shortest-altitude ratio.

The CPU or CUDA workers evaluate the same representable vertices and grid points at unit support in FP32 and FP64. Both field panels share a color scale. The third panel shows absolute disagreement or its percentage of the local FP64 magnitude or FP64 grid peak. **Check point in Maple** evaluates the selected query against the independent closed-domain reference, including at a vertex or edge. This diagnostic measures the assembled field of one element. Physical qualification uses the registered consumer case.

### Dense straight-edge fields

The [field driver](../scripts/plot_straight_edge_fields.py) evaluates an edge $(0,0)\to(\ell,0)$ in support units. It plots the signed occupancy angle, all seven tangential traces and the four inner-spline Laplacian contributions. The last group includes experimental clipping to the rounded inner knot. For the grids below every sample and tangent interval is shared exactly by FP32 and FP64. Use Matplotlib in the Warp environment to render the stored fields.

```bash
driver=scripts/plot_straight_edge_fields.py
for precision in float32 float64; do
    python "$driver" measure --length 1 --device cuda:0 --precision "$precision"
    python "$driver" measure --length 8 --nx 2048 --device cuda:0 --precision "$precision"
done
python "$driver" plot --length 1 --device cuda:0 --maple maple
python "$driver" plot --length 8 --device cuda:0 --maple maple
```

The default 513-row grid samples both boundaries and the exact $y/h=0$ line. The centreline figure shows that row and the rows immediately above and below. An even `--ny` uses cell centres. The driver saves the raw fields, synchronized wall and CUDA event times, and figures under `results/straight-moments/fields/`. Timings use warmed launches and include grid coordinates and the field evaluation. Allocation, host transfer and plot rendering are outside the launch timings. The precision diagnostic compares neighboring values of the FP32 minus FP64 residual. Maple spot-checks the largest residual steps, the exact centreline near both endpoints and the midpoint, and the rounded inner knot with eight FP32 neighbors on either side. The knot figure compares the exact clipping radius and the exact binary value of the FP32 radius with the same inner polynomial. The signed angle has an expected jump along the edge. The inner contributions have a physical square-root onset at the clipping footprint.

The Bernstein comparison uses the same grids and endpoint construction for both Wendland tangential contractions. The two columns show neighboring steps relative to the same FP64 truncated-power field. Maple also spot-checks the location of each contraction's largest absolute residual and largest residual step. Run `bash maple/verify_scripts.sh 41_wendland_bernstein_trace` for the exact positive coefficients and integration weights. The normal trace requires its own numerical experiment.

#### Full occupancy flux on a single edge

Use `--occupancy` to plot the shared `occupancy_interval` for all seven kernels on an edge from $(0,0)$ to $(L/h,0)$. Both Warp precisions receive the same stored binary line inputs, and the odd height grid includes the exact $y/h=0$ row. The longer grid includes the configured `drivenSquare` query 13491 at $(x/h,y/h)=(6.625,-0.875)$ after aligning the edge. The B7 midpoint slice includes the wrong-sign chord at the same height.

```bash
driver=scripts/plot_straight_edge_fields.py
for precision in float32 float64; do
    python "$driver" measure --occupancy --length 1 --nx 513 --device cuda:0 --precision "$precision"
    python "$driver" measure --occupancy --length 8 --nx 2561 --device cuda:0 --precision "$precision"
done
python "$driver" plot --occupancy --length 1 --device cuda:0 --maple maple
python "$driver" plot --occupancy --length 8 --device cuda:0 --maple maple
```

The figures show the signed FP64 field, the FP32 minus FP64 residual, and the largest change in that residual between adjacent queries. The sign check uses nonnegativity of the kernel inside support. Maple checks the worst residual, both endpoints of the largest residual jump, the largest wrong-sign sample for each kernel, and every sample along the two grazing slices. Use `--device cpu` for the CPU comparison. All figures, exact input axes, spot checks and warmed timings are written to `results/straight-moments/occupancy-fields/`.

#### Checking the grazing cap and partial chord

The same long-edge grid supplies the complete chord through `drivenSquare` query 13491 and a partial chord at $x/h=-1/8$. Maple verifies the factored half-angle cap against the original occupancy reference before reporting each partial-fraction term. The comparison plots the exact flux with its small factors divided out, alongside the grazing-limit polynomial. A separate rounding control forms the terms in Maple, rounds each to FP32 and sums them in Warp to expose cancellation in that particular elementary evaluation. This control uses the saved grid and introduces no dispatch threshold.

```bash
bash maple/verify_scripts.sh 43_grazing_occupancy
python scripts/plot_grazing_occupancy.py \
    --fields results/straight-moments/occupancy-fields/cuda-0-float32/length-8.npz --maple maple
```

The figure and per-query comparison are written to `results/straight-moments/occupancy-cap/`.

Run the same driver with `--enclosure --device cuda:0 --precision float32` to test the positive Bernstein evaluation and the fixed eight-term finite-distance enclosure. Use `float64` and `--device cpu` for the other runs. The CSV separates rounding of the exact limit polynomial, measured finite-distance error and the exact-arithmetic bound on omitted terms. Run `bash maple/verify_scripts.sh 44_grazing_enclosure` to check the coefficients and bounds. The experiment uses the original kernel and line inputs. It adds no solver path or dispatch threshold.

Run with `--domain --device cuda:0 --precision float32` to compare both evaluators across an entire saved edge grid. Pass either `length-1.npz` or `length-8.npz` as `--fields`. Maple exports grouped elementary endpoint coefficients at the exact binary heights. The reference evaluates those primitives in mpmath and checks the worst absolute errors and the grazing controls against direct Maple values. The output directory contains maps of signed flux, absolute and relative error, adjacent error jumps and the omitted-term bound. The eight-term calculation runs across the entire support without a conditioning switch.

Run `bash maple/verify_scripts.sh 45_occupancy_interval` to verify the direct interval identity and measure cancellation between its three elementary contributions. The check forms the coefficients and contributions at high precision and compares the sum with the independent occupancy oracle.

Run `bash maple/verify_scripts.sh 46_occupancy_backward` to check the scaled backward recurrence and the sensitivity of its starting moments to the angle term. The cases are the complete `drivenSquare` chord, a short partial chord to the rim, and a B7 knot crossing. Each recurrence starts from independent exact half-angle moments. The complete flux is checked against the area-derived occupancy reference.

The rejected deflated diagnostic is reproducible from commit `6b8d816`. Its saved grids are in `results/straight-moments/occupancy-deflation/`.

### Occupancy precision and density scale

Run `bash maple/verify_scripts.sh 48_occupancy_appell` and then `python scripts/check_occupancy_precision.py --cases ../warpSPHDevelopment/curvatureBoundaries/results/occupancy-accuracy-20261201/common/sweep-32.json` in the Warp environment. The driver uses the saved CUDA elementary-occupancy sweeps, the length-eight FP64 edge field and its matched Maple domain reference. The registered geometry coordinates and supports coincide in the two precisions. Casting the saved FP64 output to FP32 measures widening the whole evaluation through final assembly. A local mixed-precision Warp operator would need a separate measurement.

The ideal paired control rounds intermediate results to the sum of two FP32 or two FP64 words and supplies the transcendental seeds at that accuracy. The Appell control computes its polynomial coefficients at the target precision, with high-precision special-function values rounded before contraction. Both are diagnostic controls. Per-query results, individual grazing cuts, a whole-domain absolute error plot and the constant-density closure comparison are in `results/straight-moments/occupancy-precision/interval/`. For $\rho_b=\rho_0$, the raw density error in units of rest density is $|\Delta\lambda|$. These measurements precede density correction, pressure assembly and time integration.

### Plotting the Wendland6 occupancy failure

The diagnostic calls the archived rejected triangle evaluator on the original `oblique-28` triangle. The $513\times513$ query grid includes the exact archived point. Both precisions use identical input coordinates. The figure shows the FP64 field, the signed FP32 minus FP64 residual, and its largest change between adjacent queries. The diagnostic checks the archived query, the grid's peak error, and both ends of the largest residual change against Maple at 180 and 220 digits on the exact binary inputs.

```bash
archive=../warpSPHDevelopment/curvatureBoundaries/results/occupancy-accuracy-20261201
driver=scripts/plot_occupancy_failure.py
for precision in float32 float64; do
    python "$driver" measure --reference "$archive/common/sweep-32.json" \
        --candidate "$archive/occupancy/sweep_adapter.py" --precision "$precision"
done
python "$driver" plot --reference "$archive/common/sweep-32.json" --maple maple
```

The figure, arrays, warmed timings and Maple comparison are written to `results/straight-moments/occupancy-failure/`.

Run both measurements and the plot command with `--elementary` to compare the shared edge evaluator with the archived control. Omit `--candidate` when measuring the elementary evaluator. The two error fields use one FP64 baseline and a common color scale. Maple checks the peak error and both ends of the largest error jump for each evaluator. Verify the algebra with `bash maple/verify_scripts.sh 42_wendland_bernstein_occupancy`. The earlier matched contraction-only experiment is recorded in commit `60dc5eb`.

To distinguish propagated moment error from rounding in the original contraction, record $V_9$ through $V_{13}$ inside its FP32 loop. Compute each moment independently in Maple on the exact binary line chart by expanding $(1-r)^j/r^2$ and applying the elementary line primitives at both endpoints. Evaluate the original contraction in high precision first with the captured moments and then with the Maple moments, using the same FP32 kernel normalization. Their difference is the moment error propagated through the old weights. The difference between the actual runtime edge result and the high-precision contraction of the captured moments is contraction rounding, including the subtraction within each weighted term.

## 3D derivation checks

Run `bash maple/verify_scripts.sh 22_mesh3d 23_radial_terms_3d 33_spatial_wall_moments` to verify the face and radial identities and the exact 3D examples. The examples compare a hexahedral skin with six tetrahedra and a Cartesian integral, and compare coaxial and offset cylinders with support-ball sections. The [planar-face inventory](derivations/polyhedral-moments.md) and [uncapped cylinder inventory](derivations/cylinder-moments.md) identify which endpoint integrals remain open. The callable geometry reference above covers 2D.

Run `bash maple/verify_scripts.sh 34_unit_support_and_cuts` for dimensional restoration, finite cap and side traces, offset rim moments and a one-sided projected force under affine strain. The [finite-cylinder reference](../maple/cylinder_reference.mpl) evaluates a complete coaxial bulk moment per kernel power and knot interval. The [derivation and worked call](derivations/capped-cylinder-and-one-sided-moments.md#maple-reference-and-checked-scope) distinguish these values from the remaining angular integrals on general offset or clipped geometries.

Run `bash maple/verify_scripts.sh 35_infinite_cylinder_endpoints` for the [whole-arc Appell reduction](derivations/infinite-cylinder-endpoints.md). Load `maple/cylinder_reference.mpl`, set `Digits := 50`, and call `CylinderReference:-InfiniteWeight("log",2,1,2)` for the logarithmic weight at offset 2, radius 1 and knot radius 2. The same reference provides `"angle0"` and `"angle1"`. The suite checks partially and fully covered rings against independent moment expansions, and compares an assembled Wendland gradient with its spherical-volume integral.

### Elementary 3D face traces

[Open the isolated-edge report](../results/polyhedral-face/edge-fields.html) for all seven kernels. The [full viewer](../results/polyhedral-face/tetrahedral-fields.html) also opens on edges and lets you select face or tetrahedron explicitly. Selecting a measured cell updates the preview beside the table. **Open full field** shows both precisions and the difference map. Browser Back and Forward restore the selected cell, filters and view. The query-plane selector also supports comparing the worst measured plane per cell. CUDA resource counts belong to the compiled geometry entry shared by its terms. The edge entry computes seven primitives for density, affine fields and direct viscosity through quadratic torque. [Definitions and assembly](derivations/polyhedral-moments.md#seven-edge-integrals-for-the-wall-requests) Build the full viewer with `python scripts/polyhedral_report.py` and the smaller edition with `python scripts/polyhedral_report.py --edge-only`.

Select **Edge** to start with $A=(0,0,0)$, $B=(1,0,0)$ in support units. Use `--edge` with the same measure and plot commands below. Changing the sign of $y/h$ reverses the signed face contributions and preserves the line moments. Each full-resolution grid compares the same representable queries in both precisions. At marked coordinates the viewer also reports absolute FP32 error against Maple, percent of the local Maple magnitude and percent of the same field’s peak at $z/h=0.25$. The last denominator is a fixed numerical comparison scale, without a solver tolerance attached. The default edge length is one support radius.

The [Maple reference and independent checks](derivations/polyhedral-moments.md#existing-evidence-and-the-reference-still-needed) cover both scalar face traces and the assembled tetrahedral gradient and constant Laplacian. The Warp face grid measures the two **face** traces together at unit support. The tetrahedron also integrates $J$ and assembles the three outward face fluxes across its four faces. Each knot layer uses its finite polynomial degree. The normalizations come from Core in dimension three. [Warp face evaluator](../scripts/polyhedral/face_traces.py) · [Slice driver](../scripts/plot_polyhedral_face.py)

For a layer $(R-r)^k$, put $a$ equal to the absolute face height, $A=R-a$ and $u=R-r$. The radial tails for $K_1$ and $W$ are $u^k$ and $R u^{k+1}/(k+1)-u^{k+2}/(k+2)$, respectively. On the interior edge interval each tail power uses

$$
\frac{A^k-u^k}{r^2-a^2}
=\frac{1}{r+a}\sum_{j=0}^{k-1} A^{k-1-j}u^j .
$$

Outside that interval the radial primitive retains the full tail at $a$, multiplied by the subtended angle. For signed edge offset $w$ and edge coordinate $t$, the interior evaluator starts from the elementary half-angle integral of $w/(r+a)$. It generates the next weighted integral using $V_{j+1}=(R+a)V_j-w\int u^j\,dt$, where $V_j=\int w u^j/(r+a)\,dt$. Close to grazing the two terms in this subtraction can each exceed the result. The dense comparison measures the combined effect of the recurrence and edge assembly.

Run the complete table sweep in the Warp environment with Maple available for the probes. It uses all seven simulation kernels for every edge, face and tetrahedron on both devices. The dense grids have 513 points per side at $z/h=-0.875,0,0.25,0.875$. Two 65-point grids cover coplanar vertices and the base-plane support limit at $z/h=0,1$. For the edge and face the entire $z/h=1$ field vanishes. Its absolute error is defined and its slice-relative percentage has a zero denominator.

```bash
for device in cuda:0 cpu; do
    for precision in float32 float64; do
        env warpSPHCore_PRECISION="$precision" python scripts/plot_polyhedral_face.py measure --all-slices --resources --device "$device"
        env warpSPHCore_PRECISION="$precision" python scripts/plot_polyhedral_face.py edge-timings --device "$device"
    done
    python scripts/plot_polyhedral_face.py plot --all-slices --device "$device"
done
python scripts/polyhedral_report.py
```

Use `edge-timings --device DEVICE --height 0.25` on the same driver in each Core precision to measure the seven edge primitives together across all seven kernels. The matched batches have 4,096 to 1,048,576 queries drawn in shuffled order from the full grid or its support-intersecting subset with nonzero signed offset. Both sets use the same launch procedure. These measurements reuse one edge and exclude search and downstream assembly. The viewer includes synchronized wall throughput and CUDA event times. The hardware table reports compiled registers and static spills, shared across all seven profiles.

The overview defaults to the ordinary-height peak. **Compare at z/h = 0.875** shows the grazing plane across all seven kernels. For each term the color and first number use the largest sampled absolute error against Maple divided by that term’s FP64 grid peak at $z/h=0.25$. The second number divides the same error by the local Maple magnitude at the same query. A zero local value has no local percentage. At grazing, the CUDA FP32 kernel-trace results range from 0.000157% (cubic) to 0.0212% (Wendland6) on the ordinary scale. The derivative-trace range is 0.0000409% to 0.0104%.

For constant pressure, each edge contributes to $G$ through $-n_f T_e$, so the kernel-trace percentage carries through for a fixed nonzero pressure coefficient. Constant-slip direct viscosity weights $U_e$ by signed face height. At fixed support, viscosity and slip, its contribution error relative to the ordinary-height contribution peak is $|z/h|/0.25$ times the reported derivative-trace percentage. This gives 0.0364% for Wendland6 at $z/h=0.875$. As a check after assembly, the existing oblique tetrahedron at $z/h=-0.875$ gives 0.0103% for the Wendland6 gradient vector and 0.00835% for the scalar Laplacian on CUDA FP32. These divide the maximum sampled Maple error (Euclidean norm for the gradient) by the corresponding maximum FP64 magnitude at $z/h=0.25$. A solver-level comparison still needs the actual contact distribution, velocity and pressure coefficients, and net wall loads. [Assembly identities](derivations/polyhedral-moments.md#scope-of-a-tetrahedral-evaluation-and-visualization-pass)

At the CUDA Wendland6 grazing probe $(x,y,z)=(3/8,-31/128,7/8)$ the measured errors in $T_e,U_e$ are $5.30\times10^{-5},5.82\times10^{-4}$. For $k>0$, $u=(1-r)_+$, $A=1-|z|$, each true divided-difference moment has magnitude bounded by $A^k$ times the absolute subtended angle, since $0\le A^k-u^k\le A^k$. With correctly rounded moments, the final weighted sum has absolute error at most $C_3\gamma_{24}|\theta|\sum_k |c_k| A^k$, with $\gamma_{24}=24\epsilon/(1-24\epsilon)$ and $\epsilon=2^{-24}$. This allows for moment rounding, coefficient division, multiplication, accumulation and normalization. For $U_e$ take the coefficients of $W(1-u)$, and for $T_e$ take those of its primitive weighted by $1-u$ with zero constant. The [Maple calculation](../maple/51_polyhedral_face_traces.mpl) puts the two bounds below $1.68\times10^{-12}$ and $1.11\times10^{-10}$. This isolates an error upstream of the final contraction at this point. The separate effects of the interval endpoints, seeds and forward recurrence remain unmeasured.

The sweep fills missing grid and probe files under `results/polyhedral-face`. To remeasure one configuration, run `measure` and `plot` with the same explicit geometry, kernel, height, grid size and device. For CUDA entry resources, add `--resources` to a measurement in each precision with `ptxas` on the path.

The unit-support grid spans $[-2,2]^2$. The [offline viewer](../results/polyhedral-face/tetrahedral-fields.html) displays full-grid precision comparisons, exact values at selected queries, numerical limits and per-device timing. Enable **Derivation & limits** for the projected-tensor counterexample, cut-domain assumptions and the distinction between mathematical and solver coverage.

### Tetrahedral gradient, direct Laplacian and first value moment

The [assembled first moment report](../results/polyhedral-face/tet-moments.html) opens on the coplanar Wendland6 vector. Its first two maps show $\|m_1\|$. Its difference map uses $\|m_{1,32}-m_{1,64}\|$, and its Maple error uses $\|m_{1,p}-m_{1,\mathrm{Maple}}\|$. Both retain errors in direction. Select an individual Cartesian component to inspect its sign. The [joint Warp entry](../scripts/polyhedral/tetrahedron.py) also returns $G$ and $L_0$ on the same queries.

Use `measure --tet --all-slices` in each Core precision, then `plot --tet --all-slices`, for each device on the driver above. Build the focused report with `python scripts/polyhedral_report.py --tet-only`. The probes include each component’s maximum precision difference, the maximum vector difference, the origin and coincident vertices. The Maple suite checks all three components by Cartesian integration of a translated oblique tetrahedron at nonunit support in both windings, and by independent radial integration in a clipped octant for all seven kernels.

At $z/h=0$, the largest CUDA FP32 vector error against Maple is 0.0454% of that slice’s peak for Wendland6. At $z/h=-0.875$, the full slice has a peak magnitude of only $1.81\times10^{-8}h$. The largest sampled absolute vector error there is $1.06\times10^{-5}h$, or 0.0181% of the $z/h=0.25$ peak. The latter error overwhelms the grazing signal. [Coplanar probes](../results/polyhedral-face/slice-tet-wall-Wendland6-cuda-0-n513-z0.json) · [Grazing probes](../results/polyhedral-face/slice-tet-wall-Wendland6-cuda-0-n513-z-0.875.json)

On the coplanar Wendland6 grid (263,169 queries, including misses), the joint $G,L_0,m_1$ entry measured 1,418 M tet queries/s on CUDA FP32 and 81.9 M/s on CUDA FP64. The single-thread CPU entry was below 1 M/s in both precisions (0.463 and 0.313 M/s). Its rates were already within 2% of these at 4,096 queries. Each interacting tetrahedron visits four faces and up to twelve directed edges, so the CPU measurement includes repeated edge integration. The timing does not isolate individual instructions or the incremental cost of $m_1$.

### Exact disc gradient and direct Laplacian

[Open the standalone normalized disc fields](../results/disc-moments/disc-fields.html). Each row of the grid fixes the radius $R/h$ and each column fixes the signed gap $(\lVert x-c\rVert-R)/h$. The dyadic grid covers 127,360 physical geometries, including exact contact. The two measured quantities are the signed radial gradient $hG$ and direct Laplacian $h^2L_0$. Both use the same arc moments. The broad fields compare precisions. The probe table measures error against independent Maple area integrals at the exact represented inputs. Its peak percentage uses the largest sampled reference magnitude at the same radius. A vanishing local reference leaves the local percentage undefined.

Reproduce from the checkout root with the Warp environment active and Maple available. Make CUDA's `ptxas` available on the path for the offline spill measurement.

```bash
mkdir -p results/disc-moments results/disc-factored
bash maple/verify_scripts.sh 55_disc_arc_flux > results/disc-moments/maple-identities.log 2>&1
cp results/disc-moments/maple-identities.log results/disc-factored/
for device in cpu cuda:0; do
    for precision in float32 float64; do
        env warpSPHCore_PRECISION="$precision" python scripts/check_disc_moments.py measure --device "$device"
        env warpSPHCore_PRECISION="$precision" python scripts/check_disc_moments.py primitives --device "$device"
        env warpSPHCore_PRECISION="$precision" python scripts/check_disc_factored.py measure --device "$device"
        env warpSPHCore_PRECISION="$precision" python scripts/check_disc_factored.py primitives --device "$device"
    done
done
python scripts/check_disc_moments.py reference
python scripts/check_disc_factored.py reference
python scripts/check_disc_factored.py verify
python scripts/disc_moment_report.py
```

The before/after view uses the radial-power fields under `results/disc-moments/` and the factored fields under `results/disc-factored/<kernel>/`. Its percentages compare the two evaluators at the same represented Maple locations for each kernel. The overview also offers locations common to all seven kernels. When using the original Maple probe CSVs, run `python scripts/check_disc_moments.py new-extrema` after measuring both devices to add the new extrema. The per-device `wendland6-contraction.csv` separates the contribution of the measured moments from the final kernel sum at two independently checked queries.

For the earlier radial-power implementation, the joint gradient and Laplacian at 1,048,576 interactions measured 505–1,602 M/s on CUDA FP32 and 21–81 M/s on CUDA FP64. Single-thread CPU was below 1 M/s for every profile (FP32 0.249–0.630, FP64 0.128–0.333). CPU rates were similar at 65,536 and 1,048,576 interactions. Each non-contact endpoint propagates up to eight coefficients for each parity through 14 or 22 duplication rounds. The measurement covers the complete joint evaluator and does not isolate individual instructions.

The normalized Maple suite checks the centre, both tangencies, an independently integrated contact, and restoration of units under rotation and translation. Additional probes straddle support and kernel-knot transitions by one representable step and include the largest precision disagreements at selected radii. The reference driver checks its area integrals at 165 and 215 decimal digits, rising to 215 and 265 for unresolved grazing probes. The factored verification checks all seven kernels in both precisions on CPU and CUDA, including a strictly negative Maple enclosure for the small-disc Laplacian and gradient. All checks passed. The earlier radial-power implementation has its own command, `python scripts/check_disc_moments.py verify`, which reports its outstanding violations. [Derivation and cost](derivations/disc-wendland6.md#checks-and-cost) · [Factored per-kernel checks](../results/disc-factored/) · [Radial-power checks](../results/disc-moments/bounds-check.csv) [Flux bounds and moment recurrence](derivations/disc-moments.md#normalized-gradient-and-direct-laplacian-experiment)

## Disc equivalents of the straight-edge inventory

The disc report uses the straight-edge inventory viewer. Its matrix covers 41 components and seven kernels on CPU and CUDA. Selecting a cell opens its measured field alongside the matrix. Each field contains both precisions on 127,360 valid grid positions. The horizontal axis is the signed gap $(d-R)/h$ and the vertical axis is $R/h$. The default matrix shows the largest sampled absolute FP32 error against Maple, divided by that component’s FP64 grid peak. The default spatial plot uses the same denominator for the dense FP32–FP64 difference. A diamond marks the selected extremum and the pointer reads the original floating-point values. The sample table identifies off-grid probes.

| Open the report | Contents |
| --- | --- |
| [Wendland6 quadratic Laplacian trace](../results/disc-inventory/disc-quadratic-laplacian-trace-Wendland6.html) | Single scalar trace with measured field, timing and compiler resources. |
| [B7 occupancy](../results/disc-inventory/disc-occupancy-B7.html) | Single-output request with occupancy measurements, timings and compiler resources. |
| [Wendland6 radial Hessian $xx$](../results/disc-inventory/disc-hessian-xx-Wendland6.html) | Small standalone file with both devices, Maple checks, the full field and timings for the tensor entry. |
| [Wendland6 inventory](../results/disc-inventory/disc-inventory-Wendland6.html) · [All seven kernels](../results/disc-inventory/disc-inventory.html) | Standalone HTML with every selected grid embedded. |
| [Downloadable inventory](../results/disc-inventory/disc-inventory.zip) · [Checkout index](../results/disc-inventory/disc-inventory/index.html) | Extract the ZIP and open `disc-inventory/index.html` to load individual fields on demand. The checkout index opens directly in a local browser alongside its `fields/` directory. |

Run the earlier factored flux sweep above for the two existing components. In the Warp environment, run the following commands from the checkout root for the additional groups.

```bash
python scripts/check_disc_inventory.py reference
for device in cpu cuda:0; do
    for precision in float32 float64; do
        env warpSPHCore_PRECISION="$precision" python scripts/check_disc_inventory.py measure --device "$device"
    done
done
python scripts/check_disc_inventory.py extrema
for device in cpu cuda:0; do
    for precision in float32 float64; do
        env warpSPHCore_PRECISION="$precision" python scripts/check_disc_surface.py benchmark --device "$device"
    done
done
python scripts/check_disc_inventory.py report
```

Maple evaluates the Legendre expressions at 70 and 105 digits. The fixed probes include concentric and nearly concentric discs, full containment, on-contour queries, an oblique cut at tangency, a miss and a narrow lens. The second reference pass selects the largest component-scaled discrepancy in each group and device on the grid and on the common off-grid probes. The gate is a through-query half-plane. An offset chord tests the field on a moving interface, and a support-clipped quarter arc exercises both first surface moments. [Equations and domains](derivations/disc-moments.md#normalized-evaluator) · [Maple checks](../maple/57_disc_inventory.mpl)

The [oriented-gate checks](../scripts/check_disc_tensor_gates.py) also exercise axis-aligned, oblique, scaled, complementary and empty cuts. The [surface controls](../scripts/check_disc_surface.py) cover wrapping and reflected arcs, zero-offset chords and centre displacements down to $2^{-53}h$. The near-concentric oracle for the geometry-only area uses independent circular segments.

The largest sampled FP32 errors use each component’s maximum absolute FP64 grid value as the denominator. The underlying Maple comparisons use the same representable inputs.

| Measured group | CUDA error / peak | CPU error / peak | Component giving the CUDA maximum |
| --- | ---: | ---: | --- |
| Radial gradient and direct Laplacian | 0.000815% | 0.000828% | B7 radial gradient |
| Original seven independent scalar volume requests | 0.00282% | 0.00410% | Wendland6 Morris scalar |
| Three additional scalar quadratic Laplacian requests | 0.00517% | 0.00553% | Wendland6 $L_{xx}$ on a concentric disc |
| Tensor, nine outputs | 0.0316% | 0.0257% | B7 radial Hessian $xx$ |
| Surface and cuts, twenty outputs | 0.0147% | 0.0148% | Quintic cutoff $xK_1$ |

Across all seven kernels at 1,048,576 disc interactions the two new scalar diagonals and the trace span 176–1,090 M/s on CUDA FP32 and 8.03–42.25 M/s on CUDA FP64. These numbers time each quantity individually. The existing joint flux, split-tensor and surface entries display their respective combined costs in the viewer. [Per-request timings and resources](../results/disc-inventory/volume/)

The oblique world-frame check compares $L_{xx}, L_{xy}, L_{yy}$, the quadratic trace and all three assembled kernel Hessian components at seven physical probes per kernel. At $R=1/4$, $x=25/128$, $y=0$, $h=1/16$, Maple's two Wendland4 contributions to $H_{xx}$ are $-2303.99958$ and $2303.22103$ in inverse length squared. Their exact sum is $-0.77856$. Factoring the Wendland4 tensor changes the assembled CUDA FP32 result from $-0.74341$ to $-0.77881$. The remaining absolute error is $0.0002523$ in inverse length squared, or 0.0324% of the local Maple value. [World-coordinate checker](../scripts/check_disc_world_moments.py) · [Physical probes](../results/disc-inventory/world/) · [Separate Maple contributions](../results/disc-inventory/world/Wendland4-cancellation.log)

At $(R/h,d/h)=(15/16,3/64)$ the old CUDA FP32 Wendland6 radial Hessian $xx$ was 11.297025. The factored entry gives 11.142599 and Maple gives 11.142593785. The largest sampled CUDA FP32 error for this component fell from 1.386% to 0.000105% of its grid peak. The reformulation keeps the derivative in powers of the support deficit and shares the arc moments among the projected, gated and Hessian outputs. All nine components were finite on the measured chart. Small sign errors persist in projected diagonals near zero. The matrix reports their largest magnitude and the detail panel reports the count. [Symbolic identities](../maple/59_disc_tensor_factorization.mpl) · [Matched field and timing comparison](../results/disc-inventory/tensor-factor-trial/compare-cuda.txt)

On the matched grid, the factored Wendland4 radial Hessian $xx$ improved from 0.1112% to 0.000228% of peak on CUDA FP32 and from 0.0779% to 0.000281% on CPU FP32. Both revisions were checked against Maple at the extrema from both fields. At 1,048,576 disc queries the joint nine-output CUDA entry went from 386 to 285 M/s in FP32 and from 18.8 to 10.5 M/s in FP64. The FP32 register count rose from 154 to 213 per thread and local allocation fell from 320 to 96 bytes. FP64 used 255 registers in both revisions and local allocation fell from 840 to 408 bytes. [Before and after fields](../results/disc-wendland4-tensor/radial-hessian-xx.png) · [Matched Maple probes](../results/disc-wendland4-tensor/maple-comparison.csv) · [Reproduction driver](../scripts/check_disc_wendland4_tensor.py)

The disc volume inventory binds the smoothing kernel and one scalar request at setup. For example, `measurement_kernel("B7", OCCUPANCY)` uses the B7 layer degree 6 and the occupancy degree gain 2, so it carries nine coefficients through Carlson duplication. Each interaction in that launch evaluates B7 occupancy and writes one Core scalar. The ten volume requests compile 70 combinations per precision from the same equations. A caller selecting B7 occupancy needs only that entry. Each cost cell uses timing and compiler receipts for its own specialization. [Scalar evaluator](../scripts/disc_moments/volume.py) · [Polynomial degrees](derivations/disc-moments.md#normalized-evaluator)

The CUDA timing batches contain 4,096, 65,536 and 1,048,576 shuffled interactions. CPU batches contain 4,096, 16,384 and 65,536. Rates use warmed wall time. To measure one request, run `python scripts/check_disc_inventory.py measure --device cuda:0 --kernels B7 --volume-terms occupancy` in the chosen Core precision. [Field grids, scaling sweeps and resource receipts](../results/disc-inventory/volume/)

At 1,048,576 CUDA interactions, specializing B7 occupancy raised FP32 throughput from 136.1 to 426.2 M/s and FP64 from 4.70 to 10.74 M/s. Across the 49 cells the median speedups were 3.66× and 2.27×. The exceptions were all Wendland6 requests that already needed 16 coefficients. First mass $x$ and gradient $xx$ ran 26% and 4% slower in FP32, respectively. Gradient $yy$ ran 5% slower in FP64. On CPU, B7 occupancy at 65,536 interactions measured 0.0712/0.0536 M/s (FP32/FP64). Single-thread CPU rates remain below 1 M/s. The earlier shared-width CPU control isolated the expensive partial-lens arc computation. [Per-cell throughput comparison](../results/disc-inventory/term-specialization/throughput-comparison.csv) · [Full-support and partial-lens timing control](../results/disc-inventory/runtime-profile/cpu-paths/)

CUDA compile and load from an empty cache took 3.85 s for B7 occupancy in FP32 and 0.76 s in FP64. The corresponding sums for the entire inventory were 187 s and 37 s. All valid grid values and probes were finite. The largest sampled CUDA FP32 error against Maple remained 0.00282% of the field peak. [Matched accuracy comparison](../results/disc-inventory/term-specialization/accuracy-comparison.csv)

The width control holds the B7 occupancy equation, inputs and scalar output fixed while varying the polynomial width, selectors and compiler unroll limit. At width 17 the polynomial product and quotient exceed Warp 1.17’s default unroll limit of 16. Run the control directly in each Core precision.

```bash
for precision in float32 float64; do
    env warpSPHCore_PRECISION="$precision" python scripts/check_disc_volume_cost.py
done
```

Flux, tensor and surface still have combined diagnostic launches. Their detail panels list all outputs and attribute timing and registers to the complete entry. Individual costs for those components remain unmeasured.

The tensor timing comparison holds profile specialization fixed. At 1,048,576 interactions, the old and reformulated Wendland6 entries measured 381 and 204 M/s in CUDA FP32, and 15.2 and 8.47 M/s in CUDA FP64, respectively (warmed wall time). Both simultaneously compute the unrestricted tensors and an obliquely gated tensor. The factored FP64 entry uses 632 local bytes per thread. Offline assembly reports 740 spill-store bytes and 800 spill-load bytes. [Matched entries and full grids](../results/disc-inventory/tensor-factor-trial/README.md)

The largest-batch CUDA FP64 surface rates show where most of the time goes. Across profiles the combined entry measured 4.79–13.0 M/s, the exposed arc plus cone measured 4.24–13.0 M/s, and the cutoff chord alone measured 266–1,112 M/s. Per-cell details include separate launch rates, comparison with the joint field, registers, compiler local memory, theoretical occupancy and offline spills. Executed spill traffic and scheme-level costs remain unmeasured.

## Evidence

Store new measurements, JSON receipts, logs and profiler captures in the
git-ignored `results/` directory. Keep derivations and runnable source
tracked. Selected historical straight-moment receipts are under
`results/straight-moments/historical/` in this checkout. The original
development archive remains the source of historical provenance. The
[survey](../../warpSPHDevelopment/curvatureBoundaries/results/repo-survey-20261128/README.md)
records the configurations tested before the repository was parked. Earlier
`scripts/bench/`, `legacy/` and `tests/fluxbridge/` paths are at tag
`pre-cleanup-20261128`.

See the [registered geometry results](../../warpSPHDevelopment/curvatureBoundaries/results/registered-geometry-20261129/README.md)
for the CPU, CUDA and replay receipts and the
[obstacle-pair results](../../warpSPHDevelopment/curvatureBoundaries/results/registered-obstacle-pair-20261129/README.md)
for the same-type and mixed-discretization checks.

## Ordinary moments on tetrahedra and closed triangle meshes

The earlier regular-flux [closed-solid matrix](../results/polyhedral-face/tet-moments.html) compares a tetrahedron, a four-tet subdivision and its four outward faces on three $129^2$ slices. Each diagnostic returns 27 scalars together. Start with the [edge-only fields](../results/polyhedral-face/edge-fields.html) to isolate individual primitives. A separate [cubical control](#independent-controls-for-closed-geometries) changes both the shape and its triangulation.

Against Maple on CUDA FP32, the largest sampled Wendland6 errors on the closed solids occur in the quadratic Laplacian. For $L_{xy}$ at $z/h=0.875$, they reach 0.449% of the slice peak for one tet, 0.735% for the four-tet partition and 0.427% for its exterior skin. Relative to each representation’s $z/h=0.25$ peak, those same discrepancies are 0.0975%, 0.160% and 0.0928%. Another component, $L_{xz}$ on the coplanar partition slice, reaches 0.553% of its ordinary-height peak. The isolated grazing face has a much smaller signal. Its Wendland6 $C_{zy}$ discrepancy is over 32,000% of that slice’s peak and 0.0289% of the ordinary-height peak. [Partition probes](../results/polyhedral-face/slice-partition-matrix-Wendland6-cuda-0-n129-z0.875.json) · [Face probes](../results/polyhedral-face/slice-face-matrix-Wendland6-cuda-0-n129-z0.875.json)

In the direct representation comparison, 45 of 1,134 CPU FP32 entries and 44 of 1,134 CUDA FP32 entries differ by more than 0.1% of the corresponding mesh slice peak. Each entry compares one component, kernel, height and volume representation with the skin. The maxima are 0.466% and 0.456%, both Wendland6 $L_{xy}$ at $z/h=0.875$. All FP64 representation differences fall below $9\times10^{-10}$% of peak. The viewer separately reports each representation's error against Maple. [CPU differences](../results/polyhedral-face/matrix-comparison-cpu.json) · [CUDA differences](../results/polyhedral-face/matrix-comparison-cuda-0.json)

| Complete diagnostic at 1,048,576 queries, M whole queries/s across the seven kernels | CUDA FP32 | CUDA FP64 |
| --- | ---: | ---: |
| One face's contribution | 220–901 | 61.5–181 |
| One tetrahedron | 51.1–249 | 13.3–46.5 |
| Same solid, four tetrahedra | 12.8–63.7 | 2.84–12.0 |
| Same solid, four exterior faces | 50.5–251 | 13.7–48.1 |

Each row times the whole joint calculation. The CUDA tetrahedron entry used 167/255 registers and 480/776 local bytes per thread in FP32/FP64. Its FP64 cold compile/load took 230 seconds. [FP32 timing sweep](../results/polyhedral-face/matrix-timings-cuda-0-float32-z0.25.json) · [FP64 timing sweep](../results/polyhedral-face/matrix-timings-cuda-0-float64-z0.25.json)

## Independent controls for closed geometries

The [Maple controls](../maple/closed_moment_controls.mpl) use the seven kernel profiles and direct angular and radial integration. They bypass the runtime edge, Carlson and face formulas. The coordinates are exactly representable in both Core precisions. The [checker](../scripts/check_closed_moment_controls.py) records every signed component and its absolute error.

| Control at unit support | What the comparison exercises |
| --- | --- |
| Reflected quadrant | A triangle and a square each fill the same quadrant of the support disk. Reflection fixes the sign of projected $xy$. Both projected diagonals and scalar Morris have independent closed values. |
| Disc with $R=d=5/8$ | On a radial shell the two angular weights are $\arccos z\pm z\sqrt{1-z^2}$ with $z=4r/5$. Integrating them against $r^3\Delta W$ gives the two diagonal quadratic Laplacian moments and their trace without Carlson functions. A rotation with direction $(3/5,-4/5)$ also fixes all three world-frame components. |
| Reflected octant of a cube | Six tetrahedra with alternating input windings and twelve independently constructed outward faces describe the same cube. Exact spherical octant moments at its corner check all 27 stored components, including mixed Cartesian signs, the zero constant Laplacian and occupancy $1/8$. |

From the checkout root in the Warp environment, generate the oracle and run each precision on the desired device.

```sh
mkdir -p results/closed-moment-controls
maple -q maple/closed_moment_controls.mpl > results/closed-moment-controls/reference.csv
for geometry in planar disc polyhedron; do
    for precision in float32 float64; do
        env warpSPHCore_PRECISION="$precision" python scripts/check_closed_moment_controls.py "$geometry" --device cpu
    done
done
```

Each device and precision yields 56 planar, 42 disc and 378 polyhedral signed comparisons, for 1,904 in total. Every resolved control has the expected sign. Each geometry below uses unit support and each component retains its own units.

| Largest absolute control error | CPU FP32 | CUDA FP32 | CPU FP64 | CUDA FP64 |
| --- | ---: | ---: | ---: | ---: |
| Triangle and square | 8.58e−6 | 8.58e−6 | 1.60e−14 | 1.60e−14 |
| Disc, including rotated components | 9.74e−6 | 6.88e−6 | 8.66e−15 | 8.44e−15 |
| Six tetrahedra and twelve exterior faces | 4.26e−6 | 4.26e−6 | 3.97e−15 | 2.61e−15 |

These measurements used the earlier regular flux on complete boundaries. The support-local implementation below is checked against the same closed-solid controls with its own result files. [Planar derivation](derivations/triangle-polygon-moments.md) · [Polyhedral derivation](derivations/polyhedral-moments.md) · [Signed control results](../results/closed-moment-controls/)

## Support-local edge and face rows

A surface row supplies the oriented edges or triangles of one solid that meet the particle support. The evaluator sums their compact flux and adds the occupied-direction correction once. The correction on a planar corner includes the mixed tensor component. In 3D its scalar fraction $f$ contributes $f$ to occupancy, $fI$ to the affine moment, $2fI$ to the quadratic Laplacian and $6f$ to its trace. A filled triangle or tetrahedron can determine full containment from its own vertices. For an empty surface-only row, the contact calculation contributes zero under the local-interaction convention. The same empty list can describe a remote exterior or a deeply penetrated interior. A finite facet touching the support at exactly $h$ still identifies the side. Its compact flux is zero. A facet whose infinite plane touches the support but whose triangle misses it supplies no side information. Each intersecting triangle still uses its own three vertices to describe the finite face.

The [planar field matrix](../results/planar-w6-final/matrix.png) covers all 308 kernel, component and shape combinations on matched $513^2$ grids. All sampled errors fall below 0.1% of the component peak. Wendland6 triangle $L_{xy}$ went from 0.2453% to 0.0943% on CPU and 0.0925% on CUDA. Triangle $L_{xx}$ went from 0.1779% to 0.0582% on CPU and from 0.1778% to 0.0483% on CUDA. The largest sampled projected-viscosity error is 0.0323%, and the largest polygon error across all terms is 0.0457%. On a separate $1025^2$ triangle grid $L_{xy}$ reaches 0.1055% on CPU and 0.0925% on CUDA. The CPU value at its extremum is $-3.6363\times10^{-4}$ against Maple's $+8.6302\times10^{-7}$, with a field peak of 0.34563. [Before and after fields](../results/planar-w6-final/quadratic-before-after.png) · [Signed Maple probes](../results/planar-w6-final/samples.csv) · [CUDA timings](../results/planar-w6-final/cuda-0-float32/rates.csv)

The dense grid also exposed a separate occupancy error near an oblique vertex. When the perpendicular foot lies strictly inside an incident segment, it is closer than that segment's endpoint even if their squared distances round to the same FP32 value. Selecting the endpoint could reverse sidedness and add a whole unit of occupancy. The local checker exercises both facet orders and both windings against the complete Maple solid. [Focused control](../results/planar-nearest-foot/)

The [3D solid viewer](../results/polyhedral-accuracy/tet-local-moments.html) covers seven kernels, three solid representations, and three $129^2$ planes per device. The [edge, face and solid viewer](../results/polyhedral-accuracy/tetrahedral-local-fields.html) also shows the individual primitives. Each before/after comparison uses the union of the two revisions' Maple probes and the same component's FP64 field peak at $z/h=0.25$.

| Wendland6 solid | Previous CUDA FP32 maximum | Revised CUDA FP32 maximum | Revised CPU FP32 maximum |
| --- | ---: | ---: | ---: |
| Single tetrahedron | 0.2860% | 0.1250% ($L_{xz}$) | 0.1524% ($L_{xz}$) |
| Four tetrahedra | 0.4690% | 0.1250% ($L_{xz}$) | 0.1524% ($L_{xz}$) |
| Exterior triangle mesh | 0.2860% | 0.1257% ($L_{yz}$) | 0.1348% ($L_{xz}$) |

Of 1,701 scalar comparisons per device, the count above 0.1% fell from 31 to 15 on CUDA and from 33 to 7 on CPU. All remaining flags are Wendland6. One regression is the CUDA first moment $m_{1z}$ at zero height, whose maximum rose from 0.0877% to 0.1118%. The largest remaining CUDA error also occurs at zero height. For the exterior mesh at $(-1/32,17/32,0)$, FP32 gives $L_{yz}=-0.0978910$ and Maple gives $-0.0979920$. [Matched probes](../results/polyhedral-accuracy/matched-screen.csv) · [Comparison driver](../scripts/compare_polyhedral_screens.py) · [Partition difference fields](../results/polyhedral-accuracy/compare-partition-local-Wendland6-cuda-0-n129-z0.875.png)

At the original worst CUDA partition probe $(-29/32,3/16,7/8)$, the signed $L_{xz}$ error fell from $-3.8523\times10^{-4}$ to $-7.0264\times10^{-5}$. Replaying each edge in Maple on its exact represented local inputs gives signed contributions of $-3.0116\times10^{-4}$ from the original $K_1$ trace and $-1.2397\times10^{-4}$ from the original line integral of $W$. Other contributions partly cancel those errors. The residual after accounting for all seven primitives is $2.44\times10^{-9}$ in the original calculation. [Edge attribution driver](../scripts/check_tet_error_source.py) · [Before](../results/polyhedral-accuracy/source-before.json) · [After](../results/polyhedral-accuracy/source-after.json)

At 1,048,576 queries the revised Wendland6 joint single-tet entry measured 144 M query–tet interactions/s on CUDA FP32 and 30.3 M/s on CUDA FP64, compared with 112 and 32.3 M/s previously. The FP32 register count rose from 166 to 196 with 496 local bytes per thread in both versions. FP64 used 255 registers, with local allocation increasing from 768 to 824 bytes. The single-thread CPU entry measured 0.459 and 0.379 M/s at 16,384 queries. These are complete four-face, 27-component diagnostics on mixed hit/miss queries. [FP32 scaling](../results/polyhedral-accuracy/matrix-local-timings-cuda-0-float32-z0.25.json) · [FP64 scaling](../results/polyhedral-accuracy/matrix-local-timings-cuda-0-float64-z0.25.json) · [Closed and local solid controls](../results/polyhedral-accuracy/controls/)

The [local-row checker](../scripts/check_support_local_moments.py) physically withholds distant facets from Warp. Maple integrates the complete solid for each probe and its complement for each reversed row. The checks include straight walls from either side, two opposing walls, convex and reentrant corners, oblique features, and filled elements containing the support. The mesh inputs give each triangle independent indices, including copies of shared vertices at identical represented coordinates. With only three incident outward faces the orthogonal corner gives occupancy $1/8$, and reversing those faces gives $7/8$. With two faces at the edge it gives $1/4$ and $3/4$. [Signed values](../results/support-local-controls/)

There are 30,744 signed comparisons in the [revised planar](../results/planar-w6-final/controls/) and [polyhedral](../results/polyhedral-accuracy/controls/) local-row controls. The maximum errors below use a separate control peak for each kernel and component.

| Local Warp input | Values per device and precision | CPU FP32 | CUDA FP32 | CPU FP64 | CUDA FP64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Directed edges and filled-triangle control | 1,827 | 0.00843% | 0.00384% | 7.30e−12% | 8.46e−12% |
| Oriented triangles and filled-tet control | 5,859 | 0.0192% | 0.0154% | 6.54e−11% | 2.74e−11% |

From the checkout root in the Warp environment:

```sh
python scripts/check_support_local_moments.py reference
for device in cpu cuda:0; do
    for precision in float32 float64; do
        for dim in 2 3; do
            env warpSPHCore_PRECISION="$precision" python scripts/check_support_local_moments.py measure --dim "$dim" --device "$device"
        done
    done
done
```

Percentages from this checker divide each absolute error by the largest absolute Maple value for the **same kernel and component across these controls**. The dense inventory viewers use a field-grid peak. The independent reflected-quadrant and cubical controls can also be rerun with `check_closed_moment_controls.py --output results/support-local-controls/closed`.

## Infinite cylinder inventory

The [portable field report](../results/cylinder-moments/cylinder-inventory.html)
uses the straight-edge viewer. Its three rows are single-output Warp calls
for one uncapped cylinder and one query. The axes are signed gap
$(d-R)/h$ and cylinder radius $R/h$. The dense grid uses 256 radii and
513 gaps. Gray cells would place the query at negative axis distance.
The Maple comparison samples ordinary cuts, near and far tangencies,
the axis, thin cylinders, and the largest FP32–FP64 disagreement on
each device. The dense disagreement and sampled reference error have
separate controls. [Geometric operators](../scripts/cylinder_moments/surface.py)
· [Volume operator](../scripts/cylinder_moments/volume.py)

| Numerical capability | Coverage | Largest sampled FP32 error as a percentage of peak, across CPU and CUDA |
| --- | --- | ---: |
| Side area | Arbitrary offset, unweighted | 0.000031% |
| Integrated outward normal | Arbitrary offset, constant pressure on the side | 0.000061% |
| Support overlap volume | Arbitrary offset, unweighted | 0.000052% |
| Kernel-weighted occupancy | On the axis, seven kernels | 0.00548% |
| Direct Laplacian | On the axis, seven kernels | 0.0434% |
| Wendland2 radial gradient | Whole ring inside support, including far tangency | 0.00395% of the planar peak on CPU and 0.00374% on CUDA (Maple at the stress extrema) |
| Wendland2 radial gradient | Support-clipped arc, geometric assembly with shifted $F_3$ supplied offline | 0.0000283% of the planar peak; complete device evaluation remains open |

The first three rows use their own FP64 grid peak. The two axis rows
use each kernel's own sampled Maple peak at unit support. All five
returned finite values at the measured points. Thin and grazing volume
intersections can still return zero or a small negative value, and
the axial sweep includes small occupancy overshoots and Laplacian
sign reversals near the rim. For the geometric rows, Maple also checks
$\partial_R V=A$ and $-\partial_d V=N$ on whole and partial rings.
The kernel-weighted checks independently integrate 3D bulk shells.
The whole-ring gradient runs from geometry alone and can still have the
wrong sign at grazing. On a clipped arc, the former logarithmic split
gave 3,465% of planar peak error on CUDA at radius 16 and gap 0.75.
The new direct expression has one bounded special-function factor. The
[gradient report](../results/cylinder-gradient/cylinder-gradient.html)
distinguishes the measured whole-ring operation and the partial clipped
calculation with the supplied factor. [Coaxial sweep and timing](../results/cylinder-axis/README.md)
· [Off-axis gradient study](derivations/cylinder-wendland2-gradient.md)

Run these from the checkout root in the Warp environment. Both devices
are needed to select the combined reference extrema.

```bash
for precision in float32 float64; do
  export warpSPHCore_PRECISION="$precision"
  python scripts/check_cylinder_axis.py reference --output "results/cylinder-axis/reference-$precision"
  for device in cpu cuda:0; do
    python scripts/check_cylinder_geometry.py measure --device "$device"
    python scripts/check_cylinder_axis.py measure --device "$device" \
      --reference "results/cylinder-axis/reference-$precision/reference.csv"
  done
  python scripts/check_cylinder_axis.py bench --device cuda:0
done
python scripts/check_cylinder_geometry.py reference
python scripts/check_cylinder_geometry.py reference --volume
python scripts/cylinder_inventory_report.py
```

### Reproducing the off-axis cylinder gradient

The viewer compares all 4,000 whole-ring cells with the real elliptic
endpoint reference. Three independent positive volume integrals check that
reference, including the point at which Maple's direct complex continuation
differs most ($3.25\times10^{-12}$ at $R/h=1/4$, $d/h=7/256$).
The viewer retains the direct Maple values as a separate comparison.
On clipped arcs, 247 overlapping Maple values agree after rounding to
binary64. All 123,392 clipped reference cells also satisfy the elementary
enclosure. The report gives end-to-end timings for the whole-ring gradient.

```bash
set -o pipefail
mkdir -p results/cylinder-gradient results/cylinder-gradient-appell
bash maple/verify_scripts.sh cylinder_gradient_appell > results/cylinder-gradient-appell/maple.log
bash maple/verify_scripts.sh cylinder_gradient_bounds
bash maple/verify_scripts.sh cylinder_gradient_field > results/cylinder-gradient/direct-maple.log
python scripts/cylinder_whole_reference.py
python scripts/cylinder_gradient_reference.py
python scripts/cylinder_gradient_reference.py --verify
for precision in float32 float64; do
  export warpSPHCore_PRECISION="$precision"
  for device in cpu cuda:0; do
    python scripts/check_cylinder_gradient_clipped.py --device "$device"
    python scripts/check_cylinder_gradient_whole.py --device "$device" --maple
  done
done
python scripts/cylinder_gradient_report.py
python scripts/cylinder_inventory_report.py
```

The [fixed-gap comparison figure](../results/cylinder-gradient/clipped-gradient.png)
also uses the archived CUDA logarithmic-split controls. Generate them
with the [earlier split check](derivations/cylinder-wendland2-gradient.md)
and run `python scripts/plot_cylinder_gradient.py`.


### Solid capped-cylinder capability report

For the three K₇-based solid operators, run the all-kernel physical controls and the existing Wendland2 radius sweep first. From the checkout root, in the Warp environment with Maple on the path, use

```sh
mkdir -p results/capped-solid results/capped-wendland2 results/capped-weighted-side
maple -q maple/capped_wendland2_reference.mpl > results/capped-wendland2/maple.log
python scripts/check_capped_wendland2.py reference
maple -q maple/capped_weighted_side.mpl > results/capped-weighted-side/maple.log
python scripts/check_capped_weighted_side.py reference
maple -q maple/capped_solid_controls.mpl > results/capped-solid/maple.log
python scripts/check_capped_solid.py reference
for precision in float32 float64; do
    warpSPHCore_PRECISION="$precision" python scripts/check_capped_solid.py measure --device cpu
    warpSPHCore_PRECISION="$precision" python scripts/check_capped_solid.py measure --device cuda:0
done
python scripts/capped_cylinder_capability_report.py
```

All kernels have full-solid Maple controls on a whole rim, far tangency, a mixed cap and a larger clipped cylinder. Wendland2 also has near-wall, near-axis, thin same-side slab and fixed-gap radius controls through $R/h=128$. The CUDA batch repeats a common pool selected from the meridional chart by geometry alone. Each call returns one physical scalar. See [the reduction](derivations/capped-cylinder-side-period.md#physical-operators-from-the-seed).

Open the [standalone HTML](../results/capped-cylinder/capped-cylinder-capabilities.html) for FP32/FP64 Warp fields on CPU and CUDA, signed Maple controls, CUDA throughput, and the separate offline values for the mixed off-axis solid. Run `python scripts/capped_cylinder_capability_report.py` after generating the measurements. The report bundles its fields, controls and reference values. An error percentage divides by the largest absolute reference of the same term and kernel on the indicated samples.

The full bulk comparison uses one solid with its query displaced from the axis and a cap inside support. Its 66 independent Cartesian moments per kernel share the same geometry. The coaxial and meridional Warp sweeps explore different families of geometries. The oblique cone has separate controls for a reflected axis, a complementary aperture and five known volumes. Consumer qualification remains a separate step. [Bulk reference](derivations/capped-flux-euler-export.md) · [Lateral trace](derivations/capped-side-euler.md) · [Pressure plane](derivations/capped-cylinder-cuts.md) · [Oblique cone](derivations/capped-oblique-cone.md)

### Solid capped cylinder on its axis

The [capped-cylinder report](../results/capped-cylinder/capped-cylinder.html)
compares occupancy and axial query gradient to Maple at every point of a
radius–axial position grid. The cylinder length is $1.25h$. Each of seven
kernels has 8,569 chart positions and seven additional controls for radius,
length and support tangency. The peak for a percentage is the largest
absolute Maple value of that same kernel and term on the chart.

| Term | Worst CPU FP32 error / peak | Worst CUDA FP32 error / peak |
| --- | ---: | ---: |
| Occupancy | 0.00564% | 0.00450% |
| Axial gradient | 0.00341% | 0.00364% |

All four maxima are Wendland6. At $R/h=1/4096$ and cap heights $-1/8,3/4$,
the Wendland6 CUDA FP32 occupancy is $-1.43\times10^{-5}$ against
$4.89\times10^{-7}$ from Maple. Cancellation between the two radial
endpoints can exceed the local mass for thin cylinders.
The viewer includes every single-output timing, both precision modes and
per-entry GPU resources. Each term dispatches the radial kernel by its Core
identifier. This measures coaxial numerical functions. The meridional slice below extends the axial gradient to offset queries.

Run from the checkout root in the Warp environment with local Maple and CUDA.
Put the CUDA toolkit's `ptxas` on `PATH` to reproduce the offline spill counts.

```bash
mkdir -p results/capped-cylinder
bash maple/verify_scripts.sh capped_cylinder_axis > results/capped-cylinder/maple.log
for precision in float32 float64; do
  export warpSPHCore_PRECISION="$precision"
  python scripts/check_capped_cylinder.py --device cpu
  python scripts/check_capped_cylinder.py --device cuda:0
done
python scripts/capped_cylinder_report.py
```


### Solid capped cylinder through the rim

The [meridional field report](../results/capped-cylinder-rim/capped-cylinder-rim.html)
shows the upper cap's positive surface trace $hC$ and the signed axial query
gradient $hG_z$. In support units the cylinder radius is $3/4$, its caps lie at
$\pm5/8$, and the chart spans both cap planes and the radial rim. Each scalar
has 5,145 Maple comparisons per kernel, precision and device. The eleven
additional configurations include a short cylinder, offsets on either side
of $d=R$ and radii up to $2048h$. The Maple controls compare the zero-height
trace to the independent 2D disc occupancy with the 3D normalization. At a
nonzero height they compare the derivative with respect to radius to the
weighted line integral on the rim for every kernel.

| Single output | CPU FP32 max error / peak | CUDA FP32 max error / peak | CUDA FP32 M/s | CUDA FP64 M/s |
| --- | ---: | ---: | ---: | ---: |
| Upper cap trace | 0.00282% | 0.00217% | 192–796 | 6.57–24.2 |
| Axial gradient | 0.00282% | 0.00217% | 105–403 | 3.69–11.9 |

Each row uses its own kernel's peak absolute Maple field as the denominator.
The largest errors are Wendland6 on the axis. At grazing a positive trace
can acquire the wrong sign. The largest negative FP32 CUDA trace is
approximately $-1.08\times10^{-5}$ at $d/h=1$, $z/h=-9/32$, against
$2.52\times10^{-10}$ from Maple. GPU timings use a batch of
1,048,576 randomized upper-cap contacts, with both compared operations
measured on identical inputs. The FP64 entries each reach 255 registers and
have offline compiler spills. The resource table gives per-entry local bytes
and spills. Hardware spill traffic was unmeasured.

CPU rates in M interactions/s were 0.057–0.105 (FP32) and 0.035–0.067
(FP64) for the surface trace, and 0.032–0.080 and 0.022–0.051 for the
gradient. To isolate the sub-million CPU rates, the driver times the same
B7 cap heights wholly inside the disc and on the rim. FP32 falls from
6.24 to 0.030 M/s when the clipped elliptic moments are required.
[Exact cap reduction](derivations/capped-cylinder-and-one-sided-moments.md#off-axis-cap-trace-and-axial-gradient)

```bash
mkdir -p results/capped-cylinder-rim
bash maple/verify_scripts.sh capped_cylinder_rim > results/capped-cylinder-rim/maple.log
bash maple/verify_scripts.sh capped_cylinder_rim_controls > results/capped-cylinder-rim/trace-controls.log
for precision in float32 float64; do
  export warpSPHCore_PRECISION="$precision"
  python scripts/check_capped_cylinder_rim.py --device cpu --bench
  python scripts/check_capped_cylinder_rim.py --device cuda:0 --bench
done
python scripts/capped_cylinder_report.py --rim
```
