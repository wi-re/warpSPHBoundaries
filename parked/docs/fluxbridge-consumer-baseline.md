# Constant-triangle consumer baseline

This is a measured implementation/comparison milestone, **not blanket triangle
or solver acceptance**. The chain covers C2/C4/C6 constant fields, P0/P0 point
materials and the explicit triangle fluid actions in warpSPH. Higher-degree,
affine, cubic and framed material consumers keep their existing canonical Warp
paths. The polynomial FieldEvaluator snapshot/cache interface is retained;
live constant callers use Evaluator.bind_device and interpolate_device.

All rates below are **million live query–triangle adjacency interactions/s**,
including guards, requested contractions and reductions. The denominator counts
checked search candidates, including zero-overlap candidates; it excludes empty
queries, scalar components and recurrence steps. CPU is Warp CPU, not native
multicore. CUDA is an RTX PRO 6000 Blackwell; GPU access was shared. Five samples,
CUDA event medians / CPU wall medians, original per-particle masses. JIT,
diagnostic upload and readback are outside warmed rates.

The concentrated fixture has three clipped triangles, two bodies and a disjoint
third query: CPU 3,072 queries / 6,144 interactions; CUDA 786,432 / 1,572,864.
CUDA scaling uses 12,288 / 196,608 / 786,432 queries. Morris rows use a distributed
eight-triangle faceted patch per four queries: CPU 128 patches; CUDA 16,384
patches / 65,536 queries, with 128 / 2,048 / 16,384-patch scaling. These are stated
consumer workloads, distinct from the contained-triangle raw-primitive fixture.
The concentrated fixture repeats three query positions, producing a maximum
524,288 particles/cell. It measures analytic/load behavior, not realistic SPH
search occupancy. The [separate search comparison](fluxbridge-search-cost.md)
isolates this artifact and measures spaced fluid lattices, large/tessellated
walls, inclined solids and cell-width changes. Preserve these timings as stated
workload costs; do not interpret them as production fluid-search throughput.
Pressure uses normal_pressure=False; mirror viscosity uses approach_only=False.
The RHS supplies varying gravity and body acceleration. Other boolean policies
have independent fixture coverage, not a complete cost cross-product here.

† Below one million/s is suspicious. CPU slow rows combine serial analytic work
and launch/update overhead; CPU tuning remains deferred to native multicore.
CUDA sub-million rows occur only at the 512-query distributed size; they combine
launch cost, limited parallelism and local analytic work. They are latency
evidence, not GPU-throughput references; stage costs are in the archive.
Compute-bound FP64 must be interpreted against the device's 1/64 scalar peak;
integer/search, memory and atomic-dominated actions do not have that ratio.

## Current warmed consumer rates

The tables describe the concentrated acceptance fixture except for the labelled
Morris workload. Wide-body load qualification failures are listed separately
below; a rate alone does not qualify those cells.

### Wendland C2

| Consumer | CPU FP32 | CPU FP64 | CUDA FP32 | CUDA FP64 |
|---|---:|---:|---:|---:|
| Kernel scalar | 1.386 | 5.982 | 2,254.059 | 484.576 |
| Value + gradient + Hessian | 0.664† | 0.627† | 951.157 | 30.251 |
| Constant-field value | 1.379 | 5.835 | 2,228.105 | 476.982 |
| Constant-field gradient | 2.440 | 1.351 | 3,118.782 | 61.156 |
| Constant-field Hessian | 2.278 | 1.422 | 1,738.232 | 66.191 |
| Coefficient loads | 0.709† | 3.277 | 1,513.860 | 307.947 |
| Field value + coefficient loads | 0.468† | 2.098 | 1,020.344 | 191.542 |
| Resistance force/reaction/power | 0.695† | 3.007 | 1,085.968 | 265.022 |
| Resistance + A/b + response + body force | 0.458† | 1.891 | 781.505 | 169.169 |
| Summation density | 1.392 | 5.924 | 2,398.712 | 498.757 |
| Continuity | 2.433 | 1.346 | 3,155.827 | 63.722 |
| Pressure force/element/body loads | 0.203† | 0.245† | 50.700 | 13.758 |
| Mirror-viscosity force/loads | 0.780† | 0.487† | 170.209 | 24.915 |
| Consistency inverse/eigenvalue | 0.764† | 0.920† | 1,029.469 | 49.841 |
| Cone cover axis | 4.346 | 1.738 | 4,499.863 | 82.447 |
| Surface detector | 2.578 | 1.280 | 2,731.425 | 64.788 |
| Raw shift gradient | 2.472 | 1.360 | 3,492.397 | 63.801 |
| Tensile shift gradient | 0.119† | 0.101† | 101.518 | 10.440 |
| Concentration gradient | 2.473 | 1.358 | 3,534.081 | 63.779 |
| Characteristic speed | 2.273 | 1.288 | 2,799.886 | 61.021 |
| Sector area | 11.526 | 9.743 | 6,711.087 | 826.821 |
| Directional support | 14.602 | 14.080 | 6,956.128 | 1,886.037 |
| Complete supplied-fluid RHS | 0.151† | 0.147† | 44.460 | 8.135 |
| Morris no-slip force/loads | 0.165† | 0.380† | 300.409 | 28.561 |
| Rotating Morris force/loads | 0.165† | 0.380† | 297.194 | 28.520 |

### Wendland C4

| Consumer | CPU FP32 | CPU FP64 | CUDA FP32 | CUDA FP64 |
|---|---:|---:|---:|---:|
| Kernel scalar | 0.956† | 5.672 | 1,658.244 | 429.853 |
| Value + gradient + Hessian | 0.469† | 0.465† | 692.369 | 22.249 |
| Constant-field value | 0.951† | 5.562 | 1,648.566 | 423.414 |
| Constant-field gradient | 1.726 | 1.092 | 2,525.018 | 40.246 |
| Constant-field Hessian | 1.736 | 1.219 | 1,415.628 | 51.893 |
| Coefficient loads | 0.482† | 3.096 | 1,071.807 | 273.058 |
| Field value + coefficient loads | 0.320† | 1.993 | 713.661 | 169.553 |
| Resistance force/reaction/power | 0.475† | 2.848 | 741.749 | 235.906 |
| Resistance + A/b + response + body force | 0.314† | 1.809 | 535.005 | 150.608 |
| Summation density | 0.955† | 5.648 | 1,607.851 | 441.979 |
| Continuity | 1.721 | 1.092 | 2,390.313 | 43.895 |
| Pressure force/element/body loads | 0.107† | 0.195† | 25.569 | 9.876 |
| Mirror-viscosity force/loads | 0.594† | 0.419† | 125.357 | 19.977 |
| Consistency inverse/eigenvalue | 0.523† | 0.730† | 700.890 | 33.189 |
| Cone cover axis | 4.341 | 1.739 | 4,561.247 | 82.207 |
| Surface detector | 2.588 | 1.283 | 2,744.082 | 64.613 |
| Raw shift gradient | 1.745 | 1.097 | 2,635.213 | 43.891 |
| Tensile shift gradient | 0.095† | 0.085† | 76.150 | 6.076 |
| Concentration gradient | 1.747 | 1.094 | 2,628.028 | 43.875 |
| Characteristic speed | 1.644 | 1.054 | 2,177.083 | 41.654 |
| Sector area | 11.493 | 9.713 | 6,842.823 | 827.614 |
| Directional support | 14.628 | 13.971 | 7,215.502 | 1,890.389 |
| Complete supplied-fluid RHS | 0.086† | 0.119† | 25.444 | 5.979 |
| Morris no-slip force/loads | 0.107† | 0.366† | 222.930 | 26.700 |
| Rotating Morris force/loads | 0.107† | 0.366† | 219.290 | 26.669 |

### Wendland C6

| Consumer | CPU FP32 | CPU FP64 | CUDA FP32 | CUDA FP64 |
|---|---:|---:|---:|---:|
| Kernel scalar | 0.693† | 5.471 | 1,169.757 | 387.042 |
| Value + gradient + Hessian | 0.355† | 0.419† | 459.171 | 15.677 |
| Constant-field value | 0.692† | 5.318 | 1,155.919 | 381.731 |
| Constant-field gradient | 1.516 | 0.829† | 1,965.058 | 28.788 |
| Constant-field Hessian | 1.465 | 0.972† | 950.366 | 34.997 |
| Coefficient loads | 0.350† | 2.958 | 751.813 | 245.386 |
| Field value + coefficient loads | 0.232† | 1.901 | 492.470 | 152.068 |
| Resistance force/reaction/power | 0.346† | 2.724 | 470.624 | 212.931 |
| Resistance + A/b + response + body force | 0.229† | 1.734 | 344.752 | 135.634 |
| Summation density | 0.693† | 5.425 | 1,100.730 | 397.853 |
| Continuity | 1.516 | 0.830† | 1,805.466 | 31.539 |
| Pressure force/element/body loads | 0.107† | 0.152† | 20.362 | 7.313 |
| Mirror-viscosity force/loads | 0.496† | 0.332† | 79.064 | 13.526 |
| Consistency inverse/eigenvalue | 0.409† | 0.586† | 509.210 | 24.011 |
| Cone cover axis | 4.329 | 1.740 | 4,513.499 | 82.205 |
| Surface detector | 2.574 | 1.281 | 2,728.544 | 64.568 |
| Raw shift gradient | 1.535 | 0.836† | 1,900.476 | 31.602 |
| Tensile shift gradient | 0.062† | 0.067† | 49.732 | 4.124 |
| Concentration gradient | 1.535 | 0.837† | 1,914.913 | 31.600 |
| Characteristic speed | 1.455 | 0.810† | 2,013.931 | 29.915 |
| Sector area | 11.483 | 9.756 | 6,720.263 | 825.044 |
| Directional support | 14.644 | 14.150 | 7,131.747 | 1,879.186 |
| Complete supplied-fluid RHS | 0.083† | 0.093† | 18.673 | 4.317 |
| Morris no-slip force/loads | 0.080† | 0.352† | 151.318 | 25.079 |
| Rotating Morris force/loads | 0.080† | 0.352† | 148.859 | 25.044 |

## Distributed workload comparison

These rates use the largest distributed fixture (CPU 512 queries; CUDA 65,536).
They complement the concentrated tables above. **!** marks a failed body-couple
output at that size; performance is recorded without accepting its accuracy.

| Kernel | Consumer | CPU FP32 | CPU FP64 | CUDA FP32 | CUDA FP64 |
|---|---|---:|---:|---:|---:|
| C2 | Resistance force/reaction/power | 0.811† | 2.589 | 1,246.975 | 359.716 |
| C2 | Resistance + A/b + response + body force | 0.534† | 1.670 | 787.503 | 186.755 |
| C2 | Pressure force/element/body loads | 0.093† | 0.113† | 51.088 **!** | 7.994 |
| C2 | Mirror-viscosity force/loads | 0.916† | 0.603† | 183.683 **!** | 21.060 |
| C2 | Complete supplied-fluid RHS | 0.075† | 0.084† | 34.276 **!** | 5.283 |
| C2 | Tensile shift gradient | 0.098† | 0.088† | 79.035 | 8.084 |
| C4 | Resistance force/reaction/power | 0.508† | 2.484 | 920.708 | 340.051 |
| C4 | Resistance + A/b + response + body force | 0.337† | 1.607 | 568.968 | 173.660 |
| C4 | Pressure force/element/body loads | 0.048† | 0.089† | 36.148 **!** | 6.193 |
| C4 | Mirror-viscosity force/loads | 0.709† | 0.519† | 132.060 | 17.033 |
| C4 | Complete supplied-fluid RHS | 0.040† | 0.067† | 14.477 **!** | 3.963 |
| C4 | Tensile shift gradient | 0.071† | 0.071† | 57.753 | 5.062 |
| C6 | Resistance force/reaction/power | 0.376† | 2.361 | 803.019 | 321.949 |
| C6 | Resistance + A/b + response + body force | 0.250† | 1.529 | 426.056 | 161.702 |
| C6 | Pressure force/element/body loads | 0.048† | 0.074† | 35.284 **!** | 4.858 **!** |
| C6 | Mirror-viscosity force/loads | 0.593† | 0.424† | 83.729 | 12.461 |
| C6 | Complete supplied-fluid RHS | 0.039† | 0.054† | 12.170 **!** | 2.969 |
| C6 | Tensile shift gradient | 0.040† | 0.053† | 38.681 | 2.845 |

## Complete producer/search-to-output costs

The measured producer is Core's typed device hash update plus the actual
consumer adjacency updates. Cached transpose refreshes only integrate/translate;
forward-plus-load actions refresh their requested forward results too. These
whole actions run under allocation/readback/cast/host-numerics denial.
Diagnostic fixture construction is not called device preparation.

| C2 consumer, largest CUDA fixture | Warm FP32 | Whole FP32 | Warm FP64 | Whole FP64 |
|---|---:|---:|---:|---:|
| Constant-field value | 2,228.105 | 66.953 | 476.982 | 20.334 |
| Coefficient loads | 1,513.860 | 66.094 | 307.947 | 19.862 |
| Field value + coefficient loads | 1,020.344 | 64.622 | 191.542 | 19.113 |
| Resistance force/reaction/power | 1,085.968 | 64.724 | 265.022 | 19.642 |
| Resistance + A/b + response + body force | 781.505 | 63.332 | 169.169 | 18.856 |
| Pressure force/element/body loads | 50.700 | 29.343 | 13.758 | 8.353 |
| Mirror-viscosity force/loads | 170.209 | 49.282 | 24.915 | 11.476 |
| Complete supplied-fluid RHS | 44.460 | 27.222 | 8.135 | 5.878 |

The fast scalar/field kernels retain billion-interaction rates. Hash/search
updates dominate their complete moving-query chain. Pressure and the combined
RHS include the expensive physical load bundles, not just kernel integration.

## Matched existing-path comparisons

The control is the exact pre-change canonical Warp source, not a retired/native
backend. Both paths consume identical saved inputs and verified adjacency.
Numbers use the largest C2 CUDA fixture. Cached transpose is a prepared-weight
contraction; its complete refresh cost is reported above.

| Consumer | Existing FP32 | Direct FP32 | Existing FP64 | Direct FP64 |
|---|---:|---:|---:|---:|
| Constant-field value | 381.642 | 2,228.105 | 31.918 | 476.982 |
| Constant-field gradient | 291.904 | 3,118.782 | 23.826 | 61.156 |
| Constant-field Hessian | 182.237 | 1,738.232 | 15.731 | 66.191 |
| Coefficient loads | 19.553 | 1,513.860 | 8.437 | 307.947 |
| Field value + coefficient loads | 19.071 | 1,020.344 | 5.889 | 191.542 |
| Resistance force/reaction/power | 35.053 | 1,085.968 | 9.818 | 265.022 |

CPU cached-transpose reuse can be faster than local recomputation; for C2 FP32
its existing/direct rates are 32.652 / 0.709† M/s. This is an explicit cache/storage tradeoff, not evidence for a default
large analytic pack. The complete forward/refresh comparison is separate.

The old compact A/b-to-response chain fails preparation because it lacks the
collected plan required by its compact constructor. Those 48 control cells
remain unavailable; no speedup is assigned. The current P0 chain works. Twenty
other concentrated control cells fail independent accuracy. Failed control rates
describe the historical implementation. The current FieldEvaluator passes
all 16 corresponding C6 FP32 cases after adopting local weights. The other
four failures belong to the old material control, repaired by the P0 default.
There is no matched previous solver-closure implementation for every new fluid
row, so those rows establish baselines rather than backend speedups.

## Compact square rigid coupling

The coupling accuracy fixture is a uniform unit square of mass 1.5 and planar
inertia 0.25. Two triangles share its diagonal. A patch of 27 fluid particles
loads its upper right face and corner with positive pressure and mirror viscosity.
The initial square is at rest. The particle spacing is 1/16 and the support
is three spacings. Off-centre loading gives a measurable angular acceleration
for each profile: 0.59175 (C2), 0.64513 (C4), and 0.69482 (C6).

The solver applies the two physical loads and advances one rigid step. An
independent reference integrates the kernel and its normal derivative over the
four exterior faces. It computes the reaction torque about the square's centre
of mass and the angular acceleration from the square's inertia. The 96- and
160-point references agree within 1e-13 absolute plus 1e-13 relative. The
test also checks linear acceleration and orientation.

Worst scaled errors across the three kernels are below. The torque columns
include both standalone and full RHS calls. The final column compares the sum
of both body torques against the moment of the rounded total particle acceleration.
All twelve device/precision/kernel cases pass the existing 1e-5 and 1e-10
budgets. This qualifies the off-centre one-step square response.

| Device | Precision | Pressure torque | Viscous torque | Angular acceleration | Combined-acceleration diagnostic |
|---|---|---:|---:|---:|
| CPU | FP32 | 2e-08 | 1.33e-08 | 8.23e-08 | 4.79e-09 |
| CPU | FP64 | 2.57e-16 | 2.42e-16 | 1.24e-15 | 2.39e-17 |
| CUDA | FP32 | 2e-08 | 1.33e-08 | 8.23e-08 | 4.79e-09 |
| CUDA | FP64 | 2.57e-16 | 2.42e-16 | 1.24e-15 | 0 |

The 16,384 disconnected patches of the distributed performance fixture use
one common centre. Its pressure torque errors remain visible as conditioning
diagnostics. They do not gate the compact-square result.
[Regression](../../warpSPH/tests/fluxbridge/test_square_coupling.py) ·
[Per-kernel measurements and sources](../../warpSPHDevelopment/curvatureBoundaries/results/square-rigid-coupling-20261123/README.md)

### Moving periodic hit replay

The validation driver supplies the selected contact velocity and normal to
warpSPH's `mirrorViscousAcceleration`. One translating strip and one
rotating square share the periodic particle grid. Two query supports overlap
both solids. The nearest-body result selects one surface and its matching
velocity. Pressure and mirror reactions in the replay are assembled
independently for each solid and loaded into warpSPH's `advanceBodies` with
the connected-square particle-lever convention.

The CPU and CUDA replays agree with independent world boundary integrals for slip
acceleration, local relative work, both owners' loads and the square's
integrated translation and rotation. The largest scaled mirror-force errors
are `3.31e−7` FP32 and `4.20e−15` FP64. The moment of the separately rounded
combined acceleration differs from the sum of component torques by at most
`1.87e−9` FP32 and `6.94e−18` FP64.

For the rotating square, viscous reaction work evaluated at the hit differs
from rigid work computed using the particle-lever torque by
`9.81945e−3` in both precisions. With hit `p`, particle position `q` and
reaction `F`, that work difference is `ω Σ (p−q) × F`. A work-conjugate moving solver requires a
choice of reaction lever and treatment of the resulting angular momentum
balance. This is a downstream modelling decision. The measured work difference
persists at both precisions, and the independently integrated component forces
and torques pass under the stated application points. The direct triangle
`BoundaryActions` currently accepts one constant
velocity per triangle in its unframed assembly. The replay qualifies the
called local mirror law and rigid stage. The delta-SPH Morris no-slip
complement couples independently moving triangle bodies on one search,
including compact periodic motion. Its coupled stage checks use the same
periodic source-image lever for torque and the rigid point velocity.
[Coupled stage and trajectory checks](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-rigid-body-set-20261127/README.md)
[Replay driver](../scripts/bench/fluxbridge_moving_contact.py) ·
[Numerical results and sources](../../warpSPHDevelopment/curvatureBoundaries/results/contact-polygon-primal-20261123/README.md)

## Accuracy and explicit qualification limits

The snapshot-field replay used the original C6 FP32 inputs and independent
references. Rates below are warmed action millions of interactions/s at
786,432 queries and 1,572,864 interactions on a shared RTX PRO 6000 Blackwell.
Errors are maxima over the CPU workload and all three CUDA sizes.

| Snapshot action | Prior error | Current error | Prior CUDA M/s | Current CUDA M/s | Current CUDA M/s including hash and query updates |
|---|---:|---:|---:|---:|---:|
| Gradient | 1.87e-5 | 2.46e-7 | 238 | 1,223 | 33.9 |
| Hessian | 3.48e-5 | 2.28e-7 | 142 | 349 | 21.8 |
| Cached coefficient loads | 2.15e-5 | 1.97e-6 | 19.6 | 1,358 | 58.5 |
| Value and coefficient loads | 2.15e-5 | 1.97e-6 | 18.9 | 685 | 57.8 |

The original cached transpose assigned six threads to three elements and two
components. The current cached P0 CUDA kernel gives each output one 256-thread
block when the pair capacity per element reaches 256. Threads walk disjoint
parts of the reverse adjacency and reduce to one writer in a fixed order.
Retained bytes and launch count are unchanged. The FP64 large-batch rates are
1,064 M/s for coefficient loads and 294 M/s for the combined action. The
cached sum reads weights; the combined action also evaluates analytic integrals.
The snapshot gradient and Hessian benchmark builds one FieldEvaluator per
derivative axis, with two and three separate adjacency updates respectively.
This is a cost of that benchmarked API composition. The warpSPH triangle action
binding borrows its batch's adjacency, and its solver source does not construct
a FieldEvaluator per axis.
Particle-spaced wall search has a [separate baseline](fluxbridge-search-cost.md).
[Snapshot field accuracy](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-field-snapshot-20261123/README.md) ·
[CPU/CUDA cached reduction, accuracy and resources](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-cached-load-reduction-20261123/README.md)

For two failing distributed pressure loads, recomputing the torque in high
precision from the saved particle forces reproduced the error to within
3.00e-10 (C2, 8,192 queries) and 1.98e-9 (C6, 65,536 queries). The large
levers amplify errors already present in the FP32 forces. Even independently
rounding the reference forces to FP32 gives a scaled torque error of 1.21e-4
in the larger case. Both cells remain unqualified.
[Force and torque decomposition](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-pressure-couple-decomposition-20261123/README.md)

The separately published FP32 conservation check compares a body's torque
with the moment of the particle forces actually returned to the solver.
All seven original standalone pressure failures and the original standalone viscosity
failure pass that check on the archived outputs (the FP64
pressure case also passes at 1e-10). The combined delta+ RHS returns acceleration
and separate pressure and viscosity body loads. With its zero fluid-only RHS,
the sum of the two body torques can be compared to the moment of mass times
the returned acceleration. Two cases at 8,192 queries pass. At 65,536 queries
the original FP32 errors were 6.40e-4 for C2, 1.56e-4 for C4 and 2.58e-4
for C6. [Both checks on each saved output](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-pressure-couple-decomposition-20261123/actual-warp-cpu/README.md)

The revised single-body FP32 RHS folds pressure group sums in a fixed order.
It temporarily uses four scalars per worker in the final density-rate buffer
before the particle kernel writes every rate. On the C2 large case this
borrows 2 KiB and adds one launch. All nine pressure components now agree
with the moment of their returned forces within 1e-5. Against the moment
of the combined acceleration, after this reduction change alone the three 65,536-query errors were
3.89e-5 (C2), 3.06e-5 (C4) and 2.71e-5 (C6), all above budget. Converting
each component to force and rounding the sum of the accelerations each
contribute measurable error on C2. Of the nine independent analytic checks,
four pass before and after. C4 at 65,536 queries now passes and C2 at 8,192
queries now fails (1.32e-5). The old C2 pressure sum at that size passed
only one of twelve repeated launches on identical inputs. Median complete
C2 throughput at 65,536 queries was 33.88 M/s before and 33.80 M/s after.
[Nine production comparisons](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-pressure-couple-decomposition-20261123/production-pressure-reduction/README.md) ·
[C2 rounding decomposition](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-pressure-couple-decomposition-20261123/fused-c2/README.md)

Two replays of the saved FP32 component accelerations tested whether forming
the force before adding components would repair the three large combined
results. At 65,536 queries, adding the two rounded forces and dividing by
mass gives scaled errors 7.89e-5 / 1.37e-5 / 2.60e-5 for C2/C4/C6.
Converting each force back to acceleration before addition gives 3.88e-5 /
6.66e-6 / 2.60e-5. Neither order repairs all three. With the saved particles
held fixed, the allowed intervals for analytic components, returned components
and the aggregate torque have no common solution in five of nine cases. The
returned-component and aggregate intervals alone overlap in all nine. Use physical pressure
and viscosity as the rigid-body loads. Retain combined-acceleration torque as a
diagnostic of rounding. In warpSPH, `bindRigidBodyLoads(bodies, storage)`
connects each body to a view of caller-owned `[2, bodies, 3]` storage at setup.
Pass its two returned planes to the explicit RHS and supply each body's current
world centre. The rigid integrator applies the two loads. Tests check linear
and angular velocity and pose with one or two bodies whose supports overlap.
Disabled and uniform gravity use no particle-sized rigid-stage gravity field.
The regular distributed validation driver records each applied torque and the
moment of the rounded particle output alongside the independent analytic errors.
[Solver binding and report replay](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-pressure-couple-decomposition-20261123/acceleration-assembly/solver-binding/README.md)
[Rounding replay](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-pressure-couple-decomposition-20261123/acceleration-assembly/README.md)

On standalone C2 pressure, a positive-coefficient odd edge integral reduces
the 8,192-query CUDA torque error from 2.655e-5 to 2.013e-6. At 65,536 it
increases from 6.213e-4 to 7.754e-4. A Cartesian scalar line integral improves
the large CPU case from 3.146e-4 to 9.834e-5, still above budget. These
diagnostics give no basis for changing the production pressure primitive.
[Directional moment](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-pressure-couple-decomposition-20261123/c2-directional-edge/README.md) ·
[Gradient decomposition](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-pressure-couple-decomposition-20261123/c2-pressure-gradient/README.md)

Replacing just the scalar area with its correctly rounded independent value
puts the 8,192-query production CPU pressure torque within budget (8.98e-6).
At 65,536 it lowers the error to 3.72e-5. The existing collected area gives
4.98e-4 there. The production pressure algorithm therefore stays in place.
[Scalar area substitution with unchanged physical loads](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-pressure-couple-decomposition-20261123/c2-scalar-area/README.md)

A further feasibility check integrates each complete physical C2 pressure force
independently before its first FP32 rounding. At 65,536 queries, rounding
once per particle gives torque error 7.793e-5. Rounding once per interaction
and summing those forces in the reference gives 2.016e-5. Rounding that sum
to the particle output gives 1.847e-4. Computing a joint per-pair force
therefore does not by itself repair this fixture. For the once-rounded, ideal
particle force array, the analytic torque is −0.03191953 and the particle
moment is −0.03183911. Their 1e-5 acceptance intervals are disjoint.
This is a result for that specified FP32 array. All four tested orderings
pass at 8,192. These results depend on the given forces, lever arms and
rounding order. [Whole-force rounding check](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-pressure-couple-decomposition-20261123/acceleration-assembly/README.md)

The C2 mirror-viscosity repair integrates the factored radial derivative
on triangles entirely inside support. It uses the existing qualified clipped
and thin formulas elsewhere. The 65,536-particle standalone CUDA error fell
from 1.338e-5 to at most 5.434e-6 across 100 repeats. The largest fused viscous
error was 5.331e-6. At this size the new physical pressure and viscosity
loads agree with their respective returned force moments to 3.09e-9 and
4.44e-7. The discrepancy against the combined acceleration rose to 4.268e-5.

| Current FP32 CUDA test, 65,536 particles | C2 | C4 | C6 |
|---|---:|---:|---:|
| Physical pressure torque vs its returned force moment | 3.09e-9 | 3.85e-6 | 3.07e-6 |
| Physical pressure torque vs independent integral | 1.60e-4 | 7.27e-6 | 6.44e-4 |
| Sum of physical body torques vs moment of combined acceleration | 4.27e-5 | 3.06e-5 | 2.71e-5 |

All nine split pressure loads and all nine split viscous loads pass conservation
across the three sizes. Six of nine pass the combined-acceleration diagnostic.
Four of nine full FP32 distributed RHS cases meet the independent analytic gate.
The selected C2 mirror change adds no storage or launches. Complete warmed CUDA
rates in M interactions/s were 184.15 → 161.52 (distributed mirror), 34.12 →
33.24 (distributed RHS), 170.80 → 258.23 (concentrated mirror) and 44.42 →
48.57 (concentrated RHS). [Installed-source checks and matched costs](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-pressure-couple-decomposition-20261123/c2-mirror-laplacian/README.md)

Unchanged scaled budgets are 1e-5 FP32 / 1e-10 FP64. All 552 concentrated direct
timing cells pass full independent output checks. Distributed validation checks
144 further complete output cells using the actual rounded geometry and original
masses. The cumulative inventory passes **132 of 144**. The 12 failures below
are pressure torques. The latest change rechecked the affected C2 mirror and
RHS cases, retaining prior results for unaffected operators. The table gives
the recorded independent error for each current failure. Morris has separate
manufactured mesh/contact checks and complete-workload balance checks.

| Device / precision | Kernel | Queries | Output | Scaled error | Budget |
|---|---|---:|---|---:|---:|
| CUDA FP32 | C2 | 8,192 | Standalone pressure torque | 2.65514e-5 | 1e-5 |
| CUDA FP32 | C2 | 65,536 | Standalone pressure torque | 6.21293e-4 | 1e-5 |
| CUDA FP32 | C2 | 8,192 | Full RHS pressure torque | 1.31534e-5 | 1e-5 |
| CUDA FP32 | C2 | 65,536 | Full RHS pressure torque | 1.60014e-4 | 1e-5 |
| CUDA FP32 | C4 | 8,192 | Standalone pressure torque | 4.79226e-5 | 1e-5 |
| CUDA FP32 | C4 | 65,536 | Standalone pressure torque | 7.59517e-5 | 1e-5 |
| CUDA FP32 | C4 | 8,192 | Full RHS pressure torque | 4.37486e-5 | 1e-5 |
| CUDA FP32 | C6 | 8,192 | Standalone pressure torque | 1.03909e-4 | 1e-5 |
| CUDA FP32 | C6 | 65,536 | Standalone pressure torque | 3.31722e-3 | 1e-5 |
| CUDA FP32 | C6 | 8,192 | Full RHS pressure torque | 7.07879e-5 | 1e-5 |
| CUDA FP32 | C6 | 65,536 | Full RHS pressure torque | 6.44334e-4 | 1e-5 |
| CUDA FP64 | C6 | 65,536 | Standalone pressure torque | 1.37787e-10 | 1e-10 |

The largest distributed fixture is one disconnected body spanning roughly 256
units at support 0.6. Particle errors remain small while long-lever, cancelling
body sums expose this numerical limit. The comparison keeps the original
budgets and all 12 measured exceedances. Their role is to diagnose conditioning
of this common-centre torque. Compact-body coupling is judged on the connected
square. No automatic solver registration selects
this new explicit triangle closure. Existing fixed-polygon simulations are a
separate qualified domain.

C4 FP32's earlier concentrated couple failure is repaired by completing local
covariance components before pressure contraction and reusing final element
forces. The cheaper fused contraction remains for the other profiles. The
all-component trial cost C2 FP32 pressure 62.3 -> 37.4 M/s before selection;
final measured rates are above. The [derivation](derivations/fluxbridge-pressure-contraction.md)
records the real witness, rejected FMA/shared-output trials and the unchanged
budget. No additional global workspace was introduced.

## Storage and execution evidence

All 744 direct timing cells have zero analytic plans/moment/pair scratch and
zero warmed native allocations. CUDA pool high-water growth is zero. Outputs,
owned controls, query/search adjacency, scalar energy-reduction levels, bounded
body-reduction levels and
compiler storage remain real memory. Material preparation owns its adjacency;
multiple independently prepared consumers can duplicate that search state.
This is counted separately from analytic workspace.

For the largest C2 concentrated CUDA fixture, these are complete-action launch
counts and final output sizes. The retained increment is the driver's unique
buffer capacity above its existing fixture, including consumer-owned state and
outputs not already in that fixture; it is not an additional scratch figure.
Output and retained columns must not be added together.

| Consumer | Launches | Final outputs MiB FP32 / FP64 | Retained increment MiB FP32 / FP64 |
|---|---:|---:|---:|
| Constant-field value | 6 | 6 / 12 | 6 / 12 |
| Coefficient loads | 8 | <0.001 / <0.001 | 6 / 12 |
| Resistance + A/b + response + body force | 30 | 27 / 54 | 177.06 / 261.07 |
| Pressure force/element/body loads | 18 | 6 / 12 | 0 / 0 |
| Mirror-viscosity force/loads | 19 | 6 / 12 | 0 / 0 |
| Complete supplied-fluid RHS | 33 | 9 / 18 | 30 / 54 |

Pressure/mirror outputs already belong to the base fixture. The material chain
owns a separate adjacency and its requested per-query force/power/A/b/response
outputs. Core hash plus the primary adjacency update takes about 22.9 ms FP32 /
74.2 ms FP64 here. Setup/preparation times in the receipts can include JIT and
initial allocation; they are not isolated preparation-kernel timings. Per-stage
analytic/contraction/reduction timings are instrumented samples, separate from
the uninstrumented complete-action medians above. For C2 FP32 pressure, the
recorded query, element-load and body-load passes take approximately 1.47,
11.59 and 17.59 ms respectively: repeated load contractions, not the scalar
integral alone, dominate this consumer.

The compiler reports up to 255 registers and 248 local/stack bytes per thread
on the measured CUDA kernels. Small local return types are not proof of register
residency. Driver attributes/theoretical occupancy and per-stage event costs are
recorded; achieved occupancy and actual spill/load-store traffic are not measured.
No FP32/FP64 conversion instructions were found in the measured direct PTX.
Both action-only and complete-update execution deny host numerical work,
transfers, casts, synchronization and native allocation; diagnostics are explicit.

The new local slice does not port high-degree/affine/cubic/framed material
execution or other geometries. They retain their published canonical paths or
explicit rejection. Resident Wendland P0/P0 point materials integrate body
torque in frames and periodic tiles. The raw triangle C6 W^5 gradient
uses the tensile edge primitive. Weighted W^5 has its own qualification.
The supplied-contact Morris and normalized tensile consumers have distinct
contracts. Native and AD remain deferred. This comparison does not close A1.

The [external archive](../../warpSPHDevelopment/curvatureBoundaries/results/direct-consumer-chain-20261121T130615Z/README.md)
contains full cell tables, samples, work checks, failed controls, exact before/
after sources in both repositories, Core provenance and compiler artifacts.
Reproduce with warpSPH's `scripts/bench/fluxbridge_consumer_chain.py`,
`chain_accuracy.py` and `chain_distributed_accuracy.py`; runtime never imports
these independent numerical tools.
