# Triangle material execution and storage

The [current F5 operator baseline](fluxbridge-cost-stability.md) supersedes
historical cost/qualification status below. These source-pinned comparisons
remain evidence of their measured revisions; they do not expand current gaps.

`ResistanceMaterial` and `AffineResistanceMaterial` use the canonical analytic
Warp material pipeline. P0/P0 triangle point actions for cubic spline and Wendland C2/C4/C6
select [local constant contractions](fluxbridge-direct-triangles.md#constant-triangle-consumer-chain)
without retained moments, pair results or analytic workspace, including compact
A/b, body force and streams, on fixed and moving frames. Higher degrees and affine actions
retain their qualified bounded producer below. The default `precompute=False` consumes original controls and
recomputes their short products locally. `precompute=True` retains only the
centred-reference polynomial **D·us**, at its actual degree, in the compiled
material snapshot when required by the polynomial path. A constant skeleton uses
its original velocity to form slip before multiplying by D in both modes. Both modes use shared physical
contractions and deterministic reductions. No full polynomial product pack is
constructed by material compilation or action.

F5 is closed; [F6 execution/allocator acceptance](fluxbridge-execution.md) is now closed in the published domain. The comparison below is the earlier FP32
source checkpoint; current FP64 qualification/cost is in the baseline above. Prior FP64 receipts qualify their
pinned sources only. Native and AD work remain deferred.

## Inputs, physical model and outputs

For current 2D triangle areas, resistance D is a P0–P3 Bernstein tensor field;
skeleton velocity us and test functions are P0–P3 Lagrange fields. Controls are
owned selected-type Warp arrays matching the geometry/device. D must be finite,
symmetric and positive semidefinite. Point actions allow P0–P3 skeleton/test
bases. Affine actions require P1–P3 to reproduce position. Resident and streamed
point materials with a constant skeleton integrate body torque from P0–P3
Bernstein resistance for cubic spline and Wendland C2/C4/C6. Each call consumes
the current particle velocity and masses. [Body load inputs](fluxbridge-frontend.md)

At particle q, point fluid velocity is u; affine velocity is u+G(x−q). With
s=u_fluid−us, the model is a=−D s. The action returns fluid force, every nodal
reaction and dissipated power. Affine actions additionally return the supplied
gradient's physical load and RHS. These are primal quantities. Their work
identity is preserved by contracting all outputs against the same analytic
moments, not by independently assembling approximate products.

D has units T⁻¹, velocities L T⁻¹, forces M L T⁻², power M L² T⁻³ and the affine
gradient load M L² T⁻². The latter is conjugate to G (T⁻¹). Compact exports are
A=∫D W dx (T⁻¹) and b=∫D us W dx (L T⁻²); b excludes the affine-gradient
correction in the physical RHS. Kernel normalization and physical displacements
retain their existing units; bulk laws are not surface laws.

## Varying resistance with a constant skeleton velocity

For resistance degree p, let B_αᵖ be the Bernstein test of multi-index α and
let d_α = m D_α (u−us) be the solid traction control before multiplying by W.
For each vertex v_j the lever uses the product identity

\[
 B_α^p \lambda_j = \frac{α_j+1}{p+1}B_{α+e_j}^{p+1}.
\]

The pair torque about c is the sum of (v_j−c) × d_α times the corresponding
integral of B_αᵖ λ_j W. Linear, quadratic and cubic resistance use six, ten and
fifteen degree-raised moments respectively. The body reduction consumes these
locally from the original resistance controls. The existing force action
retains its bounded integration tile and five scalar results per pair.
Requesting torque adds the per-body result and lifetime metadata together
with a small immutable compiler table shared across identical plans. The same
calculation handles moving frames and the periodic image chosen by the search.

For ordinary clips the oriented edge and circle arc primitives share radial
endpoints across Bernstein moments. The cubic spline also splits at its knot.
Long-wall intersections use their normal height and clipped tangent coordinate.
An exterior intersection with nearest distance at least ¾ times the support
radius uses a support-anchored flux. In unit-support coordinates and with
v = 1−r², its j-th radial coefficient is

\[
 H_j(v)=r^{-2}\int_r^1 (s/r-1)^j\,s\,\widehat W(s)\,ds.
\]

Here Ŵ includes the 2D normalization without the common factor 1/π.
The edge's affine barycentrics and their changes along the query ray multiply
these coefficients. The differential relations are
2(1−v) H′₀ = 2 H₀ + Ŵ and
2(1−v) H′ⱼ = (j+2) Hⱼ + j Hⱼ₋₁ for j>0, with zero boundary values.
Exact compiler rational arithmetic forms their support-deficit series. The
successive-coefficient envelope used to select its truncation is
A·binomial(n+p+1,p+1) for moment degree p, where A bounds each radial source
coefficient in absolute value after the kernel's support order.

The chord scale is B = 1−d² for normal distance d and the half-chord coordinate
t is signed tangential distance divided by √B. The line integrals use moments
of tᵐ[B(1−t²)]ⁿ. Complete chords annihilate odd powers and fold the even beta
moments into the compiled coefficients. A partial chord near the foot uses
ascending powers with a rationalized endpoint difference. Near a support
crossing a descending power recurrence uses the vanishing upper endpoint and
a normalized deficit, so small positive corner loads do not depend on
subtracting large primitives. Each chart shares this one sequence of
geometric moments across all traction and lever terms. The radial and
complete-chord coefficients use typed device staging once per kernel,
degree and precision. They contain no geometry or control data.

The 65,536-interaction CPU survey keeps positive power for all twelve
varying-resistance cells. The largest relative power errors are 7.35e−6
FP32 and 2.33e−14 FP64. The C2 P1 corner action reaches 1.56/1.04 M pairs/s.
At P3, the separate edge/arc torque projection yields ordinary rates of
0.23–0.33 M pairs/s, and partial corners reach 0.45–0.58 M pairs/s. The
complete chord bypasses the partial-chord recurrence and reaches 0.68–0.87 M
pairs/s. The torque tables occupy 1,656–5,280 bytes FP32 and 4,968–14,080
bytes FP64 per compiled plan, independent of the number of pairs.
For the varying-resistance torque kernel, the CUDA default uses O2 and a
device-specific binary where Warp supports it. The measured CUDA 12.9 cold
load for C2 P1 FP32 drops from 224 seconds at O3 to 0.73 seconds. Explicit Warp
optimization and output-format settings take precedence.

At 1,048,576 C2 P1 interactions, the complete CUDA force and torque action
reaches 515/99.0 M pairs/s on ordinary walls, 744/292 on full shallow chords,
and 211/9.38 on shallow corners in FP32/FP64. The previous partial-chord
recurrence reached 136/3.05 M pairs/s. The matched ordinary action is
11%/13% slower than the previous result. The CUDA compiler reports
167/255 registers and 216/496 bytes of thread-local memory. At the ordinary
batch size the existing force action holds 20/40 MiB of pair results plus
its bounded integration tiles. Torque adds 16,400/32,784 bytes of body result
and lifetime state and 1,692/4,968 bytes of immutable coefficients. The warmed
action records zero allocation calls, readbacks and explicit synchronization.
At the same batch size the twelve varying-resistance cells span 81.3–761 M
pairs/s FP32 and 3.72–318 M pairs/s FP64 across the three workloads. P3's
compiled thread-local memory reaches 1,264/3,632 bytes per CUDA thread.
The hardware counters for executed spill traffic and occupancy were
unavailable. The GPU's scalar FP64 peak is 1/64 of its FP32 peak.
[Exact source receipts and per-operator rates](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-point-material-torque-20261123/varying-resistance/README.md)

### Supplied-affine work

The affine material action continues to require a P1–P3 test basis.
Those basis nodes receive the reaction force and reproduce position for
the moment. The gradient load is conjugate to the supplied particle
gradient and goes through the caller's reconstruction transpose. The
warpSPH consumer-chain fixtures supply constant skeleton velocity to a
point action and have no position-reproducing reaction degrees of freedom
for an affine action with a P0 basis. The P0 affine combination is an
intentional contract exclusion, covered by a constructor rejection test.

## Integrated torque for constant point materials

Given a centre `c`, the solid force density of one interaction is
`d W(x−q)`, with `d = m D (u−us)`. Let `I = ∫ W dx` and
`J = ∫ (x−q) W dx` over the triangle. The pair contributes force `I d`
and torque `[J + (q−c) I] × d` in units M L² T⁻². Equal and opposite
resultants from two particles can generate a nonzero couple on one element.
The Wendland scalar integral uses a consistent edge chart under reflections.
The mirrored queries in the cancelling-stream fixture use the same rounded
integral and retain the cancellation in the summed body force.

For the cubic spline, let `E(r) = ∫₀ʳ s Ŵ(s) ds` in unit-support coordinates.
The mass uses the outward flux of `u E(r)/r²` and the first moment uses the
outward flux of `E(r)−E(1)` times the edge normal. Each intersecting edge
splits at radii ½ and 1. The finite polynomial edge primitives share endpoint
radii and a single logarithmic endpoint difference per piece. For an
exterior triangle entirely in the outer spline interval, both fluxes use
`E(r)−E(1)` in a support-anchored primitive. This keeps positive dissipation
when only a thin circular cap intersects the element. An edge grazed close
to a triangle vertex uses a short radial-interval recurrence with an explicit
remainder bound in the selected precision. The torque action returns all three moments
from that traversal. The force and compact A/b actions request mass alone.

Request body torque on the prepared material batch and pass `velocity`
and `masses` explicitly to `loads.apply_device(centers, velocity=u, masses=m)`.
This refreshes fluid forces, element reactions, power, dissipation and body
loads from the same physical inputs. The first moment is integrated directly
from the current vertices and support. The torque output costs one scalar per
body plus two int64 generation counters per prepared load. On CUDA, bodies with
long reverse-adjacency rows share the first level of the existing dissipation
reduction after its final result has been published. The power and dissipation
outputs remain available. Additional workspace per interaction is zero.

On a moving body the velocity and resistance components are material-local.
The supplied torque centre is in world coordinates. The body reducer
transforms it into local coordinates and rotates the final force into world
coordinates. Proper 2D rotations preserve scalar torque. For a periodic
interaction the integration query is the stored local query minus its stored
image shift. The returned torque refers to the supplied source tile about its
centre. This also applies to top and bottom walls spanning a semi-periodic
channel. [Frames and image conventions](fluxbridge-frontend.md#entry-point-body-sets-and-named-terms)

For a material stream, call the same body-load action with full-length velocity
and mass arrays. Each window updates its adjacency once, applies the material,
then integrates torque before reusing the window. The two body-force output
slots temporarily hold the running torque sum and its roundoff residual.
After the last window, the body reduction writes the final force to those
slots. A bad final-window material input invalidates the complete outputs.
A body-ownership update marks the last load stale on device even when the
caller reuses the same ID array. Replaying a captured action refreshes this
status and consumes the current ownership, centres and material controls.
`loads.check()` reports invalid centres after replay as well.

At 262,144 channel particles, eight windows of 32,768 reduced the material
batch from 49.70 to 9.97 MB FP32 and from 66.74 to 15.73 MB FP64. Including
pose refresh, hash, search, material force and torque, the CUDA rates were
175.50 M/s resident and 35.52 M/s streamed for FP32, and 16.74 M/s resident
and 2.35 M/s streamed for FP64. These decimal MB figures include the material
batch and its adjacency. [Complete streamed and resident comparison](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-point-material-torque-20261123/streamed/README.md)

On the grouped resident cubic spline benchmark, 1,048,576 clipped interactions
with prepared adjacency returned particle and body forces at 2,491 M/s in
FP32 and 83.8 M/s in FP64. Including integrated torque gave 1,659 and 47.5 M/s
on the RTX PRO 6000 Blackwell. For 65,536 particles on one wall triangle,
the complete torque rates were 132 and 15.1 M/s. [CPU and CUDA measurements and shallow-cap controls](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-point-material-torque-20261123/cubic/README.md)

For 65,536 interactions against one triangle, the complete C2 force-and-torque
action measured 119.3 M/s FP32 and 16.77 M/s FP64 on CUDA. The matched
force-only actions measured 193.7 and 137.9 M/s. For 1,048,576 interactions
distributed over 4,096 bodies, the combined action measured 1,008.4 and
80.18 M/s. These timings begin with prepared adjacency. The benchmark compares
both loads against an independent circular-cap integral. [Matched CPU/CUDA results](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-point-material-torque-20261123/)

In the semi-periodic channel, 262,144 particles emitted 720,896 triangle pairs
across two bodies. With prepared adjacency the moving-frame C2 action measured
278.7 M/s FP32 and 17.32 M/s FP64 on CUDA, including world/local conversion and
world body loads. Including pose refresh, the Core particle hash and triangle
search gave 176.2 and 16.80 M/s. The body reduction distributes owned elements
across workers, then divides a long element row between the remaining workers.
At 45,056 pairs this improved the FP32 moving-frame action from 1.17 to
22.68 M/s. [Periodic channel measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-point-material-torque-20261123/framed-periodic/README.md)

## What is prepared and why

Write ζ=(λ1−1/3, λ2−1/3). The optional Du cache has degree r+p≤6 and shape
`(elements, (r+p+1)*(r+p+2)//2, 2)`. P3/P3 therefore retains **28×2=56 scalars per
element**, not per interaction. At 131,072 elements that is 28 MiB FP32. The
source material initially owns controls only; compilation snapshots them and
prepares one Du cache. The evaluator aliases that cache rather than copying it.
The default mode retains no Du cache.

The query-chart action forms D*u_fluid−Du and consumes test functions, position
factors and slip locally. It does not retain ND, NDu, energy, ZD, ZZD, ZDu or NZD
product fields. See the [factored contraction derivation](derivations/fluxbridge-factored-material.md).
There is no per-query packed polynomial intermediate.

Geometry uses the existing chart selection: query-relative homogeneous moments
when every query barycentric coordinate lies in [−2/3,4/3], and the original
Bernstein material contraction outside that domain. The exterior contraction
uses original controls in both modes; the optional centred cache is consumed by
the query chart. This retains the existing domain/conditioning guard. It does
not force distant exterior interactions through a poorly conditioned translation.

Both charts use finite edges and actual clipped circle arcs, shared endpoint
primitives and finite polynomial contractions for cubic spline and Wendland
W2/W4/W6. W6 uses the collected whole-profile primitives in the existing endpoint
charts. See [moments and charts](derivations/fluxbridge-bernstein-material.md),
[profile conditioning](derivations/fluxbridge-material-profile.md) and
[edge residual bound](derivations/fluxbridge-edge-residual.md). No quadrature,
fitted profile, numerical fallback, precision conversion or paired arithmetic is
used. Exact integer schedules and shared analytic plans remain compiled; this
is not a claim of no precomputation anywhere.

## Explicit full polynomial export

A caller needing every separate polynomial product can explicitly request:

```python
material = AffineResistanceMaterial(
    geometry, resistance_controls, skeleton_controls,
    resistance_degree=3, velocity_degree=3, precompute=True,
)
field = material.prepare_fields_device()
```

Only this operation constructs the full product graph and packed `PolynomialField`.
It also exposes `field`, `resistance`, `skeleton`, `offsets` and `affine_offsets`.
These attributes are absent beforehand; inspection never triggers allocation.
The affine P3 export still has **55×175 scalars/element** and can be large. It is
an explicit output representation, not material execution scratch or a default.
Its pointwise export tests do not qualify every downstream integration use.

`update_device` refreshes owned controls, any existing Du cache and any explicitly
requested full export in place. Compiled evaluators own independent snapshots;
source-material updates do not change them. Update the compiled evaluator
explicitly, then submit a new action. Invalid controls gate outputs; recovery
requires fresh valid preparation/action. Source writes, shape rebinding and
stale query moments do not become valid through pointer reuse.

## Retained storage

Matched FP32 P3/P3, 4,194,304 interactions, 131,072 elements, one pair/query:

| Prepared operator | Previous retained GiB | Current retained GiB | Current including active caller inputs GiB |
|---|---:|---:|---:|
| Point | 13.838 | 1.621 | 1.759 |
| Affine | 29.411 | 1.808 | 2.009 |
| Compact A/b | — | 1.269 | 1.408 |

Before/after totals use identical owner roots and deduplicate aliases. The last
column additionally includes active caller inputs; it is not comparable to an
old total that excluded them. These are live-array inventories, not allocator
peak measurements. Remaining totals include geometry, controls, search/CSR,
query snapshots, physical outputs and their deterministic reductions.

P3 point/affine analytic workspace is bounded at **40.391 MiB scratch + 20.563 MiB
moments** (96,256 workers), replacing 1,760+896 MiB. Physical pair results contain
23 point / 29 affine scalars (368 / 464 MiB at 4M); the former 67/175-component
pair tables and duplicate query tables are gone. Query polynomial intermediates
are zero bytes. A/b uses 20.563+10.648 MiB workspace and 96 MiB pair outputs.
The prepared mode adds only the 28 MiB Du cache over the control mode in this
workload. No full field export is retained in these measurements.

## Current matched accuracy and performance

Rates below are **million actual query–element interactions/s**, complete warmed
actions including physical assembly/reductions. Values are **controls / prepared**.
CUDA: RTX PRO 6000 Blackwell, Warp 1.17, five alternating samples, scaling at
65,536 / 262,144 / 1,048,576 / 4,194,304 interactions; table shows the largest.
CPU: Warp CPU, 4,096 interactions, three samples. The workload has 32 distinct
particles per regular clipped triangle, h=1, seed-22 varying controls, P3/P3.
Shared GPU access and unlocked clocks limit small percentage conclusions.

| Profile | Operator | CUDA FP32 M/s | CPU FP32 M/s | Maximum CUDA sampled independent scaled error |
|---|---|---:|---:|---:|
| cubic | point | 65.902 / 65.899 | 0.04628 / 0.04694 | 3.49e-08 |
| cubic | affine | 60.589 / 61.472 | 0.04797 / 0.04843 | 1.25e-07 |
| cubic | A/b | 147.333 / 145.532 | 0.13533 / 0.15735 | 4.13e-08 |
| w2 | point | 89.828 / 90.418 | 0.07479 / 0.07655 | 6.66e-08 |
| w2 | affine | 81.447 / 83.173 | 0.07491 / 0.07711 | 1.07e-07 |
| w2 | A/b | 203.986 / 199.184 | 0.19607 / 0.24526 | 1.09e-07 |
| w4 | point | 78.655 / 79.366 | 0.07951 / 0.08170 | 6.07e-07 |
| w4 | affine | 71.708 / 72.824 | 0.07902 / 0.08063 | 9.98e-07 |
| w4 | A/b | 187.164 / 183.265 | 0.18778 / 0.23137 | 1.95e-06 |
| w6 | point | 50.421 / 50.459 | 0.06378 / 0.06505 | 2.52e-08 |
| w6 | affine | 47.062 / 47.946 | 0.06367 / 0.06458 | 4.72e-08 |
| w6 | A/b | 196.581 / 192.355 | 0.16336 / 0.19716 | 7.02e-08 |

All **48 CUDA scaling cells and 12 CPU cells** pass sampled independent physical
oracles and whole-batch control/prepared comparisons. Error is
max(abs(actual−oracle)/(1+abs(oracle))); the unchanged FP32 budget is 1e-5.
Refined oracles execute outside runtime. The original thin/clipped/exterior
conditioning matrix and retained regular W6 single/32-query witness also pass
both modes on CPU/CUDA. This is fixture/domain qualification, not all meshes.
The approximately 33:1 thin fixture remains a diagnostic, not an invented mesh
quality threshold. FP64 was not measured at that earlier checkpoint; the consolidated current results are in the baseline above.

The prior accurate prepared point/affine CUDA rates were 4.306/4.184 M/s cubic
and 7.557/7.225 M/s W6. The current reduction removes those cost outliers without
new moment formulas. W6 prepared control updates fall from 811.565/2200.491 ms
to 0.164/0.165 ms. Default recomputation remains appropriate: the optional cache
buys little warmed CUDA throughput and A/b is slightly slower. CPU rates below
one million/s remain slow; the analytic moment stage dominates. CPU optimization
is deferred to native multicore work, not hidden as accepted fast execution.

At 4M, point/affine use 275 action launches; A/b uses 225. Prepared complete
update/producer/search/action cycles use 378 / 304 launches, two more than
controls for Du preparation and validation. Both warmed action and complete
cycles report zero allocations, allocator calls, material readbacks or explicit
host/device synchronizations. Same-device copies remain. Independent graph,
stream, changed-input, failure/recovery and buffer-address checks pass.

Static FP32 compiler resources: query/exterior moment producers use 123/124
registers per thread, 256/14,336 shared bytes per block and 376 stack bytes;
prepared affine contraction uses 168 registers, 20,992 shared bytes, zero stack.
Reported spill stores/loads are zero. These are compiler reports, not executed
traffic or achieved occupancy. Hardware counter access is denied. The selected
precision audit covers 73 FP32 modules with zero opposite-precision instructions;
the enumerated whole-path source audit reports zero findings. Neither proves
all-library enforcement or allocator peak, and [F6 execution/allocator acceptance](fluxbridge-execution.md) is now closed in the published domain.

## Reproduction and remaining work

[Exact measured sources, raw tables, rejected prototypes, tests and audits](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-f5-material-storage-20261118/README.md)
are archived externally. Raw benchmark keys `direct` / `expanded` mean controls /
compact prepared mode; `expanded` no longer means a full product pack.

Use `scripts/bench/fluxbridge_direct_material.py` with `--variants direct expanded
--degrees 3 --families point affine integrals --precision float32 --device cuda:0
--counts 65536 262144 1048576 4194304 --repeats 5 --oracle --stages --kernel w6`
and an external `--output` path; repeat the four profiles, CPU separately.
The archive includes exact environment and source identities.

F5's operator/cost survey and consolidated FP64 pass are complete; see the
current baseline above. [F6 whole-path enforcement and allocator peaks](fluxbridge-execution.md) are now separately accepted. No geometry continuation, native port or AD is implied.
