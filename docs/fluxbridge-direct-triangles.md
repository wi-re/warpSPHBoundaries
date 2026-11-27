# Direct low-order triangle terms

The canonical `Evaluator` internally selects query-local analytic evaluation for
triangle area meshes with Wendland C2/C4/C6 when every requested term is one of:

- unweighted kernel value, gradient or symmetric Hessian;
- first spatial moment or first-weighted kernel gradient;
- normalized cone gradient or unweighted support area.

Ordinary FP32/FP64, typed geometry/query snapshots, Core search, generations,
status/conditioning guards and the existing result layout remain the contract.
The cubic spline also has a direct P0 Hessian reduction. It splits the radial
edge integral at the spline knot and shares the three symmetric entries across
requested columns. General mixed requests use the public analytic routes in
the [operator matrix](fluxbridge-primal-matrix.md).

Mirror viscosity consumes a scalar integral of the kernel Laplacian over each
triangle. For FP32 Wendland C2 on a fully supported triangle, the divergence
theorem reduces it to three edge integrals. In unit support coordinates the
normal projection of the radius is constant along each edge, and
`W′(r)/r = −20 (1−r)³` for the unnormalized shape. The kernel integrates the
positive cubic, weights it by the signed edge height and applies the original
normalization and inverse squared support radius. Clipped and thin triangles
keep their existing Hessian trace. This calculation uses the current vertices
and adds no retained storage. warpSPH applies the wall law and computes each
physical body load.

When a long C2/C4 edge spans the entire support chord, the derivative path
clips its supporting line directly. On the two-triangle floor of length
131h and depth 2h, this reduced the largest scaled FP32 errors for the two
diagonal Hessian components to 2.11e−7 (C2) and 2.62e−7 (C4). The
regression checks each triangle and their sum against independent boundary
fluxes. The physical contraction, including the fluid-side sign, is checked
for all four kernels. The downstream triangle solver binds C2/C4/C6.
[Floor accuracy, cubic staged/direct costs and exact sources](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-naive-laplacian-20261124/README.md)

## Execution and storage

A raw action reads current triangle vertices and query/image adjacency, evaluates
finite edge primitives and accumulates directly into requested query outputs.
Its integration plan is `None`; numeric analytic workspace and retained pair
results are zero bytes. Only the current requested sums and selected-type local
reduction corrections live inside the kernel. Duplicate/reordered requests retain
their output columns. Related components share their primitive evaluation.
Different primitive groups launch separately, without producer/consumer storage;
complete CPU jets share the existing fused primitive where requested.
Compiler-local storage and register use are separate measured resources.

`prepare_device`, `update_device`, `launch`, explicit `check`, streamed evaluation
and explicit frame/periodic query conventions are unchanged. Raw batches omit
unused reverse adjacency. An explicit internal `integrate_into(out)` consumer
can request caller-owned pair results; those results are not cached by the batch.
`reduce_into()` rejects on direct batches because no retained pair results exist.

Higher-degree polynomial fields/materials, cubic spline and framed material
actions retain their collected analytic contraction paths and explicit cache
lifetimes. The constant consumer extension below is measured separately from
this raw-term adoption; neither result qualifies an unported geometry or term.

## Constant triangle consumer chain

`Evaluator.bind_device(adjacency)` borrows current shared Core adjacency and
returns a canonical batch with caller-owned outputs. For the direct request
set above, it provides `launch(out=..., status=...)`,
`interpolate_device(values, out=..., status=...)` and
`transpose_device(loads, volumes, out, status=...)`. Live discontinuous constant
element fields have layout `[E,C]`, field results/loads `[N,R,C]`, and physical
coefficient loads `[E,C]`. Supplied volumes must be finite and nonnegative.
The physical transpose is the same weighted contraction, not an AD operation.
Request order, duplicates and component counts are preserved. Reverse adjacency
must be prepared explicitly for coefficient loads. No pair weights or unused
raw result arrays are allocated by a binding. The higher-level polynomial
field API retains its existing snapshot and staged/cache contracts.

P0 resistance and P0 skeleton velocity now select local material execution
internally for unframed C2/C4/C6 triangle areas. Original controls feed local
force, reaction and power contractions; total dissipation uses the existing
bounded scalar reduction. Requested A/b exports write six final scalars per
query, with strided tensor/vector views directly accepted by `local_response`.
Body forces and resident streams use the existing interfaces. Analytic plans,
retained pair values and moment scratch are zero bytes for this slice. Resident
nonperiodic point materials also integrate exact body torque. For a constant
reaction density the lever integral is the query-relative first kernel moment
plus the query-to-centre displacement times the zeroth kernel moment.
Passing live masses and velocities to the body action keeps its refreshed force
and torque consistent. After the material action publishes dissipation, long
CUDA rows reuse its first reduction level for torque partials. The final energy
scalar remains available to the caller. At 65,536 interactions on a single C2
wall this raises force-plus-torque throughput from 1.94 to 119 M/s FP32 and
0.170 to 16.8 M/s FP64. [Body load contract](fluxbridge-frontend.md) ·
[CPU/CUDA comparison and storage](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-point-material-torque-20261123/README.md)

The remaining physical closures live in warpSPH's
`modules/analyticBoundary/fluxbridgeActions.py` and private `_fluxbridge_*`
modules. `bindBoundaryActions(batch)` borrows the canonical batch without
allocating buffers. It assembles density, continuity, pressure and mirror
viscosity forces/element/body loads, consistency inverses, cone-based detection,
concentration/shifting, characteristic speed and a complete supplied-fluid
delta-SPH RHS. Morris/no-slip uses current fluid CSR/contact/calibration inputs,
including rotating bodies and actual-mesh complement contractions. Analytic
Morris and normalized tensile integrals stay in this repository; thresholds,
closure coefficients, surface classification and force assembly stay in
warpSPH. The zero-copy `applyBoundaryRHS` adapter accepts current typed Warp or
Torch state and caller-owned final RHS/load arrays, checks stale positions on
device, and preserves the caller's CUDA stream. At setup, warpSPH's
`bindRigidBodyLoads(bodies, storage)` connects its separate pressure and
viscosity output planes to each body's rigid integration step. The element
owner indices and current centres must follow the same body order. This is an explicit triangle
consumer entry point; existing automatic fixed-polygon timesteps are unchanged.

Local reductions use selected-type compensation. CUDA final coefficient,
element and body sums use bounded workers and atomics, without partial-sum
arrays. They are not bitwise deterministic; qualification is limited to the
passing cells in the [complete consumer baseline](fluxbridge-consumer-baseline.md).
Shared adjacency, owned controls, requested outputs, scalar energy-reduction
levels, bounded body-reduction levels and compiler-local storage are distinct
from analytic scratch. Invalid
input, stale/overflow adjacency and nonrepresentable results gate final outputs.
Warmed actions allocate no device arrays; explicit `check()` is diagnostic.
For C4 FP32 affine pressure completes its small covariance components before
coefficient contraction; other profiles/types retain the cheaper fused recipe.
Body force reuses the final element reactions. The
[contraction derivation and large-load regression](derivations/fluxbridge-pressure-contraction.md)
explain the measured FP32 repair and bounded local recomputation.

The full comparison passes all 552 concentrated accuracy cells. The distributed
throughput fixture has 12 pressure torque exceedances in 144 cells (11 CUDA
FP32, one CUDA FP64). The common centre of its disconnected patches makes
these a cancellation diagnostic. Compact-obstacle coupling has its own
[connected-square accuracy check](fluxbridge-consumer-baseline.md#compact-square-rigid-coupling)
on the explicit solver binding.

Cubic and higher-degree fluid closures, automatic solver coverage and weighted
W^5 have separate gates. The raw C6 P0 gradient shares the finite edge
integral with tensile shifting. Their output normalizations differ by the
published physical factors. Native and AD remain deferred.

## Triangle sectors

The existing `batch.sector_area_device(axes, half_angles, out)` also accepts
triangle area meshes. It sums exact triangle/disk/sector intersections using
local line/circle events, with no clipped-polygon/event array. Axes are planar
three-component vectors in the query/geometry frame; half angles are in
`[0,pi]`, and zero/full sectors allow zero axes. Output units are L^2. Outputs
are caller-owned and may not alias inputs or retained state. Invalid arguments
or nonrepresentable results gate the complete output. This is geometric area,
not a surface-classification or contact policy.

## Current operator baseline

Rates are **million actual query–triangle interactions/s**, including complete
warmed raw actions and guards. CPU uses 4,096 interactions; CUDA uses 1,048,576,
with 65,536/262,144/1,048,576 scaling for scalar/jets. Each triangle has 32 nearby
queries, one live triangle per query, support 1 and unit right triangles spaced
four units apart. The triangles lie within the support disks. Sector angles
are 1.2 radians. This is a specified arithmetic/storage workload, not a general
SPH distribution or a clipped-cap throughput bound. Kernel-independent rows
show W2 bindings; all three bindings were measured and checked.
Preparation/search, JIT and diagnostic readback are outside these action rates;
matched complete producer/search/update rates are in the external archive.
GPU access is shared. Timings are observations, not hardware-peak claims.

| Operator | Kernel | CPU FP32 | CPU FP64 | CUDA FP32 | CUDA FP64 |
|---|---|---:|---:|---:|---:|
| Kernel scalar | W2 | 1.164 | 6.161 | 4,128.334 | 801.262 |
| Kernel scalar | W4 | 0.788 | 5.668 | 2,685.207 | 704.684 |
| Kernel scalar | W6 | 0.563 | 5.477 | 1,894.730 | 631.144 |
| Value + gradient + Hessian | W2 | 0.512 | 0.409 | 1,557.771 | 39.478 |
| Value + gradient + Hessian | W4 | 0.363 | 0.318 | 1,217.423 | 29.595 |
| Value + gradient + Hessian | W6 | 0.275 | 0.291 | 856.212 | 21.258 |
| First spatial moments | W2 | 1.256 | 0.650 | 4,565.000 | 52.659 |
| First spatial moments | W4 | 0.863 | 0.510 | 3,190.652 | 35.823 |
| First spatial moments | W6 | 0.707 | 0.377 | 2,361.317 | 26.462 |
| First gradient moments | W2 | 0.619 | 0.657 | 1,708.093 | 65.517 |
| First gradient moments | W4 | 0.418 | 0.539 | 1,175.793 | 44.287 |
| First gradient moments | W6 | 0.329 | 0.433 | 826.683 | 32.272 |
| Cone gradient | kernel-independent | 3.333 | 1.104 | 7,747.604 | 101.524 |
| Support area | kernel-independent | 10.708 | 8.539 | 12,306.796 | 843.392 |
| Sector area | kernel-independent | 14.288 | 11.940 | 9,022.569 | 1,180.960 |

All 108 current timing cells' sampled outputs pass independent references:
worst scaled errors are 4.09e-7 FP32 / 1.25e-14 FP64, with oracle refinement
below 6.1e-15. Four old-control cells (one CPU and three CUDA sizes of the W6
FP32 jet) fail the unchanged budget; they are labelled unqualified controls,
not accepted matched-accuracy speedups. The new path repairs those samples.

The storage tradeoff has real FP64 costs: at one million CUDA interactions,
W6 jets fall 51.26 -> 21.26 M/s and first moments 59.57 -> 26.46 M/s; W4 first
moments/gradient moments and W2 jets also regress. The zero-storage route stays
explicit; its cost is not hidden by comparing FP32 with FP64 or only timing
scalars. The tested fused FP64 jet did not improve the CUDA result and was not
adopted there. CPU sub-million rows remain suspiciously slow; selected-type
analytic evaluation dominates this serial Warp path, with native multicore
optimization deferred. No general performance closure is inferred.

At one million interactions, the W6 FP64 jet removes 14,630,912 workspace bytes
and 50,331,648 retained pair-result bytes, plus unused reverse-adjacency storage;
its 50,331,648-byte requested final output remains. Warmed actions have zero
native allocations and zero measured CUDA-pool used/high-water growth.
Scalar actions have four counted launches; separate CUDA jets six. Compiled
resource maxima over all measured stages are 196/172 registers and 16/40 local
bytes per thread (FP32/FP64); minimum theoretical occupancy is 16.7%. These are
compiler allocations/ceilings, not executed spill traffic or achieved occupancy.
52 CUDA module audits find no unexplained opposite-precision instructions or
physical FP32/FP64 conversions. Executed traffic/occupancy were not measured;
the existing hardware-counter denial is separate evidence.

## Provenance and qualification

The scalar, edge, jet and sector formulas were imported from
`codex/direct-triangle-loads`, HEAD `62090191c24ef2d75bbe22ae4698d4260ae8ff3f`
plus its source-pinned uncommitted continuation. They now live in
`_triangle_direct_scalar.py`, `_triangle_direct_edge.py`,
`_triangle_direct_jets.py` and `_triangle_sector.py`; `_triangle_direct.py`
connects only analytic computation to the current frontend. Scheme-specific
pressure, viscosity, shifting and classification assembly belongs in warpSPH.
Warp `func_native` supplies arithmetic bodies to the Warp JIT; this is not a
restored standalone native backend or AD implementation.

Independent frozen values, quadrature-only validation, repaired support-cap
inputs, sector-area references, changes/aliases/staleness, streamed actions and
resident execution checks are in `tests/fluxbridge/test_direct_triangle_adoption.py`.
The imported near-collinear FP32 primitive diagnostic with basis condition about
9e4 remains rejected by the existing public geometry limit 1e4; no guard or
1e-5/1e-10 budget was relaxed.

The [external adoption archive](../../warpSPHDevelopment/curvatureBoundaries/results/direct-triangle-adoption-20261121T121207Z/README.md)
records exact before/adopted/worktree sources, matched CPU/CUDA accuracy,
preparation/search, complete-action throughput, storage, launch counts and
compiled resources. Reproduce with `scripts/bench/fluxbridge_direct_adoption.py`
in separate processes selecting the frozen/current package source. This does
not complete higher-degree direct fields, generic W^5, remaining contact/torque,
polygon consumers, discs or the later native/AD sweeps.

## Sun and Michel shifting on a connected triangle wall

The downstream Sun preset and Michel shifting extension request the two
unweighted components of `Q = grad_q integral(W^5)`. The named simulations
construct a C2 directed polygon tank through `wallTerms.resolveWall`. The
triangle action bound by `bindBoundaryActions` evaluates the ordinary gradient
`G` and the tensile correction together in the interaction loop. With unit
packing and equal particle/rest density the wall terms are
`(G + R Q / (5 W0^4)) / 4` for Sun and `G + R Q / (5 W0^4)` for Michel.
`W0` is evaluated at `sqrt(m / rho0) / kernelScale`. Both contributions have
units of inverse length. Michel also uses the gradient direction to reflect
the relative velocity and takes the characteristic speed over supported
directions. The selected consumer requires unweighted gradients.

The local replay uses the downstream
[square rigid-coupling fixture](../../warpSPH/tests/fluxbridge/test_square_coupling.py)
with two triangles, 27 exterior queries at normal offsets of 0.5, 1.5 and 2.5
particle spacings, and rows extending past the upper corner. The spacing is
`dx = 1/16` and the support is `H = 3 dx = 0.1875`. Warp evaluates the public
triangle actions and the actual fluid shifting terms. The independent
reference evaluates the authored outer faces and exhaustively enumerates the
fluid pairs from the same representable inputs. Separate triangle-edge
integration identifies the two elemental contributions.

At `q = (3.03125, 2.0625)`, C6 `Q_y` is `-42131.714` in inverse length to the
ninth power, from contributions of approximately `-16180.84` and `-25950.88`.
The old FP32 maximum dimensional scaled error was `5.013e-5` on CPU and
`4.744e-5` on CUDA. A short clipped interval subtracted a nearly complete
prefix, and adding the edge length to the far endpoint projection reduced
precision at the near endpoint. C6 FP32 now projects both endpoints directly
and extends its existing support-anchored primitive into the overlap of the
two analytic charts. The longer fixed recurrence is confined to the new chart
range. The maximum errors are `2.664e-6` and `2.509e-6`. The dimensional
error at this query falls from 2.112 to 0.112 on CPU and 1.999 to 0.085 on CUDA.
In the Michel wall assembly the corresponding weighted term is `-3.740e-5`
beside an ordinary gradient of `-0.61668`, in inverse length.

At `q = (3.15625, 2)` the clipped portion of the top edge is collinear with
the query. The ordinary gradient is small, while its direction produces a
finite reference C6 characteristic speed of `0.9340134`. The old difference
of completed collinear antiderivatives gave `0.9333600`. The existing
support-anchored primitive is regular at zero line height and now evaluates
this interval directly. The revised speed is `0.9340124` on both devices.
Maximum FP32 scaled speed errors fall from `5.043e-5` to `1.799e-6` for C4
and from `3.379e-4` to `2.448e-6` for C6.

The C6 square also contains cancellation between fluid and wall terms. At
`q = (3.03125, 1.6875)` the Michel x contributions from fluid ordinary and
tensile terms and wall ordinary and tensile terms are `+7.680283`,
`+0.016714`, `-7.435094` and `-0.092025` in inverse length. The net
`+0.169878` is 1.12% of the sum of their magnitudes. Sun uses the same terms
divided by four at this point. The transverse reference is a symmetry zero.
The C6 FP32 absolute Michel displacement error at this query is
`4.23e-10` lengths on CPU and `1.65e-9` on CUDA along x. The absolute
transverse residuals are `4.66e-11` and `3.02e-10` lengths.

Across C2, C4 and C6, the maximum FP32 Sun error is `4.19e-8` lengths per
unit Mach and the maximum Michel error is `5.93e-9` lengths. FP64 maxima are
`2.10e-16` and `3.29e-17` in the same units. These are local physical action
checks on the recorded square. Canonical exterior weighted FP32 rejections
and other bundle limits are listed in the
[fifth-power term matrix](fluxbridge-cost-stability.md#fifth-power-term-extension).
The actions require zero analytic workspace, zero retained pair results and
zero warmed native allocations.

The table reports complete C6 resident action rates in millions of
query-element interactions per second. Each square tile preserves all
27 physical query positions and both triangles. The CPU endpoint has
32,768 interactions and the CUDA endpoint has 2,097,152.

| C6 action | CPU FP32 | CPU FP64 | CUDA FP32 | CUDA FP64 |
|---|---:|---:|---:|---:|
| Ordinary gradient | 1.876 | 3.147 | 1667.6 | 47.95 |
| Fifth-power gradient | 0.220 | 0.248 | 112.55 | 6.57 |
| Sun wall shift | 0.197 | 0.229 | 104.36 | 5.78 |
| Michel wall shift | 0.197 | 0.229 | 104.37 | 5.78 |
| Michel characteristic velocity | 1.747 | 2.767 | 1430.7 | 46.09 |

On the same workload the former FP32 fifth-power gradient and Sun/Michel
actions ran at 89.84, 82.02 and 81.78 million interactions/s on CUDA and
0.197, 0.177 and 0.170 million interactions/s on CPU. CPU powered and fused
shift rates reflect compute in the finite edge primitives. Launch counts are
four for each public gradient, six for each wall shift and seven for the
characteristic velocity. All loaded CUDA stages have zero driver-reported
local bytes. The C6 powered principal kernel uses 102/247 registers and
33.3%/16.7% theoretical occupancy in FP32/FP64. The fused shift uses 125/255
registers at the same occupancy. Hardware traffic counters were unavailable.
Exact inputs, source snapshots, raw terms, displacements and device receipts
are in the
[external square replay](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-sun-michel-shifting-20261124/README.md).
