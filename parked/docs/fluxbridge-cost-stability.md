# FluxBridge cost and stability — F5

F5 is closed for the current published 2D triangle consumer domain. This page is the current operator
baseline and storage contract, not a work history. F1–F4 acceptance domains stay
unchanged; [F6 whole-path enforcement and allocator peaks](fluxbridge-execution.md) are separately accepted. Native and AD
remain deferred. No required survey cell remains failed or unmeasured; this is finite-workload qualification, not a universal error/performance bound.

The [direct low-order triangle baseline](fluxbridge-direct-triangles.md#current-operator-baseline)
supersedes the raw C2/C4/C6 scalar/jet/moment/cone/support costs below for that
specialization and adds triangle sectors. It reports zero retained pair/work
storage, current CPU/CUDA FP32/FP64 rates, the repaired old W6 FP32 jet samples
and explicit FP64 cost regressions. Field/material and wider request rows below
retain their own execution contracts; direct constant-material loads have not
been adopted by this first analytic import.

## Complete unshifted ACSPH consumer

[ACSPH](fluxbridge-acsph.md) now connects default AC-2L wall smoothing and the
complete unshifted pseudo-time step, using signed pressure and reflected MG
viscosity. Fixed C2 tank runs complete 600 CPU / 2,000 CUDA steps in both types;
every solve meets the unchanged −6 target with an explicit 400-iteration cap.
Startup needs 276 iterations; the library default remains 200. CUDA maximum
crossings are 0.2389 / 0.2411 dx (FP32/FP64), below the diagnostic's 0.5-dx
counting threshold. Strict containment and whole-solver F6 are not claimed.

| Execution / unit | CPU FP32 | CPU FP64 | CUDA FP32 | CUDA FP64 |
|---|---:|---:|---:|---:|
| Complete AC-2L + spatial residual, M fluid+wall interactions/s | 13.394 | 16.389 | 14463.934 | 1555.194 |
| Complete action ms | 117.823 | 96.290 | 3.542 | 32.943 |
| Two AC-2L passes ms | 71.260 | 64.524 | 2.239 | 18.822 |
| Residual with prepared diffusion ms | 40.028 | 24.312 | 1.345 | 13.445 |
| Independent sampled scaled error | 1.850e-6 | 5.514e-13 | 3.103e-6 | 5.512e-13 |
| Total retained MiB | 31.072 | 42.699 | 999.706 | 1371.707 |
| Analytic workspace bytes | 0 | 0 | 0 | 0 |

CPU uses 32,768 particles; CUDA uses 1,048,576 with a three-size scaling sweep.
Rates count unique fluid CSR pairs plus live wall-edge candidates once, despite
three fluid sweeps. Surface-enabled full steps request twelve components;
operator-only smoothing/momentum requests nine. The gradient reuses acceleration,
with one distinct live scalar diffusion result. Warmed allocations/pool growth
are zero. Ordinary RK tensors and explicit scalar convergence checkpoints remain
in the full solver. The [contract](fluxbridge-acsph.md) records stage/search costs,
launch counts, compiler resources, memory, exact sources and optional rejections.

Earlier isolated CUDA FP32 wall rates remain **3,178 M/s pressure-only** and
**791 M/s signed momentum/MG**. Their repeated-wall workload differs from the
resolved fluid lattice above; the readable prior CPU/CUDA FP32/FP64 tables stay
in the contract. The prior CPU momentum rates 0.846 / 0.722 M/s are flagged:
analytic moments dominate, and CPU optimization remains deferred to native
multicore. Contact policies, other smoothing/pressure selectors and the remaining
named extensions stay unsupported; native and AD stay deferred.

Requested ACSPH contact geometry/support flags now pass package 1. At the
published sizes, contact rates are **107.740 / 79.983 M/s CPU** and
**20,448.050 / 2,802.540 M/s CUDA** (FP32/FP64), counting all four query-edge
pairs. Requested results add 21 / 37 bytes/query, zero analytic workspace;
default storage is unchanged. [Complete geometry/search rates, live accuracy,
allocation and compiler checks](fluxbridge-acsph-contacts.md)
keep this geometry action distinct from the fluid residual and pseudo-time solve.

External Michel shifting and full pressure/vector Taylor transport now pass
package 2, including finite analytic wall maxima and typed Core particle CSR.
All eight CPU/CUDA FP32/FP64 dam/column runs converge, with zero recorded
continuous crossing. The [shifting contract](fluxbridge-acsph-shifting.md)
records the source-matched operator tables, CUDA scaling, stage costs and memory.

| Shift/transport execution / unit | CPU FP32 | CPU FP64 | CUDA FP32 | CUDA FP64 |
|---|---:|---:|---:|---:|
| Complete proposal including query refresh, M active interactions/s | 2.373 | 2.724 | 2355.973 | 360.492 |
| Complete proposal ms | 597.380 | 520.255 | 19.528 | 127.621 |
| Independent scaled error, maximum across sweep | 6.207e-7 | 1.107e-15 | 1.189e-6 | 5.225e-15 |
| Total retained MiB | 33.028 | 49.530 | 1055.443 | 1583.445 |
| Physical J/count/offset/scan storage MiB | 10.877 | 10.877 | 348.063 | 348.063 |
| Analytic workspace bytes | 0 | 0 | 0 | 0 |

CPU uses 32,768 particles; CUDA uses 1,048,576. These rates count strict
in-support nonself fluid pairs plus live wall candidates once, unlike the
unshifted residual's inclusive CSR denominator above. They describe different
complete actions. Ordinary Torch proposal/transport allocation remains explicit
and belongs to package 12; the analytic wall actions and typed CSR reuse pass
allocation-free enforcement. CPU moment rates below 1M/s are flagged in the
contract and deferred to native multicore.

## Projected viscosity and incompressible consumer

The canonical implementation now provides regularized Morris moments through
degree two and projected-viscosity moments through degree four, for all four
kernels. Fixed C2 polygon walls assemble free/no-slip reflection, both laws'
quadratic geometric no-slip balance and Morris's optional discrete-complement
correction. The [consumer contract](fluxbridge-incompressible.md) and
[Morris derivation](derivations/fluxbridge-morris-viscosity.md) state the actual
regularization, physical coefficients, distance floor and coverage/passivity
rules. Circular turning frames and moving-body assembly are not implemented by
this fixed-tank consumer.

C2 scale-1/0.7 CPU/CUDA raw checks preserve `1e-5 / 1e-10` budgets. Worst
scaled errors are **1.863e-6 / 5.911e-15 for projected viscosity**, and
**5.911e-7 / 2.550e-15 for Morris** (FP32/FP64). The published 33:1 thin C2
triangle now passes relative budgets for every degree-2..4 alpha moment,
including mixed pressure/derivative/cone/support/Morris/W^5 bundles. Its small
`M_(1,3)` changed from 21.4% FP32 relative error to about `6.54e-6` relative.
This is a finite qualification, not a uniform relative guarantee for every
geometry/near-zero moment.

Rates below count candidate query-edge interactions, not scalar outputs. CUDA
scaling uses 32,768 / 262,144 / 1,048,576 queries, with about 1.793 million
interactions at the largest size. CPU uses 8,192 queries / 14,006 candidates.
Each action includes requested moments, winding/reduction, closest contact and
physical viscosity contraction. The redundant full-profile angular route was
removed after the homogeneous flux fixed thin accuracy: projected reflection
recovers from 929 to about 1,208 M/s, against the preceding 1,199 M/s reference.
Quadratic closures consume the current fluid-only viscous acceleration. The
reflection probe uses free slip.

| C2 complete boundary action | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s | Analytic scratch |
|---|---:|---:|---:|---:|---:|
| Morris reflection, one scalar | 1.490 | 0.978 | 2,580.821 | 88.532 | 0 B |
| Morris quadratic no-slip, six moments | 0.813 | 0.641 | 766.942 | 74.112 | 0 B |
| Projected reflection, three components | 1.256 | 0.952 | 1,207.896 | 105.182 | 0 B |
| Projected quadratic no-slip, twelve moments | 0.548 | 0.497 | 444.255 | 71.631 | 0 B |

| Same action including fresh hash/search | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| Morris reflection, one scalar | 1.263 | 0.865 | 124.259 | 34.229 |
| Morris quadratic no-slip, six moments | 0.735 | 0.591 | 109.640 | 31.739 |
| Projected reflection, three components | 1.075 | 0.843 | 115.400 | 36.252 |
| Projected quadratic no-slip, twelve moments | 0.509 | 0.463 | 101.885 | 31.262 |

Sub-million CPU cells are slow serial Warp traversal, not a numerical host
fallback. CPU multicore optimization remains deferred to native work. GPU access
is shared; these are achieved rates, not an isolated hardware ceiling. Complete
actions mix memory, transcendental and launch costs. This does not alter the
RTX PRO 6000 Blackwell's 1/64 scalar FP64/FP32 peak. C4/C6/cubic physical-consumer
costs are not inferred from C2 raw correctness.

| Largest GPU action | FP32 retained MiB | FP64 retained MiB | FP32/FP64 Warp pool reserved peak MiB | FP32/FP64 pair bytes per capacity slot | FP32 static plan bytes |
|---|---:|---:|---:|---:|---:|
| Morris reflection, one scalar | 288.135 | 416.136 | 320/448 | 4/8 | 460 |
| Morris quadratic no-slip, six moments | 356.137 | 552.138 | 384/576 | 24/48 | 1844 |
| Projected reflection, three components | 312.136 | 464.137 | 352/512 | 12/24 | 1180 |
| Projected quadratic no-slip, twelve moments | 428.139 | 696.141 | 480/768 | 48/96 | 4176 |

Retained totals include inputs, Core hash/search, adjacency and requested
pair/query/physical results. Static plans are exact coefficient/index schedules,
independent of interaction count; no sampled integral values are retained.
Warm native allocator count/peak are zero, with no warmed used-pool increase.
All four actions use eight warmed launches; refresh includes the producer and
search launches. Query-centred weights are consumed locally; no staged
translation or additional analytic scratch is retained.

The new complement path reads the solver's existing CSR and recomputes three
fluid moments and coverage locally. Its separate, matched probe is an eight-row
`n_h=4` shallow lattice: 1,048,576 queries, 1,048,640 query-edge interactions
and 40,893,932 CSR candidate visits at the largest GPU size. Both modes retain
exactly the same arrays; the complement adds zero retained/transient arrays.

| Matched shallow-lattice action | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| Geometric no-slip | 0.579 | 0.466 | 484.160 | 70.056 |
| Guarded discrete complement | 0.526 | 0.418 | 411.491 | 50.249 |

That probe retains 794.129 MiB FP32 /
1234.131 MiB FP64 **overall**, including its
existing fluid CSR and all inputs/results. It is not zero total storage; its
additional analytic/complement scratch is zero. Both matched actions launch
eight kernels, allocate nothing warmed, and leave pool used peaks unchanged.
Warp pool reserved peaks are 640/992 MiB (FP32/FP64); total retained accounting
also includes Torch-owned CSR/state/output arrays. No whole-driver VRAM peak
is claimed.

Static CUDA audits include the actual viscosity-plus-seven-pressure/density
unions, not just bare radial producers. FP32 producer registers are 113–234;
FP64 204–223. Selected raw and mixed producers, physical contractions and CSR
closure have zero stack/spill stores/loads and no opposite-type instructions.
The CSR closure uses about 38 FP32 / 66 FP64 registers. Hardware counters remain
unavailable: achieved occupancy and executed local traffic are not claimed.

IISPH and the three existing DFSPH variants complete matched one-second impact
runs in all device/type combinations. The [solver comparison](fluxbridge-incompressible.md#executed-dfsph-comparison)
reports every CUDA model/type row, convergence criteria and unchanged
periodic-fluid diagnostic failure. The
geometric and guarded-complement no-slip models remain distinct physical
closures. Strict containment is still not accepted; see the consumer page's
per-model table. The earlier unguarded complement produced acceleration 20,257
and velocity outliers up to 245.6; the actual failed neighborhood is a regression
fixture. The physical validity guard reduces that neighborhood's acceleration
to 3.42. Those rejected trajectories are not counted as accepted support.

Reproduce radial accuracy with `fluxbridge_viscosity_accuracy.py --profile
viscosity_morris` (or `viscosity_alpha`), actions with
`fluxbridge_polygon_wall.py --terms morris-action|morris-noslip|alpha-action|alpha-noslip`,
and the matched CSR probe with `fluxbridge_viscosity_complement.py`.
[Exact sources, commands, allocator/resource receipts and trajectories](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-viscosity-completion-20261120/README.md)
remain outside the checkout. Native and AD remain deferred; A1 is not closed.

## Polygon delta+ wall comparison

The user authorized this polygon prerequisite ahead of unfinished triangle
terms. [Directed-edge domains](derivations/fluxbridge-polygon-domain.md) now use
the canonical typed path. The measured bundle produces 14 requested scalar
components: occupancy, kernel gradient, first gradient tensor, cone gradient,
two diagonal kernel Hessians, two W^5 gradients and support area. It also writes
sector area and signed closest-contact outputs. **These are boundary-action
measurements and wall-term comparisons, not complete fluid simulation results.**
The separate [first complete delta+ simulation](fluxbridge-delta-simulation.md)
now covers fixed C2 walls through one-second impact, with both aggregate and
individual-particle differences reported. Morris/curved alpha no-slip laws, polygon interior
control/material fields and periodic image winding are not implied.

The reference is the previous package frozen at `8e03502`, executed separately
in FP64 on exactly the selected-type physical inputs. Its numerical integration
and wider preparation are oracle-only; no import/fallback enters canonical
execution. Independent frozen/polar references and lifecycle tests complement
this historical comparison. Maximum scaled errors across CPU/CUDA, after
physical support normalization, preserve the `1e-5 / 1e-10` budgets:

| Wall quantity | C2 FP32 | C2 FP64 | C4 FP32 | C4 FP64 |
|---|---:|---:|---:|---:|
| Occupancy | 1.57e-7 | 2.45e-15 | 1.35e-7 | 1.13e-14 |
| Kernel gradient | 2.81e-7 | 1.06e-14 | 1.14e-6 | 1.13e-13 |
| First gradient tensor | 1.57e-7 | 7.64e-15 | 4.52e-7 | 9.02e-14 |
| Cone gradient | 9.80e-8 | 2.13e-16 | 9.80e-8 | 2.13e-16 |
| Kernel Laplacian | 2.50e-7 | 3.15e-14 | 1.90e-6 | 5.55e-13 |
| Tensile vector | 2.24e-7 | 5.91e-16 | 8.57e-7 | 6.13e-15 |
| Full support area | 2.50e-7 | 6.05e-16 | 2.50e-7 | 6.05e-16 |
| Sector area | 5.85e-7 | 5.58e-16 | 5.85e-7 | 5.58e-16 |

`scripts/bench/fluxbridge_polygon_wall.py` records all stages. Action reuses
current adjacency but recomputes integrals, winding, sectors and contact;
**refresh** additionally rebuilds the production Core particle hash and
query-edge adjacency. Rates count actual candidate query-edge interactions,
not scalar outputs. CUDA: RTX PRO 6000 Blackwell, shared access permitted;
the final benchmark processes run serially. CPU is the existing Warp path.

| Device | Kernel | Queries | FP32 action M/s | FP64 action M/s | FP32 refresh M/s | FP64 refresh M/s |
|---|---|---:|---:|---:|---:|---:|
| CPU | C2 | 4,096 | 0.370 | 0.299 | 0.347 | 0.282 |
| CPU | C4 | 4,096 | 0.268 | 0.236 | 0.258 | 0.226 |
| CUDA | C2 | 1,048,576 | 97.56 | 7.614 | 56.24 | 6.698 |
| CUDA | C4 | 1,048,576 | 72.63 | 5.204 | 46.57 | 4.761 |

Measured CUDA stages at that size, milliseconds (independently timed; their
medians need not sum to the measured action):

| Kernel/type | Core hash | Search/update | Moments | Winding/reduction | Sector area | Contact |
|---|---:|---:|---:|---:|---:|---:|
| C2 FP32 | 0.561 | 13.269 | 17.382 | 0.223 | 0.169 | 0.188 |
| C2 FP64 | 0.570 | 31.892 | 229.873 | 0.513 | 3.049 | 1.866 |
| C4 FP32 | 0.564 | 13.174 | 23.954 | 0.223 | 0.170 | 0.194 |
| C4 FP64 | 0.571 | 31.881 | 339.170 | 0.514 | 3.068 | 1.862 |

CPU sub-million rates are suspiciously slow: finite primitive integration
accounts for roughly 91–94% of action cost. CPU optimization stays deferred to
native multicore. The 64-query CUDA cases are latency evidence, not throughput
references. The 32,768/262,144/1,048,576 sweeps have no sustained plateau:
achieved FP32 action rates decline with size (C2 about 137/113/98 M/s; C4 about
101/89/73 M/s). Do not claim peak throughput or infer occupancy from these rates.
The FP64 ratios do not indicate an extra defect against the device's 1/64
scalar FP64 peak; this is a mixed-operation bundle, not a pure FMA benchmark.

At one million queries the action has 10 launches; refresh has 80 CUDA / 38 CPU
launches. Both whole paths pass blocked host numerics, casts, transfers, sync
and warmed allocations. Native warmed allocation count/bytes/peak are zero,
including refreshed hash/search/actions. The CUDA pool high-water remains at
its live used-byte count. A cached-code audit covers 24 observations (14 distinct
modules): no numerical precision conversions, stack frames or spills in the
polygon preparation, integration, winding/reduction, sector and contact
kernels. Register ranges are 24–128 FP32 / 24–246 FP64. Executed occupancy and
hardware traffic counters remain unavailable. Warp emits its existing 1 KiB
tile-allocator shared reservation per block; these kernels store no analytic
values there. The reservation is visible in the archived PTX/ptxas reports.

Full retained storage at one million queries, MiB (C2; C4 differs by <2 KiB):

| Owner / lifetime | FP32 | FP64 |
|---|---:|---:|
| Core particle-hash producer | 136.063 | 160.063 |
| Boundary adjacency | 84.063 | 124.063 |
| Bounded analytic workspace | 10.281 | 20.562 |
| Requested pair values, consumed by query reduction | 112 | 224 |
| Requested query integrals | 56 | 112 |
| Sector/contact physical results | 24 | 44 |
| Caller query/support/axis/angle inputs | 32 | 64 |
| Geometry/search/static plan | <0.02 | <0.02 |
| **All reachable device allocations, aliases counted once** | **454.418** | **748.701** |

No winding cache, clipped-polygon array, sector scratch or contact scratch is
retained. Unused reverse adjacency and global angular groups are removed.
The fixture explicitly supplies capacity 2N, proven by its eight unit-length
edges and support 0.4; this is not a dense N*E default. The total includes all
results and producer/input storage, not just analytic workspace. CUDA pool
reserved peaks are 512/832 MiB, separately from used/retained storage.

Source manifests, all samples/stage costs, independent/reference inputs,
compiler reports, numerical/lifetime tests and rejected pre-audit candidates
are in the [external polygon archive](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-polygon-domain-20261119/README.md).
The remaining simulation task is a downstream canonical-consumer cutover,
followed by matched delta+ trajectories. The removed Scene bridge is not restored.

## Finite acceptance inventory

| Required family | FP32 CPU/CUDA | FP64 CPU/CUDA | Evidence / boundary |
|---|---|---|---|
| Fixed triangle jets and physical material conditioning | Pass | Pass | Unchanged 1e-5/1e-10 budgets; all four profiles; both material modes |
| Raw P0/P9 and ordinary P3/P9 values / coefficient transposes | Pass | Pass | Default bounded recomputation versus explicit cached weights |
| Differential P0/P3/P9 forward, standalone and joint loads | Pass | Pass | Independent moments and physical work; no forced experimental atomic path |
| R0/R3, P0–P3 point/affine and compact A/b | Pass | Pass | Four profiles, controls/cache, sampled independent material oracle |
| Local response, supplied G/Gᵀ and body force/torque | Pass | Pass | Practical reconstruction fixture, correctly sized hash domain |
| Eight-triangle walls, varying support and empty rows | Pass | Pass | 32²–1024² particle scaling; actual pair count, not particle count |
| Resident streams and preparation/search/update costs | Pass | Pass | Complete action, stage/launch counts and allocation-free reuse |
| Selected-type emitted instructions and static resources | Pass | Pass | Counter access denied: no claim of achieved occupancy/local traffic |

The consolidated FP64 regressions pass **651 CPU / 700 CUDA tests**, with
60 / 8 explicit skips and no failures or accepted xfails. FP32 broad regression
and final bounded-value/profile/wall/body regressions pass separately; their
sources and overlapping test selections are preserved in the archive. The
current source audit covers 66 constructor/update, 38 preparation, 40 field/
material and 64 consumer definitions, with zero known host-processing findings.
Both emitted-type audit bundles cover 28 material-producer, 30 value, 13 jet and
23 CPU-reduction modules without opposite-precision instructions. These source/
compiler checks do not constitute F6 whole-dependency enforcement.

## Storage decisions and numerical repairs

Raw moments and ordinary physical field values now use the existing bounded
worker policy, rather than one analytic workspace per pair. At 4,194,304 FP32
pairs, matched degree-nine raw workspace falls **7.375 GiB → 127.998 MiB**;
ordinary field moment/work/weight storage falls **9.094 GiB → 67.195 MiB**.
Raw action throughput rises **49.216 → 71.366 M/s** and ordinary values
**40.678 → 48.429 M/s**, at unchanged oracle budgets. These figures exclude
requested outputs/adjacency, which still scale with the requested result.

Explicit `transpose=True` retains weights for repeated coefficient operations.
Cached moments and weights share one array, translated in place once per query
generation. P9 weights alone occupy 880 MiB FP32 at four million pairs; default
values retain none. The cache's measured repeated-transpose rate is about
4,500 M/s, so it remains a justified explicit option, not the ordinary default.
The [field contract](fluxbridge-fields.md) specifies stage/update semantics.

Both material modes share bounded finite-edge integration and contractions.
Optional preparation retains only D*us (56 scalars/element at P3/P3). The former
29.41 GiB retained affine owner inventory is 1.81 GiB on matched owner roots
(2.01 GiB including active caller inputs); full polynomial exports are explicit.
The [material comparison](fluxbridge-direct-material.md) retains those exact
matched storage measurements and lower-storage alternatives.

The practical box-wall FP32 mixed-Hessian failure is repaired by physical edge
directions, nearer-endpoint normal coordinates and removing a common primitive
constant before rounding. Worst sampled wall-jet error is 6.515e-6, budget 1e-5.
CPU long coefficient reductions use element-lifetime selected-type compensation
(440 payload bytes at vector P9), not global scratch or wider arithmetic. See
[edge/primitive derivation](derivations/fluxbridge-wall-conditioning.md).
W2 material means now reuse the existing W6 collected profile algebra: the
3,072-particle reconstruction body's torque error falls 1.164e-5 → 3.758e-7.
See [profile derivation](derivations/fluxbridge-material-profile.md).

The W2 correction costs throughput on the matched P3 FP32 case: controls-only
point **89.77 → 73.74 M/s**, affine **80.66 → 67.76 M/s** and compact A/b
**203.40 → 201.54 M/s**. Both P3 comparison rows pass their sampled oracle;
the motivating assembled-body couple fails before the correction. This is a
reported accuracy/cost tradeoff, not a speedup. The W2 P9 reference producer
has static register spills; the raw/value/jet kernels below do not. These are
different analytic producers, and their resource claims must remain separate.

All rates below are **millions of actual query–triangle interactions/s**, wall medians. CPU is a Warp reference (1,024 field / 4,096 material queries), not native multicore. CUDA uses 4,194,304 interactions; scaling receipts also contain 65,536 and 1,048,576. Shared GPU access was permitted; these are achieved rates, not a peak claim. Errors use `max |actual−oracle|/(1+|oracle|)`; original budgets remain 1e-5 / 1e-10.

## Raw and field operators

| Operator (W2) | CPU FP32 | CPU FP64 | CUDA FP32 | CUDA FP64 | FP32 error | FP64 error |
|---|---:|---:|---:|---:|---:|---:|
| raw | 1.846 | 1.665 | 3715.502 | 347.294 | 1.47e-07 | 1.06e-15 |
| raw9 | 0.067 | 0.064 | 71.366 | 15.597 | 1.47e-07 | 1.30e-15 |
| field3 | 0.444 | 0.443 | 511.422 | 152.605 | 1.95e-08 | 1.98e-16 |
| field9 | 0.058 | 0.058 | 48.429 | 13.070 | 2.54e-08 | 1.61e-15 |
| field-transpose3 | 5.699 | 5.719 | 10973.562 | 4817.927 | 6.78e-08 | 2.96e-15 |
| field-transpose9 | 2.625 | 2.623 | 4499.896 | 1094.193 | 6.78e-08 | 1.12e-14 |
| transpose0 | 0.719 | 0.722 | 683.221 | 235.301 | 4.92e-08 | 9.44e-15 |
| transpose3 | 0.183 | 0.188 | 161.584 | 51.435 | 1.47e-07 | 1.39e-14 |
| transpose9 | 0.030 | 0.031 | 16.507 | 4.650 | 4.75e-07 | 1.05e-13 |

`raw` is P0; `raw9` exports all 55 query-centred monomials. `field*` returns a two-component polynomial value. `field-transpose*` explicitly caches weights: its rate excludes rebuilding them. `transpose*` is a standalone all-six-jet physical transpose and recomputes analytic moments. Joint and complete rates below use the same interactions.

| Degree | CUDA FP32 forward | standalone transpose | joint forward/transpose | complete | CUDA FP64 forward | standalone transpose | joint | complete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 799.195 | 683.221 | 647.187 | 340.554 | 252.777 | 235.301 | 221.200 | 162.831 |
| 3 | 179.296 | 161.584 | 146.709 | 122.707 | 53.125 | 51.435 | 42.364 | 37.926 |
| 9 | 17.496 | 16.507 | 24.433 | 23.560 | 4.194 | 4.650 | 4.532 | 4.344 |

## Material outputs, default original controls

Resistance degree is three; skeleton degree is P. `point` includes force/reaction/power/total dissipation, `affine` additionally gradient loads, and `integrals` exports compact resistance A and forcing b. The same physical bundles are checked against independent barycentric material oracles.

| Profile | P | Output | CPU FP32 | CPU FP64 | CUDA FP32 | CUDA FP64 | FP32 error | FP64 error |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| cubic | 0 | point | 0.584 | 0.519 | 699.100 | 42.951 | 3.15e-08 | 1.04e-12 |
| cubic | 0 | integrals | 0.504 | 0.453 | 789.996 | 44.045 | 4.90e-08 | 2.06e-12 |
| cubic | 1 | point | 0.237 | 0.223 | 227.557 | 17.554 | 2.98e-08 | 7.11e-13 |
| cubic | 1 | affine | 0.233 | 0.219 | 214.808 | 17.347 | 2.72e-08 | 6.66e-13 |
| cubic | 1 | integrals | 0.312 | 0.289 | 374.331 | 28.745 | 4.90e-08 | 2.06e-12 |
| cubic | 2 | point | 0.098 | 0.095 | 109.819 | 7.248 | 1.49e-08 | 5.18e-13 |
| cubic | 2 | affine | 0.098 | 0.094 | 101.321 | 7.219 | 3.02e-08 | 9.75e-13 |
| cubic | 2 | integrals | 0.206 | 0.193 | 250.287 | 17.602 | 4.90e-08 | 2.06e-12 |
| cubic | 3 | point | 0.046 | 0.045 | 65.865 | 3.195 | 4.59e-08 | 8.71e-13 |
| cubic | 3 | affine | 0.046 | 0.045 | 61.101 | 3.191 | 9.92e-08 | 6.73e-13 |
| cubic | 3 | integrals | 0.131 | 0.124 | 145.720 | 11.008 | 4.90e-08 | 2.06e-12 |
| w2 | 0 | point | 0.794 | 0.705 | 694.937 | 51.097 | 1.08e-08 | 3.09e-13 |
| w2 | 0 | integrals | 0.631 | 0.589 | 829.024 | 52.197 | 1.89e-08 | 6.49e-13 |
| w2 | 1 | point | 0.324 | 0.294 | 305.737 | 20.751 | 9.84e-09 | 2.27e-13 |
| w2 | 1 | affine | 0.320 | 0.288 | 291.564 | 20.478 | 1.27e-08 | 1.46e-13 |
| w2 | 1 | integrals | 0.374 | 0.351 | 601.250 | 33.231 | 1.89e-08 | 6.49e-13 |
| w2 | 2 | point | 0.156 | 0.145 | 136.234 | 9.094 | 1.60e-08 | 2.10e-13 |
| w2 | 2 | affine | 0.154 | 0.144 | 123.410 | 9.049 | 2.25e-08 | 2.54e-13 |
| w2 | 2 | integrals | 0.268 | 0.246 | 360.513 | 20.902 | 1.89e-08 | 6.49e-13 |
| w2 | 3 | point | 0.075 | 0.070 | 73.743 | 4.271 | 1.35e-08 | 2.68e-13 |
| w2 | 3 | affine | 0.071 | 0.070 | 67.756 | 4.259 | 2.63e-08 | 2.36e-13 |
| w2 | 3 | integrals | 0.190 | 0.175 | 201.543 | 13.485 | 1.89e-08 | 6.49e-13 |
| w4 | 0 | point | 0.689 | 0.639 | 856.457 | 59.383 | 4.11e-07 | 5.88e-15 |
| w4 | 0 | integrals | 0.577 | 0.540 | 974.117 | 60.681 | 1.91e-06 | 2.29e-14 |
| w4 | 1 | point | 0.334 | 0.308 | 280.025 | 24.412 | 4.54e-07 | 2.95e-15 |
| w4 | 1 | affine | 0.327 | 0.301 | 271.506 | 24.090 | 8.73e-07 | 3.04e-15 |
| w4 | 1 | integrals | 0.398 | 0.373 | 476.179 | 40.142 | 1.91e-06 | 2.29e-14 |
| w4 | 2 | point | 0.159 | 0.153 | 144.098 | 10.279 | 1.11e-06 | 4.60e-15 |
| w4 | 2 | affine | 0.158 | 0.152 | 127.497 | 10.220 | 9.65e-07 | 5.59e-15 |
| w4 | 2 | integrals | 0.276 | 0.260 | 306.650 | 24.631 | 1.91e-06 | 2.29e-14 |
| w4 | 3 | point | 0.077 | 0.075 | 78.488 | 4.682 | 6.07e-07 | 9.22e-15 |
| w4 | 3 | affine | 0.076 | 0.075 | 71.936 | 4.668 | 9.98e-07 | 7.96e-15 |
| w4 | 3 | integrals | 0.180 | 0.172 | 189.450 | 15.490 | 1.91e-06 | 2.29e-14 |
| w6 | 0 | point | 0.698 | 0.640 | 730.368 | 40.294 | 3.16e-08 | 2.74e-15 |
| w6 | 0 | integrals | 0.581 | 0.542 | 827.425 | 40.923 | 6.16e-08 | 1.56e-14 |
| w6 | 1 | point | 0.303 | 0.287 | 281.413 | 16.730 | 2.12e-08 | 3.59e-15 |
| w6 | 1 | affine | 0.295 | 0.280 | 262.531 | 16.480 | 1.16e-08 | 4.42e-15 |
| w6 | 1 | integrals | 0.373 | 0.347 | 574.755 | 25.474 | 6.16e-08 | 1.56e-14 |
| w6 | 2 | point | 0.132 | 0.127 | 165.665 | 8.245 | 2.32e-08 | 4.51e-15 |
| w6 | 2 | affine | 0.131 | 0.127 | 149.537 | 8.219 | 4.29e-08 | 3.74e-15 |
| w6 | 2 | integrals | 0.254 | 0.240 | 310.714 | 16.743 | 6.16e-08 | 1.56e-14 |
| w6 | 3 | point | 0.064 | 0.063 | 50.012 | 4.002 | 2.52e-08 | 3.63e-15 |
| w6 | 3 | affine | 0.064 | 0.063 | 47.299 | 3.992 | 2.38e-08 | 3.86e-15 |
| w6 | 3 | integrals | 0.164 | 0.157 | 201.341 | 11.187 | 6.16e-08 | 1.56e-14 |

## Constant resistance and optional preparation

R0 checks distinguish the low-order physical path from R3. Every row below passes the same material oracle; `controls / Du cache` reports both implementations. P0 affine is unsupported (there is no gradient skeleton law); no skipped affine result is counted as support.

| Profile | P | Output | CUDA FP32 controls / cache | CUDA FP64 controls / cache |
|---|---:|---|---:|---:|
| cubic | 0 | point | 850.722 / 850.041 | 37.750 / 37.951 |
| cubic | 0 | integrals | 858.384 / 869.386 | 38.444 / 38.494 |
| cubic | 3 | point | 138.902 / 144.177 | 11.111 / 11.178 |
| cubic | 3 | affine | 136.978 / 131.627 | 11.062 / 11.125 |
| cubic | 3 | integrals | 774.834 / 797.594 | 44.124 / 50.751 |
| w2 | 0 | point | 1286.937 / 1282.777 | 76.110 / 76.881 |
| w2 | 0 | integrals | 1337.223 / 1340.857 | 78.407 / 79.210 |
| w2 | 3 | point | 198.057 / 196.531 | 13.676 / 13.731 |
| w2 | 3 | affine | 188.939 / 179.457 | 13.607 / 13.614 |
| w2 | 3 | integrals | 822.300 / 849.290 | 52.632 / 62.511 |
| w4 | 0 | point | 1188.616 / 1185.610 | 75.516 / 75.097 |
| w4 | 0 | integrals | 1235.499 / 1224.227 | 77.614 / 77.727 |
| w4 | 3 | point | 179.857 / 182.146 | 15.749 / 15.879 |
| w4 | 3 | affine | 178.542 / 165.524 | 15.728 / 15.693 |
| w4 | 3 | integrals | 971.036 / 987.085 | 61.385 / 75.079 |
| w6 | 0 | point | 1052.451 / 1052.490 | 73.751 / 73.479 |
| w6 | 0 | integrals | 1094.449 / 1082.771 | 75.585 / 75.536 |
| w6 | 3 | point | 187.572 / 189.561 | 11.318 / 11.361 |
| w6 | 3 | affine | 182.250 / 173.008 | 11.275 / 11.304 |
| w6 | 3 | integrals | 814.299 / 838.671 | 41.188 / 46.938 |

## Response and physical reconstruction

| Complete consumer | CPU FP32 action / complete | CPU FP64 action / complete | CUDA FP32 action / complete | CUDA FP64 action / complete |
|---|---:|---:|---:|---:|
| response | 1.608 / 1.164 | 1.539 / 1.128 | 1839.461 / 781.499 | 289.260 / 217.938 |
| reconstruction/body loads | 1.031 / 0.628 | 0.910 / 0.568 | 870.826 / 133.570 | 84.384 / 52.894 |

Response solves the supplied device-local 2×2 system after analytic A/b production. Reconstruction applies supplied G and Gᵀ, assembles final particle forces and reduces element reactions to 64 body force/torque outputs; it uses three particles per distinct triangle. CUDA response has 3,670,016 actual pairs in 4,194,304 queries; reconstruction has 3,145,728 pairs/queries and 1,048,576 triangles. The corrected benchmark domain contains the full lattice.

All cells, preparation/search/stage times, launch counts and exact commands are in `operator-baseline.csv` and the source-pinned JSON receipts. No cached-contraction rate is presented as a complete integration rate.

## Sparse walls and bounded streams

The wall case uses 1,048,576 CUDA particles but only 24,576 candidate pairs; CPU uses 1,024 particles / 768 pairs. Counted pairs include exact-zero analytic interactions. Wall rates measure sparse complete actions, not saturated GPU throughput. The streams below use 65,536-query CUDA windows over 4,194,304 pairs (CPU: 256-query windows over 1,024 pairs).

| Path | CPU FP32 action / complete | CPU FP64 action / complete | CUDA FP32 action / complete | CUDA FP64 action / complete |
|---|---:|---:|---:|---:|
| eight walls P0 | 0.693 / 0.438 | 0.610 / 0.402 | 42.767 / 16.715 | 17.727 / 10.635 |
| eight walls P3 | 0.216 / 0.175 | 0.207 / 0.169 | 23.601 / 12.589 | 9.455 / 5.579 |
| eight walls P9 | 0.034 / 0.031 | 0.033 / 0.030 | 5.509 / 4.370 | 2.096 / 1.119 |
| stream field3 | 0.279 / 0.264 | 0.275 / 0.260 | 27.098 / 26.794 | 20.269 / 20.063 |
| stream field9 | 0.053 / 0.052 | 0.053 / 0.052 | 14.558 / 14.522 | 6.550 / 6.552 |
| stream transpose3 | 0.117 / 0.114 | 0.117 / 0.114 | 21.455 / 21.227 | 13.013 / 12.914 |
| stream transpose9 | 0.022 / 0.022 | 0.022 / 0.022 | 11.821 / 11.803 | 3.512 / 3.506 |

## Static selected-kernel resources

Values are `registers/thread; stack bytes; spill load/store bytes; shared bytes/block`, from ptxas, not executed memory traffic or achieved occupancy. Raw/value/translation blocks have 256 threads; joint P3 uses 256 and joint/standalone P9 uses 32.

| Kernel | FP32 | FP64 |
|---|---:|---:|
| raw P9 | 108; 0; 0/0; 1024 | 179; 0; 0/0; 1024 |
| values P9 | 140; 0; 0/0; 1024 | 174; 0; 0/0; 1024 |
| cached P9 | 34; 0; 0/0; 1024 | 40; 0; 0/0; 1024 |
| joint P3 | 178; 0; 0/0; 1024 | 190; 0; 0/0; 1024 |
| joint P9 | 147; 0; 0/0; 128 | 182; 0; 0/0; 128 |
| transpose P9 | 142; 0; 0/0; 128 | 187; 0; 0/0; 128 |

W2 material producer resources (same format; reference blocks 64 threads, finite FP32/FP64 blocks 256/128):

| Producer | FP32 | FP64 |
|---|---:|---:|
| W2 P2 finite | 62; 0; 0/0; 1024 | 90; 0; 0/0; 6656 |
| W2 P2 reference | 80; 120; 0/0; 1792 | 140; 240; 0/0; 3328 |
| W2 P9 finite | 164; 0; 0/0; 1024 | 150; 0; 0/0; 20992 |
| W2 P9 reference | 255; 296; 324/300; 14336 | 255; 1696; 3972/3052; 28416 |

## Rates below one million and window costs

The four CUDA rows below one million/s are FP64 latency/ownership cases:

| Case | Actual interactions | Measured M/s | Work distribution |
|---|---:|---:|---|
| P9 standalone, 65,536-query distributed case | 65,536 | 0.313 | Only 2,048 element-owning threads; large case reaches 4.650 M/s |
| P9 eight walls, 256² particles, action / complete | 6,144 | 0.560 / 0.511 | 192 active 32-thread groups over 188 SMs, plus full particle outputs/search |
| P9 eight walls, 512² particles, complete | 12,288 | 0.904 | 384 active groups; 1024² case reaches 1.119 M/s complete |

These small active sets are not CUDA throughput references. Wall action latency
is approximately 11 ms across the first two sizes; increasing active pairs raises
its achieved rate. This is structural launch/ownership evidence, not measured
occupancy. Small-batch tuning is deferred by user direction. CPU sub-million
rows remain the explicitly deferred native multicore finding, not a silent
numerical fallback or an accepted failure.

Explicit windows repeat borrowed-hash/search work. At FP64 P3, stream complete
rates fall 49.123 → 20.063 M/s from 1,048,576 → 4,194,304 pairs with fixed
65,536-query windows; full-batch values reach 152.605 M/s at the latter size.
This measured cost is not hidden as warmed contraction throughput. Full batches
are the default and now have bounded analytic workspace; callers select streams
for their query/adjacency storage tradeoff. No efficiency/plateau guarantee is
claimed for fixed-window scaling.

## Limits and reproducibility

The GPU is an RTX PRO 6000 Blackwell Workstation Edition, 188 SM, sm120;
CPU Core Ultra 9 285K; Warp 1.17.0. FP64 scalar peak is 1/64 FP32. Static
registers/spills are compiler evidence, not achieved occupancy or executed local
traffic. Hardware counters are unavailable; allocator peaks are now measured in the separate [F6 report](fluxbridge-execution.md).
The largest sampled CUDA rates are achieved references, not asserted plateaus: standalone P3 and reconstruction still improve materially between the two largest scales. Small/windowed batches and few active wall pairs measure latency/ownership,
not saturated interaction throughput. CPU rates below one million/s are retained
as the explicitly deferred native multicore optimization finding.

The F5 acceptance archive measures the published triangle foundation domain.
Later consumer checks have their own domains and costs.

| Consumer | Current scope and limits | Measurements |
|---|---|---|
| Triangle W^5 | Four-kernel P0 scalar, gradient and Hessian and scalar x and y first moments. Raw scalars and derivatives reach degree nine for all four kernels in both precisions. | [Powered operators](#fifth-power-term-extension) |
| Wedge and viscosity | Triangle and polygon sector areas; Morris and projected viscosity moments and the fixed C2 no-slip consumer. Circular turning frames remain open. | [Sector areas](fluxbridge-direct-triangles.md) · [Viscosity](fluxbridge-incompressible.md) |
| Torque and moving contact | Triangle point-material force and torque cover P0–P3 resistance with constant skeleton velocity for C2/C4/C6/cubic, including streamed loads. Compact and single-axis spanning triangles and directed polygons select periodic hits on authored physical sides. | [Material](fluxbridge-direct-material.md) · [World contact](fluxbridge-frontend.md#entry-point-body-sets-and-named-terms) |
| Polygon interior fields | Fixed ordinary polygon fields cover P0–P3 values, gradients, Hessians and physical coefficient loads on all four kernels. Periodic actions have a separate [release inventory](../parked/plan-fluxbridge-2d-closeout.md). | [Canonical field contract](fluxbridge-frontend.md#construct-and-prepare) |
| Implicit discs and cylinders | Discs use typed Core search and analytic evaluation. The [2D closeout](../parked/plan-fluxbridge-2d-closeout.md) records the qualified disc fields, materials, contact and viscosity actions. Cylinders are a later 3D milestone. | [Disc accuracy and primitive throughput](derivations/fluxbridge-disc-scalar.md) |
| Forced direct-atomic transpose | Failed numerical qualification. Production uses the grouped reduction. | No accepted throughput |

The distant-edge certificate bounds exact-arithmetic truncation. Separate
physical tests check the published budgets.

[Exact sources, command receipts, all cells, rejected fixtures and static reports](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-f5-acceptance-20261118/README.md)
are outside this checkout. `operator-baseline.csv` includes each dtype/device,
profile/degree/output and both material modes; raw JSON contains preparation,
search, stage, launch, graph, reusable-buffer and complete-action details.

## Initial W2 fifth-power correctness

This table preserves the first scalar/x-gradient checkpoint; it is superseded
for current coverage by the [term extension below](#fifth-power-term-extension).
It qualifies neither the full weighted family nor complete throughput. Independent refined polar quadrature checks
13 geometries at supports 1 and 0.7 on actual selected-type inputs, on CPU and
RTX PRO 6000 Blackwell CUDA. See the
[positive Bernstein/tail derivation](derivations/fluxbridge-power5-scalar.md).

| Output | CPU FP32 max scaled error | CUDA FP32 | CPU FP64 | CUDA FP64 | Cells per dtype/device | M interactions/s |
|---|---:|---:|---:|---:|---:|---|
| P0 integral W2^5 | 5.313e-7 | 5.313e-7 | 1.985e-15 | 1.985e-15 | 26 | Not measured |
| P0 integral d_x(W2^5), equal to 5*T_x | 6.542e-6 | 6.542e-6 | 1.307e-14 | 1.307e-14 | 26 | Not measured |

The former scalar failure was cancellation of regular Green edge terms with
absolute sum **0.447983** to obtain only **2.95817e-7** (condition factor
1.51 million). The repair evaluates a factored remaining-mass Green field for
distant exterior triangles, anchored at the support boundary. Tail-edge absolute
sum is **3.14633e-7** and the factor is **1.064**. It uses ordinary selected-type
arithmetic; no promoted inputs, paired arithmetic, numerical integration,
profile tables or new analytic buffers. The near-query/interior regular chart
is retained. Changing only the final reduction would not repair the lost digits.

| Exterior scalar witness | CPU FP32 before, relative error | CUDA FP32 before, diagnostic edge sum | CPU/CUDA FP32 after, relative error | CPU/CUDA FP64 after |
|---|---:|---:|---:|---:|
| h=1 | 4.90% | 13.55% | 1.123e-7 | 1.969e-15 |
| h=0.7, normalized | 72.90% | 72.90% | 2.814e-7 | 1.611e-15 |

Before CUDA values are explicit edge diagnostics, not a formerly qualified CUDA
frontend. The earlier CUDA refusal is removed after current canonical checks.
The expanded exterior matrix includes a rotated triangle, clipped wall and
corner; its worst scalar relative error is **4.110e-6 FP32 / 4.296e-15 FP64**
on both devices. These checks enforce relative error <=1e-5/1e-10 **in addition
to** the unchanged scaled budgets; the former absolute-only pass cannot hide
this defect again. No universal bound for arbitrary shrinking geometry is claimed.

| Resident integration kernel, sm_120 compiler report | FP32 registers | FP64 registers | Stack / spill stores / spill loads |
|---|---:|---:|---|
| Scalar | 93 | 158 | 0 / 0 / 0 bytes, both types |
| X-gradient | 78 | 136 | 0 / 0 / 0 bytes, both types |

That checkpoint's generated code has zero opposite-precision arithmetic instructions. Ptxas
also reports 1 KiB/block of Warp's generated tile-storage prologue; no analytic
shared array is added. These are static compiler results, not measured occupancy
or executed traffic. Analytic workspace and device profile tables remain **zero
bytes**; existing interaction/query result buffers remain allocated. Changed-input
resident repeats retain all pointers and allocate zero native bytes, with host
numerical libraries, casts, readback, sync and warmed allocations blocked.

That checkpoint's complete CPU/CUDA regression run passes 91 tests, including ordinary frozen
triangle jets, units/support scaling, both analytic line charts, exact positive
profile identities and unsupported-request rejection before compilation. Direct
line oracles refine from 70 to 90 digits independently of runtime recurrences.
Performance was deliberately unmeasured under shared GPU use. Complete
throughput and occupancy/traffic remained unqualified at that checkpoint.
The current P0 extension, explicit rejections and resource limits are recorded
below; the rejected weighted candidate is not canonical support.

Reproduce with `scripts/bench/fluxbridge_power5_scalar.py --device cpu` or
`--device cuda:0`; `--compiler-only --precision float32` / `float64` records
selected-type PTX and static resources without GPU timing. Receipts, exact
commands and source snapshots are in the
[external cancellation archive](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-power5-cancellation-20261119/README.md).

## Fifth-power term extension

The canonical extension has the following **numerical** request domain; complete
cost/allocator-peak acceptance remains open. Failed candidates are withdrawn
before device setup, including mixed bundles containing rejected requests.

| W^5 requests | FP32 | FP64 |
|---|---|---|
| P0 scalar, all four kernels | Available | Available |
| P0 Hessian, all four kernels | Available | Available |
| P0 gradient, all four kernels | Available | Available |
| Linear scalar, x or y weight, all four kernels | Available | Available |
| Raw linear through octic derivative bundles, all four kernels | Available | Available |
| Raw quadratic through quartic scalar bundles, all four kernels | Available | Available |
| Raw quintic and sextic scalar bundles | Available for all four kernels | Available for all four kernels |
| Raw septic scalar bundles | Available for all four kernels | Available for all four kernels |
| Raw octic scalar bundles | Available for all four kernels | Available for all four kernels |
| Raw ninth-degree scalar bundles | Available for all four kernels | Available for all four kernels |
| Raw ninth-degree derivative bundles, all four kernels | Available | Available |
| Scalar or derivative weights above degree nine | Rejected | Rejected |

The original 13-geometry CPU and CUDA inventory checked 598 supported cells per device at
1e-5 / 1e-10. The local C6 gradient check covers both components on
13 geometries at two supports (52 outputs per device and precision). Exterior scalars also require relative
accuracy. Regression tests separately exercise supports 1 and 0.7, mixed/reversed/
repeated requests, whole-path resident guards, changed inputs, empty/poisoned
outputs and zero warmed allocations. Rejection tests are not numerical support.

The degree-nine replay before the later FP32 scalar additions passes 6,400
admitted FP32 cells and all 6,600 FP64 cells on each device. It records
200 expected FP32 guards. CPU and
CUDA share the same authored runtime source for this replay. The C6 FP32
quintic regular chart and the cubic FP32 ninth Hessian split have separate
source-matched controls.
[Complete degree-nine inventory](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-inventory-degree-nine-20261123/README.md)

| Powered kernel / P0 output | CPU FP32 error | CUDA FP32 error | CPU FP64 error | CUDA FP64 error | M interactions/s, all devices/types |
|---|---:|---:|---:|---:|---|
| w2 / scalar | 9.246e-08 | 9.246e-08 | 7.030e-16 | 7.030e-16 | Not measured |
| w2 / gradient vector (5 × tensile) | 1.525e-06 | 1.525e-06 | 3.445e-15 | 3.445e-15 | Not measured |
| w2 / symmetric Hessian | 1.095e-06 | 1.095e-06 | 2.680e-14 | 2.680e-14 | Not measured |
| w4 / scalar | 3.465e-07 | 3.465e-07 | 1.459e-15 | 1.459e-15 | Not measured |
| w4 / gradient vector (5 × tensile) | 6.314e-06 | 4.942e-06 | 9.347e-15 | 9.347e-15 | Not measured |
| w4 / symmetric Hessian | 7.963e-07 | 7.963e-07 | 6.536e-14 | 6.536e-14 | Not measured |
| w6 / scalar | 4.809e-07 | 4.809e-07 | 2.994e-15 | 2.994e-15 | Not measured |
| w6 / gradient vector (5 × tensile) | 3.004e-6 | 2.888e-6 | 2.472e-14 | 2.472e-14 | CPU 0.105 / 0.085; CUDA 216.3 / 30.77 |
| w6 / symmetric Hessian | 9.952e-07 | 9.952e-07 | 2.102e-13 | 2.102e-13 | Not measured |
| cubic / scalar | 4.579e-08 | 4.579e-08 | 2.903e-16 | 2.903e-16 | Not measured |
| cubic / gradient vector (5 × tensile) | 9.895e-07 | 9.895e-07 | 1.768e-15 | 1.768e-15 | Not measured |
| cubic / symmetric Hessian | 5.059e-07 | 5.059e-07 | 7.109e-15 | 7.109e-15 | Not measured |

The separate **rejected candidate** matrix (before canonical withdrawal) checks 330 requests on five fixtures per kernel: **117 of
6,600 cells fail**, comprising 116 exterior scalar relative failures and one
scaled-error failure. No expected failure counts as support. The exterior
weighted angular reconstruction is rejected in these failed cells; an algebraic
formula compiling is not an acceptable numerical implementation.

| Kernel | Failed cells / 1,650 | Worst positive exterior y^9 relative error | Worst scaled error across all cells |
|---|---:|---:|---:|
| w2 | 28 | 15.36% | 2.437e-06 |
| w4 | 31 | 55.56% | 4.942e-06 |
| w6 | 35 | 149.33% | 1.432e-05 |
| cubic | 23 | 7.24% | 1.045e-06 |

C6's exterior y^9 result is 3.28082e-17 versus the positive reference
1.31587e-17: 2.49 times the reference, not a sign error. The
additional C6 scaled-error failure is `alpha=(0,1), derivative=(1,1)` on the
rotated thin triangle: 1.432e-5, above 1e-5. The positive exterior oracle's
coarse/refined relative agreement is checked separately; a small absolute
reference is not permission to accept a bad relative result.

These failures belong to the withdrawn angular reconstruction. The subsequent
public degree-nine replay passed all 6,600 FP64 cells and 6,400 admitted FP32
cells per device. Subsequent frozen replays extend the public FP32 raw scalar
families through degree nine for all four triangle kernels. The live
inventory admits all 220 FP32 scalar requests through degree nine
and all 1,320 raw scalar, gradient and Hessian requests through that
degree in both precisions. Field derivatives and
coefficient-load bundles have separate degree and resource limits.
[Degree-nine replay and frozen source](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-inventory-degree-nine-20261123/README.md)
· [Current raw qualification and inventory](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The [connected-square shifting replay](fluxbridge-direct-triangles.md#sun-and-michel-shifting-on-a-connected-triangle-wall)
checks the unweighted ordinary and fifth-power gradient at physical support
`H = 3 dx` with the downstream fluid and wall assembly. It independently
resolves the clipped C6 fifth-power gradient and the ordinary gradient
direction used by Michel. The table above records the weighted request guards.

The former P0 C6 thin y-gradient exceeded budget at h=0.7 (1.297e-5).
The shared tensile boundary primitive gives 2.263e-6 CPU and 2.081e-6 CUDA
on that input. On the small exterior triangle both signed components also
pass 1e-5 relative error. The standalone gradient retains zero pair
results and zero analytic workspace in both precisions. At 1,048,576 interactions,
CUDA rates including Core hash refresh and search were 172.0/29.52 M/s.
The FP32/FP64 query kernels use 102/247 registers per thread and zero
driver-reported local bytes. FP64 raw evaluation fell from 244.74 to 34.08 ms
and freed 16 MiB of pair storage on this workload. The CPU rates above use
16,384 interactions. Scalar Warp edge evaluation dominates their cost.
[FP32 and previous FP64 measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-raw-power5-gradient-20261123/README.md) ·
[Current FP64 accuracy, sources and scaling](../../warpSPHDevelopment/curvatureBoundaries/results/c6-fp64-direct-gradient-20261123/README.md)

The two new direct weight vectors also drive live constant fields and their
physical coefficient loads. This table uses 16,384 live pairs on CPU and
1,048,576 on CUDA. Each physical field has one component. The action rate
includes checking inputs, evaluating both weights and writing the output.

| Operator | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 W⁵ linear moments, constant field | 0.870 | 0.570 | 1,300.1 | 33.69 |
| C2 W⁵ linear moments, coefficient loads | 0.886 | 0.573 | 1,248.3 | 33.58 |
| C6 W⁵ raw gradient, constant field | 0.098 | 0.084 | 217.3 | 30.23 |
| C6 W⁵ raw gradient, coefficient loads | 0.103 | 0.085 | 214.7 | 30.18 |
| Cubic W⁵ linear moments, raw | 0.624 | 0.296 | 1,056.2 | 17.85 |
| Cubic W⁵ linear moments, constant field | 0.620 | 0.303 | 953.2 | 17.57 |
| Cubic W⁵ linear moments, coefficient loads | 0.621 | 0.304 | 927.9 | 17.53 |

The CPU rows spend most of the action in serial edge integration. All rows
use the existing field/transpose contractions with live values and zero
warmed allocations. [Complete update costs and source manifests](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-raw-power5-gradient-20261123/README.md)
The cubic first-moment actions report zero CUDA compiler-local bytes in both
precisions. [Cubic split-knot accuracy and batch scaling](derivations/fluxbridge-power5-first-moments.md#cubic-spline)

The default raw P0 scalar/Hessian actions now reduce directly over resident
adjacency. At 1,048,576 pairs they remove 4/8 MiB of scalar pair output and
12/24 MiB of Hessian pair output in FP32/FP64. The prior collected action
remains available with explicit `transpose=True`. Both paths retain zero
analytic workspace and make zero warmed allocations. CPU rates below one
million pairs/s reflect the serial recurrence over triangle edges.

| Bounded P0 bundle | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 scalar | 0.660 | 0.459 | 1142.5 | 24.04 |
| C4 scalar | 0.387 | 0.306 | 780.3 | 14.15 |
| C6 scalar | 0.224 | 0.192 | 267.3 | 14.91 |
| Cubic scalar | 0.479 | 0.249 | 820.4 | 14.13 |
| C2 Hessian | 0.340 | 0.172 | 671.2 | 10.57 |
| C4 Hessian | 0.210 | 0.108 | 386.6 | 6.21 |
| C6 Hessian | 0.093 | 0.073 | 264.7 | 4.25 |
| Cubic Hessian | 0.399 | 0.209 | 642.8 | 10.76 |

For a pure C6 FP64 P0 scalar bundle, the default driver-JIT PTX specialization uses Warp CUDA
optimization level 2 on the measured Blackwell device. The combined
analytic action and its edge recurrences are unchanged. At 1,048,576
standard interactions, raw, collected, field and coefficient-load rates
increase from 8.74 / 8.70 / 8.87 / 8.86 to 14.91 / 14.52 / 14.96 / 14.72
M/s. The exterior comparison increases from 4.03 / 4.03 / 4.04 / 4.04
to 4.33 / 4.31 / 4.33 / 4.35 M/s. The serial Warp CPU recurrence runs
at 0.189–0.194 M/s on the standard case and 0.077–0.079 M/s on the
exterior case at 16,384 interactions. Both CPU and CUDA return identical
values to the previous code in the 26 independent public comparisons
per device, with maximum scaled error 3.991e−15 and exterior relative
error 9.318e−15.

O2 PTX uses 224 / 222 / 224 / 230 registers per thread with zero
driver-reported local bytes, down from 96 / 72 / 120 / 112 local bytes
at O3. The measured 16.67% theoretical occupancy ceiling is unchanged.
The 48 CUDA and 32 CPU scaling rows and the final module-registration
replays use zero analytic workspace and zero warmed allocations. Only explicit collected evaluation retains
pair results, at eight bytes per interaction. An explicit optimization
level and the selected CUDA output format are respected at evaluator
construction. Distinct module identities keep the settings isolated in the
same process. The direct CUBIN control uses the original O3 local frames.
Explicit O2 CUBIN uses 296 local bytes in the diagnostic and remains
outside this storage qualification. Hardware spill traffic is unavailable.
[Matched compiler, accuracy and scaling evidence](../../warpSPHDevelopment/curvatureBoundaries/results/power5-c6-p0-ptx-o2-20261124/README.md)

The prior split regular/exterior candidate reached 9.00 M/s with 88
peak compiler-local bytes and two launches.
[Matched accuracy, storage and scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-bounded-p0-20261123/README.md)
· [C6 FP32 near-edge Hessian replay](../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-low-mixed-20261123/README.md)

The same default PTX compiler setting qualifies the pure C6 FP64
first-moment bundle. CUDA scaling covers 65,536, 262,144 and 1,048,576
interactions. At 1,048,576 interactions, the five active routes measure
the following warmed action rates.

| C6 FP64 P1 action | Previous M/s | Scoped O2 PTX M/s | Scoped registers/thread |
|---|---:|---:|---:|
| Raw x/y | 12.04 | 16.71 | 218 |
| Caller-bound raw x/y | 12.18 | 16.58 | 218 |
| Explicit caller-owned pair output | 12.48 | 16.69 | 206 |
| Field | 12.04 | 16.61 | 218 |
| Coefficient loads | 12.17 | 16.62 | 216 |

All five routes move from 24 local bytes to zero, with zero analytic
workspace or warmed allocations. The caller-owned pair output costs
16 bytes per interaction. Pure direct evaluation does not create a
retained pair cache when transpose preparation is requested. The
26-case CPU and CUDA checks agree bitwise with their previous builds.
Maximum scaled error is 8.191e−15 and exterior relative error is
1.226e−14 across devices. The CPU action runs near 0.24 M/s at 16,384
interactions on its serial recurrence. Compiler overrides and mixed
bundles retain inherited settings.
[Matched C6 FP64 P1 measurements](../../warpSPHDevelopment/curvatureBoundaries/results/power5-c6-p1-ptx-o2-20261124/README.md)

Pure raw fifth-power bundles also reduce directly over resident adjacency.
The matched mixed bundle requests all six unweighted components and both
linear scalars. It removes 32/64 MiB of retained pair results in FP32/FP64
at 1,048,576 pairs. Both paths have zero analytic workspace and warmed
allocations. The CUDA FP64 C4 and C6 bounded actions use peak local frames
of 16 and 96 bytes. The C6 collected control uses 72 bytes. The other
measured mixed bundles report zero local bytes. Interleaved public actions
give comparable CPU rates. CUDA FP32 improves in each kernel. CUDA FP64 C2
and cubic lose about four and ten percent, respectively, and the other two
rates are comparable.

| Unweighted jet and linear scalars | CPU FP32 collected / bounded M/s | CPU FP64 collected / bounded M/s | CUDA FP32 collected / bounded M/s | CUDA FP64 collected / bounded M/s |
|---|---:|---:|---:|---:|
| C2 | 0.118 / 0.117 | 0.063 / 0.062 | 188.1 / 216.8 | 3.79 / 3.64 |
| C4 | 0.072 / 0.072 | 0.041 / 0.041 | 116.3 / 133.8 | 2.24 / 2.24 |
| C6 | 0.040 / 0.040 | 0.028 / 0.028 | 60.1 / 69.3 | 2.03 / 2.09 |
| Cubic | 0.116 / 0.116 | 0.058 / 0.058 | 92.3 / 187.7 | 2.97 / 2.68 |

[Mixed bundle accuracy, storage and scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-bounded-powered-bundles-20261123/README.md)

The mixed ordinary and advanced fifth-power controls share one adjacency
and retain zero pair results or analytic workspace. The C2/C4/C6 direct
ordinary stage has 16/32 CUDA local bytes in FP32/FP64. The cubic ordinary
plan has zero local bytes, with 24 bytes in one FP64 powered stage. Those
nonzero resource gates remain open. The long weighted recurrence and
separate query launches limit the C4 and C6 FP64 CUDA rates below one
million pairs/s. CPU rates also
reflect the serial recurrence. The largest batches use 16,384 CPU and
1,048,576 CUDA pairs.

| Mixed ordinary and powered bundle | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 | 0.041 | 0.015 | 85.57 | 1.254 |
| C4 | 0.025 | 0.010 | 48.71 | 0.826 |
| C6 | 0.021 | 0.007 | 33.61 | 0.578 |
| Cubic | 0.028 | 0.015 | 38.81 | 1.127 |

[Direct ordinary and powered mixed scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-ordinary-mixed-20261123/README.md)
· [Cubic ordinary plan and powered scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-cubic-ordinary-mixed-20261123/README.md)

The mixed quadratic-scalar control adds all three ordinary quadratic
values through the local plan. At the same batch sizes the CUDA FP32
stages report zero local bytes. The ordinary FP64 local frames are 176
bytes for C2/C4/C6 and 448 bytes for cubic. One C4 powered stage uses
eight bytes. The local-storage gates remain open.

| Mixed bundle with ordinary quadratic scalars | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 | 0.042 | 0.022 | 98.21 | 2.306 |
| C4 | 0.028 | 0.018 | 47.60 | 1.872 |
| C6 | 0.051 | 0.018 | 108.12 | 1.316 |
| Cubic | 0.033 | 0.035 | 51.92 | 2.590 |

[Quadratic ordinary accuracy and scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-ordinary-quadratic-mixed-20261123/README.md)

The 33-term ordinary jet comparison includes all quadratic derivatives
and keeps the same explicit storage contract. CUDA compiler-local frames
are 256/256/256/696 bytes in FP32 and 848/848/848/1,288 in FP64, in
C2/C4/C6/cubic order. The local-storage gates stay open.

| Mixed bundle with ordinary quadratic jets | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 | 0.054 | 0.032 | 80.48 | 2.257 |
| C4 | 0.036 | 0.026 | 42.15 | 1.845 |
| C6 | 0.048 | 0.018 | 79.13 | 1.300 |
| Cubic | 0.038 | 0.031 | 43.82 | 2.506 |

[Mixed quadratic jet scaling and resource details](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-ordinary-quadratic-mixed-20261123/README.md)

The full 39-term ordinary quadratic-weight jet includes the ordinary
linear Hessians in the same bounded union. At 262,144 live CUDA pairs,
compiler-local frames are 424/424/424/944 bytes FP32 and
1,064/1,064/1,064/1,584 bytes FP64. These gates stay open.

| Mixed bundle with all 39 ordinary jet terms | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 | 0.050 | 0.030 | 72.13 | 2.07 |
| C4 | 0.034 | 0.026 | 38.16 | 1.69 |
| C6 | 0.053 | 0.018 | 71.63 | 1.19 |
| Cubic | 0.033 | 0.020 | 39.16 | 2.29 |

[Full quadratic-weight mixed jet sweep](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-ordinary-quadratic-mixed-20261123/README.md)

The ordinary cubic-weight jet has 63 ordinary terms and one fifth-power
Hessian. Its largest CPU and CUDA batches are 16,384 and 1,048,576 live
pairs. It retains zero pair results or workspace and makes zero warmed
allocations. CUDA local frames are 1,328 bytes FP32 and 2,160 bytes FP64
for C2/C4/C6, and 2,160/3,000 for cubic. These resource gates remain open.

| Mixed bundle with all 63 ordinary jet terms | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 | 0.041 | 0.025 | 62.79 | 2.18 |
| C4 | 0.029 | 0.020 | 35.75 | 1.79 |
| C6 | 0.039 | 0.015 | 57.34 | 1.27 |
| Cubic | 0.023 | 0.020 | 33.52 | 2.35 |

[Cubic ordinary mixed accuracy and scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-ordinary-cubic-mixed-20261123/README.md)

A private cubic FP64 six-stage derivative grouping reduced the 3,000-byte
local frame to 224 bytes. It repeated primitive work and increased static
plan storage by 34,636 bytes. At the same batches, throughput fell from
2.35 to 1.46 M pairs/s on CUDA and from 0.020 to 0.007 on CPU. The single
ordinary stage remains in use and its local-storage gate stays open.

The mixed unweighted fifth-power jet and first moments use the same
bounded ordinary route. At 1,048,576 live pairs, this removes 284/568 MiB
of FP32/FP64 pair results. It also removes 43,122,688/86,245,376 workspace
bytes for C2/C4/C6 and 82,395,136/134,217,376 for cubic. The bounded ordinary
CUDA stages retain the 63-term compiler-local frames above. The CPU rows
use 16,384 live pairs.

| Mixed unweighted jet and first moments | CPU FP32 collected / bounded M/s | CPU FP64 collected / bounded M/s | CUDA FP32 collected / bounded M/s | CUDA FP64 collected / bounded M/s |
|---|---:|---:|---:|---:|
| C2 | 0.042 / 0.033 | 0.023 / 0.024 | 58.79 / 69.59 | 3.144 / 3.191 |
| C4 | 0.024 / 0.025 | 0.017 / 0.018 | 43.00 / 52.39 | 1.980 / 2.012 |
| C6 | 0.017 / 0.017 | 0.013 / 0.013 | 32.82 / 35.81 | 1.915 / 1.899 |
| Cubic | 0.023 / 0.019 | 0.017 / 0.015 | 38.50 / 41.68 | 1.921 / 2.442 |

[Bounded and collected mixed raw accuracy, storage and scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-p0-p1-ordinary-mixed-20261123/README.md)

The raw-only gradient bundles return four fixed-weight derivatives per query.
The largest timed batches use 16,384 live pairs on CPU and 1,048,576 on CUDA.

| Linear-gradient kernel | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 | 0.255 | 0.144 | 458.7 | 7.85 |
| C4 | 0.378 | 0.085 | 411.4 | 4.42 |
| C6 | 0.217 | 0.052 | 267.2 | 2.95 |
| Cubic | 0.248 | 0.127 | 193.0 | 6.03 |

These actions retain zero pair results and analytic workspace, with no warmed
allocations. The CPU rates fall below one million pairs/s because each worker
uses a serial analytic edge recurrence. CUDA C6 FP64 reports eight local bytes
per thread, so its local-storage gate stays open. All other rows report zero.
The measured C6 FP64 split by diagonal and cross terms was slower at
1.73 M pairs/s and used 16 local bytes in its diagonal kernel. The combined
action is retained. Achieved occupancy and executed spill traffic were unavailable.
[Accuracy, source and complete path timings](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-linear-gradients-20261123/README.md)
· [FP32 C4/C6 regular-chart update](../../warpSPHDevelopment/curvatureBoundaries/results/power5-linear-derivatives-near-edge-20261123/README.md)

The raw linear Hessian bundles return six fixed-weight derivatives. They
retain zero pair/workspace bytes and make no warmed allocations. The two
C6 FP64 stages use 254 and 255 registers per thread and zero CUDA local bytes.
The other Hessian stages also report zero local bytes. Measured CPU rates below
one million pairs/s come from the serial analytic edge recurrence. The largest
timed batches use 16,384 CPU and 1,048,576 CUDA pairs.

| Linear Hessian kernel | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 | 0.105 | 0.046 | 182.9 | 2.63 |
| C4 | 0.212 | 0.192 | 224.0 | 7.84 |
| C6 | 0.107 | 0.050 | 156.5 | 2.38 |
| Cubic | 0.118 | 0.055 | 96.3 | 2.58 |

[Accuracy, source and complete path timings](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-linear-hessians-20261123/README.md)

The raw quadratic bundle returns x², xy and y² with zero retained pair/workspace
bytes and no warmed allocation. These rates use 16,384 pairs on CPU and
1,048,576 on CUDA. The serial edge recurrence puts all measured CPU rates below
one million pairs/s. The CUDA C6 FP64 producer reports 16 local bytes per
thread, so its local-storage gate stays open. The other producers report zero.
Separating the C6 square weights from xy lowered the diagonal frame to eight
bytes and lowered the complete action rate from 4.76 to 3.31 M pairs/s.

| Quadratic scalar kernel | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 | 0.376 | 0.303 | 751.2 | 15.22 |
| C4 | 0.200 | 0.170 | 234.2 | 8.39 |
| C6 | 0.108 | 0.093 | 147.2 | 4.76 |
| Cubic | 0.271 | 0.145 | 486.8 | 7.86 |

[Accuracy, source and complete path timings](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-quadratic-scalars-20261123/README.md)

The raw cubic bundle returns x³, x²y, xy² and y³. These rates use 16,384
CPU and 1,048,576 CUDA interactions. The serial edge recurrence limits CPU
rates below one million pairs/s. The C6 FP64 CUDA stage uses 16 local bytes,
so its resource gate stays open. The other stages report zero local bytes.
All rows retain zero pair/workspace bytes and make no warmed allocations.

| Cubic scalar kernel | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 | 0.392 | 0.336 | 772.3 | 16.92 |
| C4 | 0.209 | 0.186 | 456.6 | 8.94 |
| C6 | 0.115 | 0.105 | 249.7 | 5.32 |
| Cubic | 0.224 | 0.108 | 405.2 | 6.07 |

[Accuracy, source and complete path timings](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-cubic-scalars-20261123/README.md)

The raw quartic bundle returns the five degree-four scalar weights. Every
stage retains zero pair and workspace bytes and has zero warmed allocations.
The serial edge recurrence puts CPU rates below one million pairs/s. CUDA
FP32 reports zero local bytes. The FP64 stages report 24, 16, 64 and 8 local
bytes for C2, C4, C6 and cubic, leaving their resource gates open.

| Quartic scalar kernel | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 | 0.238 | 0.205 | 265.5 | 10.01 |
| C4 | 0.122 | 0.108 | 158.4 | 5.24 |
| C6 | 0.067 | 0.060 | 97.6 | 3.13 |
| Cubic | 0.146 | 0.076 | 163.8 | 4.03 |

[Accuracy, source and complete path timings](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-quartic-scalars-20261123/README.md)

The six quintic scalar weights have zero analytic workspace, retained pair
results and warmed allocations. CUDA FP32 reports zero local bytes for the
measured bundles. FP64 C4 and C6 use eight and 32 local bytes. Those gates
remain open. CPU sub-million rates reflect the serial edge recurrence.

| Quintic scalar kernel | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 | 0.175 | 0.157 | 501.3 | 10.60 |
| C4 | 0.088 | 0.082 | 152.5 | 5.22 |
| C6 | 0.062 | 0.048 | 105.10 | 3.49 |
| Cubic | 0.092 | 0.038 | 187.2 | 2.67 |

[Quintic scalar accuracy, storage and scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-quintic-scalars-20261123/README.md)

The C6 FP32 quintic addition checks all six scalar weights on 13 fixtures at
two supports and both windings. Maximum exterior relative error is
`5.70e-6` on CPU and CUDA. The reflected connected-square fixture uses the
same `H = 3 dx = 0.1875` as the downstream rigid coupling control. At
`q = (1.96875, 0.9375)` the two elementary contributions to the `x^5`
weight are `1.75684e-5` and `3.48732e-6` in inverse length cubed. The
old FP32 relative error of `7.86e-4` falls to `1.10e-6` on both devices.
An exterior `y^5` value of `6.86952e-34` in the same units has relative
error `1.28e-6`, down from `2.08e-4`. The existing bound on positive
tail recurrence, both public error budgets, and zero mathematical workspace
apply.

At 1,048,576 matched CUDA interactions the complete resident action achieves
`105.10` million interactions/s versus `105.25` for the guard-only
baseline diagnostic. The loaded principal kernel uses zero local bytes.
The CPU result at 16,384 is `0.062` million interactions/s, reflecting the
serial edge recurrences. Raw scalar coverage is independent of higher
polynomial field derivative qualification.
[C6 pure quintic external replay](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-scalar-guards-20261124/README.md)

The seven sextic scalar weights retain zero pair results and analytic
workspace and make no warmed allocations. CUDA FP32 local frames are zero.
FP64 C2, C4, C6 and cubic have 96/104/168/56 local bytes, leaving those
resource gates open. CPU sub-million rates reflect the serial recurrence.

| Sextic scalar kernel | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 | 0.115 | 0.103 | 203.5 | 7.12 |
| C4 | 0.060 | 0.055 | 105.4 | 3.57 |
| C6 | 0.043 | 0.032 | 73.7 | 2.34 |
| Cubic | 0.068 | 0.029 | 91.5 | 2.10 |

[Sextic scalar accuracy, storage and scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-sextic-scalars-20261123/README.md)

The C6 FP32 sextic controls have maximum exterior relative errors of
`3.754e-6` on the existing fixtures and `4.214e-6` on the reflected
square. At `q = (1.96875, 0.9375)` the physical `x^6` values of the two
triangles are `8.252e-7` and `1.233e-7` in inverse length squared.
Selecting the support-anchored radial remainder brings this sum's
relative error from `3.91e-4` in the trace-only variant to `8.93e-7`.
At 1,048,576 interactions the CUDA principal kernel retains zero local
bytes and 167 registers. The complete resident action compares
`73.76` with `73.74` million interactions/s in the guard-only control.
[C6 pure sextic external replay](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-scalar-guards-20261124/README.md)

The eight septic scalar weights retain zero analytic workspace and pair
results and perform no warmed allocations. CUDA C4 FP32 uses zero local
bytes. The FP64 local frames are 16/56/104/192 bytes in C2/C4/C6/cubic
order, leaving the resource gates open. CPU rates reflect the serial
edge recurrence.

| Septic scalar kernel | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 | Guarded | 0.089 | Guarded | 5.82 |
| C4 | 0.051 | 0.048 | 100.3 | 3.57 |
| C6 | 0.037 | 0.029 | 53.64 | 1.98 |
| Cubic | Guarded | 0.019 | Guarded | 1.48 |

[Septic scalar accuracy, storage and scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-septic-scalars-20261123/README.md)

The C6 FP32 pure septic addition uses dominant-product-order geometric
projection. The maximum exterior relative error on 13 geometries at both
supports and windings is `7.60e-6` in either axis order. The square maximum
is `7.78e-6` on CPU and CUDA. At 1,048,576 CUDA interactions the full
resident action achieves `53.64` million interactions/s, compared with
`56.57` for the guard-only control. Its loaded principal kernel uses
168 registers and zero local bytes. The previous mixed-only stage remains
available without the pure-power chart. [C6 pure septic external replay](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-scalar-guards-20261124/README.md)

The FP64 octic scalar action returns nine weights without analytic workspace,
pair results or warmed allocations. At 1,048,576 CUDA pairs C2/C4/C6/cubic
run at 4.44/2.65/1.52/1.25 M pairs/s. Their driver-reported local frames
are 184/232/760/400 bytes. The storage gates remain open. At 16,384 CPU
pairs they reach 0.054/0.029/0.017/0.015 M pairs/s, limited by the serial
edge recurrence.
The ten ninth-degree FP64 scalar weights use the same zero-workspace path.
In the same kernel order they reach 3.65/2.09/1.18/0.848 M pairs/s at
the largest CUDA batch with 104/176/216/416 local bytes. The cubic rate
falls below one million pairs/s with the two radial pieces and longer
serial edge recurrence. At 16,384 CPU pairs the rates are
0.051/0.028/0.018/0.011 M pairs/s.
[Octic and ninth-degree scalar accuracy and scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-octic-ninth-scalars-20261123/README.md)

The higher mixed FP32 weights use zero retained pair results, analytic
workspace, warmed allocations and CUDA compiler-local bytes. The serial
edge recurrence limits the CPU rates. The rows use 16,384 CPU pairs and
1,048,576 CUDA pairs.

| Selected mixed FP32 scalar weights | CPU M/s | CUDA M/s |
|---|---:|---:|
| C2 degree seven | 0.057 | 348.19 |
| C2 degree eight, both exponents ≥2 | 0.057 | 131.26 |
| C2 degree nine, both exponents ≥3 | 0.069 | 140.30 |
| C4 degree eight | 0.037 | 80.90 |
| C4 degree nine | 0.033 | 76.34 |
| C6 degree five | 0.058 | 148.75 |
| C6 degree six | 0.025 | 73.47 |
| C6 degree seven | 0.037 | 68.77 |
| C6 degree eight | 0.021 | 43.97 |
| C6 degree nine, both exponents ≥2 | 0.018 | 37.42 |
| Cubic degree seven | 0.052 | 74.92 |
| Cubic degree eight, both exponents ≥2 | 0.039 | 55.59 |
| Cubic degree nine, both exponents ≥3 | 0.031 | 50.03 |

[Higher mixed FP32 scalar accuracy and scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-fp32-mixed-scalars-20261123/README.md)
· [Selected octic and ninth-degree scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-fp32-selected-scalars-20261123/README.md)
· [C6 higher mixed scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-fp32-c6-higher-scalars-20261123/README.md)

The additional FP32 scalar groups below pass both typed coordinate orders,
both windings and two supports against the independent clipped integral.
They also pass the positive two-triangle square at physical support
`H = 3/16`. The matched baseline runs remove the constructor guard only.
Every new CUDA raw stage reports zero local bytes from the loaded function.
There is zero retained pair workspace and zero warmed native allocation.
CPU rates use 16,384 interactions, where the serial edge recurrence is
sub-million. CUDA rates use 1,048,576 after the 65,536 and 262,144 batches.

| FP32 raw action | Max exterior relative error | CPU baseline → new M/s | CUDA baseline → new M/s | New CUDA registers/thread |
|---|---:|---:|---:|---:|
| C4 all degree-eight weights | 9.21e-6 | 0.049 → 0.048 | 80.91 → 76.85 | 202 |
| C6 all degree-eight weights | 7.11e-6 | 0.025 → 0.028 | 44.52 → 42.29 | 255 |
| C2 degree-eight unit-exponent pair | 6.92e-6 | 0.326 → 0.327 | 718.89 → 710.98 | 127 |
| Cubic degree-eight unit-exponent pair | 5.98e-6 | 0.149 → 0.140 | 244.95 → 243.17 | 127 |
| C2 degree-nine unit-exponent pair | 4.77e-6 | 0.171 → 0.173 | 546.08 → 299.23 | 137 |

Combining the unit-exponent pair with the existing mixed family adds one
raw launch and preserves the old mixed-only stage. The corresponding
CUDA rates for the combined C2 degree-eight, cubic degree-eight, and C2
degree-nine actions are 106.44, 42.98, and 113.09 M/s. Their guard-only controls
reach 124.89, 51.84, and 133.31 M/s. The C6 degree-nine pair passes at
6.95e-6 relative error and reaches 99.47 M/s versus 99.84 M/s for the
guard-only CUDA control. The combined C6 action reaches 27.28 versus
37.43 M/s. The frozen public-source sweep repeats at 104.72 and 28.62 M/s.
Both C6 stages use 168 registers per thread and zero local bytes.
At 16,384 CPU pairs the isolated and combined actions achieve 0.068
and 0.017 M/s. The guard-only control gives 0.069 and 0.024 M/s.
The warmed rates exclude the minute-scale CPU JIT for the mixed stage.
The C2 degree-nine squared-exponent pair passes at 8.28e-6 relative
error. It achieves 118.55 M/s isolated and 63.81 M/s in the complete
mixed action when it shares the conditioned stage with the unit-exponent
pair. The three-stage prototype reaches 55.22 M/s. The inaccurate
guard-only controls reach 230.44 and 91.40 M/s. The final two loaded
stages use 168 and 167 registers per thread and zero local bytes. The
frozen public action achieves 118.79 and 63.76 M/s on CUDA and 0.076 and
0.041 M/s on CPU, using the same batch scales. The bound numerical
control gives relative field and coefficient-load errors of 3.49e-6
and 1.26e-7, with zero CUDA local bytes.
The C2 pure seventh- through ninth-degree scalar weights are available
in raw and bound actions. C4 pure eighth-degree scalar weights are
also available in raw and bound actions.
The matching benchmark operators in `scripts/bench/fluxbridge_direct_adoption.py`
are `power5_octic_scalar`, `power5_octic_pure_scalar`, `power5_octic_unit_exponent_scalar`,
`power5_ninth_unit_exponent_scalar`, `power5_ninth_minimum2_cross_scalar`,
and `power5_mixed_octic_scalar`. Use `power5_mixed_ninth_scalar` for the
complete C2/C6 mixed family. `power5_c2_ninth_mixed_scalar` recreates the
C2 subset without the squared-exponent pair.
[FP32 scalar guard replay and matched measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-scalar-guards-20261124/README.md)

The C4 FP32 pure-octic clipping correction retains one shared regular
stage for the complete octic request and separate radial-axis stages.
On the standard exterior workload at 1,048,576 CUDA pairs, the pure
pair and complete octic family reach 34.45/34.35 M/s, versus
37.80/37.62 M/s with the former Cartesian chart. Complete rates are
34.54/34.21 M/s. The loaded pure stages use 172/255/255 registers
and the full stages use 202/255/255. Each has zero local bytes and
retains zero pair results or analytic workspace. At 16,384 CPU pairs
both actions reach 0.030 M/s on the standard exterior workload and
0.049 M/s interior. Serial edge traces limit these CPU rates.
On the repeated physical defect triangle at `h=3/16`, the repaired
CPU pure/full actions reach 0.00161/0.00160 M/s at 16,384 pairs.
The inaccurate Cartesian action reaches 0.134/0.127 M/s there.
On CUDA at 1,048,576 pairs this physical workload reaches
19.29/17.48 M/s, with complete rates of 18.41/16.73 M/s.
The inaccurate CUDA action reaches 189.07/186.16 M/s on the
same geometry.
The positive radial contractions across clipped edge intervals
dominate the corrected physical workload.
[C4 pure-octic source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The C4 pure-octic split Bernstein producer supports bound fields and
coefficient loads. The independent two-component CPU field/load errors
are 1.98e-6/1.69e-6 and the CUDA errors are 1.74e-6/1.96e-6. The
regular CUDA stages load 167/168 registers and each radial stage
uses 255. Their local bytes are zero. At 1,048,576 pairs the
one-component field/load actions reach 83.43/82.49 M/s interior
and 35.75/35.56 M/s exterior. Complete rates reach 71.60/73.92 and
33.08/33.26 M/s. The prior private one-component actions reached
80.57/80.04 and 34.21/31.51 M/s and used 8 local bytes in each
two-component radial stage. At 16,384 CPU pairs the selected actions
reach 0.03866/0.04833 M/s interior and 0.02986/0.03000 M/s exterior.
The prior private CPU actions reach 0.04960/0.04974 and
0.03012/0.03036 M/s. The serial radial work limits the CPU rates.
On the physical clipped element, pure/full raw rates increase
from 19.29/17.48 to 27.90/23.04 M/s on CUDA and
from 0.00161/0.00160 to 0.00471/0.00449 M/s on CPU.
The raw and bound actions use zero analytic
workspace and retain zero pair results.
[C4 pure-octic bound source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

For the C2 FP32 pure-octic pair and full octic family, CUDA action rates
at 1,048,576 pairs are 131.15/60.53 M/s interior and 111.33/26.72 M/s
exterior. Complete rates are 111.61/55.53 and 97.72/26.85 M/s. The
inaccurate guard-only source reaches 131.49/110.79 and 52.39/36.83 M/s.
The two pure stages use 168/255 registers and zero local bytes, and
both actions keep zero pair results and analytic workspace. CPU rates
at 16,384 pairs are 0.098/0.042 M/s interior and 0.028/0.014 M/s
exterior. The additional independent scalar family adds serial edge
work to the full request.
[C2 pure-octic source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The C2 FP32 pure-octic bound field and coefficient-load checks use
two distinct coefficient columns on both clipped triangle elements.
The CUDA relative errors are 1.47e−6/1.57e−6. At 1,048,576 pairs,
the field/load actions reach 134.97/134.46 M/s interior and
125.78/124.65 M/s exterior. Complete rates are 115.74/113.32 and
110.40/107.58 M/s. One- and two-column CUDA actions use zero
loaded local bytes. CPU field/load rates at 16,384 pairs are
0.102/0.098 M/s interior and 0.029/0.029 M/s exterior, limited by
serial edge contractions. Both actions retain zero pair results
and analytic workspace.
[C2 pure-octic bound source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The C2 FP32 pure-ninth bound field and coefficient-load reference
errors are 1.37e-6/1.41e-6 on CPU and 1.31e-6/1.41e-6 on CUDA.
The two-component CUDA field stages load 168/255 registers, and the
load stages 128/255. Both report zero local bytes. The one-component
CUDA actions reach 117.72/180.85 M/s interior and 116.47/116.24 M/s
exterior at 1,048,576 pairs. Complete rates are 103.27/147.52 and
103.10/101.26. At 16,384 CPU pairs, action rates are 0.074/0.071
M/s interior and 0.026/0.027 M/s exterior. Serial edge traces limit
the CPU rates. Both actions retain zero pair results and analytic workspace
and allocate no memory when warmed.
[C2 pure-ninth bound source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

For the C2 FP32 pure ninth pair and full ninth family, the raw CUDA
action rates at 1,048,576 pairs are 181.42/45.96 M/s interior and
108.11/12.87 M/s exterior. Complete rates are 145.35/43.50 and
95.37/12.72 M/s. The inaccurate guard-only action gives
187.28/53.51 and 62.04/13.74 M/s. The isolated stages load
128/255 registers with zero local bytes. Pair results and analytic
workspace stay zero. At 16,384 CPU pairs pure/full rates are
0.071/0.026 M/s interior and 0.026/0.008 M/s exterior, limited
by serial edge work. The full request includes the previously
supported mixed stages.
[C2 pure-ninth source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The cubic FP32 pure-septic pair and complete septic family reach
66.02/35.20 M/s interior and 98.40/53.28 M/s exterior on CUDA
at 1,048,576 pairs. Complete rates are 60.85/33.61 and 87.52/49.82
M/s. The inaccurate guard-only action reaches 66.25/65.51 and
104.65/103.26 M/s. The three pure stages load 168/255/255
registers and zero local bytes. The fused radial prototype used
56 local bytes. CPU pure/full rates at 16,384 pairs are
0.061/0.032 M/s interior and 0.025/0.021 M/s exterior, limited
by the serial inner/outer edge traces. Both raw actions retain
zero pair results and analytic workspace.
[Cubic pure-septic source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The cubic FP32 pure-septic bound field and coefficient-load actions pass
the independent two-component physical control on both devices with
relative errors of 2.00e-6 and 2.06e-6. The two-component CUDA field stages
load 168/255/255 registers and the load stages 164/255/255, all with
zero local bytes. The one-component CUDA actions reach 63.09/65.56 M/s
interior and 107.96/107.01 M/s exterior at 1,048,576 pairs. Complete
rates are 59.65/57.93 and 93.55/90.54 M/s. At 16,384 CPU pairs, action
rates are 0.060/0.061 M/s interior and 0.026/0.026 M/s exterior. Serial
split-knot edge evaluation limits those rates. Both actions retain zero
pair results, use zero analytic workspace and allocate no memory when warmed.
[Cubic pure-septic bound source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The cubic FP32 pure-octic pair and complete octic family reach
54.30/24.75 M/s interior and 89.33/38.23 M/s exterior on CUDA
at 1,048,576 pairs. Complete rates are 50.08/23.67 and
81.26/36.55 M/s. The inaccurate guard-only action reaches
54.11/44.97 and 85.62/70.45. The pure stages load
227/255/255 registers and zero local bytes. CPU pure/full
actions at 16,384 pairs reach 0.050/0.021 M/s interior and
0.024/0.017 M/s exterior, limited by serial edge work. Both
raw actions keep zero pair results and analytic workspace.
[Cubic pure-octic source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The cubic FP32 pure-octic inner Cartesian contraction now qualifies
bound fields and coefficient loads. The independent two-component
errors are 1.97e-6/2.00e-6 on CPU and 1.77e-6/1.94e-6 on CUDA.
The CUDA field stages load 247/255/255 registers and the load stages
231/255/255. Each reports zero local bytes. At 1,048,576 pairs the
one-component CUDA field/load actions reach 56.43/56.29 M/s interior
and 98.70/97.38 M/s exterior. Complete rates are 52.05/51.44 and
85.62/82.95 M/s. At 16,384 CPU pairs, the actions reach 0.0490/0.0498
M/s interior and 0.0226/0.0230 M/s exterior, limited by serial split-knot
edge work. Selected pure/full raw CUDA rates are 55.96/25.32 M/s
interior and 90.05/39.52 M/s exterior. The corresponding CPU rates
are 0.0439/0.0209 and 0.0210/0.0161 M/s. The raw and bound actions
keep zero pair results and analytic workspace.
[Cubic pure-octic bound source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The C4 FP32 pure ninth pair and complete ninth-degree family reach
62.17/34.03 M/s interior and 21.84/12.91 M/s exterior on CUDA at
1,048,576 pairs. Complete rates are 57.50/31.88 and 20.98/12.57 M/s.
The inaccurate guard-only action reaches 65.96/62.84 and 29.01/29.09.
The regular stage loads 168 registers and the four radial stages
load 255 each, all with zero local bytes. At 16,384 CPU pairs the
selected actions reach 0.03083/0.01632 M/s interior and
0.00530/0.00417 M/s exterior. The guard-only CPU rates are
0.03760/0.03743 and 0.02371/0.02521 M/s. The serial degree-144
edge contractions and repeated reduction stages explain the low CPU
rates. The raw actions retain zero pair results and analytic workspace.
[C4 pure-ninth source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The C6 FP32 pure ninth pair and complete ninth-degree family reach
33.20/13.57 M/s interior and 15.30/7.28 M/s exterior on CUDA at
1,048,576 pairs. Complete rates are 29.44/14.66 and 14.88/7.18 M/s.
The inaccurate guard-only actions reach 34.53/25.86 and 20.32/13.00.
The five pure-pair stages load 168/255/255/255/255 registers and
zero local bytes. Increasing the endpoint ratio from 1.032 to 1.126
while retaining the reciprocal remainder bound raised exterior rates
from 5.67/4.03 to 15.30/7.28 M/s. At 16,384 CPU pairs the selected
pure/full actions reach 0.01967/0.00890 M/s interior and
0.00366/0.00241 M/s exterior. The matched guard-only rates are
0.01968/0.01495 and 0.01863/0.00760 M/s. Repeated serial
degree-174 edge contractions limit the warmed CPU throughput.
Several regular CPU stages also take 19–22 minutes to compile
cold. Both raw actions retain zero pair results and analytic workspace.
[C6 pure-ninth source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The cubic FP32 pure ninth pair and complete ninth-degree family reach
36.36/13.68 M/s interior and 79.96/21.48 M/s exterior on CUDA at
1,048,576 pairs. Complete rates are 34.65/13.87 and 72.44/21.98 M/s.
The inaccurate guard-only action reaches 38.52/19.00 and 58.85/26.51.
The regular and radial-axis kernels load 219/255/255 registers and
zero local bytes. CPU pure/full rates at 16,384 pairs are 0.035/0.013
M/s interior and 0.022/0.007 M/s exterior. Serial evaluation repeats
the edge charts for the requested weights. Both raw actions retain zero
pair results and zero analytic workspace.
[Cubic pure-ninth source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

Cubic FP32 pure-ninth bound field and coefficient-load errors are
2.08e-6/2.10e-6 on CPU and 2.00e-6/2.10e-6 on CUDA. The independent
two-component CUDA field stages load 231/255/255 registers and
the coefficient-load stages 226/255/255, all with zero local bytes.
At 1,048,576 pairs one-component CUDA field/load rates are
27.16/26.81 M/s interior and 77.70/83.35 M/s exterior. Complete
rates are 25.55/24.10 and 79.68/76.27 M/s. At 16,384 CPU pairs,
actions reach 0.0272/0.0273 M/s interior and 0.0188/0.0188 exterior.
The serial knot and edge contractions limit CPU throughput.
The actions retain zero pair results, use zero analytic workspace
and allocate no memory when warmed.
[Cubic pure-ninth bound source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

For the FP32 cubic ninth-degree unit-exponent pair and the six-weight mixed
bundle, the fused actions at 1,048,576 pairs reach 115.40/50.10 M/s for
interior queries and 814.61/74.26 M/s for exterior queries. Complete rates
are 101.46/47.08 and 417.54/67.66 M/s. The isolated and mixed loaded kernels
use 168 and 179 registers respectively, with zero local bytes. The mixed CPU
rates at 16,384 pairs are 0.045 and 0.061 M/s. The independent CPU/CUDA
field and load checks on the clipped square use both triangle pieces.
The exterior bound pair reaches 0.308/0.308 M/s for fields/loads on CPU
at 16,384 pairs. CUDA rates at 65,536, 262,144 and 1,048,576 pairs are
227.38/198.24, 522.21/500.96 and 776.72/756.46 M/s, with complete rates of
61.31/50.75, 196.51/174.27 and 433.92/403.31 M/s. Both CUDA kernels use
168 registers and zero local bytes.

The cubic FP32 ninth-degree `(7,2)/(2,7)` pair and complete mixed
bundle reach 38.18/21.54 M/s interior and 51.54/30.08 M/s exterior
on CUDA at 1,048,576 pairs. Complete rates are 36.16/20.63 and
48.79/29.10 M/s. The inaccurate guard-only comparison reaches
41.78/41.18 M/s interior and 66.70/63.40 M/s exterior. The
regular stage and two axis stages use 219/255/255 registers
with zero local bytes, zero pair results and zero analytic
workspace. At 16,384 CPU pairs these actions reach 0.034/0.019 M/s
interior and 0.013/0.010 M/s exterior. The serial edge contractions
and extra radial stage launches account for the cost of resolving
these two additional outputs.
[Cubic squared-exponent source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The cubic FP32 `(7,2)/(2,7)` pair also supports constant-coefficient
interpolation and the volume-weighted coefficient load. A two-column
clipped-square check gives CUDA relative errors of 1.55e−6 and 7.23e−7.
The CUDA field/load action rates at 1,048,576 pairs are 37.51/37.48 M/s
interior and 58.08/57.83 M/s exterior. Complete rates are 35.89/37.09
and 54.50/55.04 M/s. All loaded field and load stages have zero local
bytes in the one- and two-coefficient checks. At 16,384 CPU pairs
both actions reach 0.035 M/s interior and 0.013 M/s exterior. These
rates reflect serial edge contractions.
[Cubic bound field and load evidence](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The C2 FP32 pure septic pair and complete seventh-degree bundle reach
162.96/112.31 M/s for the CUDA interior action and 126.84/59.97 M/s for
the exterior action at 1,048,576 pairs. Complete rates are 134.38/96.46
and 109.68/55.51 M/s. The raw pair uses 151/255 registers and zero local
bytes. The matched three-stage radial trial reaches 43.75/31.61 M/s on
the exterior workload. Sharing the radial interval work for both axes
improves those rates. On CPU the public action reaches 0.127/0.069 M/s
interior and 0.031/0.021 M/s exterior at 16,384 pairs. Serial edge
contractions limit the CPU rates. All measured actions retain zero pair
results and analytic workspace and make zero warmed native allocations.
[Frozen C2 radial source and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The C2 FP32 pure seventh-degree bound field and coefficient-load
actions use the same two source stages. The independent two-component
positive square gives field/load relative errors of 1.51e−6/7.71e−7
on CUDA. Both actions use zero loaded local bytes, pair results or
analytic workspace. At 1,048,576 CUDA pairs the field/load actions
reach 180.30/178.42 M/s interior and 141.00/139.59 M/s exterior.
Complete rates are 148.91/144.36 and 122.88/118.93 M/s. CPU rates
at 16,384 pairs are 0.098/0.098 M/s interior and 0.031/0.031 M/s
exterior, limited by serial edge contractions.
[C2 bound accuracy and scaling](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-positive-radial-20261125/README.md)

The raw quadratic-weighted bundles have six gradient and nine Hessian
components. Streams retain zero pair/workspace bytes and the measured resident
actions made no warmed allocations. All CUDA gradient and FP32 Hessian stages
report zero local bytes. The C4, C6 and cubic FP64 Hessian actions separate the
slope and lower-order contributions in two launches, accumulating into the
requested query outputs. They use 8, 80 and 32 peak local bytes per thread.
Their resource gates remain open. Serial edge
and radial recurrences limit CPU rates below one million pairs/s. At smaller
GPU batches the C6 FP64 Hessian remains limited by the FP64 edge recurrence
and its spill frame.
The alternate split by lower-order dependencies uses 0, 24 and 32 peak local
bytes for C4, C6 and cubic FP64, with largest-batch rates of 0.648, 0.448 and
0.958 M pairs/s. The original combined stages used 104, 176 and 200 local
bytes and reached 1.52, 1.02 and 2.12 M pairs/s respectively.

| Quadratic derivative bundle | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 gradient | 0.201 | 0.089 | 365.4 | 5.37 |
| C4 gradient | 0.131 | 0.058 | 228.1 | 3.46 |
| C6 gradient | 0.192 | 0.041 | 259.3 | 2.39 |
| Cubic gradient | 0.224 | 0.106 | 180.9 | 5.14 |
| C2 Hessian | 0.089 | 0.042 | 95.6 | 2.43 |
| C4 Hessian | 0.054 | 0.035 | 59.8 | 1.56 |
| C6 Hessian | 0.087 | 0.023 | 135.8 | 1.38 |
| Cubic Hessian | 0.090 | 0.061 | 79.2 | 2.97 |

[Accuracy, source and complete path timings](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-quadratic-derivatives-20261123/README.md)
· [C6 FP32 quadratic near-edge repair and updated timings](../../warpSPHDevelopment/curvatureBoundaries/results/power5-quadratic-regular-near-edge-20261123/README.md)

The raw cubic-weighted bundles return eight gradients or twelve Hessians.
They retain zero analytic workspace and pair results and make zero warmed
allocations. CUDA FP32 local bytes are zero. FP64 gradient local bytes are
0/40/80/160 in C2/C4/C6/cubic order. FP64 Hessians now separate slope and
lower-order contributions, reducing peak local bytes from 40/104/112/160 to
0/24/24/104. The nonzero resource gates remain open. The serial edge recurrence
limits CPU rates below one million pairs/s. The CUDA C6 FP64 Hessian remains
below that threshold at the largest batch, with a long FP64 recurrence and
a 24-byte compiler-local frame in each stage.

| Cubic derivative bundle | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 gradient | 0.159 | 0.080 | 173.6 | 4.58 |
| C4 gradient | 0.093 | 0.049 | 104.2 | 2.79 |
| C6 gradient | 0.137 | 0.033 | 214.6 | 1.87 |
| Cubic gradient | 0.143 | 0.075 | 131.9 | 3.69 |
| C2 Hessian | 0.068 | 0.037 | 72.8 | 2.19 |
| C4 Hessian | 0.043 | 0.024 | 47.8 | 1.43 |
| C6 Hessian | 0.080 | 0.017 | 126.3 | 0.883 |
| Cubic Hessian | 0.073 | 0.045 | 68.3 | 1.99 |

[Accuracy, source and complete path timings](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-cubic-derivatives-20261123/README.md)
· [C6 FP32 regular chart accuracy and refreshed timings](../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-cubic-weights-20261123/README.md)

The raw quartic-weighted bundles return ten gradients or fifteen Hessians.
They have no retained pair or workspace bytes and make no warmed allocations.
CUDA FP32 stages report zero local bytes. FP64 gradients use 0/8/24/64 local
bytes in C2/C4/C6/cubic order. Splitting FP64 Hessian slope and lower-order
terms reduces peak local bytes from 264/296/296/504 to 56/136/136/312. The
nonzero resource gates remain open. CPU rates fall below one million pairs/s
because of the serial edge recurrence. CUDA FP64 C6 Hessians still fall below
that threshold at the largest batch, with a long FP64 recurrence and spill frame.

| Quartic derivative bundle | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 gradient | 0.133 | 0.058 | 74.6 | 3.47 |
| C4 gradient | 0.085 | 0.038 | 95.3 | 1.94 |
| C6 gradient | 0.111 | 0.027 | 214.16 | 1.63 |
| Cubic gradient | 0.139 | 0.067 | 131.8 | 3.30 |
| C2 Hessian | 0.059 | 0.035 | 67.6 | 2.07 |
| C4 Hessian | 0.036 | 0.022 | 36.4 | 1.28 |
| C6 Hessian | 0.050 | 0.015 | 106.57 | 0.874 |
| Cubic Hessian | 0.058 | 0.037 | 58.8 | 1.85 |

[Accuracy, source and complete path timings](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-quartic-derivatives-20261123/README.md)

The C6 FP32 regular radial chart improves the raw quartic gradient and
Hessian from 70.5 and 30.7 M pairs/s on CUDA with zero compiler-local bytes.

The raw quintic-weighted actions return twelve gradients or eighteen
Hessians with zero pair/workspace bytes and warmed allocations. CUDA FP32
uses zero local bytes. FP64 gradient local frames are 136/184/192/288 bytes
in C2/C4/C6/cubic order. Separating the FP64 Hessian slope and lower-weight
terms reduces peak frames from 216/328/336/384 to 120/192/192/376 bytes.
These resource gates remain open. The serial edge recurrence limits CPU
rates below one million pairs/s. The C4 and C6 FP64 CUDA Hessians remain
below that threshold at the largest batch, with long FP64 recurrences and
compiler-local frames.

| Quintic derivative bundle | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 gradient | 0.109 | 0.052 | 123.2 | 2.95 |
| C4 gradient | 0.065 | 0.034 | 77.9 | 1.87 |
| C6 gradient | 0.084 | 0.023 | 173.01 | 1.34 |
| Cubic gradient | 0.103 | 0.049 | 100.5 | 2.55 |
| C2 Hessian | 0.044 | 0.025 | 51.4 | 1.49 |
| C4 Hessian | 0.028 | 0.016 | 34.8 | 0.932 |
| C6 Hessian | 0.047 | 0.012 | 104.54 | 0.691 |
| Cubic Hessian | 0.047 | 0.029 | 48.0 | 1.45 |

[Accuracy, source and staged scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-quintic-derivatives-20261123/README.md)
· [C6 FP32 regular-chart replay](../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-quintic-weights-20261123/README.md)

The sextic-weighted actions return fourteen gradients or twenty-one
Hessians with zero pair/workspace bytes and warmed allocations. CUDA FP32
uses zero local bytes. FP64 gradient local frames are 64/128/144/344 bytes
in C2/C4/C6/cubic order. Separating the FP64 Hessian contributions reduces
peak frames from 416/544/400/680 to 360/336/288/440 bytes. These resource
gates remain open. The CPU serial recurrence limits rates below one million
pairs/s. The C4 and C6 FP64 CUDA Hessians also fall below that threshold at
the largest batch, with long FP64 recurrences and compiler-local spills.

| Sextic derivative bundle | CPU FP32 M/s | CPU FP64 M/s | CUDA FP32 M/s | CUDA FP64 M/s |
|---|---:|---:|---:|---:|
| C2 gradient | 0.085 | 0.039 | 103.7 | 2.41 |
| C4 gradient | 0.054 | 0.026 | 69.9 | 1.56 |
| C6 gradient | 0.038 | 0.019 | 51.6 | 1.17 |
| Cubic gradient | 0.093 | 0.044 | 92.3 | 2.19 |
| C2 Hessian | 0.039 | 0.017 | 48.3 | 1.28 |
| C4 Hessian | 0.024 | 0.010 | 31.8 | 0.874 |
| C6 Hessian | 0.016 | 0.008 | 22.8 | 0.588 |
| Cubic Hessian | 0.039 | 0.018 | 41.7 | 1.27 |

[Accuracy, source and staged scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-sextic-derivatives-20261123/README.md)

The septic-weighted actions return sixteen gradients or twenty-four
Hessians, with zero retained pair results, analytic workspace or warmed
allocations. CUDA FP32 reports zero compiler-local bytes. FP64 gradient
frames are 240/312/264/536 bytes in C2/C4/C6/cubic order. The adopted
split FP64 Hessians reduce peak local frames from 416/520/376/688 to
312/440/296/664 bytes. Their largest-batch CUDA rates are 1.028, 0.684,
0.515 and 0.866 M pairs/s. The FP64 storage gates remain open. The long
FP64 edge recurrence and compiler-local storage limit the sub-million
CUDA Hessians.
[Septic derivative accuracy and staged scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-septic-derivatives-20261123/README.md)

The octic-weighted bundles return eighteen gradients or twenty-seven
Hessians. They use zero pair results, analytic workspace and warmed
allocations. At 1,048,576 CUDA pairs the C2/C4/C6/cubic FP32 gradient
rates are 72.60/53.44/35.58/62.60 M pairs/s. The Hessians reach
34.26/24.88/20.61/36.77 M pairs/s with zero local bytes. Splitting the C6
and cubic FP32 Hessians removes 136/104 local bytes and improves their
earlier rates of 16.22/26.58 M pairs/s. The FP64 gradient and Hessian rates are
1.636/1.202/0.844/1.527 and 0.945/0.646/0.479/0.880 M pairs/s. Their
local frames are 168/296/208/496 and 448/616/624/744 bytes, respectively.
The sub-million CUDA rows spend time in the long FP64 edge recurrence
and compiler-local spills. The nonzero resource gates remain open.
[Octic derivative accuracy and CUDA scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-octic-derivatives-20261123/README.md)

The ninth-degree bundles return twenty gradients or thirty Hessians.
They retain zero pair results and analytic workspace and make zero warmed
allocations. At 1,048,576 CUDA pairs the C2/C4/C6/cubic FP32 gradients
reach 66.13/46.90/30.72/52.99 M pairs/s, and Hessians reach
28.22/19.19/13.03/26.92. Splitting the cubic Hessian's slope and lower
trace increased its rate from 22.43 M pairs/s and reduced its local frame
from 128 to 88 bytes. The other FP32 stages use zero local bytes. The FP64
gradients reach 1.529/1.086/0.754/1.277 M pairs/s with 368/616/736/608 local bytes. Their
Hessians reach 0.736/0.541/0.377/0.695 M pairs/s with 464/680/544/744
local bytes. The long FP64 edge recurrence and compiler-local spills
limit the sub-million CUDA rates. The storage gates remain open.
Splitting the cubic FP32 slope into diagonal and mixed stages eliminated
the remaining 88 local bytes. At 262,144 CUDA pairs, the extra recurrence
reduced throughput from 25.08 to 17.76 M pairs/s. CPU throughput fell
from 0.020 to 0.014 M pairs/s at 16,384 pairs. The two-stage action remains
the production path.
With the FP64 cubic candidate, ordinary FP64 query accumulation reduced
the gradient and Hessian local frames from 608/744 to 440/496 bytes.
CUDA throughput at 1,048,576 pairs remained 1.277/0.696 M pairs/s.
Three independent reflected 511-pair geometries passed on CPU and CUDA.
CPU cost and exact public regression remain pending for this candidate.
[Ninth-degree derivative accuracy and CUDA scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-raw-ninth-derivatives-20261123/README.md)

The corresponding CPU measurements use 16,384 live pairs. Each worker's
serial edge recurrence limits the rates below one million pairs/s.

| Raw higher derivative bundle | CPU FP32 gradient / Hessian M/s | CPU FP64 gradient / Hessian M/s |
|---|---:|---:|
| C2 degree seven | 0.055 / 0.022 | 0.036 / 0.013 |
| C4 degree seven | 0.034 / 0.014 | 0.021 / 0.008 |
| C6 degree seven | 0.022 / 0.010 | 0.015 / 0.007 |
| Cubic degree seven | 0.054 / 0.024 | 0.032 / 0.014 |
| C2 degree eight | 0.044 / 0.020 | 0.017 / 0.014 |
| C4 degree eight | 0.029 / 0.014 | 0.013 / 0.007 |
| C6 degree eight | 0.020 / 0.011 | 0.009 / 0.005 |
| Cubic degree eight | 0.057 / 0.026 | 0.022 / 0.012 |
| C2 degree nine | 0.038 / 0.016 | 0.018 / 0.009 |
| C4 degree nine | 0.025 / 0.010 | 0.012 / 0.006 |
| C6 degree nine | 0.017 / 0.008 | 0.009 / 0.004 |
| Cubic degree nine | 0.038 / 0.020 | 0.017 / 0.010 |

The constant-field and volume-weighted coefficient-load actions use caller-
owned outputs and interaction-local linear derivative or quadratic scalar
weights. The entries below list **field / loads** in M pairs/s, using 16,384
pairs on CPU and 1,048,576 on CUDA. The serial edge recurrence limits all
CPU rates below one million pairs/s. Both actions retain zero pair/workspace
bytes and make zero warmed allocations.

| Bound powered bundle | CPU FP32 | CPU FP64 | CUDA FP32 | CUDA FP64 |
|---|---:|---:|---:|---:|
| C2 linear gradient | 0.245 / 0.245 | 0.139 / 0.138 | 435.08 / 431.34 | 7.97 / 7.97 |
| C4 linear gradient | 0.382 / 0.381 | 0.082 / 0.082 | 412.13 / 405.59 | 4.47 / 4.46 |
| C6 linear gradient | 0.221 / 0.221 | 0.052 / 0.052 | 270.64 / 269.32 | 3.69 / 3.78 |
| Cubic linear gradient | 0.236 / 0.237 | 0.123 / 0.123 | 193.66 / 192.78 | 5.90 / 6.08 |
| C2 linear Hessian | 0.106 / 0.105 | 0.046 / 0.046 | 182.21 / 181.17 | 2.67 / 2.67 |
| C4 linear Hessian | 0.215 / 0.217 | 0.192 / 0.191 | 226.70 / 225.07 | 8.24 / 8.24 |
| C6 linear Hessian | 0.109 / 0.109 | 0.050 / 0.050 | 156.54 / 155.83 | 4.39 / 2.45 |
| Cubic linear Hessian | 0.119 / 0.118 | 0.054 / 0.054 | 97.29 / 96.96 | 2.62 / 2.62 |
| C2 quadratic scalar | 0.377 / 0.376 | 0.303 / 0.301 | 392.84 / 676.99 | 15.62 / 15.61 |
| C4 quadratic scalar | 0.200 / 0.199 | 0.170 / 0.171 | 227.22 / 227.61 | 8.53 / 8.53 |
| C6 quadratic scalar | 0.107 / 0.107 | 0.092 / 0.092 | 145.06 / 144.53 | 8.45 / 8.44 |
| Cubic quadratic scalar | 0.269 / 0.272 | 0.143 / 0.145 | 459.41 / 452.53 | 7.85 / 7.91 |

The FP64 C4 linear-gradient field retains an 8-byte CUDA local frame.
Achieved occupancy and spill traffic were unavailable.
[Source, work checks and complete path timings](../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-weighted-fields-20261123/README.md)

For the four C6 FP64 linear-gradient weights applied to a single coefficient
component, the default CUDA driver-JIT PTX uses optimization level 2. The loaded
field and load kernels use 252/244 registers and 0/0 local bytes per thread,
compared with 255/255 registers and 24/8 bytes at the prior default. At
65,536, 262,144 and 1,048,576 pairs the new field/load action rates are
2.59/2.58, 3.38/3.48 and 3.69/3.78 M/s. The complete rates, including search
refresh, are 2.45/2.49, 3.35/3.40 and 3.59/3.66 M/s. The independent exterior
field and load relative errors are 9.55e−15 and 7.33e−15. The measured actions
use zero retained pair results, analytic workspace and warmed allocations.
CPU, explicit compiler settings and CUBIN, raw evaluation, mixed bundles and
multiple coefficient components use their existing compiler policies.
[Matched scaling and option isolation](../../warpSPHDevelopment/curvatureBoundaries/results/power5-c6-linear-gradient-bound-20261124/README.md)

The three C6 FP64 quadratic scalar weights bound to one coefficient
component use the same default CUDA driver-JIT PTX option. They reach
field/load action rates of 5.74/5.74, 7.64/7.70 and 8.45/8.44 M/s at
65,536, 262,144 and 1,048,576 pairs. The largest complete rates increase
from 4.69/4.68 to 8.37/8.35 M/s. Loaded registers decrease from 255/254
to 254/248 and local bytes from 8/0 to 0/0. Independent physical field
and load relative errors are 2.42e−14 and 2.31e−14. These calls use
zero pair results, analytic workspace and warmed allocations.
[Matched quadratic-scalar work and compiler resources](../../warpSPHDevelopment/curvatureBoundaries/results/power5-c6-quadratic-scalar-bound-20261125/README.md)

The six C6 FP64 linear-Hessian channels use the same default driver-JIT
PTX option on the single-component field action. At 65,536, 262,144 and
1,048,576 pairs the field reaches 3.01, 4.04 and 4.39 M/s, up from 1.69,
2.27 and 2.44 M/s. At the largest batch the complete rate increases from
2.44 to 4.38 M/s. The two loaded field stages use 228/236 registers and
zero local bytes, compared with 254/255 registers and 0/8 local bytes
before. The independent exterior field relative error is 9.55e−15.
Raw and adjoint actions retain their existing compiler choices.
[Matched Hessian-field work and compiler resources](../../warpSPHDevelopment/curvatureBoundaries/results/power5-c6-linear-hessian-field-20261125/README.md)

The bound unweighted scalar, gradient and Hessian actions and the mixed
unweighted jet/first-moment action use the same bounded execution. The table
uses 16,384 live pairs on CPU and 1,048,576 on CUDA. The serial edge
recurrence limits all CPU rows below one million pairs/s. FP32 CUDA uses
zero local bytes. In FP64, C4 mixed field/load uses 24/8 local bytes. C6
scalar and mixed field/load each used 120/112 in the original sweep. The
pure C6 scalar now has a qualified default PTX specialization with zero
local bytes. The mixed resource gates remain open. All measured calls use
zero pair storage, analytic workspace and warmed allocations.

| Bound unweighted or mixed bundle | CPU FP32 field / loads M/s | CPU FP64 field / loads M/s | CUDA FP32 field / loads M/s | CUDA FP64 field / loads M/s |
|---|---:|---:|---:|---:|
| C2 scalar | 0.509 / 0.501 | 0.187 / 0.195 | 940.64 / 905.41 | 22.60 / 22.52 |
| C2 gradient | 0.259 / 0.259 | 0.070 / 0.118 | 541.09 / 566.16 | 9.94 / 10.14 |
| C2 Hessian | 0.258 / 0.258 | 0.129 / 0.129 | 595.10 / 630.03 | 10.71 / 11.21 |
| C2 jet and first moments | 0.089 / 0.089 | 0.053 / 0.054 | 204.72 / 213.85 | 3.78 / 3.86 |
| C4 scalar | 0.307 / 0.311 | 0.263 / 0.128 | 660.04 / 652.49 | 13.79 / 13.66 |
| C4 gradient | 0.169 / 0.164 | 0.047 / 0.092 | 332.78 / 331.73 | 6.14 / 6.13 |
| C4 Hessian | 0.154 / 0.154 | 0.092 / 0.051 | 340.62 / 338.01 | 6.27 / 6.25 |
| C4 jet and first moments | 0.052 / 0.049 | 0.028 / 0.030 | 123.77 / 123.93 | 2.27 / 2.27 |
| C6 scalar | 0.174 / 0.173 | 0.146 / 0.143 | 247.84 / 244.90 | 8.79 / 8.80 |
| C6 gradient | 0.078 / 0.043 | 0.064 / 0.064 | 198.20 / 195.30 | 27.33 / 27.27 |
| C6 Hessian | 0.049 / 0.055 | 0.052 / 0.052 | 151.00 / 226.49 | 4.30 / 4.29 |
| C6 jet and first moments | 0.019 / 0.034 | 0.021 / 0.019 | 56.49 / 64.22 | 2.17 / 2.17 |
| Cubic scalar | 0.389 / 0.390 | 0.187 / 0.187 | 694.53 / 673.86 | 13.61 / 13.05 |
| Cubic gradient | 0.307 / 0.278 | 0.089 / 0.138 | 503.13 / 502.09 | 9.71 / 9.76 |
| Cubic Hessian | 0.341 / 0.345 | 0.155 / 0.159 | 553.42 / 544.92 | 10.87 / 10.88 |
| Cubic jet and first moments | 0.059 / 0.105 | 0.043 / 0.044 | 173.18 / 173.06 | 3.16 / 3.16 |

[Bound unweighted and mixed accuracy and scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-low-mixed-20261123/README.md)

A translated thin two-element C6 FP32 field exposed scaled error
1.631e−5 in one unweighted scalar weight. The independent area reference
was stable from orders 128 through 1,024. Per-edge checks isolated the
κ=0.077881 seed. The revised crossover brings that pair to scaled error
1.389e−7 on CUDA. The revised seed passes 1,542 high-precision endpoint
comparisons per device with maximum relative error 7.766e−6. The raw
oracle passes 52 comparisons per device, with maximum scaled error
4.880e−7 and maximum positive exterior relative error 7.451e−6. The
public raw, distinct element-field and physical coefficient-load
regression passes on CPU and CUDA.

The C6 FP32 scalar measurements below use 16,384 CPU or 1,048,576 CUDA
interactions and show action throughput in M/s. The 24 CPU and 36 CUDA
rows cover both workloads and both source versions. The translated
thin baseline is the failing accuracy control. All rows have zero
retained pair results, analytic workspace and warmed native allocations.
CUDA inspection reports zero local bytes and zero physical precision
conversions. The CPU rates reflect the serial endpoint recurrence.

| Workload and seed | CPU raw / field / loads M/s | CUDA raw / field / loads M/s |
|---|---:|---:|
| Standard, previous | 0.179 / 0.177 / 0.178 | 262.71 / 245.21 / 240.77 |
| Standard, revised | 0.225 / 0.224 / 0.221 | 265.50 / 248.50 / 243.49 |
| Translated thin, previous | 0.134 / 0.135 / 0.134 | 191.67 / 183.18 / 184.80 |
| Translated thin, revised | 0.130 / 0.131 / 0.130 | 196.72 / 184.35 / 185.14 |

The quadratic derivative field and load actions follow the same storage and
timing conventions. FP64 CUDA Hessian field / load local frames are 16/0,
8/0, 72/8 and 32/0 bytes in C2/C4/C6/cubic order. The C4 FP64 gradient
field uses eight bytes. Those resource gates remain open. The other gradient
and FP32 paths use zero local bytes. The timed CUDA rows contain zero
physical precision conversions.

| Bound quadratic derivative bundle | CPU FP32 field / loads M/s | CPU FP64 field / loads M/s | CUDA FP32 field / loads M/s | CUDA FP64 field / loads M/s |
|---|---:|---:|---:|---:|
| C2 gradient | 0.203 / 0.204 | 0.090 / 0.090 | 354.61 / 352.11 | 5.47 / 5.46 |
| C4 gradient | 0.132 / 0.132 | 0.059 / 0.059 | 225.25 / 223.60 | 3.51 / 3.51 |
| C6 gradient | 0.196 / 0.196 | 0.042 / 0.042 | 261.72 / 261.39 | 2.44 / 2.44 |
| Cubic gradient | 0.227 / 0.227 | 0.108 / 0.107 | 180.47 / 310.34 | 5.24 / 5.23 |
| C2 Hessian | 0.090 / 0.091 | 0.043 / 0.043 | 96.77 / 96.97 | 2.48 / 2.48 |
| C4 Hessian | 0.055 / 0.055 | 0.035 / 0.035 | 61.47 / 61.81 | 1.89 / 1.60 |
| C6 Hessian | 0.088 / 0.089 | 0.023 / 0.023 | 140.49 / 140.82 | 1.40 / 1.26 |
| Cubic Hessian | 0.089 / 0.088 | 0.061 / 0.061 | 80.28 / 80.75 | 3.03 / 3.03 |

[Quadratic derivative accuracy, cost and storage](../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-quadratic-derivatives-20261123/README.md)

The cubic weights use the same bounded field and load actions. The CUDA
FP32 producers report zero local bytes. The nonzero FP64 field / load
frames are C4 gradient 56/8, C4 Hessian 32/8, C6 scalar 16/8, C6 gradient
144/48, C6 Hessian 136/0, cubic gradient 136/24 and cubic Hessian 104/0
bytes. These resource gates remain open. The CPU serial recurrence limits
rates below one million pairs/s.

| Bound cubic-weight bundle | CPU FP32 field / loads M/s | CPU FP64 field / loads M/s | CUDA FP32 field / loads M/s | CUDA FP64 field / loads M/s |
|---|---:|---:|---:|---:|
| C2 scalar | 0.384 / 0.385 | 0.331 / 0.330 | 718.80 / 706.05 | 17.83 / 17.80 |
| C4 scalar | 0.207 / 0.208 | 0.183 / 0.183 | 448.01 / 436.38 | 9.31 / 9.30 |
| C6 scalar | 0.113 / 0.114 | 0.099 / 0.103 | 156.59 / 237.02 | 5.53 / 5.53 |
| Cubic scalar | 0.221 / 0.220 | 0.106 / 0.106 | 385.17 / 380.19 | 6.12 / 6.11 |
| C2 gradient | 0.158 / 0.158 | 0.079 / 0.080 | 173.62 / 278.82 | 4.68 / 4.69 |
| C4 gradient | 0.093 / 0.093 | 0.048 / 0.049 | 104.64 / 105.22 | 2.82 / 2.84 |
| C6 gradient | 0.137 / 0.137 | 0.033 / 0.032 | 231.76 / 232.83 | 1.90 / 1.91 |
| Cubic gradient | 0.143 / 0.136 | 0.075 / 0.074 | 134.46 / 133.62 | 3.76 / 3.77 |
| C2 Hessian | 0.068 / 0.068 | 0.036 / 0.037 | 73.71 / 119.81 | 2.19 / 2.04 |
| C4 Hessian | 0.042 / 0.043 | 0.024 / 0.023 | 49.49 / 49.52 | 1.46 / 1.46 |
| C6 Hessian | 0.080 / 0.080 | 0.017 / 0.017 | 135.19 / 136.84 | 1.01 / 1.02 |
| Cubic Hessian | 0.073 / 0.073 | 0.044 / 0.044 | 69.43 / 69.73 | 2.22 / 2.23 |

[Cubic weights accuracy, cost and storage](../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-cubic-weights-20261123/README.md)

The quartic bound actions retain zero pair results and analytic workspace
and make zero warmed allocations. At the largest batch, FP32 CUDA uses
zero local bytes. FP64 scalar field/load frames are 48/0, 24/8, 112/48 and
24/0 bytes in C2/C4/C6/cubic order. The gradient frames are 0/0, 16/0,
104/0 and 72/0. The Hessian frames are 48/0, 136/0, 240/72 and 320/104.
These nonzero storage gates remain open. The C6 FP64 CUDA Hessians are
below one million pairs/s because of the long edge recurrence and local
frames. The serial recurrence limits the Warp CPU rates.

| Bound quartic bundle | CPU FP32 field / loads M/s | CPU FP64 field / loads M/s | CUDA FP32 field / loads M/s | CUDA FP64 field / loads M/s |
|---|---:|---:|---:|---:|
| C2 scalar | 0.182 / 0.180 | 0.146 / 0.152 | 263.17 / 261.96 | 10.29 / 10.48 |
| C2 gradient | 0.096 / 0.098 | 0.039 / 0.035 | 147.52 / 240.35 | 3.58 / 3.38 |
| C2 Hessian | 0.043 / 0.040 | 0.024 / 0.026 | 68.99 / 69.40 | 2.12 / 2.12 |
| C4 scalar | 0.090 / 0.103 | 0.080 / 0.082 | 155.66 / 156.74 | 5.42 / 5.42 |
| C4 gradient | 0.073 / 0.084 | 0.027 / 0.027 | 97.88 / 157.50 | 2.29 / 2.30 |
| C4 Hessian | 0.023 / 0.022 | 0.016 / 0.014 | 44.00 / 44.02 | 1.31 / 1.33 |
| C6 scalar | 0.051 / 0.047 | 0.047 / 0.044 | 97.52 / 97.02 | 3.23 / 3.22 |
| C6 gradient | 0.112 / 0.114 | 0.015 / 0.019 | 225.73 / 226.87 | 1.66 / 1.68 |
| C6 Hessian | 0.045 / 0.051 | 0.010 / 0.010 | 117.48 / 119.07 | 0.89 / 0.91 |
| Cubic scalar | 0.090 / 0.111 | 0.055 / 0.054 | 159.60 / 159.96 | 4.06 / 4.06 |
| Cubic gradient | 0.110 / 0.111 | 0.047 / 0.039 | 132.95 / 133.16 | 3.40 / 3.41 |
| Cubic Hessian | 0.044 / 0.045 | 0.027 / 0.026 | 57.97 / 58.25 | 1.91 / 1.90 |

[Quartic weights accuracy, cost and storage](../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-quartic-weights-20261123/README.md)

The quintic bound actions use the same storage contract and batch sizes.
The measured FP32 CUDA stages report zero local bytes for all four kernels.
The nonzero FP64 field/load frames are C2 gradient 152/0 and Hessian
96/0, C4 scalar 16/8, gradient 160/8 and Hessian 208/8, C6 scalar 64/16,
gradient 288/128 and Hessian 328/64, and cubic gradient 312/104 and
Hessian 352/80. The serial recurrence limits the CPU rows. Long FP64 edge
recurrences and local frames limit the C4 Hessian, C6 gradient field and
C6 Hessian CUDA rates.

| Bound quintic bundle | CPU FP32 field / loads M/s | CPU FP64 field / loads M/s | CUDA FP32 field / loads M/s | CUDA FP64 field / loads M/s |
|---|---:|---:|---:|---:|
| C2 scalar | 0.137 / 0.169 | 0.197 / 0.197 | 414.65 / 406.48 | 11.11 / 10.93 |
| C2 gradient | 0.085 / 0.084 | 0.042 / 0.032 | 111.87 / 111.64 | 3.04 / 3.04 |
| C2 Hessian | 0.033 / 0.033 | 0.017 / 0.017 | 38.92 / 38.91 | 1.54 / 1.53 |
| C4 scalar | 0.084 / 0.086 | 0.080 / 0.079 | 116.93 / 117.19 | 5.61 / 5.60 |
| C4 gradient | 0.048 / 0.055 | 0.021 / 0.023 | 57.48 / 58.42 | 1.95 / 1.34 |
| C4 Hessian | 0.024 / 0.024 | 0.010 / 0.010 | 29.16 / 32.96 | 0.98 / 1.00 |
| C6 mixed scalar in FP32 | 0.070 / 0.069 | 0.047 / 0.047 | 146.38 / 144.86 | 3.67 / 3.67 |
| C6 gradient | 0.084 / 0.084 | 0.016 / 0.016 | 185.66 / 186.68 | 0.64 / 1.38 |
| C6 Hessian | 0.047 / 0.048 | 0.008 / 0.008 | 111.29 / 111.88 | 0.72 / 0.72 |
| Cubic scalar | 0.077 / 0.091 | 0.037 / 0.037 | 104.75 / 157.50 | 2.72 / 2.68 |
| Cubic gradient | 0.080 / 0.080 | 0.034 / 0.034 | 85.39 / 90.95 | 2.62 / 2.61 |
| Cubic Hessian | 0.036 / 0.030 | 0.029 / 0.029 | 46.15 / 43.78 | 1.50 / 1.50 |

[Quintic weights accuracy, cost and storage](../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-quintic-weights-20261123/README.md)

The C6 FP32 complete scalar quintic addition also passes the bound
constant-coefficient interpolation and physical load gates. At 16,384
CPU interactions each action reaches `0.062` million interactions/s.
At 1,048,576 CUDA interactions the rates are `107.73` and `107.40`
million interactions/s. Both loaded principal stages use 168 registers
and zero local bytes. [Full C6 quintic bound evidence](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-scalar-guards-20261124/README.md)

The sextic bound sweep reaches 16,384 live CPU pairs, 1,048,576 CUDA
pairs for C2/C4/cubic and 262,144 CUDA pairs for C6. It retains zero pair
results or analytic workspace. FP32 CUDA stages use zero local bytes.
The FP64 field/load frames are 120/8, 64/0 and 328/32 for C2 scalar,
gradient and Hessian, 112/24, 136/0 and 312/40 for C4, 232/136, 256/56
and 432/168 for C6, and 64/24, 360/128 and 456/168 for cubic. These
resource gates remain open. The long FP64 edge recurrence and local
frames limit the C4 and C6 Hessian rates below one million pairs/s.

| Bound sextic bundle | CPU FP32 field / loads M/s | CPU FP64 field / loads M/s | CUDA FP32 field / loads M/s | CUDA FP64 field / loads M/s |
|---|---:|---:|---:|---:|
| C2 scalar | 0.148 / 0.148 | 0.100 / 0.100 | 196.35 / 194.71 | 7.64 / 7.64 |
| C2 gradient | 0.085 / 0.082 | 0.027 / 0.024 | 103.07 / 163.13 | 2.51 / 2.51 |
| C2 Hessian | 0.026 / 0.030 | 0.016 / 0.016 | 49.71 / 49.75 | 1.40 / 1.43 |
| C4 scalar | 0.060 / 0.058 | 0.071 / 0.071 | 105.57 / 105.55 | 3.81 / 3.80 |
| C4 gradient | 0.042 / 0.042 | 0.026 / 0.026 | 70.70 / 71.12 | 1.66 / 1.66 |
| C4 Hessian | 0.024 / 0.024 | 0.015 / 0.015 | 32.82 / 32.87 | 0.92 / 0.93 |
| C6 mixed scalar in FP32 | 0.036 / 0.037 | 0.032 / 0.032 | 63.09 / 62.10 | 2.25 / 2.25 |
| C6 gradient | 0.035 / 0.038 | 0.013 / 0.013 | 46.45 / 46.18 | 1.12 / 1.12 |
| C6 Hessian | 0.016 / 0.016 | 0.008 / 0.008 | 21.99 / 22.04 | 0.60 / 0.61 |
| Cubic scalar | 0.082 / 0.066 | 0.029 / 0.027 | 91.37 / 90.73 | 2.18 / 2.18 |
| Cubic gradient | 0.071 / 0.069 | 0.029 / 0.032 | 93.41 / 94.30 | 2.31 / 2.30 |
| Cubic Hessian | 0.030 / 0.030 | 0.015 / 0.017 | 43.61 / 43.65 | 1.32 / 1.32 |

[Sextic weights accuracy, cost and storage](../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-sextic-weights-20261123/README.md)

The full C6 FP32 sextic scalar family also passes the bound coefficient
forward and load checks. The CPU rates are `0.043` million interactions/s
at 16,384. At 1,048,576 CUDA interactions, interpolation reaches `68.88`
and loads reach `71.06` million interactions/s. Both loaded principal
stages use 168 registers and zero local bytes.
[Full C6 sextic bound evidence](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-w5-scalar-guards-20261124/README.md)

The septic bound sweep uses 16,384 CPU pairs and reaches 1,048,576 CUDA
pairs for C2, C4 FP64 and cubic, and 262,144 for C4 FP32. The measured
FP32 CUDA stages use zero local bytes. The FP64 field/load frames are
16/0, 224/16 and 280/56 for C2 scalar, gradient and Hessian, 72/8,
320/88 and 448/88 for C4, and 200/56, 552/336 and 664/296 for cubic.
These resource gates remain open. The long FP64 recurrence and local
frames limit the C4 Hessian rates below one million pairs/s.

| Bound septic bundle | CPU FP32 field / loads M/s | CPU FP64 field / loads M/s | CUDA FP32 field / loads M/s | CUDA FP64 field / loads M/s |
|---|---:|---:|---:|---:|
| C2 scalar | 0.116 / 0.116 | 0.089 / 0.089 | 208.15 / 331.98 | 6.74 / 6.73 |
| C2 gradient | 0.056 / 0.056 | 0.025 / 0.026 | 93.84 / 94.46 | 2.22 / 2.00 |
| C2 Hessian | 0.022 / 0.022 | 0.012 / 0.012 | 38.44 / 38.62 | 1.07 / 1.11 |
| C4 scalar | 0.026 / 0.037 | 0.048 / 0.047 | 88.51 / 87.27 | 3.97 / 3.97 |
| C4 gradient | 0.020 / 0.028 | 0.017 / 0.017 | 51.51 / 50.98 | 1.45 / 1.45 |
| C4 Hessian | 0.013 / 0.012 | 0.008 / 0.008 | 25.03 / 24.75 | 0.72 / 0.73 |
| Cubic scalar | 0.056 / 0.056 | 0.019 / 0.019 | 74.47 / 74.18 | 1.52 / 1.51 |
| Cubic gradient | 0.055 / 0.055 | 0.025 / 0.034 | 74.63 / 74.95 | 1.85 / 1.85 |
| Cubic Hessian | 0.025 / 0.025 | 0.020 / 0.020 | 35.11 / 34.73 | 1.05 / 1.04 |

[Septic weights accuracy, cost and storage](../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-septic-weights-20261123/README.md)

The octic bound sweep reaches 16,384 CPU pairs and 262,144 CUDA pairs
for C2/cubic, and 1,048,576 CUDA pairs for C4 FP32. It retains zero pair
results or analytic workspace and makes zero warmed allocations. FP32
CUDA stages use zero local bytes. The
FP64 field/load frames are 200/80, 176/0 and 464/80 bytes for the C2
scalar, gradient and Hessian, and 400/288, 504/240 and 752/400 for cubic.
The FP64 resource gates remain open. The long FP64 recurrence and local
frames limit CUDA Hessian rates below one million pairs/s at this batch.

| Bound octic bundle | CPU FP32 field / loads M/s | CPU FP64 field / loads M/s | CUDA FP32 field / loads M/s | CUDA FP64 field / loads M/s |
|---|---:|---:|---:|---:|
| C2 scalar | 0.073 / 0.072 | 0.036 / 0.064 | 124.76 / 124.03 | 4.58 / 4.57 |
| C2 gradient | 0.044 / 0.057 | 0.018 / 0.011 | 69.85 / 63.66 | 1.61 / 1.66 |
| C2 Hessian | 0.025 / 0.026 | 0.011 / 0.006 | 32.17 / 32.30 | 0.94 / 0.98 |
| C4 mixed scalar | 0.039 / 0.039 | Guarded | 85.16 / 85.03 | Guarded |
| C4 gradient | 0.027 / 0.029 | Guarded | 56.78 / 56.73 | Guarded |
| C4 Hessian | 0.014 / 0.013 | Guarded | 26.20 / 26.47 | Guarded |
| Cubic scalar | 0.049 / 0.039 | 0.014 / 0.015 | 47.96 / 47.34 | 1.18 / 1.19 |
| Cubic gradient | 0.049 / 0.042 | 0.021 / 0.021 | 58.78 / 57.94 | 1.52 / 1.50 |
| Cubic Hessian | 0.027 / 0.026 | 0.010 / 0.014 | 34.20 / 34.30 | 0.86 / 0.86 |

[Octic weights accuracy, cost and storage](../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-octic-weights-20261123/README.md)

The ninth-degree C2 and cubic bound sweeps reach 16,384 CPU pairs and
1,048,576 CUDA pairs. They retain zero pair results or workspace and
make zero warmed allocations. The cubic FP32 Hessian field uses 104
local bytes, leaving its resource gate open. The other FP32 stages use
zero local bytes. C2 FP64 scalar, gradient and Hessian field/load frames
are 112/16, 352/72 and 464/56 bytes. Cubic FP64 uses 416/272, 616/312 and
760/304 bytes. The long FP64 recurrence and local frames limit both
Hessian rates and the cubic scalar rates below one million pairs/s.

| Bound ninth-degree bundle | CPU FP32 field / loads M/s | CPU FP64 field / loads M/s | CUDA FP32 field / loads M/s | CUDA FP64 field / loads M/s |
|---|---:|---:|---:|---:|
| C2 scalar | 0.070 / 0.069 | 0.051 / 0.051 | 167.91 / 292.56 | 4.12 / 4.18 |
| C2 gradient | 0.041 / 0.048 | 0.025 / 0.025 | 71.77 / 71.87 | 1.50 / 1.54 |
| C2 Hessian | 0.018 / 0.015 | 0.011 / 0.011 | 30.54 / 30.77 | 0.79 / 0.81 |
| Cubic scalar | 0.034 / 0.034 | 0.011 / 0.011 | 52.43 / 52.20 | 0.88 / 0.89 |
| Cubic gradient | 0.037 / 0.048 | 0.016 / 0.017 | 58.20 / 58.51 | 1.37 / 1.37 |
| Cubic Hessian | 0.028 / 0.028 | 0.010 / 0.010 | 31.96 / 32.43 | 0.76 / 0.76 |

[Ninth-degree bound accuracy, storage and scaling](../../warpSPHDevelopment/curvatureBoundaries/results/power5-bound-ninth-weights-20261123/README.md)

Analytic workspace and device profile tables are **zero bytes** for powered-only
requests. Requested pair/query results each cost 24 bytes per item for the six
P0 outputs in FP32, 48 in FP64; the actual two-component tensile request costs
8/16 bytes per item. Legacy mixed requests using the collected ordinary-action
plan retain its workspace width. Bounded ordinary/powered mixed batches use
zero workspace. The rejected 330-channel candidate used 1,320/2,640 bytes per pair or query
for explicit results. The full dense bundle rejects before allocation.
C6 FP32 scalar-plus-Hessian requests have four components, 16 bytes per item.

The original scalar/gradient/Hessian receipts also have an exact
cached-code audit (23 modules):

| Type | Modules | Registers | Entry stack | Numerical precision conversions |
|---|---:|---:|---:|---:|
| FP32 | 11 | 83–168 | 0 bytes, no entry/helper spills | 0 |
| FP64 | 12 | 150–255 | 72 bytes for C6 scalar only | 0 |

C6 FP64 scalar reports 48 bytes spill stores / 48 bytes spill loads
in that original audit. The other measured standalone scalar/vector/Hessian
configurations have no spills in that audit. The newer default PTX gate for
C6 FP64 P0 uses the measured O2 specialization above. Joint six-component and mixed ordinary/powered contexts were checked
numerically and for warmed allocations, but their resource/allocator-peak
qualification remains separate. Explicit workspace being zero does not erase compiler storage.

The actual cached PTX from the 6,600-cell CUDA run is audited across **all
116 integration kernels** (29 per profile), rather than inferring a complete
resource bound from a few isolated recompilations. The full 330-output request
union was identical for each profile. Static ptxas reports:

| Kernel | Integration stages | Peak entry registers | Peak entry stack bytes | Stages with entry/helper spills |
|---|---:|---:|---:|---:|
| w2 | 29 | 255 | 72 | 2 |
| w4 | 29 | 255 | 88 | 3 |
| w6 | 29 | 255 | 72 | 4 |
| cubic | 29 | 255 | 224 | 6 |

Thus **all four dense weighted candidate bundles fail the no-additional-spill
gate**. The separate C2 linear scalar pair runs at 1,451.0/30.9 M/s on CUDA
FP32/FP64 and 0.899/0.572 M/s on CPU. It uses 96/170 registers and zero
driver-reported local bytes on CUDA. Its finite tail trace passes the unchanged
relative exterior budget. The C4 pair gives 1,002.8/20.56 M/s on CUDA
at 1,048,576 live pairs and 0.530/0.366 M/s on CPU at 16,384 pairs. The largest
C4 exterior relative errors were 7.19e−6 CPU and 3.79e−6 CUDA in FP32, and
5.19e−15 on both in FP64. C4 raw/field/coefficient-load CUDA kernels use zero
local bytes per thread in FP32 and 24/24/8 in FP64. All three retain zero
per-pair results and analytic workspace. [Public accuracy, work and scaling](derivations/fluxbridge-power5-first-moments.md)
C6 reaches 568.8/12.15 M/s for the two raw weights, 534.7/12.10 for a live field,
and 532.8/12.53 for coefficient loads on 1,048,576 CUDA pairs (FP32/FP64).
The closest C6 exterior check was 9.889e−6 on CPU. On the same GPU the C6
kernels report 0/24 local bytes per thread. [C6 scaling and errors](../../warpSPHDevelopment/curvatureBoundaries/results/power5-c6-first-moments-20261123/README.md)

Candidate P0 scalar/full-jet stages have no spills in this run; this is
not a complete resource acceptance of every current mixed/P0 configuration.
Earlier isolated probes
reported 8 bytes for one C6 Hessian; that is not the complete production
footprint. Use the cached-run table above as the current resource inventory.
For the matched W2 330-output request union, peak stack falls 2,480→72 bytes
from the five-group candidate, while integration launches increase 5→29. Both
variants fail weighted accuracy; this is a storage/launch tradeoff, not accepted
support or a throughput speedup.

The cached-code precision audit covers these 116 FP32 modules and 16 P0
FP32/FP64 modules. FP32 has zero FP64 instructions; there are zero numerical
FP32↔FP64 conversions. FP64 `exp(double)` emits 24 FP32 abs/comparison
instructions on reinterpreted IEEE high words. They are traced through bit
moves and recorded explicitly; they do not round numerical data to FP32.
Do not report zero opposite-type instructions for that library classifier.
These are static checks, not executed traffic or achieved occupancy. The
dense rejected-candidate resource table is FP32; its weighted FP64 resources
remain unaudited. Current canonical P0 resources are reported separately above.

No complete throughput or allocator-peak acceptance is claimed for the new
family. Shared-GPU correctness runs are not large-batch throughput evidence.
The current ordinary/material tables above retain their separate F5 scope.
The consumer table above gives the current torque and periodic contact scope.
Supplied-affine material work requires a position-reproducing P1–P3 test basis.
Circular viscosity with turning normals remains a separate physical model.

Reproduce current quantities with `scripts/bench/fluxbridge_triangle_terms.py
--degree 0 --jets scalar` (or `gradient` / `hessian`) and `--device cpu` or
`cuda:0`. The driver records rejected bundles and exits nonzero; it never
drops them from a requested bundle. The archived `final-source` snapshot
reproduces the rejected weighted inventory. `--compiler-only` inspects internal
candidate code without qualifying canonical support.
`scripts/bench/fluxbridge_power5_cached_audit.py` audits the exact cached PTX
from labelled numerical logs, avoiding assumptions from isolated code generation. Receipts checkpoint
after each geometry case, so a later interrupted compilation does not discard
earlier measured failures. Exact sources, rejected/intermediate variants and
final receipts are in the
[external extension archive](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-power5-terms-20261119/README.md).
