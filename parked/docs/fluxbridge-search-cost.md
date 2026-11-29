# Particle-hash and boundary-search cost

This comparison isolates the existing shared Core particle hash, triangle-cell
traversal and forward/reverse adjacency. It changes the benchmark and its
interpretation, not production search, precision or geometry support. Reproduce
with `scripts/bench/fluxbridge_search_balance.py`. Independent candidate oracles,
readback and fixture generation stay outside runtime execution and timing.

## Current traversal and the earlier reference

Core chooses a cell width close to its supplied particle support bound, adjusted
to the domain. It does not choose triangle-sized cells. FluxBridge precomputes
cells covered by each support-expanded element AABB. CUDA gives each element-cell
task 32 lanes, which traverse that cell's particles. Count/fill visit particles
separately. The final candidate filter is support-to-AABB distance, not exact
support-to-triangle distance. Geometry-only tasks are reused across particle
updates; validation, scans and CSR construction still process current particles.

Large elements can create many empty-cell tasks; crowded cells can leave long
particle loops in a few warps. Larger cells trade fewer tasks for more particle
visits. The benchmark varies producer cell width while preserving actual query
supports and the boundary support bound.

The [consumer baseline](fluxbridge-consumer-baseline.md) repeats three positions
to compare analytic actions under concentrated loads. Its largest case places
524,288 particles in one cell: this is not representative SPH occupancy. Its
reported producer cost includes adjacency, not just hash construction.

| Concentrated reference, 786,432 queries | CUDA FP32 ms | CUDA FP64 ms |
|---|---:|---:|
| Core hash rebuild | 0.509 | 0.502 |
| Forward adjacency | 21.964 | 72.969 |
| Forward + reverse adjacency | 22.367 | 73.376 |

Only 27 element-cell tasks are live. Count/fill dominate; the device has little
parallel work despite huge particle visits. Action rates remain valid for that
workload, but its whole-chain rates do not establish production fluid-search
throughput or justify a new search design requirement.

## Spaced particles and rectangular walls

A unit tank contains a regular 128²/512²/1024² fluid lattice, spacing dx and
support 2.6 dx. Four solid wall rectangles use eight triangles, or 256 triangles
describing the same walls. The largest case has 1,048,576 particles, 12,252 within
support of the walls and 24,576 AABB candidates for eight triangles. Times are
five-sample CUDA event medians on the shared RTX PRO 6000 Blackwell. Independently
measured phase medians and instrumented stages are not additive whole-call costs.

| Eight triangles, particle-sized cells | FP32 ms | FP64 ms |
|---|---:|---:|
| Core hash rebuild | 0.584 | 0.585 |
| Forward adjacency | 0.268 | 0.285 |
| Adjacency with reverse CSR | 0.418 | 0.412 |
| Scalar action | 0.235 | 0.420 |
| Forward adjacency + scalar | 0.481 | 0.686 |
| Hash + forward adjacency + scalar | 0.969 | 1.176 |

The complete forward chain processes 1,083 / 891 million particles/s, but only
25.4 / 20.9 million boundary candidates/s. Hashing/validation process all particles;
only about 1.2% are near walls. Candidate interactions/s alone is consequently a
poor producer-efficiency measure. Scalar timings are workload costs, not
saturated analytic-integration peak claims.

At 128² -> 512² -> 1024² particles, FP32 whole-chain times are
0.817 -> 0.928 -> 0.969 ms; FP64 times are 0.942 -> 1.103 -> 1.176 ms. Small
cases are latency evidence. The 256-triangle wall mesh takes 0.267 / 0.286 ms
for forward adjacency at the largest size, with 27,552 candidates.

| Largest eight-triangle FP32 case | Particle-sized cells | About 4x wider cells |
|---|---:|---:|
| Maximum particles/cell | 9 | 121 |
| Element-cell tasks | 4,716 | 784 |
| Particle visits per count/fill pass | 32,768 | 81,920 |
| Forward adjacency ms | 0.268 | 0.266 |

Coarsening exchanges task count for candidate testing without material benefit
here. Particle-array validation/scans and launches remain. A timestep can reuse
its current fluid hash and adjacency across consumers; no action requires a
fresh hash rebuild internally.

## Inclined solid: empty cells and loose bounding boxes

A right-triangular solid occupies half the square; 523,776 lattice particles
occupy the other half at the largest resolution. One triangle and a 64-triangle
uniform tessellation describe the same solid without thin elements. Exactly
3,066 particle supports intersect that solid, independently of tessellation.

| Largest CUDA FP64 inclined case | One triangle, small cells | One triangle, 4x cells | 64 triangles, small cells |
|---|---:|---:|---:|
| Element-cell tasks | 154,449 | 9,409 | 171,396 |
| Occupied element-cell tasks | 77,421 | 4,753 | 11,004 |
| AABB candidate interactions | 523,776 | 523,776 | 70,632 |
| Forward adjacency ms | 0.569 | 0.357 | 0.345 |
| Hash + adjacency + scalar ms | 1.203 | 1.050 | 1.024 |

Empty-cell traversal matters here and coarser cells help. Loose AABBs also admit
many particles outside actual triangle support. Subdivision reduces candidates
but still enumerates many empty solid cells; it is not a free general solution.
Candidate throughput can appear higher simply because more irrelevant candidates
are counted. Compare elapsed cost, particle count and physical support coverage.
No geometry-index replacement or triangle-sized shared grid is selected here.

## Checks and limits

All 76 main CUDA cells pass independent complete forward-pair checks; the 16
reverse cells also pass exact reverse-order checks. Both types and changed cell
sizes are covered. CPU uses small correctness cases; optimization remains deferred.
Warmed whole calls deny numerical host libraries, transfers, casts, synchronization
and allocation. Native allocation counts and CUDA pool growth are zero. Existing
retained hash/search/scan buffers remain real storage; no production workspace or
precomputed analytic state is added.

Scalar outputs are checked for status/finiteness, not independently integrated
across these new scales. These are search qualifications, not new analytic
accuracy acceptance. Achieved occupancy/spill traffic and exclusive-GPU speed
are not claimed. Native, AD and geometry milestones are unchanged. Exact sources,
full tables, stage profiles and commands are in the
[external search archive](../../warpSPHDevelopment/curvatureBoundaries/results/search-cell-balance-20261121/README.md).
