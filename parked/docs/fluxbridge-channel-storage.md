# Reusing triangle polynomial channels

The [current F5 operator baseline](fluxbridge-cost-stability.md) supersedes
historical cost/qualification status below. These source-pinned comparisons
remain evidence of their measured revisions; they do not expand current gaps.

The selected CUDA vector/all-six-jet implementation uses two polynomial
channels for forward, joint and standalone physical transpose calls. For W2 P9,
**688 global scalars/worker become 468, with no private 55-value polynomial
vector**. This is a production change to the existing prepared batch, not a new
frontend or an additional coefficient precomputation. CPU, scalar/tensor and
gradient-only consumers retain their existing Warp strategies. F5 is closed in the current baseline; [F6 execution/allocator acceptance](fluxbridge-execution.md) is now closed in the published domain.

## What is live, and when

| W2 P9 storage | Previous production | Selected layout |
|---|---:|---:|
| Analytic edge accumulators | 357 | 357 |
| Interior/boundary mode | 1 | 1 |
| Six assembled polynomial families | 330 | 0 |
| Reused polynomial channels | 0 | 110 |
| Private/shared polynomial temporary | 0 | 0 |
| Total global scalars/worker | 688 | 468 |
| FP32 / FP64 bytes/worker | 2,752 / 5,504 | 1,872 / 3,744 |

The 357 edge values are 215 tangent-y, 135 negative-tangent-x and seven signed
height contractions of Cartesian monomials with analytic radial profiles. They
are accumulated across the three triangle edges. They feed short compensated
linear sums for the requested moments; they are not 357 unrelated integrals.
They remain live until both forward and physical-load consumers finish.

Only the first 55 polynomial slots are needed for a forward family. It is
assembled, translated about the element's declared physical origin, contracted
with both field components and overwritten by the next of the six families.
After all forward outputs have consumed the edge values, the same storage holds
the two physical-load-contracted families (55 weights per vector component).
Each raw moment contributes to both load components before it is discarded.
Those two families are translated and reduced into element coefficient loads.
The old extra forward temporary and the full 330-moment array are unnecessary.

Endpoint primitives still run once per interaction/edge/radius/family. Only the
short finite moment sums are reconstructed for their live consumers. All
geometry, moment scaling, translations, field/load products and assembly stay in
the requested ordinary precision. The canonical edge/support classifier is
shared with the full-moment triangle evaluator. No CPU numerical work, sampled
integration or material readback is introduced.

## Matched CUDA measurements

RTX PRO 6000 Blackwell Workstation Edition, 188 SMs, sm120, Warp 1.17.0.
Rates below are **million actual query–triangle interactions/s**, warmed wall
medians. W2 vector polynomial fields request interpolation, gradient, Hessian,
Laplacian, divergence, curl and physical coefficient loads. There are 32 distinct
nearby queries per triangle. The saturated case has 4,194,304 queries and 131,072
triangles. Complete actions include coefficient update, the actual Core hash
producer, resident search/reverse layout, forward results and physical loads.

At fixed original worker counts, the smaller rows reduce analytic storage while
preserving concurrency. The P3 worker cap is 96,256; P9 uses 48,770 FP32 / 24,385
FP64 workers in this comparison.

| Degree | Precision | Original MiB | Selected MiB | Original complete M/s | Selected complete M/s |
|---|---|---:|---:|---:|---:|
| 3 | FP32 | 44.062 | 29.375 | 121.101 | 114.990 |
| 3 | FP64 | 88.125 | 58.750 | 38.120 | 35.248 |
| 9 | FP32 | 127.997 | 87.068 | 16.745 | 15.928 |
| 9 | FP64 | 127.997 | 87.068 | 3.347 | 3.156 |

The pre-adoption equal-budget comparison instead allows 71,696 FP32 / 35,848 FP64 P9
workers. This gives **21.211 / 4.064 M/s complete**, versus **16.745 / 3.347**
for the original production layout; joint actions reach **22.208 / 4.252 M/s**.
The final constructor below budgets the reduced layout directly, without first
allocating the old full-moment array. The pool ceiling remains 128 MiB; P3 stops
at its existing worker cap and uses less storage. Requested outputs and
adjacency are separate from this analytic workspace. At fixed P9 workers,
analytic storage per interaction falls 32.000→21.767 bytes in this four-million
case; near the pool ceiling it remains approximately 32 bytes/interaction while
more workers execute. P3 falls 11.016→7.344 FP32 and 22.031→14.688 FP64
bytes/interaction.

The raw receipts retain producer, search, coefficient update, forward-only,
standalone transpose, joint, complete, graph and allocation/synchronization
measurements. Small 65,536-entry timings are latency evidence. The full scaling
comparison includes 65,536, 1,048,576 and 4,194,304 interactions.

## Current-source production comparison

Final ordinary-precision CUDA measurements, 4,194,304 interactions, three warmed
wall samples. Both layouts use the final shared triangle edge/support helper.
The retained control explicitly restores the old full-moment layout and all
three old kernel bindings. These are **M interactions/s**, not scalar outputs/s.

| Degree | Measured operation | FP32 retained | FP32 selected | FP64 retained | FP64 selected |
|---|---|---:|---:|---:|---:|
| 3 | Forward outputs | 150.504 | 177.308 | 43.908 | 49.672 |
| 3 | Standalone physical transpose | 154.391 | 153.709 | 48.501 | 49.298 |
| 3 | Joint outputs + loads | 150.299 | 141.196 | 42.757 | 39.496 |
| 3 | Complete update/search/joint | 121.883 | 118.266 | 37.815 | 35.400 |
| 9 | Forward outputs | 7.212 | 16.663 | 1.779 | 3.919 |
| 9 | Standalone physical transpose | 14.615 | 15.733 | 3.025 | 4.383 |
| 9 | Joint outputs + loads | 17.413 | 22.535 | 3.452 | 4.270 |
| 9 | Complete update/search/joint | 16.884 | 21.632 | 3.338 | 4.073 |

P9 complete throughput improves **28.1% FP32 / 22.0% FP64**; forward-only improves
**131% / 120%**. P3 complete falls **3.0% / 6.4%**, while its analytic workspace
falls by one third. This lower-storage tradeoff is deliberate. Standalone P3
transpose is comparable; its storage change is not presented as a speed gain.

Selected default P9 pools have **71,680 / 35,840 workers**, FP32/FP64, and use
**127.969 MiB** each. Grouped launches already round down incomplete worker
blocks; the constructor now omits those unused rows and aligns columns. Its
workspace is **31.992 bytes/interaction** at this batch size. No old full-moment
allocation is made first. P3 pools have 96,256 workers and use 29.375/58.750 MiB.
At four million entries, selected total batch-owned storage is 862.126/1483.501
MiB for P3 and 960.720/1552.720 MiB for P9, including requested outputs and
adjacency; the analytic pool is only one part. Unique owner/batch/query/Core
spans are separately recorded, not labelled allocator peak.

The following selected component wall medians are independent measurements and
are not an additive decomposition of the fused kernel:

| Degree | Type | Producer ms | Search ms | Coefficient update ms | Joint ms | Complete ms |
|---|---|---:|---:|---:|---:|---:|
| 3 | FP32 | 2.085 | 4.098 | 0.051 | 29.705 | 35.465 |
| 3 | FP64 | 2.160 | 9.135 | 0.052 | 106.194 | 118.483 |
| 9 | FP32 | 2.060 | 6.301 | 0.083 | 186.123 | 193.891 |
| 9 | FP64 | 2.159 | 43.113 | 0.251 | 982.184 | 1029.678 |

Joint actions make **nine Warp kernel calls**, including guards, assembly and
transactional output checks, plus asynchronous buffer operations. At a million
entries, the complete path makes **103 Warp kernel calls**; four-million FP64
receipts record 109. These counts exclude driver memory operations. All timed
methods report zero allocations, allocator calls, readbacks and implicit device
synchronizations. Graph replay and changed/poisoned input checks pass.
Moments, translation and contractions are fused; no separately timed arithmetic
stage is inferred from the kernel event. Earlier full-moment ablations remain
historical diagnostic evidence rather than timings of this selected layout.

Nsight Compute, selected joint kernel, 1,048,576 entries:

| Degree | Type | Registers/thread | Warp occupancy % | Shared bytes/block | Local bytes/interaction |
|---|---|---:|---:|---:|---:|
| 3 | FP32 | 178 | 16.67 | 5120 | 0 |
| 3 | FP64 | 208 | 16.67 | 7168 | 0 |
| 9 | FP32 | 156 | 24.26 | 640 | 0 |
| 9 | FP64 | 202 | 12.00 | 896 | 0 |

All four selected joint profiles have **zero measured local traffic**. The
1,024-byte configured stack is not evidence of a spill. DRAM-byte metrics return
unavailable; raw cache-sector counters and emitted CUDA/PTX remain archived.
The 16 final scaling/control cells pass the unchanged independent integral,
refinement and work budgets, in addition to the 20 focused current-constructor
checks and corrected broad regression.

CPU is unchanged and not retimed here. The preceding small N=1,024 reference
([source-pinned CPU table](fluxbridge-differential-transpose.md)) has complete
P3 0.152/0.145 and P9 0.024/0.024 M/s FP32/FP64. These sub-million rates remain
suspicious scalar analytic/translation costs, deferred to later native multicore
work; they are not CUDA throughput references or new CPU qualification.

## Smaller alternatives that were rejected

A single 55-value channel reduces P9 to 413 global scalars/worker, but reconstructs
each raw load moment separately for the two components. At the 128 MiB limit it
achieves **12.429 / 3.771 M/s complete**, versus **21.211 / 4.064** for two
channels. The extra 55 values therefore have a measured live consumer and cost
benefit. They are not retained for a generic interface or future work.

An early version forced all polynomial loops to unroll, including reductions.
Its P9 generated CUDA source was 1.70 MB and FP32 complete throughput was only
8.319 M/s. Runtime-sized coefficient loops reduce that source to 0.37 MB and
recover 14.288 M/s at fixed concurrency for the single-channel version. Bounded
recurrence and coefficient loops are retained; no large series is introduced.

Direct edge-to-output contractions remove the 357 edge accumulators entirely.
They use the inverse exact request schedule to scatter each edge contribution
into its field/load consumers. The first dynamic-accumulator version uses 250
registers/thread and generates 149,908 local bytes/interaction. Scalarized output
accumulators and bounded loops improve it, but its FP32 complete rate at a
million entries is still only **9.277 M/s**, versus 17.031 M/s for the original
layout at that size. FP64 complete throughput is **2.125 M/s**, versus 3.345 M/s originally.
After those fixes, the candidate uses 166 FP32 registers/thread and zero local
traffic, but executes 58.5% more warp instructions and requests 3.33 times the
global load/store cache-sector bytes (224,198 versus 67,326 bytes/interaction).
DRAM byte metrics are unavailable on this GPU; sector requests are not DRAM
bandwidth. These experimental kernels and inverse metadata are not
production defaults or accepted support. Their exact sources and measurements
are archived separately. The retained 357 entries are justified by the measured
current implementation; this is not a claim that they are a mathematical minimum.

## Qualification and remaining limits

The original FP32/FP64 budgets remain **1e-5 / 1e-10**. Validation covers all four
profiles, all public polynomial degrees, mixed elements, padding, changed inputs,
poisoned storage, physical support scaling, repeated concentrated load assembly,
standalone forward/transpose calls, streaming, failure/recovery and graph replay.
Independent frozen integral and angular quadrature oracles are outside runtime.
No expected failure counts as support.
The corrected broad run has **699 passes, 12 skips and one rejected-control
failure**. The forced direct-atomic CUDA P9 FP32 coefficient error is 2.405e-5,
above 1e-5. Ten repeated selected P3/P9 coefficient checks have maxima
4.017e-6 / 8.427e-6 FP32 and 3.017e-14 / 2.124e-14 FP64. Both emitted-code
audits cover 13 modules with zero opposite-precision instructions. The source
audit passes its 49 consumer, 65 construction, 38 preparation and 25 field
checks, with no recorded finding; it remains a known-call-path audit, not a
vendor-library enforcement proof. A further **20** bounded-worker/current-
constructor checks pass. The complete launch counts above are Warp calls, not
a claim to have enumerated every driver memory operation.

An earlier extended run was invalidated by the explicit retained-layout test
control resizing its buffer without switching its standalone kernel. That
illegal access poisoned the CUDA context and cascaded into allocation errors.
The control now switches all methods consistently; the clean broad rerun has
no memory-access error. Raw invalidated receipts remain archived and are not
counted as qualification. A retained-control benchmark also hit a Warp 1.17
cached-symbol mismatch; isolated caches reproduce the final valid controls
without changing numerical code. Compute Sanitizer is unavailable on this host.

CPU timing/optimization is not this change's target; its existing Warp strategy
is retained pending later native multicore work. The thin FP32 conditioning failures recorded at that source are repaired by
the current material producer. Forced direct-atomic failures remain rejected
alternatives, not production.
Standalone element-owned transposes can still underfill CUDA: the selected P9
FP64 65,536-entry result is **0.301 M/s**. Only 2,048 element-owning
threads have integration work, underfilling 188 SMs despite the larger allocated
pool. This sub-million result is latency/ownership evidence, not a GPU throughput
reference. The reduction in storage does not
repair that ownership strategy, streaming/search cost or material representation
cost. None of this accepts the remaining F5/F6 gates or advances geometry work.

## Evidence

The source head is `902c26bd8a49c593769a021bddee052c9fa590ef` plus the preserved
uncommitted tree. Receipts include per-file SHA256 inventories, exact commands,
raw repetitions, independent errors and device/compiler versions. Rejected
experiments retain their actual numerical sources, rather than depending on a
later changed working tree. See the final archive manifest for the selected
source digest and emitted-code/resource reports. The final runtime SHA256 is
`749a80ffc7eff73fdd68e203ac1ef870eef96667f2255706be7dd058e39f409f`;
all 16 final performance/control cells have that same runtime digest.
[Exact sources, commands, invalidated runs, numerical checks and raw counters](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-f5-channel-reuse-20261117/README.md)
are stored outside the repository. The initial dirty snapshot and file-by-file
preservation check retain the pre-existing frontend changes.
