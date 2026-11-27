# Grouped COO analytic joint actions

The [current cost/stability baseline](fluxbridge-cost-stability.md) supersedes
historical F5 status and cost findings below. F5 is closed in its published
domain; [F6 execution/allocator acceptance](fluxbridge-execution.md) is now closed in the published domain. These source-pinned comparisons retain their actual
measured errors and rates; old failures do not become new current blockers.

CUDA joint differential actions now use grouped COO for **vector polynomial
fields P0–P9 with all six derivative jets**, through the existing
`batch.launch(loads=..., volumes=..., coefficient_loads=...)`. Streaming selects
the same kernel. P9 uses 32-thread blocks; other degrees retain 256. This closes
the higher-degree continuation of the constant-field reduction, not F5/F6.

The subsequent [moment-storage comparison](../../warpSPHDevelopment/curvatureBoundaries/results/repository-cleanup-20261118/docs/fluxbridge-moment-storage.md) tests
bounded reconstruction and smaller global buffers on these joint actions. It
records benchmark-only controls; the production selection below is unchanged.

## Calculation and scope

One shared Warp function performs the existing analytic interaction: moments
once, load contraction into dead integration workspace, translations once for
the two contracted load channels and six forward channels, then forward
contraction. The element-owned and direct-atomic controls use that same function.
No integration primitive, profile, translation formula, unit or precision policy
changes. CPU keeps the same typed Warp execution strategy.

Within each CUDA block, integer element/row indices sort once. Each worker
integrates one COO entry; its forward contribution goes to the original row.
One coefficient component at a time passes through two shared reduction buffers.
Five stages for 32 threads, or eight for 256, sum only equal element indices;
group tails perform atomics. The buffers are reused for all 110 P9 coefficient
components. Padding, failures and workspace-stride rounds take matching
collectives. There is no per-entry coefficient pack or new global allocation.

| Consumer | Current execution |
|---|---|
| CUDA vector, six derivative jets, P0–P8 joint action | Grouped COO, 256 threads |
| Same consumer, P9 | Grouped COO, 32 threads |
| Resident stream with supplied loads | Same degree selection and existing device aggregation |
| CPU | Existing element-owned Warp strategy; grouped CUDA kernels reject before work |
| Scalar/tensor or gradient-only bundles | Existing Warp kernels; grouping not extended/qualified here |
| Standalone physical transpose after forward | Existing Warp kernel; its small-window cost is not repaired here |
| Point/affine materials | Existing implementations, unchanged by this continuation |

No public selector, facade, native dispatch or AD implementation is added.

## Matched complete performance

Rates are **million query–triangle interactions/s**, RTX PRO 6000 Blackwell,
188 SMs, Warp 1.17.0. Three warmed wall-time samples per scope; event and graph
samples are in the receipts. Distributed geometry has 32 distinct nearby queries
per triangle and one entry per query. Four million entries mean 131,072 triangles.
Complete execution includes coefficient update, resident Core particle-hash
rebuild, resident triangle candidate/count/scan/fill/reverse-layout rebuild,
forward outputs and physical coefficient loads. All are selected-type device work.

| Precision | Degree | Element-owned complete | Direct-atomic complete | Selected grouped complete |
|---|---:|---:|---:|---:|
| FP32 | 3 | 104.895 | 119.398 | **119.516** |
| FP32 | 9 | 11.790 | 9.399 | **16.487** |
| FP64 | 3 | 33.430 | 38.332 | **37.677** |
| FP64 | 9 | 2.166 | 2.398 | **3.334** |

The P9 gain over element ownership is **40% FP32 / 54% FP64**. Direct FP32
atomics remain numerically unqualified; their rates are controls, not support.
The fresh P0 pinned-source check gives joint 683.946→693.112 / 218.786→212.363
and complete 331.318→359.621 / 157.273→157.959 M/s (FP32 / FP64). Its FP64
joint rate falls 2.9%; the complete rate is comparable. Historical P0 scaling and
its original scalar diagnosis remain in the previous pinned archive.

The block choice is measured: at four million entries, 32 versus 256 threads
changes P3 complete FP32 119.516→109.098 and FP64 37.677→38.148 M/s.
The FP32 regression rejects that P3 choice. For P9, the corresponding trial
changes 9.421→16.791 and 2.313→3.312. The selected-default retiming is below.
Intermediate degrees are numerically checked; their block tuning is not claimed.

| Precision | Degree | Entries | Joint action | Complete | Complete stream, C=65,536 |
|---|---:|---:|---:|---:|---:|
| FP32 | 3 | 65,536 | 70.484 | 38.979 | 34.518 |
| FP32 | 3 | 1,048,576 | 146.863 | 117.985 | 47.372 |
| FP32 | 3 | 4,194,304 | 142.665 | 119.516 | 19.646 |
| FP32 | 9 | 65,536 | 12.103 | 10.187 | 10.340 |
| FP32 | 9 | 1,048,576 | 17.153 | 16.470 | 10.401 |
| FP32 | 9 | 4,194,304 | 17.202 | 16.487 | 7.934 |
| FP64 | 3 | 65,536 | 28.873 | 20.891 | 19.606 |
| FP64 | 3 | 1,048,576 | 42.173 | 37.647 | 20.786 |
| FP64 | 3 | 4,194,304 | 42.428 | 37.677 | 12.427 |
| FP64 | 9 | 65,536 | 3.170 | 2.973 | 3.003 |
| FP64 | 9 | 1,048,576 | 3.447 | 3.325 | 2.974 |
| FP64 | 9 | 4,194,304 | 3.455 | 3.334 | 2.697 |

At a million entries, P9 complete stream improves 0.826→10.401 FP32 and
0.212→2.974 FP64 against fresh element-owned controls. The large-element-count
stream decline remains: repeated producer/search and full element-output work
are not removed by grouping. The redundant four-million FP64 element-owned
stream timing was stopped after its million-entry result; that missing cell is
not filled from history. Its large full-batch control was measured separately.
Standalone transpose at 65,536 entries still reaches only 0.29 M/s FP64 because
2,048 element-owned workers underfill the device; this continuation does not
accept that cost. CPU tuning remains deferred to native multicore work.

| Selected four-million run | Coefficient update ms | Core hash ms | Adjacency rebuild ms | Joint ms | Complete ms |
|---|---:|---:|---:|---:|---:|
| FP32 P3 | 0.055 | 1.908 | 4.291 | 29.400 | 35.094 |
| FP32 P9 | 0.092 | 1.908 | 6.008 | 243.820 | 254.397 |
| FP64 P3 | 0.053 | 2.170 | 9.068 | 98.858 | 111.321 |
| FP64 P9 | 0.249 | 2.162 | 42.407 | 1213.867 | 1258.019 |

These are separately measured scopes, not an additive timing decomposition.
The raw reports also retain standalone transpose, captured replay and per-kernel
launch/event data; standalone timings are not relabelled as joint execution.

## Practical eight-triangle walls

Four finite-thickness rectangular walls surround a particle lattice. Support is
2.6 spacings; most particles have no boundary adjacency. Entries below are actual
broadphase interactions, including exact-zero contributions. These diagnose
scheduling and complete cost, not saturated GPU throughput. Grouped P3 uses 256,
P9 32. Direct controls are fresh within the corresponding wall sweep.

| Precision | Degree | Particles / entries | Direct → grouped joint | Direct → grouped complete | Direct → grouped work error |
|---|---:|---:|---:|---:|---:|
| FP32 | 3 | 65,536 / 6,144 | 6.827 → 6.841 | 3.598 → 3.587 | 2.08e-07 → 1.59e-07 |
| FP32 | 3 | 262,144 / 12,288 | 13.098 → 13.748 | 6.909 → 7.047 | 7.53e-06 → 8.31e-08 |
| FP32 | 3 | 1,048,576 / 24,576 | 22.198 → 23.387 | 11.990 → 11.868 | 1.13e-05 → 2.45e-08 |
| FP32 | 9 | 65,536 / 6,144 | 1.459 → 1.514 | 1.250 → 1.305 | 2.21e-06 → 3.35e-07 |
| FP32 | 9 | 262,144 / 12,288 | 3.136 → 3.093 | 2.455 → 2.551 | 6.71e-07 → 6.30e-07 |
| FP32 | 9 | 1,048,576 / 24,576 | 5.618 → 5.922 | 4.366 → 4.342 | 7.62e-06 → 1.24e-06 |
| FP64 | 3 | 65,536 / 6,144 | 2.132 → 2.689 | 1.607 → 1.987 | 7.07e-15 → 1.16e-16 |
| FP64 | 3 | 262,144 / 12,288 | 4.468 → 5.362 | 3.185 → 3.882 | 1.50e-14 → 1.18e-16 |
| FP64 | 3 | 1,048,576 / 24,576 | 8.180 → 7.912 | 4.790 → 5.280 | 4.22e-14 → 1.18e-16 |
| FP64 | 9 | 65,536 / 6,144 | 0.406 → 0.576 | 0.391 → 0.501 | 4.57e-16 → 1.07e-15 |
| FP64 | 9 | 262,144 / 12,288 | 0.799 → 1.136 | 0.686 → 0.904 | 1.09e-14 → 1.53e-16 |
| FP64 | 9 | 1,048,576 / 24,576 | 1.277 → 1.550 | 0.830 → 0.951 | 3.63e-14 → 2.15e-15 |

The P9 FP64 complete wall cells remain suspiciously sub-million. At a million
particles/24,576 entries, action is **15.85 ms** and complete **25.86 ms**:
producer/search/update add about 10 ms; that aggregate is not further isolated
in this wall receipt. Small active boundary counts also underfill integration.
The separate four-million scaling reaches 3.334 M/s. These costs remain explicit
F5 findings, not an argument to weaken accuracy or to count all particles as
interactions. Wall work checks do not independently qualify every integral.

## Accuracy and execution checks

Budgets remain **1e-5 FP32 / 1e-10 FP64**. Frozen independent integrals check
all coefficient components; angular-oracle refinement is separate from runtime.
The 1,024-entry concentrated fixture varies loads/volumes and repeats each grouped
action ten times. Maximum coefficient errors for the selected blocks are:

| Degree / block | FP32 | FP64 |
|---|---:|---:|
| P0 / 256 | 1.83e-7 | 8.76e-16 |
| P3 / 256 | 4.02e-6 | 3.02e-14 |
| P9 / 32 | **8.43e-6** | **2.08e-14** |

P9 FP32 is close to the budget, not a large safety margin. Distributed oracles check every coefficient for one element’s 32 queries; work
checks cover the whole batch. Selected distributed coefficient errors are ≤4.35e-7 / 1.04e-13, work ≤1.56e-6 / 9.01e-14,
and oracle refinement ≤1.90e-13. Selected stream/full coefficients are
bit-identical in this distributed sweep; atomics give no general determinism guarantee.

Final regression: **302 CPU passes**, 12 skips explicitly for CUDA-only grouped
execution; **397 CUDA passes and one failure**. The failed forced direct-atomic
P9 FP32 control has **1.804e-5** coefficient error. The earlier broad run also
failed direct P3 FP32 at **1.385e-5**; its later single pass does not retract that
failure or qualify direct atomics. No xfail or tolerance change masks either.
All selected grouped cases pass. Coverage includes all profiles at P0/P3/P9,
W2 at every intervening degree, mixed elements, blocks 32/128/256, padding,
workspace rounds, poisoned buffers, invalid volumes, changed inputs, zero live
entries, graph replay, streams and moving periodic frames.

Ten emitted modules per precision cover P0/P3/P9 at the actual 32/128/256
compilation block dimensions and the finite guard with zero opposite-precision instructions. The known source audit
passes 48 consumer definitions. Neither audit closes F6. No CUDA race-sanitizer
run is claimed; compute-sanitizer is unavailable in this environment.

## Storage and measured resources

All matched element/direct/grouped storage inventories are identical. Caller
loads, volumes and coefficient outputs are additional and unchanged. Retained
inventories are not allocator peaks. At four million entries:

| Selected case | Analytic work + moments MiB | Workspace bytes/entry | Batch MiB | Owner/batch/query/Core retained MiB |
|---|---:|---:|---:|---:|
| FP32 P3 | 44.06 | 11.02 | 876.81 | 1660.58 |
| FP32 P9 | 128.00 | 32.00 | 960.75 | 1834.59 |
| FP64 P3 | 88.12 | 22.03 | 1512.88 | 2498.15 |
| FP64 P9 | 128.00 | 32.00 | 1552.75 | 2718.12 |

The P9 workspace is the pre-existing bounded work/moment allocation, not 110
coefficient contributions times all interactions. It feeds live translations
and both contractions and is reused by workspace-stride rounds. No new global
buffers are retained by grouping. Full batch totals include requested particle
outputs and adjacency. Allocator-peak acceptance is now documented in the separate [F6 report](fluxbridge-execution.md).

Warmed grouped joint actions retain **nine kernels, five device copies and output
zeroing**; selected complete actions have 109 kernels/14 copies. Both scopes
record zero allocations, allocator calls, readbacks and synchronizations.
Captured actions are checked. Diagnostic checks/readback remain explicit.

| Selected full kernel | Registers/thread | Shared static + dynamic B/block | Active-SM warp occupancy | Local traffic B/entry |
|---|---:|---:|---:|---:|
| FP32 P3 | 166 | 1,024 + 4,096 | 16.67% | 0 |
| FP32 P9 | 154 | 128 + 512 | 16.88% | 0 |
| FP64 P3 | 207 | 1,024 + 6,144 | 16.67% | 0 |
| FP64 P9 | 200 | 128 + 768 | 8.45% | 0 |

Configured stack is 1,024 B; measured local traffic is zero, not proof that the
bounded global moment arrays became registers. P9 gets faster with 32 threads
despite lower measured FP64 active-SM occupancy. Throughput, not occupancy alone,
chooses the implementation.

Exact-source P9 controls at 1,048,576 entries retain the selected 32-thread
assembly while removing suffixes of the shared interaction. Milliseconds:

| Control | FP32 | FP64 |
|---|---:|---:|
| Moments + assembly | 41.587 | 206.368 |
| Add load contraction | 43.515 | 212.237 |
| Add translations | 58.626 | 298.730 |
| Full joint action | 59.733 | 303.871 |

These are suffix ablations, not additive isolated timings: assembly is retained,
omitted forward outputs are zeroed, moments-only also zeros folded loads, and
compiler scheduling can change. Adding translations costs about 15.1/86.5 ms
in these controls; adding forward contraction changes about 1.1/5.1 ms. This
identifies translation cost without attributing all baseline time to moments.

## Remaining gates and provenance

At this source checkpoint F5 remained open for the listed wall/standalone costs and other bundle
ownership strategies, material representation/conditioning findings and complete
consumer cost/lifetime coverage. F6 whole-path/peak acceptance is now closed separately; see [execution acceptance](fluxbridge-execution.md).
CPU performance tuning, geometry continuation, native and AD remain deferred.
This change does not accept missing geometry/profile cells or old failures.

[Exact sources, commands, tables, test XML, PTX, Nsight profiles and manifests](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-f5-higher-grouped-20261117/README.md)
record both measured source revisions. Final host selection changes only
`initialize`; the grouped kernel and shared interaction bodies are identical to
the explicitly selected measurements/audits. The previous
[constant-only receipt](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-f5-grouped-20261116/README.md)
and [single-coefficient diagnosis](../../warpSPHDevelopment/curvatureBoundaries/results/repository-cleanup-20261118/docs/fluxbridge-coo-accuracy.md) remain historical
evidence. Production has no quadrature, host numerical fallback or precision conversion.
