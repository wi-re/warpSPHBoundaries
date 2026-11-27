# Differential physical transpose: shared F5 execution

The [current cost/stability baseline](fluxbridge-cost-stability.md) supersedes
historical F5 status and cost findings below. F5 is closed in its published
domain; [F6 execution/allocator acceptance](fluxbridge-execution.md) is now closed in the published domain. These source-pinned comparisons retain their actual
measured errors and rates; old failures do not become new current blockers.

The first joint differential milestone computes analytic moments once per
interaction for both forward outputs and supplied physical coefficient loads.
At 4,194,304 matched W2 CUDA interactions, complete throughput improves
**4.846→11.929 M/s FP32 and 1.111→2.171 M/s FP64**, without added storage.
F5 was open at this source checkpoint; its current closure is in the baseline above. F6, geometry, native and AD work remain deferred.

The subsequent [COO/atomic assembly experiment](../../warpSPHDevelopment/curvatureBoundaries/results/repository-cleanup-20261118/docs/fluxbridge-coo-assembly.md)
removes element-owned serial integration on the existing adjacency and workspace.
It is private, explicitly injected and not the default; the linked tables expose
few-triangle wall accuracy failures and atomic repeat variation. Production and
preceding-source results below retain their exact original meaning.

The [grouped polynomial continuation](fluxbridge-grouped-coo.md) now replaces
element ownership for P0–P9 vector CUDA joint actions with all six derivative
jets. P9 uses 32-thread blocks, other degrees 256. Its current complete P9 rates
are 16.487/3.334 M/s FP32/FP64 at four million entries. CPU, other bundles and
standalone execution retain their existing strategies. The tables below pin the
preceding milestone; grouping does not close F5.

## Consumer contract

Use the existing differential field batch, prepared with `transpose=True`:

```python
results = batch.launch(loads=loads, volumes=volumes, coefficient_loads=out)
```

All three keywords are required. `loads` names existing differential outputs;
`volumes` and caller-owned `out` retain the selected dtype/device. No preliminary
forward launch is required. Both forward results and coefficient loads become
current, with the existing units, result generations and shared failure status.
Invalid loads/volumes, stale preparation or nonrepresentable results reject all
requested outputs. Aliases that would overwrite inputs reject before launch.

Differential streaming `transpose_device` uses this joint action automatically
and still refreshes its forward outputs. The standalone batch `transpose_device`
remains available for loads formed after a separate forward operation; it retains
its last-launch lifetime contract. Supplied loads that depend on newly computed
forward outputs require those separate operations. Ordinary field transposes,
material actions and their interfaces are unchanged.

## Work and storage

Previously, complete execution integrated 330 moments twice: 55 monomials × six
derivative jets in the forward pass, then again in the physical transpose.
Forward translation evaluated 4,290 finite binomial contributions. The earlier
F5 load-first repair reduced transpose translation to 880 contributions for a
vector field, plus 660 moment/load products, but retained the second integration.

The joint action integrates the 330 moments once. Integration then releases its
358-column worker workspace. Its first 110 columns hold the two load-contracted
moment channels while the original moment row feeds the forward outputs. These
live values are translated and consumed in this interaction, before the next
interaction reuses the same workspace. Nothing is retained for the whole batch.

Forward translation reuses the material-derived descending two-axis finite
algebra: 440 contributions per jet, 2,640 across six jets. Transpose keeps the
qualified load-first ordering and its 880 contributions. A gradient-only tensor
that has more components than jets uses the shared translated jets instead.
A static workspace-width check selects these algebraic orderings; no allocation
or numerical integration fallback is involved.

The ordinary FP32/FP64 analytic primitives/profile formulas are unchanged.
There is no precision conversion, paired mode, quadrature, CPU assembly or
native/AD implementation. Extracting the shared translation function preserves the preceding
standalone-transpose arithmetic order. The standalone transpose's measured rate remains unchanged.

## Matched CUDA throughput

Rates are **million query-element interactions/s**, three wall-time samples,
RTX PRO 6000 Blackwell, Warp 1.17.0. W2, vector fields, all six differential result
loads nonzero, exactly one interaction per query. Each triangle has 32 distinct
coherent near-corner queries. Geometry, coefficient seed and coordinates match
the [F4 reference](fluxbridge-device-consumers.md). This is an arithmetic reference,
not qualification of arbitrary SPH spatial distributions.

At N=4,194,304 / 131,072 elements, fresh controls execute the source-pinned
preceding forward and load-first transpose on the same prepared input layout:

| Scope | FP32 before → joint | FP64 before → joint |
|---|---:|---:|
| Complete: coefficient update + Core producer + search + both consumers | 4.846 → 11.929 | 1.111 → 2.171 |
| Joint consumers alone | — → 12.232 | — → 2.221 |
| Standalone transpose only | 15.025 → 15.033 | 3.007 → 3.009 |

The preceding published FP64 complete observation was 1.103 M/s; its fresh
control is 1.111. Standalone transpose and joint-consumer rates represent
different work and are not presented as interchangeable speedups.

| Current joint execution | N=1,048,576 FP32 / FP64 | N=4,194,304 FP32 / FP64 |
|---|---:|---:|
| Joint consumers alone | 12.167 / 1.690 | 12.232 / 2.221 |
| Complete | 12.044 / 1.656 | 11.929 / 2.171 |
| Complete stream, C=1,048,576 | 11.801 / 1.654 | 11.770 / 1.645 |

At four million interactions, the preceding source-pinned C=1,048,576 stream
rates were 4.881/0.979 M/s. These are historical F5 observations, separately
identified from the fresh full-batch controls above.

Lower-degree complete regressions also pass, N=4,194,304:

| Field | Preceding FP32 / FP64 | Joint FP32 / FP64 |
|---|---:|---:|
| Constant differential | 242.906 / 92.034 | 339.666 / 147.458 |
| Cubic differential | 69.106 / 21.674 | 106.273 / 33.771 |

The preceding column here is the first F5 source-pinned receipt. The unchanged
point material reference with constant resistance/cubic skeleton is about
172.6/33.8 M/s; it has 28 non-derivative moments versus 330 derivative moments in
the degree-nine differential consumer. Those faster paths remain in the baseline.

## Default-sized windows and remaining cost

C=65,536 remains explicit bounded execution, not silently enlarged to obtain
large-batch rates. N=1,048,576 current complete stream rates are **0.841/0.213 M/s**
FP32/FP64. They remain suspiciously below one million/s. Each coherent window
contains only 2,048 active elements: approximately eight active 256-thread blocks
for 188 SMs. Repeated hash validation/traversal and element-output scans remain
additional window costs. F5 has not qualified this cost.

A fresh immediately preceding C=65,536 control reaches **0.937/0.246 M/s**.
The joint action is therefore about **10%/13% slower** at this capacity: forward
work joins the underfilled element-owned kernel, while the separate forward pass
had query-level parallelism. These are one-wall-sample diagnostics after warming,
not saturated GPU throughput qualification. The regression remains an explicit
F5 cost failure. Larger windows are not silently selected as a workaround.
The original F4 0.482/0.140 figures preceded the load-first repair and must not
be used to claim this joint change improved the default-sized windows.

Exact-source joint controls remove suffixes of the interaction body while
retaining ownership, guards, workspace and output assembly. They are diagnostic
programs with stale/zero outputs, not valid operators. Their differences estimate
incremental cost; compilation/register scheduling may change. See the direct
table below and all samples in the evidence archive. No earlier standalone-stage
timing is relabelled as a joint-kernel timing. Three wall samples, N=4,194,304:

| Included work | FP32 ms | FP64 ms |
|---|---:|---:|
| Analytic moments | 245.770 | 1175.295 |
| Above + physical load combination and both finite translations | 335.609 | 1836.568 |
| Joint consumers, including contractions/assembly | 340.505 | 1889.506 |

Moments account for approximately 72%/62% of current joint wall time under these
controls. The two-pass integration is eliminated; moment evaluation and FP64
translation remain the larger arithmetic costs. Profiling controls are not an
accuracy qualification and their differences are not exact additive stages.

## Registers, storage and execution

Nsight at four million, block size 256:

| Type | Registers/thread | Active-SM warp occupancy | Local B/interaction | Profiled joint kernel ms |
|---|---:|---:|---:|---:|
| FP32 | 140 | 16.65% | 0 | 334.703 |
| FP64 | 199 | 16.59% | 0 | 1898.069 |

The preceding standalone kernel used 142/198 registers. Occupancy limits remain;
configured stack is 1,024 B, with zero measured local loads/stores. FP64 still has
96 grid blocks for 188 SMs, FP32 191; worker counts are not increased. These work/moment rows remain bounded global
arrays; zero local traffic describes compiler spills, not register residency of
those arrays.

Added numerical-buffer storage is **zero bytes**. At one million interactions, batch storage stays
336.19/484.19 MiB FP32/FP64, including query outputs, CSR, pairs and analytic
workspace (336.19/484.19 bytes per interaction at that size). At four million,
the same batch accounting is 240.19/388.19 bytes per interaction because the
worker workspace is bounded. Caller-owned coefficient loads are separate and unchanged. Analytic
work/moment storage stays within its existing 128 MiB allowance. The joint action
uses eight kernel launches and five device status/generation copies, versus
12 launches for separate forward and transpose. Warmed actions report zero
allocations, allocator calls, readbacks and synchronizations. The same buffers
support updates and captured replay.

## Accuracy and validation

Unchanged budgets: 1e-5 FP32 / 1e-10 FP64. Large W2 workloads independently compare
coefficient loads with refined angular integrals and check physical work.
Maximum coefficient error is 4.56e-7/1.03e-13; maximum work residual is
8.02e-6/3.37e-14. The preceding FP32 work residual was 7.47e-6. The joint path
preserves load-first coefficient results while changing forward translation
rounding. No tolerance or expected-failure allowance changes.

An initial common-weight joint kernel reached 12.794 M/s complete FP32 but failed
four-million work at 1.28e-5. It is rejected. Reusing dead integration storage
retains the successful load-first ordering without an output correction pack.
The rejected source and receipts are preserved separately.

**222 CPU and 222 CUDA targeted checks pass.** Independent frozen references cover
both forward outputs and coefficient loads for W2/W4/W6/cubic, scalar/vector/tensor
fields and degrees 0/1/3/9. Other checks cover physical support scaling, individual
load subsets, no-prelaunch joint calls, alias rejection, changed coefficients and
queries, empty/failed/recovered windows, captured replay, moving frames and
spanning periodic walls. Performance measurements here are W2 only.

The source execution audit covers the new joint helpers and passes. Both selected
precision audits include standalone/joint algebraic orderings across degree
0/3/9 and scalar/vector/tensor gradient/Hessian consumers: **61 distinct modules
per precision, zero opposite-precision instructions**. F6 whole-path/allocator-
peak qualification remains separate. CPU remains a correctness/small-reference
measurement; no CPU optimization or native multicore work is performed.
At N=1,024, three wall samples, rates in M interactions/s:

| Field | Joint consumers FP32 / FP64 | Complete FP32 / FP64 |
|---|---:|---:|
| Constant differential | 0.708 / 0.668 | 0.493 / 0.470 |
| Cubic differential | 0.172 / 0.165 | 0.152 / 0.145 |
| Degree-nine differential | 0.026 / 0.025 | 0.024 / 0.024 |

All CPU cells remain below one million/s; heavy scalar analytic moment and
translation loops dominate. These are small CPU references, not multicore or
saturated-device qualification. CPU tuning remains deferred to native work.

## Provenance and continuation

Benchmarks: `scripts/bench/fluxbridge_f4.py`, `--transpose-control` for frozen
preceding code; `--profile full --joint-profile --transpose-stages` for diagnostic
joint controls. Nsight: `fluxbridge_f4_profile.py --joint`.
Exact commands, sources, numerical checks, scaling/window samples, storage,
launch audits, register profiles and test logs are in the
[joint-action evidence archive](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-f5-joint-20261116).
The [first repair's archive](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-f5-transpose-20261116)
retains its original tables and rejected alternatives.

Current runtime SHA256:
`4b71a4a0f1373c12e9f87749f0147582fdce22bc2a2119bdca530e339109ec64`.
Snapshots include inherited uncommitted work; HEAD alone is not provenance.
Loaded Core remains unchanged at
`f9f9021d972286665c05a8c58da8d969201ae67cf70cf5180595d86fd16bf8f7`.

Duplicated integration is removed from the joint/streaming path. F5 still owns
analytic-moment cost, underfilled windows/repeated search scans, material conditioning and complete-path cost surveys. Control-only default adoption
and compact A/b exports are now implemented; see [current material tables](fluxbridge-direct-material.md). [F6 execution acceptance](fluxbridge-execution.md) is now closed separately. No geometry/native/AD
continuation is accepted by these results.
