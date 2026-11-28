# FluxBridge device consumers: F4

The [current F5 operator baseline](fluxbridge-cost-stability.md) supersedes
historical cost/qualification status below. These source-pinned comparisons
remain evidence of their measured revisions; they do not expand current gaps.

The tables below pin the F4 execution baseline. The subsequent F5 differential
transpose/joint-action repair and current before/after costs are in
[differential transpose](fluxbridge-differential-transpose.md); it adds no storage
and leaves the original F4 execution contract intact. The later
[grouped COO](fluxbridge-grouped-coo.md) and
[two-channel storage](fluxbridge-channel-storage.md) changes supersede the
CUDA vector/all-six-jet implementation/cost rows below. They use block-local
load reduction followed by atomic assembly, and share endpoint integration
while reconstructing finite moment sums for live consumers.

F4 is closed for the current typed 2D triangle consumer domain. F5 cost/stability is closed in the current baseline; [F6 whole-path/peak-memory acceptance](fluxbridge-execution.md) is now closed separately. Native, AD and subsequent geometry implementations are deferred. These F4 measurements did not adopt the interval-material prototype; the current material implementation is documented separately.

## Implemented contract

- Differential physical transposes accept scalar, vector and rank-two polynomial fields through degree nine, C2/C4/C6/cubic profiles, and any subset of interpolation/gradient/Hessian/Laplacian/divergence/curl loads. Prepare the existing field batch with `transpose=True`; forward-only batches omit reverse CSR. Full Hessian work includes both off-diagonal load entries.
- Moments are evaluated once per interaction within each forward or transpose. F5 joint actions integrate once for supplied physical transpose loads and forward outputs, reusing dead integration workspace for load-first translation. One writer owns each element reduction; there are no floating atomics or per-pair coefficient-load packs. The default reduction has no global correction array.
- `prepare_streamed_device(q, h, query_capacity=..., pair_capacity=..., transpose=False)` belongs to the existing raw, field and material evaluators. It borrows full typed query/support bindings and reuses at most two bounded window batches (main size and final remainder). No full-query snapshot or host numerical processing is retained.
- `launch()` returns device field outputs. Material `apply_device` retains the existing force/reaction/power tuple, plus affine gradient-load/RHS properties and scalar `dissipation`. Reactions and dissipation accumulate on device in fixed window order. Body loads and supplied reconstruction transposes consume the same aggregate results.
- Stream field `transpose_device(loads, volumes, out)` recomputes current window weights and refreshes forward outputs. It retains one coefficient-output-sized partial array for the immediately following sum. It never stores complete-query weights.
- The five former host-processing wrappers reject or require typed device inputs. Host material/affine `apply`, host field `transpose` and host chunk iteration reject immediately. `local_response` and `pullback_gradient` accept only their resident contracts; old NumPy overloads are removed.

```python
stream = compiled_material.prepare_streamed_device(
    queries, supports, query_capacity=65536, pair_capacity=pair_capacity)
stream.apply_device(velocity, masses)  # add velocity_gradient for affine material
force, reaction, power = stream.force, stream.reaction, stream.power
dissipation = stream.dissipation      # (1,), same dtype/device
stream.check()                       # explicit synchronizing diagnostic
```

Inputs must remain alive and ordered on the caller’s stream. Results describe the last completed action; arbitrary caller writes to borrowed inputs are not watched by `check()`. Submit a fresh action after changing them. Each action snapshots its current window and rebuilds candidates using the existing Core particle hash. Rebuild the producer after source query/support changes. Geometry/pose/coefficient generations retain their existing explicit update rules. Rebinding addresses/layout/status requires recreating the stream and graphs. Physical input/output/workspace overlap rejects before mutation. Window overflow, bad input, stale dependencies or nonrepresentable outputs fail the entire action, including earlier successful windows; valid subsequent inputs recover. No per-query Python assembly, readback, precision conversion, NumPy/SciPy/CPU Torch or implicit synchronization occurs in these actions.

Interpolation has field units F; gradient/divergence/curl have F/L, Hessian/Laplacian F/L². A physical coefficient transpose satisfies Σq Vq⟨loadq, outputq⟩ = Σe,a⟨coefficient_load[e,a], coefficient[e,a]⟩. Volumes enter once; each supplied load has the dual units of its output. For monomial degree |a| and derivative order j, the coefficient-load factor carries V × load × L^(|a|−j). Material force/reaction remain M L/T², gradient load M L²/T² and power/dissipation M L²/T³. Dissipation is a rate.

## Accuracy and execution checks

**665 CPU/CUDA regression tests pass**, with unchanged FP32 1e-5 / FP64 1e-10 budgets. An additional 102 CPU and 102 CUDA direct-material/interval regression checks preserve the inherited implementations; the interval candidate remains unadopted. Coverage includes four profiles, scalar/vector/tensor fields, P0–P3 point and P1–P3 affine materials, expanded/direct preparation, independent frozen/area/angular references, virtual work, force/torque, empty/disjoint/tail windows, changed inputs/coefficients/poses, spanning semi-periodic walls, aliases, failure recovery and CUDA graphs. Warmed actions/updates are tested with host numerics, readback, synchronization and allocation blocked. No expected failure is counted as support.

A demonstrated old guard failure is also repaired: finite velocity 10 and finite half-maximum masses produced 14 nonfinite force entries, 6 reaction entries, 7 powers and a nonfinite dissipation while status stayed 0 and `check()` succeeded. The new shared device finite-result check sets status 6 and gates the complete output bundle. It adds two kernels, no numerical scratch. This deliberately nonrepresentable case tests rejection only; it introduces no extreme physical support requirement or new numerical solver.

Independent errors below are max |actual−reference|/(1+|reference|) across the scaling sweep. Work errors are normalized by 1+|work|. Frozen unit-basis tests independently verify every coefficient; large W2 transpose checks integrate all 32 particles of one representative element. Material area oracles sample three distributed particles; full reactions are also checked by matched-batch and work tests.

| Operator | FP32 independent error | FP64 independent error | FP32 work error | FP64 work error |
|---|---:|---:|---:|---:|
| Scalar occupancy | 1.47e-07 | 1.06e-15 | 0 | 0 |
| Cubic vector field | 1.95e-08 | 1.91e-16 | 0 | 0 |
| Cubic field coefficient transpose | 2.85e-08 | 3.11e-15 | 4.78e-08 | 2.16e-16 |
| Constant-field differential transpose | 1.45e-07 | 9.44e-15 | 1.43e-06 | 1.26e-15 |
| Cubic-field differential transpose | 5.12e-07 | 1.44e-14 | 1.62e-07 | 0 |
| Degree-nine differential transpose | 5.28e-07 | 1.03e-13 | 2.12e-06 | 1.92e-16 |
| Point: constant skeleton | 1.07e-07 | 3.28e-13 | 1.36e-07 | 3.36e-16 |
| Point: cubic skeleton | 7.09e-08 | 3.48e-13 | 8.21e-08 | 1.7e-16 |
| Affine: cubic skeleton | 5.83e-08 | 3.42e-13 | 8.6e-08 | 1.52e-16 |

All 76 CUDA scaling/window cells and 18 CPU reference cells pass their unchanged budgets. Maximum angular/area oracle refinement is 9.97e-13. The 65 construction/update, 38 preparation/frame, 25 field/material and 40 consumer source checks report no forbidden numerical host calls. FP32 and FP64 audits each cover 270 existing/new transpose/search/consumer modules plus two added result-guard modules, with zero opposite-precision instructions. The archived AST inventory proves all 242 prior Warp function/struct/kernel declarations unchanged by the result-guard addition; its five new declarations are included by those two modules. This is source/compiler and resident-action evidence, not F6 vendor/peak-memory acceptance.

## Matched CUDA performance

RTX PRO 6000 Blackwell, 188 SM, Warp 1.17.0, ordinary FP32/FP64. Every row uses W2, support 1, shape-regular triangles, 32 distinct nearby particles per triangle and 4-unit element spacing. This is a coherent near-corner arithmetic reference: x=.25+.002(i mod 8), y=.25+.004 floor(i/8), i=0…31. It does not qualify a general SPH particle distribution; the practical moving semi-periodic wall is separate accuracy/lifetime coverage. N grows with E=N/32; exactly one query–element candidate exists per query. Material resistance is constant (degree zero); skeleton/test degree is shown. These are not the earlier cubic-resistance P3 workloads, so their rates cannot establish improvement over those older tables. Other profiles have accuracy regression coverage, not a new throughput sweep here.

At **4,194,304 interactions** the achieved rates are below. These are measured implementation rates, not a claim of hardware-peak utilization. Full action/complete definitions match the smaller table. Degree-nine FP64 complete throughput remains suspiciously below one million/s.

| Operator | Full action FP32 | Complete FP32 | Full action FP64 | Complete FP64 |
|---|---:|---:|---:|---:|
| Scalar occupancy | 3128.714 | 589.357 | 337.533 | 214.695 |
| Cubic vector field | 484.036 | 272.375 | 109.494 | 90.341 |
| Cubic field coefficient transpose | 10662.385 | 267.238 | 4844.476 | 88.578 |
| Constant-field differential transpose | 644.066 | 240.560 | 203.044 | 91.145 |
| Cubic-field differential transpose | 113.812 | 58.517 | 37.584 | 19.175 |
| Degree-nine differential transpose | 7.948 | 3.738 | 1.618 | 0.843 |
| Point: constant skeleton | 2115.812 | 521.080 | 271.126 | 192.745 |
| Point: cubic skeleton | 232.921 | 172.578 | 36.188 | 33.756 |
| Affine: cubic skeleton | 223.426 | 170.249 | 35.580 | 33.201 |

The FP64 larger-window corroboration uses one wall sample per scope; all other large cells use three. Exact samples/device-event times remain in the receipts.

All rates are **millions of query–element interactions/s**, wall medians, N=1,048,576. Full action reuses prepared search; ordinary coefficient transpose also reuses translated weights. Differential transpose recomputes analytic moments/weights. Streaming action includes each window’s search, integration, contractions, copies and aggregation. **Complete** additionally includes the real typed Core producer and compiled coefficient/control update; full complete rebuilds search and forward outputs before transpose. Barrier/event setup is outside resident actions.

| Operator | Full action FP32 | Stream action FP32 | Full action FP64 | Stream action FP64 |
|---|---:|---:|---:|---:|
| Scalar occupancy | 2781.202 | 96.255 | 330.377 | 66.526 |
| Cubic vector field | 433.435 | 75.706 | 107.135 | 42.251 |
| Cubic field coefficient transpose | 5957.300 | 73.420 | 3018.029 | 41.350 |
| Constant-field differential transpose | 484.333 | 22.979 | 162.636 | 8.638 |
| Cubic-field differential transpose | 85.797 | 4.913 | 28.902 | 1.680 |
| Degree-nine differential transpose | 7.683 | 0.481 | 1.225 | 0.140 |
| Point: constant skeleton | 1403.055 | 93.133 | 292.266 | 58.212 |
| Point: cubic skeleton | 228.612 | 61.803 | 35.868 | 19.975 |
| Affine: cubic skeleton | 209.901 | 58.939 | 35.382 | 19.393 |

| Operator | Full complete FP32 | Stream complete FP32 | Full complete FP64 | Stream complete FP64 |
|---|---:|---:|---:|---:|
| Scalar occupancy | 543.213 | 94.937 | 204.117 | 64.665 |
| Cubic vector field | 254.416 | 75.317 | 90.396 | 40.433 |
| Cubic field coefficient transpose | 273.077 | 70.250 | 92.690 | 39.371 |
| Constant-field differential transpose | 205.404 | 23.296 | 81.856 | 8.585 |
| Cubic-field differential transpose | 49.915 | 4.901 | 16.351 | 1.668 |
| Degree-nine differential transpose | 3.765 | 0.482 | 0.718 | 0.140 |
| Point: constant skeleton | 514.419 | 80.544 | 178.359 | 55.210 |
| Point: cubic skeleton | 172.612 | 58.313 | 33.824 | 19.051 |
| Affine: cubic skeleton | 160.870 | 57.769 | 33.269 | 18.924 |

Streaming uses C=65,536 queries/pairs per window (16 windows). It is a storage/cost tradeoff, not a default replacement for full batches or a peak-GPU-throughput claim. Sub-million degree-nine transpose rates are suspiciously slow; see the resource/window evidence below. No new CPU tuning was performed.

| Operator / dtype | Full complete: 32,768 / 262,144 / 1,048,576 | Stream complete: same sizes |
|---|---:|---:|
| Scalar occupancy FP32 | 39.779 / 246.801 / 543.213 | 37.826 / 114.195 / 94.937 |
| Scalar occupancy FP64 | 33.537 / 153.626 / 204.117 | 34.502 / 94.673 / 64.665 |
| Cubic vector field FP32 | 33.258 / 146.182 / 254.416 | 32.451 / 89.625 / 75.317 |
| Cubic vector field FP64 | 26.067 / 74.197 / 90.396 | 26.378 / 50.523 / 40.433 |
| Cubic field coefficient transpose FP32 | 29.331 / 163.326 / 273.077 | 24.672 / 72.163 / 70.250 |
| Cubic field coefficient transpose FP64 | 26.133 / 68.135 / 92.690 | 23.635 / 51.637 / 39.371 |
| Constant-field differential transpose FP32 | 10.893 / 81.074 / 205.404 | 10.308 / 25.251 / 23.296 |
| Constant-field differential transpose FP64 | 4.631 / 30.851 / 81.856 | 4.280 / 9.026 / 8.585 |
| Cubic-field differential transpose FP32 | 2.551 / 17.103 / 49.915 | 2.417 / 5.015 / 4.901 |
| Cubic-field differential transpose FP64 | 0.896 / 6.083 / 16.351 | 0.888 / 1.701 / 1.668 |
| Degree-nine differential transpose FP32 | 0.253 / 1.589 / 3.765 | 0.253 / 0.485 / 0.482 |
| Degree-nine differential transpose FP64 | 0.072 / 0.452 / 0.718 | 0.072 / 0.141 / 0.140 |
| Point: constant skeleton FP32 | 30.725 / 211.913 / 514.419 | 26.611 / 83.387 / 80.544 |
| Point: constant skeleton FP64 | 26.986 / 126.173 / 178.359 | 26.090 / 72.823 / 55.210 |
| Point: cubic skeleton FP32 | 25.507 / 118.262 / 172.612 | 23.872 / 76.003 / 58.313 |
| Point: cubic skeleton FP64 | 14.829 / 29.968 / 33.824 | 14.340 / 22.198 / 19.051 |
| Affine: cubic skeleton FP32 | 25.541 / 115.190 / 160.870 | 23.778 / 71.289 / 57.769 |
| Affine: cubic skeleton FP64 | 14.547 / 28.397 / 33.269 | 13.919 / 21.288 / 18.924 |

## Storage and launch costs

Batch bytes below exclude static geometry, compiled models/tables and the borrowed producer/input owners. They include final query outputs, bounded adjacency/analytic/pair workspace, and element outputs. Receipts additionally report unique reachable spans including all those owners; neither measure is allocator peak. Streaming query/pair workspace is capacity-bounded; final outputs and element loads necessarily scale with their requested output sizes. A tail may require a second smaller window batch.

| Operator | Full MiB FP32 / FP64 | Stream MiB FP32 / FP64 | Window workspace MiB FP32 / FP64 | Action launches full / stream |
|---|---:|---:|---:|---:|
| Scalar occupancy | 148.19 / 236.19 | 13.38 / 22.88 | 9.38 / 14.88 | 5 / 674 |
| Cubic vector field | 452.19 / 844.19 | 36.38 / 68.88 | 28.38 / 52.88 | 13 / 802 |
| Cubic field coefficient transpose | 452.19 / 844.19 | 38.88 / 73.88 | 30.88 / 57.88 | 5 / 899 |
| Constant-field differential transpose | 213.70 / 367.20 | 89.13 / 174.38 | 17.13 / 30.38 | 6 / 808 |
| Cubic-field differential transpose | 252.25 / 444.31 | 117.63 / 231.38 | 45.63 / 87.38 | 6 / 808 |
| Degree-nine differential transpose | 336.19 / 484.19 | 226.88 / 321.88 | 154.88 / 177.88 | 6 / 808 |
| Point: constant skeleton | 122.29 / 184.39 | 21.38 / 38.88 | 9.13 / 14.38 | 33 / 821 |
| Point: cubic skeleton | 224.45 / 388.70 | 49.38 / 94.88 | 34.88 / 65.88 | 33 / 821 |
| Affine: cubic skeleton | 272.45 / 484.70 | 76.38 / 148.88 | 37.88 / 71.88 | 33 / 823 |

The first implementation retained compensated coefficient-output/window sums. Matched lower-storage evaluation removes the correction packs while preserving budgets. At N=1,048,576/degree nine this saves **13.75/27.50 MiB FP32/FP64** per full transpose and **27.50/55.00 MiB** per stream. The required one-window coefficient-load array remains consumed immediately by the aggregate reduction. No hundreds-of-scalars-per-interaction coefficient-load scratch is introduced. The frozen compensated source and receipts remain an explicit comparison, not a public mode.

| Full transpose action, same successful workload | Compensated FP32 → default FP32 | Compensated FP64 → default FP64 |
|---|---:|---:|
| Cubic vector field | 76.426 → 85.797 M/s | 27.931 → 28.902 M/s |
| Degree-nine vector field | 7.500 → 7.683 M/s | 1.181 → 1.225 M/s |

FP32 degree-nine work residual at one million interactions changes from 2.27e-7 to 2.12e-6, below the unchanged 1e-5 budget. These source-pinned before/after observations are not an isolated causal timing experiment: the final composed streaming paths also include the repaired output guards. The pure transpose action does not execute the new forward-output guard.


## Window/resource diagnosis

The 128 MiB analytic-workspace ceiling is reused, not enlarged for the transpose. Active-SM warp occupancy is about 16.6% with a 256-thread block: the 142/198 register FP32/FP64 kernels permit one block per SM. **Measured local load/store traffic is zero**; the reported 1,024-byte configured stack is not evidence of spills. Degree-nine FP64 has only 96 blocks for 188 SMs because the workspace limits worker count. Small windows add a stronger limit: 65,536 spatially grouped queries contain only 2,048 active elements (about eight blocks doing analytic work).

| Degree / dtype | Worker rows | Grid blocks | Registers/thread | Active-warp occupancy | Local B/interaction | Profiled transpose ms, 4,194,304 interactions |
|---|---:|---:|---:|---:|---:|---:|
| 3 / FP32 | 96,256 | 376 | 142 | 16.67% | 0 | 36.952 |
| 3 / FP64 | 96,256 | 376 | 198 | 16.67% | 0 | 110.826 |
| 9 / FP32 | 48,770 | 191 | 142 | 16.65% | 0 | 534.419 |
| 9 / FP64 | 24,385 | 96 | 198 | 16.60% | 0 | 2629.051 |

The generic field translation also grows from 35 to 715 finite binomial contributions **per jet** between degree three and nine; six jets use 210 versus 4,290 contributions per interaction, with moment unions of 60 versus 330. Current source shares each weight across field components, but the higher-order translation and register/workspace limits are still F5 costs. No long series, iterative special-function loop or precision exception is introduced.

| Stream / dtype | C=65,536, N=1,048,576 | C=1,048,576, same N | C=1,048,576, N=4,194,304 | Window-owned MiB at largest N |
|---|---:|---:|---:|---:|
| Cubic-field differential transpose FP32 | 4.901 | 49.171 | 44.563 | 262.63 |
| Cubic-field differential transpose FP64 | 1.668 | 16.625 | 15.953 | 464.69 |
| Degree-nine differential transpose FP32 | 0.482 | 3.844 | 3.737 | 391.56 |
| Degree-nine differential transpose FP64 | 0.140 | 0.719 | 0.713 | 594.56 |

Window-owned bytes include the window outputs, CSR, pair arrays and live coefficient-load partial, not just analytic workspace. Larger windows buy occupancy at a recorded memory cost; they are not an automatic default. For the other seven operators at N=4,194,304/C=65,536, complete stream rates fall to raw 25.77/21.63, field3 23.39/17.96, field-transpose3 23.02/17.62, transpose0 13.71/6.76, point0 24.97/20.18, point3 20.93/11.91, affine3 20.86/11.85 M/s FP32/FP64. Repeated whole-hash validation/traversal and full element-output scans per window make that fixed-capacity path cost grow with window count; F5 must address it.

At N=1,048,576 the instrumented FP32 degree-nine stream spends about 2.1 s in transpose kernels versus about 12 ms in search and about 0.11 s in forward jets. These are stage-event measurements inside complete invocations, with instrumentation overhead separate. Integration/translation/load contraction are fused within each transpose kernel; they are not presented as independently timed stages. All exact launches/stage samples, producer/search/update costs and retained spans are in the receipts.

## CPU reference (no optimization)

N=1,024, C=256; three wall samples. These are small CPU reference observations, not multicore throughput qualification. Rates below one million/s are suspicious: degree-dependent analytic moment/translation loops dominate heavy operators; bounded streaming adds hash verification/scan/sort and window launch overhead. Native multicore optimization remains deferred by user direction.

| Operator | Full action FP32 / FP64 | Full complete FP32 / FP64 | Stream complete FP32 / FP64 |
|---|---:|---:|---:|
| Scalar occupancy | 1.982 / 1.769 | 0.929 / 0.889 | 0.540 / 0.495 |
| Cubic vector field | 0.422 / 0.406 | 0.352 / 0.327 | 0.252 / 0.238 |
| Cubic field coefficient transpose | 5.955 / 5.584 | 0.329 / 0.309 | 0.210 / 0.200 |
| Constant-field differential transpose | 0.770 / 0.722 | 0.325 / 0.303 | 0.201 / 0.195 |
| Cubic-field differential transpose | 0.181 / 0.171 | 0.084 / 0.079 | 0.073 / 0.069 |
| Degree-nine differential transpose | 0.021 / 0.021 | 0.010 / 0.010 | 0.010 / 0.009 |
| Point: constant skeleton | 1.518 / 1.434 | 0.779 / 0.767 | 0.400 / 0.377 |
| Point: cubic skeleton | 0.134 / 0.133 | 0.126 / 0.122 | 0.111 / 0.105 |
| Affine: cubic skeleton | 0.137 / 0.133 | 0.127 / 0.122 | 0.110 / 0.103 |

## Limits and provenance

- Current integration/consumers are typed 2D triangle areas. Three-dimensional analytic consumers/body loads and other geometries remain subsequent work. Resident and streamed point-material torque with a constant skeleton takes current velocity, masses and world centres. It covers P0–P3 resistance for Wendland C2/C4/C6 and cubic, including on moving frames and periodic source tiles. Supplied-affine work requires a P1–P3 test basis. Divergence/curl require a 2-vector field. Current powered requests are listed in the [analytic plan](../parked/plan-fluxbridge-analytic.md). Existing explicit rank-two transforms remain available. Material streams reject the field-only `transpose=True` flag before allocation.
- Small streaming windows underfill the element-owned transpose; search currently revisits the borrowed hash for each window. The implementation is device resident but not cost qualified by F5. Those historical thin-material, expanded-storage and compact A/b limitations are repaired in the current baseline; the rejected interval prototype is not a production alternative. No extreme aspect/stiffness/period probe becomes a new acceptance requirement.
- F6 qualification/allocator peaks are now documented separately in [execution acceptance](fluxbridge-execution.md); these historical receipts do not claim them. CPU tuning and native/AD remain deferred. CUDA was actually exercised outside the sandbox; there is no hardware substitution.

Raw commands, exact source snapshots/manifests/patches, independent checks, stages, device events, audits and register profiles are archived at [the F4 evidence directory](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-f4-20261116). Benchmark: `scripts/bench/fluxbridge_f4.py`; each JSON receipt includes the exact invocation. Runtime SHA256: `24a92ca6128885aa25582d7a79076528abdec7114d91ebdef2a01e143537a78e`; Core Python SHA256: `f9f9021d972286665c05a8c58da8d969201ae67cf70cf5180595d86fd16bf8f7`. Source snapshots recover the actual measured code, including inherited uncommitted work; Git HEAD alone is not used as provenance.

Published runtime SHA256: `23b3c11481521dbd1d10da86d109436d5afb94176f591f4198b9f3980e27b8f2`. Post-measurement runtime edits only strengthen metadata validation: material streams reject the field-only transpose flag before allocation, and transpose/reconstruction outputs cannot alias retained field/material owners. No numerical kernel declaration changed. The wall timings pin the measured snapshot, before these final span checks; their small host-submission cost is not separately remeasured. All source snapshots and the exact patches are archived.
