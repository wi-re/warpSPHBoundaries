# Control-only Warp material actions

The canonical material constructors expose `precompute=False`: original typed resistance/skeleton controls enter analytic Warp actions without prepared element material/basis/product coefficients. Point P0–P3 and affine P1–P3 cover resistance degrees P0–P3. This remains opt-in: the expanded default, reusable A/b response exports and F4–F6 acceptance remain open.

```python
material = AffineResistanceMaterial(
    geometry, resistance_controls, skeleton_controls,
    resistance_degree=3, velocity_degree=3, precompute=False,
)
owner = material.compile(precision=geometry.precision, device=geometry.device, search=search)
batch = owner.prepare_device(queries, supports, pair_capacity=capacity)
batch.apply_device(velocity, masses, velocity_gradient)
```

## What is stored, and where

**The coefficient count is general static data per compiled analytic plan, not per interaction or element.** It depends on kernel and requested moments/profiles. Every evaluator currently uploads its own copy; there is no device-wide shared table cache. Reusing that evaluator adds no copies when queries/elements grow. w2 moments through degrees 3/5/7/9 use 1,145/2,868/5,768/10,218 coefficient values respectively.

The previous reduced w2 degree-nine table had 22,243 values. The adopted layout has 10,218: 54.1% fewer. First remove unreachable coordinate forms, then share equal rows and omit zero padding. Since c²≤r², `(r,1-c²)` is unreachable for r<1/2. Even primitives use the existing conditioned H form when c²≥1/2, so their corresponding Q variant is unconsumed. No conditioned formula is replaced by an unshifted unstable expansion.

Each radial row has one exact integer descriptor: coefficient offset, lowest power and live span. Real coefficients retain their old rounded values. Horner/FMA evaluation retains live-coefficient order; omitted low powers still perform their original multiplications. Exact reconstruction checks cover all retained blocks for four kernels, including the 330-channel moment/gradient/Hessian unions. Sixteen independent CPU/CUDA corner-cap tests exercise the high-offset branch with nonzero odd moments. No quadrature, fit, new special-function series or runtime precision conversion replaces storage.

Degree-nine direct plan sizes include compact slots/row descriptors, excluding unchanged per-request scales. Before means the immediately preceding 22,243-entry w2 source, not the much older 449,192-entry source:

| Kernel | Coefficients before → adopted | Row descriptors | Plan KiB FP32 before → adopted | Plan KiB FP64 before → adopted |
|---|---:|---:|---:|---:|
| w2 | 22,243 → 10,218 | 2,735 | 103.30 → 65.46 | 191.79 → 106.97 |
| w4 | 35,154 → 15,402 | 3,452 | 153.74 → 88.51 | 292.66 → 150.27 |
| w6 | 48,205 → 22,654 | 4,169 | 204.72 → 119.64 | 394.62 → 209.73 |
| cubic | 16,004 → 7,093 | 2,272 | 84.96 → 57.45 | 150.18 → 87.86 |

Each edge/radius prepares expensive endpoint geometry once. Each active radial family computes endpoint differences into at most 12 local selected-type scalars, then its Cartesian consumers contract them before that vector dies. w2 degree nine retains 84 primitive records, 22 families and 157 Cartesian groups. These are general plan records, not per-interaction copies.

The action still uses bounded primitive/moment workspace: w2 P3 has 128/55 scalars per tile worker, at most 128 MiB combined, not a full-batch array. Translation overwrites raw moments, which the next action recomputes. Two descending axis passes generate exact integer binomials locally: 440 contributions instead of 715 at degree nine, with zero device translation-schedule storage. The existing endpoint logarithm remainder is unchanged. Material P3 private shared lanes remain 20/40 KiB per 128-thread block plus 512 bytes bookkeeping; cheap reaction bases are recomputed after their earlier consumers die.

## Shared-memory experiment

Device attributes read through the CUDA driver on this RTX PRO 6000: 100 KiB shared/SM, 99 KiB opt-in per block, 48 KiB default per block, 65,536 registers/SM and 1,536 threads/SM. w2 coefficient payloads are 86.9/173.8 KiB before and **39.9/79.8 KiB adopted**, FP32/FP64. Both reduced payloads fit the opt-in limit; the complete FP64 plan (107.0 KiB) does not. Metadata can remain in cached global storage. Coefficients belong to the moments kernel, separate from the material kernel's shared allocation.

A shared copy is per block, reused by its 256 interaction threads, recreated for later blocks. Moving the original 86.9 KiB FP32 table wholesale would permit only one block/SM. The reduced FP32 payload permits two blocks by shared capacity. FP64 permits one, as its register demand already does. Capacity alone does not establish a speedup.

Serial seven-sample complete-action trials, same P3 affine controls within this table, 65,536 / 262,144 / 1,048,576 interactions; M actual query-element interactions/s:

| Candidate | FP32 scaling M/s | FP64 scaling M/s |
|---|---:|---:|
| Previous dense layout | 39.000 / 48.147 / 46.632 | 5.299 / 6.700 / 7.015 |
| Prune unreachable forms only | 41.966 / 51.519 / 53.954 | 5.534 / 7.088 / 7.285 |
| Compact rows — adopted | 41.777 / 48.778 / 52.444 | 5.410 / 7.096 / 7.381 |
| Compact rows + explicit shared copy — prototype | 44.728 / 53.321 / 57.015 | not implemented |
| Compact rows + Warp shared tile — prototype | 28.042 / 34.825 / 36.632 | 5.851 / 7.338 / 7.708 |

All candidate rows pass sampled independent force/gradient-load/power budgets. These do not qualify shared staging generally. The explicit shared copy was tested only with whole blocks; its unpadded partial-block path is not accepted. The Warp tile trial pads launches and guards excess lanes but has not passed the broader consumer/lifetime suite. An initial tile code-generation failure required an explicit source offset; failed logs remain in the evidence and are not counted as passes. **Neither shared prototype is adopted.**

Nsight at 65,536 live interactions; moments stage only. Dynamic tile bytes also come from emitted Warp metadata (16-byte alignment); local traffic is measured load+store sectors, not configured stack size:

| Layout/type | Registers/thread | Shared bytes/block static + dynamic | Achieved occupancy | Local B/interaction | Profiled moments ms |
|---|---:|---:|---:|---:|---:|
| Compact FP32 | 96 | 1,024 + 0 | 22.78% | 0 | 1.561 |
| Explicit shared FP32 | 128 | 41,896 + 0 | 22.91% | 0 | 1.370 |
| Warp tile FP32 | 144 | 1,024 + 40,880 | 16.67% | 0 | 2.380 |
| Compact FP64 | 194 | 1,024 + 0 | 16.67% | 0 | 9.988 |
| Warp tile FP64 | 171 | 1,024 + 81,744 | 16.67% | 0 | 9.509 |

Compared with the previous moments kernel's 108/189 registers (FP32/FP64), compact evaluation uses 96/194, with zero measured local traffic. The Warp FP32 tile uses 144 registers/thread: two 256-thread blocks require 73,728 registers, exceeding 65,536/SM. It loses occupancy versus the 128-register explicit copy. The FP64 tile gains 4.4% complete throughput over compact global reads without an occupancy change. Shared placement is promising but is not a blanket policy. Profile durations exclude complete-action reductions and launch cost.

## Complete operator baseline

RTX PRO 6000 Blackwell / 188 SMs, driver 610.43.02, Warp 1.17.0; non-exclusive desktop GPU. Intel Core Ultra 9 285K. P3 Bernstein resistance, P0–P3 Lagrange skeleton/test controls vary by element; triangles have legs 2, support 1, spacing 4 and 32 distinct particles/element. Elements/domain grow with N. Search uses the explicit validation particle-grid producer, current before timing; its host oracle construction is not part of the resident execution claim.

Complete resident actions include analytic moments, translation, contractions, physical query/reaction/energy reductions. Search/control updates are measured separately. Frozen previous/adopted sources run serially; expanded/direct actions alternate. Seven wall samples, largest GPU workload 1,048,576 interactions / 32,768 elements. This seven-operator matrix uses a different matched control sequence from the P3-only table above.

| Operator | FP32 direct before → adopted M/s | FP32 expanded adopted M/s | FP64 direct before → adopted M/s | FP64 expanded adopted M/s | Direct independent error FP32 / FP64 |
|---|---:|---:|---:|---:|---:|
| Point P0 | 355.642 → 400.835 | 292.505 | 39.035 → 40.741 | 40.187 | 2.08e-08 / 2.42e-13 |
| Point P1 | 193.237 → 202.835 | 118.461 | 23.978 → 25.007 | 19.498 | 1.17e-08 / 1.56e-13 |
| Affine P1 | 178.830 → 193.449 | 94.760 | 23.507 → 24.687 | 16.130 | 2.84e-08 / 2.35e-13 |
| Point P2 | 96.061 → 104.688 | 49.498 | 13.019 → 13.969 | 8.686 | 1.88e-08 / 2.33e-13 |
| Affine P2 | 88.725 → 92.847 | 43.662 | 12.976 → 13.867 | 7.266 | 1.22e-08 / 1.79e-13 |
| Point P3 | 52.251 → 57.382 | 24.242 | 6.986 → 7.402 | 4.416 | 3.25e-08 / 2.18e-13 |
| Affine P3 | 48.553 → 52.826 | 21.157 | 6.950 → 7.365 | 3.633 | 2.34e-08 / 2.65e-13 |

Scaled errors are abs(actual−reference)/(1+abs(reference)); budgets stay 1e-5/1e-10. Sampled oracles cover force, affine gradient load and power; expanded/direct comparison checks every physical output, and independent tests additionally check reactions/work/torque. No plateau/peak rate is claimed. All-operator curves are in the receipts; P3 affine curves for each kernel are:

| Kernel | Adopted FP32 scaling M/s | Adopted FP64 scaling M/s |
|---|---:|---:|
| w2 | 37.998 / 50.658 / 52.826 | 5.502 / 6.972 / 7.365 |
| w4 | 35.816 / 44.961 / 46.673 | 5.302 / 6.515 / 6.814 |
| w6 | 31.507 / 39.416 / 40.058 | 4.570 / 5.931 / 6.179 |
| cubic | 25.068 / 29.495 / 31.287 | 2.305 / 2.948 / 2.795 |

CPU uses the same typed Warp path, 1,024/4,096 interaction scaling and five samples. Largest-case complete rates and independent errors:

| Operator | FP32 M/s | FP64 M/s | Independent error FP32 / FP64 |
|---|---:|---:|---:|
| Point P0 | 0.3294 | 0.3052 | 1.42e-08 / 3.09e-13 |
| Point P1 | 0.1622 | 0.1641 | 9.17e-09 / 1.44e-13 |
| Affine P1 | 0.1650 | 0.1627 | 1.10e-08 / 2.34e-13 |
| Point P2 | 0.0892 | 0.0876 | 1.40e-08 / 1.80e-13 |
| Affine P2 | 0.0891 | 0.0875 | 2.03e-08 / 2.20e-13 |
| Point P3 | 0.0506 | 0.0502 | 2.94e-08 / 1.42e-13 |
| Affine P3 | 0.0502 | 0.0492 | 1.67e-08 / 2.68e-13 |

Every CPU rate remains suspiciously below one million/s. Serial analytic moments/contractions dominate; the user defers CPU tuning to later native multicore work. No native implementation is started.

## Full costs, storage and execution

P3 affine w2 at 1,048,576 interactions; ms. Medians are separate measurements, not additive; translation is fused with material contraction, without a standalone translation timer:

| Cost | FP32 before → adopted ms | FP64 before → adopted ms |
|---|---:|---:|
| Control update | 0.066 → 0.067 | 0.065 → 0.071 |
| Query/search update | 0.919 → 1.000 | 1.804 → 1.804 |
| Complete warmed action | 21.596 → 19.850 | 150.872 → 142.377 |
| Update + search + action | 21.963 → 21.343 | 152.461 → 143.816 |

Instrumented float32 moments / translation+material / other: 16.30/2.78/0.44 ms; captured complete action 20.41 ms. Profiling overhead is separate from complete timing.

Instrumented float64 moments / translation+material / other: 115.65/26.86/0.88 ms; captured complete action 142.55 ms. Profiling overhead is separate from complete timing.

| P3 action/type | Previous direct MiB | Adopted direct MiB | Adopted expanded MiB |
|---|---:|---:|---:|
| Point P3 float32 | 367.88 | 367.84 | 5117.34 |
| Affine P3 float32 | 415.88 | 415.84 | 9104.35 |
| Point P3 float64 | 595.66 | 595.58 | 10100.91 |
| Affine P3 float64 | 691.66 | 691.58 | 18074.92 |

These are unique reachable Warp buffer spans, including struct/Plan arrays and aliases, not allocator/driver peak memory. The coefficient reduction saves a constant 38,756/86,856 bytes per degree-nine evaluator, FP32/FP64, irrespective of interaction count. It does not remove the physical pair outputs or bounded tiles. At one million P3 affine interactions, direct pair outputs use 29 scalars/pair (116/232 MiB); tiles use 47.00+20.20 MiB FP32 and 89.53+38.47 MiB FP64. Complete actions retain 31/33 launches. All measured warmed actions have zero allocation/allocator calls, host readbacks or explicit synchronizations, and retain their buffers across changed inputs.

The material kernels are unchanged. Previous full resource receipts retain the FP64 P0 exception of 16 B/interaction local traffic; other 13 material cells measured zero. Current P3 compact and shared trials also measure zero local traffic in moments/material. The faster old fully unrolled translation alternative remains rejected for storage: 640 B/interaction FP64 traffic versus bounded translation's zero P3 traffic, for a 4–6% speed advantage. Its pinned evidence remains linked below.

## Qualification and remaining limits

**360 adopted-source CPU/CUDA checks pass (180/device)**: independent moments/gradients/Hessians, point/affine physical force/reaction/work/torque, resistance/velocity degrees, all four kernels, units, PSD/finite/overflow guards, zero masses, changed geometry/control/query inputs, stale-result rejection, snapshots, blocked host numerical work/allocations, partial blocks/reused tiles, periodic/framed loads and graph replay. Both emitted-instruction audits cover 254 modules/precision, including Core production, with zero opposite-precision arithmetic instructions.

All 88 regular workload rows pass independent budgets (42 CUDA w2 expanded/direct rows, 28 CPU w2 rows, 18 other-kernel CUDA rows). All 14 previous-source matrix rows and 27 candidate scaling rows also pass sampled budgets. Shared candidates have only the screening scope above. Production imports no validation quadrature.

Thin FP32 P3 remains a failed diagnostic at the unchanged 1e-5 budget:

| Device/operator | Expanded error | Direct error |
|---|---:|---:|
| cpu point | 1.603812e-03 | 1.603874e-03 |
| cpu affine | 1.600996e-03 | 1.601058e-03 |
| cuda-0 point | 1.603874e-03 | 1.071804e-03 |
| cuda-0 affine | 1.601017e-03 | 1.070261e-03 |

Each conditioning command exits nonzero with four failed cells; no xfail or tolerance change accepts them. Small/rotated FP32 and all FP64 diagnostic cells pass. This 33:1 mesh-quality diagnostic does not create an unconditional anisotropic FVM requirement.

Current coverage is 2D triangle bulk materials. P0 affine/torque, 3D materials/integration, later geometries, W^5, native and AD remain unsupported/deferred. Direct outputs are force, nodal reactions, power/device dissipation and affine gradient loads/forcing; reusable A/b tensors and packed PolynomialField exports remain missing. Host apply rejects. Expanded-default adoption, original F4 consumers/streaming/wrappers, remaining F5 cost/stability and F6 whole-path/allocator-peak acceptance remain open.

## Reproduction and source provenance

The [manifest](/tmp/fluxbridge-rowtables/manifest.json) records exact source snapshots, scripts, commands, receipts, failed experiment logs, emitted shared allocation metadata and hashes. [Inventory](/tmp/fluxbridge-rowtables/inventory.json), [union reconstruction](/tmp/fluxbridge-rowtables/union-equivalence.json), [CUDA FP32](/tmp/fluxbridge-rowtables/final-cuda-float32.json), [CUDA FP64](/tmp/fluxbridge-rowtables/final-cuda-float64.json), [CPU FP32](/tmp/fluxbridge-rowtables/final-cpu-float32.json), [CPU FP64](/tmp/fluxbridge-rowtables/final-cpu-float64.json). Evidence is temporary /tmp storage, not an external archive.

Previous runtime `58bd99646a75e7cb456cb14f45add5fa2b35ce9c3242936b39966afddd24c445`; adopted `547a9d9096cf5b7790089222204cd327a0fd7a48660b71f1f87c226978acad88`; Core `f9f9021d972286665c05a8c58da8d969201ae67cf70cf5180595d86fd16bf8f7`. This iteration changes only triangle_plan.py and triangle_func.py at runtime. Exact commands are in [qualification/measurement driver](/tmp/fluxbridge-rowtables/qualify_measure.py) and [candidate runner](/tmp/fluxbridge-rowtables/run.py). The older large-table/translation baseline remains in its [manifest](/tmp/fluxbridge-tables/manifest.json); the earlier register/shared-material investigation remains [source-pinned](/tmp/fluxbridge-shared/manifest.json). No frontend/native/AD/geometry continuation is introduced.
