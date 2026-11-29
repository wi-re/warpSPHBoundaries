# FluxBridge field/material preparation — F3

F3’s original field/material preparation gate passes for the current 2D triangle-area path. It covers P0–P3 Lagrange/Bernstein controls, discontinuous element fields, algebraic products through degree nine, PSD/finite guards, packing and owned/compiled control updates in ordinary FP32/FP64 on CPU/CUDA. F4–F6 and subsequent geometry work are not accepted by this result.

The [material default](fluxbridge-direct-material.md) avoids product packs.
Optional `precompute=True` prepares only centred D*us in the compiled snapshot;
P3/P3 retains 56 scalars/element. Both modes share bounded material execution.
The full homogeneous/degree-elevated Bernstein product export now requires an
explicit `prepare_fields_device()` call. The ordinary `PolynomialField`
physical-coordinate contract remains unchanged. The old F3 preparation/storage
tables below are source-pinned history, not current material execution costs.

## Fixed polygon fields

`PolynomialField` takes one constant or affine polynomial for the entire polygon.
The planar origin and coefficients are typed device arrays. Fixed domains support
scalar or component-valued integrals and either individual first kernel derivative
with the four ordinary kernels. Holes use
the same field as the rest of the polygon, and exterior domains integrate the
polynomial on the support outside its loops. [Polynomial definition and execution](derivations/fluxbridge-polygon-domain.md#interior-polynomial-fields)

## Ordinary field execution and optional weight retention

Live constant C2/C4/C6 triangle fields also have a caller-owned route through
the canonical `Evaluator.bind_device(adjacency)`; see the
[constant consumer chain](fluxbridge-direct-triangles.md#constant-triangle-consumer-chain).
It recomputes requested local integrals for field actions and physical loads,
without retained pair weights. This supplements the polynomial snapshot/cache
API below; it introduces no backend or precompute selector.

`FieldEvaluator(...).prepare_device(q, h, pair_capacity=...)` defaults to
bounded recomputation for physical polynomial values. `launch()` evaluates each
interaction's analytic moments, translates its requested weights, contracts the
field components and writes the requested results. It retains no complete-pair
moment/weight table or physical relative-position array. Raw moment evaluation
uses the same 8 MiB CPU / 128 MiB CUDA analytic-workspace ceiling. Raw evaluation
also caps workers at 1,024 CPU or 512 per CUDA SM; physical fields cap CUDA
workers at 512 per SM. Requested outputs,
adjacency and field coefficients are separate from this analytic workspace.

For unframed physical P0 triangle snapshots, each C2/C4/C6 value or single
requested kernel derivative uses the same local analytic weight as the live
field binding. The default retains zero integration workspace, moments and
pair results. An explicit transpose cache stores one weight per pair slot and
uses the existing pair contraction and reverse reduction. Translating a constant
weight leaves it unchanged. [Independent field comparison](fluxbridge-consumer-baseline.md#accuracy-and-explicit-qualification-limits)

For a large reverse row the CUDA cache reduction assigns one block to each
element/component output. It uses the stored weight and selected-type compensated
thread sums, then a fixed block reduction. It writes directly into the caller's
output. It needs no atomics, global partial sums or extra kernel launches.

For repeated coefficient contractions/transposes, explicitly select
`prepare_device(..., transpose=True)`. This retains translated weights for every
pair. The moment and weight arrays share storage: the two-axis finite binomial
recurrence translates that array in place once per query generation. A repeated
`translate()` is idempotent; a fresh `integrate()` invalidates those weights.
Coefficient-only updates preserve current weights. Query/support/geometry
updates invalidate them. The staged `integrate()/translate()/contract()` API
requires this explicit retention; default batches use `launch()` instead.
`transpose_device()` works in both modes, recomputing moments in the default
mode. Streaming retains only its current window's weights.

The optional cache is substantial: vector-independent P9 scalar weights occupy
55 scalars/pair, or 880 MiB FP32 at 4,194,304 pairs. Its purpose is repeated
contraction/transpose work; it is not a prerequisite for ordinary values.
Explicit material-reference field exports retain their requested wide tables;
physical material actions do not construct or consume those exports. See
[current cost/storage qualification](fluxbridge-cost-stability.md).

A differential batch prepared with `transpose=True` can evaluate supplied physical
loads together with its forward outputs:

```python
results = batch.launch(loads=loads, volumes=volumes, coefficient_loads=out)
```

P0–P9 vector CUDA joint actions with all six jets now select local equal-triangle
COO reductions (32-thread P9, 256 for other degrees). CPU retains its existing
Warp execution strategy; see the
[scope, accuracy and measured tradeoff](fluxbridge-grouped-coo.md).
[Two-channel reuse](fluxbridge-channel-storage.md) now reduces their analytic
storage across forward, joint and standalone physical transpose methods.

All three keyword arguments are required. `out` is caller-owned, selected-type
coefficient-load storage. This joint action evaluates analytic endpoint primitives once per
interaction, reconstructs short moment sums for their live consumers, refreshes
both output families and shares their failure status;
there is no preliminary `launch()`. Loads must be supplied independently of the
outputs being refreshed and may not overlap them. The standalone
`transpose_device` remains available when loads are formed after a forward
operation. Differential streams use the joint action internally. See
[the measured comparison](fluxbridge-differential-transpose.md).

## Coordinate and packing changes

The physical monomial frame is now position minus geometry.origins, with the triangle origin computed on device as a + (b-a)/3 + (c-a)/3. Source vertices, winding, analytic query-centred moments, units and material laws do not change. The existing translation step uses the centred origin once per interaction. Basis preparation includes the constant terms of the affine barycentric map at that actual rounded origin. No quadrature, precision conversion, paired mode or numerical fallback is used.

**Raw monomial inputs:** PolynomialField(geometry, coefficients, degree=...) now interprets coefficients about the triangle centroid rather than its first vertex. There is no automatic rebasing of supplied coefficients. Callers that form raw coefficients must use geometry.origins; from_controls/basis handle the conversion. Independent frozen-moment and benchmark references use the declared origin. Control-based physical oracles and their budgets are unchanged.

Affine material preparation now packs the nine live product fields directly into one final layout. The prior complete point-material pack was retained only to copy it into the affine pack. It is no longer allocated or updated. Public output order and point/affine offsets are preserved. Products still use the shared algebraic preparation; no new frontend or geometry operation was added.

## Numerical and lifecycle checks

| Original FP32 product | Corner-origin error | Centred-origin error | Budget |
|---|---:|---:|---:|
| N D u_s nodal-load product | 1.31347e-5 | 4.35698e-7 | 1e-5 |
| u_s^T D u_s energy | 1.09277e-5 | 1.50827e-7 | 1e-5 |

All resistance/velocity degree combinations P0–P3 are checked on axis-aligned, rotated and small shape-regular triangles, both windings, random interior points and P3 nodal points. References evaluate barycentric basis functions directly, without runtime coefficient transforms/products. Tests also cover changed controls and geometry, independent compiled snapshots, empties, stale/failure recovery, CUDA graph replay and allocation/readback/host-numerics blocks. Current selected regression: **812 CPU/CUDA tests pass**, plus **12 distinct P3 physical action/small-element tests** (824 in total across the two runs). Both emitted-code audits cover **204 modules with zero opposite-precision instructions**. Source audits inspect 65 constructor/update, 38 preparation/frame-consumer and 25 field/material definitions.

A separately run frontend isolation test still fails because it forbids importing Core, while F2 intentionally reuses Core periodic primals. That test is outside those passing tests; it is not xfailed or counted as support. The historical Scene/provider test likewise remains incompatible with the intentionally removed bridge. The five F4 host wrappers are now rejected or typed; see [device consumers](fluxbridge-device-consumers.md).

## Preparation cost

Ultra 9 285K CPU / RTX PRO 6000 Blackwell 96 GB; Warp 1.17.0. Median wall time, nine samples, identical physical controls/workloads and exact before/after sources. The before FP32 P3 rows fail the 1e-5 accuracy budget and are cost evidence only, not accepted support or a matched-accuracy speedup claim; FP64 rows pass in both versions. Distinct shape-regular elements at fixed spacing/size; source controls vary independently per element. CPU E=256/1024/4096; CUDA E=1024/4096/16384. The table uses each largest case. **These rates count updated elements, not query-element interactions; no integration is timed.**

| Operator | CPU FP32 M elements/s | CPU FP64 M elements/s | CUDA FP32 M elements/s | CUDA FP64 M elements/s |
|---|---:|---:|---:|---:|
| point-P0 | 0.301 → 0.288 | 0.297 → 0.300 | 28.550 → 28.455 | 27.564 → 27.788 |
| point-P1 | 0.090 → 0.089 | 0.092 → 0.092 | 26.983 → 27.150 | 26.937 → 26.917 |
| affine-P1 | 0.025 → 0.027 | 0.025 → 0.027 | 12.912 → 13.769 | 8.621 → 9.376 |
| point-P2 | 0.031 → 0.030 | 0.031 → 0.031 | 21.488 → 21.615 | 10.125 → 9.822 |
| affine-P2 | 0.011 → 0.011 | 0.010 → 0.012 | 6.223 → 7.238 | 3.428 → 4.375 |
| point-P3 | 0.012 → 0.012 | 0.012 → 0.012 | 7.880 → 7.904 | 4.047 → 4.037 |
| affine-P3 | 0.005 → 0.005 | 0.005 → 0.005 | 2.768 → 3.804 | 1.627 → 1.904 |

Largest-case sampled pointwise errors, max abs(actual-reference)/(1+abs(reference)), before→after:

| Operator | CPU FP32 error | CPU FP64 error | CUDA FP32 error | CUDA FP64 error |
|---|---:|---:|---:|---:|
| point-P0 | 1.67e-08 → 7.99e-08 | 1.13e-14 → 1.13e-14 | 1.78e-08 → 4.41e-08 | 1.83e-14 → 1.82e-14 |
| point-P1 | 7.45e-08 → 8.00e-08 | 3.62e-14 → 3.62e-14 | 7.45e-08 → 5.82e-08 | 6.06e-14 → 6.06e-14 |
| affine-P1 | 1.49e-07 → 1.09e-07 | 4.14e-14 → 3.62e-14 | 1.49e-07 → 5.82e-08 | 7.46e-14 → 6.06e-14 |
| point-P2 | 1.79e-06 → 1.02e-07 | 8.96e-14 → 8.94e-14 | 7.30e-07 → 1.19e-07 | 1.45e-13 → 1.45e-13 |
| affine-P2 | 1.79e-06 → 1.36e-07 | 1.04e-13 → 8.94e-14 | 7.30e-07 → 1.24e-07 | 1.88e-13 → 1.45e-13 |
| point-P3 | 3.36e-05 → 1.08e-06 | 1.79e-13 → 1.79e-13 | 2.19e-05 → 5.85e-07 | 2.85e-13 → 2.85e-13 |
| affine-P3 | 3.36e-05 → 1.08e-06 | 2.27e-13 → 1.79e-13 | 2.19e-05 → 5.85e-07 | 3.59e-13 → 2.85e-13 |

CUDA affine-P3 update scaling at E=1024/4096/16384: FP32 1.108 → 3.246 → 3.804 M elements/s; FP64 1.036 → 2.066 → 1.904 M elements/s. FP64 decreases at the largest retained state; no uniform scaling or peak-throughput claim is made.

All 84 final preparation/scaling cells pass their 1e-5 FP32 / 1e-10 FP64 budgets; maximum sampled coefficient-field errors:

| Device/type | Maximum error |
|---|---:|
| cpu-float32 | 1.538e-06 |
| cpu-float64 | 1.794e-13 |
| cuda0-float32 | 1.749e-06 |
| cuda0-float64 | 2.846e-13 |

Each ordinary control update reports zero allocations, readbacks and synchronization calls. Point updates retain 55 launches; affine updates fall from 95 to 91. Raw records include first-object construction times, all stage samples, launch/copy counts and retained buffer spans. Construction times include allocation and cached-code setup; they are not cold-JIT measurements. Geometry-dependent basis kernels rerun only after geometry changes; control-only updates reuse that basis. CPU cost is recorded for later native multicore work as directed; it is not tuned here.

## Historical expanded preparation storage

The measurements below describe the former expanded default. Constructors now
select control-only execution; only explicit `prepare_fields_device()` requests
this full exported representation. Ordinary force/reaction/work and A/b exports do not need it.
See the [current default/storage comparison](fluxbridge-direct-material.md).

Unique reachable Warp-buffer spans, including the source model, preparation plans, geometry and caller inputs; aliases counted once. These are retained bytes, not allocator-reserved or peak-memory measurements. One model is counted here, without a compiled copy or interaction batch.

| Device/type | Elements | P3 point MiB before→after | P3 affine MiB before→after |
|---|---:|---:|---:|
| cpu float32 | 4096 | 100.87 → 100.95 | 305.74 → 248.24 |
| cpu float64 | 4096 | 201.70 → 201.85 | 611.43 → 496.41 |
| cuda0 float32 | 16384 | 403.45 → 403.72 | 1222.89 → 992.85 |
| cuda0 float64 | 16384 | 806.77 → 807.28 | 2445.64 → 1985.54 |

Removing the duplicate affine point pack saves E × monomial_count × point_component_count × scalar_bytes, plus its status/generation. At CUDA E=16384/P3/FP64 this removes **460.625 MiB** before the small centred-basis metadata increase. The explicit expanded representation retains dense degree/channel padding and product plans; its approximately 1.94 GiB P3 FP64 preparation is not the current default or accepted storage efficiency. At this case the final affine pack alone has 55 × 175 scalars/element, or 1203.125 MiB; the remaining 782.41 MiB includes retained product/basis/control plans, geometry and caller inputs. The adopted control-only path removes these products rather than optimizing their dense padding. No new per-interaction scratch or launch is introduced by centring; two extra scalars per element per prepared basis hold its affine constants.

## Complete physical action regression

P1 point/affine channel, actual query-element interactions, fixed physical resolution and distinct particles. Complete includes pose, Core producer, local-query/CSR rebuild, component conversions, analytic material action and world body loads. CPU N=8192/I=22528; largest CUDA N=131072/I=360448. CUDA scales N=4096/16384/65536/131072. Same before/after numerical budgets; median wall M interactions/s:

| Device/type | Point before→after | Affine before→after |
|---|---:|---:|
| cpu float32 | 0.266 → 0.272 | 0.215 → 0.221 |
| cpu float64 | 0.242 → 0.243 | 0.195 → 0.197 |
| cuda0 float32 | 93.483 → 88.051 | 83.491 → 83.557 |
| cuda0 float64 | 14.581 → 14.395 | 13.879 → 13.864 |

These actions do not exercise every P3 integration/conditioning cell. F3’s degree-nine pointwise checks do not qualify remaining F5 integration failures. CPU sub-million action/search rates remain visible and are deferred to native multicore tuning. Any slower CUDA row is a measured regression, not a speedup; no peak/plateau or statistical significance claim is made. Full FP32 scaling and all per-output errors remain in the raw records.

## Changed preparation kernels

Nsight Compute 2026.3, two first-construction launches per kernel at E=16384, separate runs excluded from throughput timing. Basis rows are Bernstein then Lagrange. Gradients use one thread/element; basis work uses one thread/element/monomial/component. These numerical factories are byte-identical before and after the packing-only change.

| Type/kernel/launch | Registers/thread | Achieved occupancy % | Local load/store sectors |
|---|---:|---:|---:|
| profile-float32-basis/0 | 34 | 78.06 | 0/0 |
| profile-float32-basis/1 | 34 | 43.44 | 0/0 |
| profile-float32-gradients/0 | 33 | 16.37 | 0/0 |
| profile-float32-gradients/1 | 33 | 16.55 | 0/0 |
| profile-float64-basis/0 | 44 | 61.75 | 0/0 |
| profile-float64-basis/1 | 44 | 41.86 | 0/0 |
| profile-float64-gradients/0 | 50 | 16.46 | 0/0 |
| profile-float64-gradients/1 | 50 | 16.54 | 0/0 |

Zero local traffic applies to these preparation kernels only. It does not qualify register residency or spills of the analytic integration kernels. Lower occupancy of the small gradient grid is reported above.

## Sources and remaining scope

Before runtime SHA256: `1ba017fdbcf84a3c78aa76bbfeb2071f9b202f11a7b2cf916243d338afc1da2b`. Final runtime SHA256: `317349398a61549b3a5b39adf826ad29d9081ce6314ec98ea2c7df49c3dc59eb`. Exact file inventories, frozen source trees, commands, before/after samples, errors, counters and profiles: [F3 manifest](/tmp/fluxbridge-f3/manifest.json), [machine-readable tables](/tmp/fluxbridge-f3/summary.json). `centred-only/` retains the intermediate duplicate-pack measurements; the tables above use the final direct pack.

Native and AD remain deferred. Three-dimensional field/material preparation and later geometry representations remain unsupported. F4 consumer/streaming/host-wrapper execution is now closed separately. F5 storage/integration stability is closed for the current consumer domain; [F6 complete-path/peak-memory acceptance](fluxbridge-execution.md) is now closed separately. Historical thin/concentrated/long-lever diagnostics keep their source/workload qualifications; no extreme-case requirement or tolerance exception is introduced.
