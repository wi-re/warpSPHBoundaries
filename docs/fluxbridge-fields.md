# FluxBridge field/material preparation — F3

F3’s original field/material preparation gate passes for the current 2D triangle-area path. It covers P0–P3 Lagrange/Bernstein controls, discontinuous element fields, algebraic products through degree nine, PSD/finite guards, packing and owned/compiled control updates in ordinary FP32/FP64 on CPU/CUDA. F4–F6 and subsequent geometry work are not accepted by this result.

The subsequent user-requested [control-only material comparison](fluxbridge-direct-material.md) avoids preparing these material coefficients/products entirely. Its operator tables compare actual actions and storage; the expanded preparation below remains the pinned F3 reference, not a justification for retaining that representation.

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

A separately run frontend isolation test still fails because it forbids importing Core, while F2 intentionally reuses Core periodic primals. That test is outside those passing tests; it is not xfailed or counted as support. The historical Scene/provider test likewise remains incompatible with the intentionally removed bridge. Five F4 host wrappers remain unaccepted.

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

## Retained storage remains an F5 issue

Unique reachable Warp-buffer spans, including the source model, preparation plans, geometry and caller inputs; aliases counted once. These are retained bytes, not allocator-reserved or peak-memory measurements. One model is counted here, without a compiled copy or interaction batch.

| Device/type | Elements | P3 point MiB before→after | P3 affine MiB before→after |
|---|---:|---:|---:|
| cpu float32 | 4096 | 100.87 → 100.95 | 305.74 → 248.24 |
| cpu float64 | 4096 | 201.70 → 201.85 | 611.43 → 496.41 |
| cuda0 float32 | 16384 | 403.45 → 403.72 | 1222.89 → 992.85 |
| cuda0 float64 | 16384 | 806.77 → 807.28 | 2445.64 → 1985.54 |

Removing the duplicate affine point pack saves E × monomial_count × point_component_count × scalar_bytes, plus its status/generation. At CUDA E=16384/P3/FP64 this removes **460.625 MiB** before the small centred-basis metadata increase. Existing dense degree/channel padding and retained product plans are still too large; the remaining approximately 1.94 GiB P3 FP64 preparation is not accepted storage efficiency. At this case the final affine pack alone has 55 × 175 scalars/element, or 1203.125 MiB; the remaining 782.41 MiB includes retained product/basis/control plans, geometry and caller inputs. F5 must reduce dense padding and these lifetimes/layouts along with interaction workspace. No new per-interaction scratch or launch is introduced by centring; two extra scalars per element per prepared basis hold its affine constants.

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

Native and AD remain deferred. Three-dimensional field/material preparation and later geometry representations remain unsupported. F4 consumer/streaming/host-wrapper work, F5 storage/integration stability and F6 complete-path/peak-memory acceptance remain open. Historical thin/concentrated/long-lever diagnostics keep their source/workload qualifications; no extreme-case requirement or tolerance exception is introduced.
