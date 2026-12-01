# Integral work plan

Update the affected row when an experiment changes its status or next action. [Geometry milestones](../PLAN.md#geometry-milestones-for-the-warp-primal-sweep) · [Interaction contract](discretization-interface.md)

## Term status for 2D triangles and directed polygon loops

🟢 Live implementation or completed check · 🟡 Research candidate or partial measurement · 🔴 Known accuracy failure · ⚪ Pending

| Term | Implementation | Accuracy on triangles and directed polygon loops | Registered CPU (FP32 / FP64) | Registered CUDA (FP32 / FP64) |
| --- | --- | --- | ---: | ---: |
| Continuity gradient $G_j$ | 🟢 Live directed-edge evaluator | 🟢 Registered rate and gradient verified against Maple | [Per-case tolerance][continuity] | [Per-case tolerance][continuity] |
| [Occupancy $\lambda=I_0[W]$][mass] | 🟡 Partitioned Euler and centred slab mass | 🟢 Standalone Maple budget met on triangles and complete loops. Worst FP32 relative error for $\lambda\ge10^{-20}$ was $9.29\times10^{-4}$. | 2.09e−5 / 7.11e−14 | 1.95e−5 / 1.04e−13 |
| [Affine trace $B_{ja}$][affine] | 🟡 Factored projections and local loop closure | 🔴 B7 knot-strip error fell from 51% to about $10^{-6}$ relative. Near-origin strips and offset grazing caps still lose FP32 accuracy. | 1.08e−5 / 1.60e−14 | 1.06e−5 / 1.35e−14 |
| Affine bulk $C=B+\lambda I$ | 🟡 Rounded component assembly | 🔴 Separate FP32 rounding erases a small diagonal even with exact inputs. The measured inputs lose additional accuracy. | 1.98e−5 / 7.11e−14 | 1.95e−5 / 1.04e−13 |
| [Direct bulk $C$ on complete chords][bulk] | 🟡 Centred slab and complementary cap | 🟡 Recovers the positive Wendland4 diagonal $3.15\times10^{-17}$ to $2.07\times10^{-5}$ relative in FP32. 🔴 Nearly equal chords at a spline knot still cancel. | Complete chords only | Complete chords only |
| [Direct Laplacian $L_0$][lap] | 🟡 Paired derivative flux | 🟡 Short triangle and loop recovered. Largest resolved FP32 relative error on the common CPU sweep is 0.31% on a thin triangle. | 6.17e−7 / 1.90e−15 | 5.07e−7 / 1.76e−15 |

🟢 **Independent verification.** The last two columns give maximum component-relative error over six stage-0 `drivenSquare` particle rows, each evaluated on both triangles and the directed square loop, across seven kernels. The occupancy and affine sweep covers 155 geometries plus 27 rotated or translated cases. Occupancy also has 49 edge and vertex cases. The Laplacian used the original 155. All use independent Maple values in both precisions on CPU and CUDA. For $C=B+\lambda I$ the checker rounds the sum of device outputs at Core precision. The independent full-chord candidate computes $C$ directly. Both are compared with the Maple bulk integral. Solver qualification is ⚪ pending. [Per-geometry errors, throughput and GPU resources][joint] · [Sweep procedure][sweep]

**Polygon scope.** The paired calculations use complete oriented loops. A polygon CSR entry supplies one edge. The [independent-edge control][independent] on the short B7 loop still loses the mixed affine component. Per-edge loads and fields need their own checks. Polygon occupancy takes the occupied angular fraction at the query as input.

**Readiness.** Triangle occupancy and $L_0$ are ready for read-only consumer checks when their callers are in place. The whole-loop results still need verification through directed-edge adjacency. Production qualification includes the caller's physical output and complete CUDA operation. Single-threaded Warp CPU throughput is recorded for reference. [Occupancy accuracy and CUDA throughput][mass] · [Step 13 acceptance](../PLAN.md#13-geometry-evaluators-behind-the-callers)

**Cost per clipped kernel layer.** For polynomial degree $p$, the centred occupancy and affine contractions use $O(p^2)$ arithmetic and $O(p)$ local storage. The Laplacian's merged Bernstein contraction uses $O(p^3)$ arithmetic and $O(p^2)$ local storage. The [kernel timings and compiler storage figures][joint] cover both ordinary and close-pair paths.

### Next experiments

| Term | Next calculation | Deciding case |
| --- | --- | --- |
| Occupancy | Exercise the triangle caller and measure the directed polygon assembly on the same inputs. | The oblique Wendland6 error fell from 1.59% to $3.51\times10^{-7}$ relative in CPU FP32. The wide partial chord remains the most expensive CUDA path. |
| Affine trace and bulk | Carry the difference of two bulk slab tensors before rounding. Track the clipped trace endpoint separately on offset caps. | Across-knot Wendland6 strip and the offset cap whose FP32 normal trace exceeds its Wendland2 reference by a factor of 122. |
| Direct Laplacian | Check the triangle contribution in physical units through the viscosity caller. For polygons, compare the directed-edge sum against the complete-loop reference. | Retain the thin Wendland4 triangle as a conditioning check. Its FP32 absolute error in $h^2L_0$ is $2.88\times10^{-10}$ on CPU and $2.58\times10^{-10}$ on CUDA. |

## Geometry and analytic complexity

| Geometry | Current implementation | Exact basis for ordinary moments | Additional difficulty |
| --- | --- | --- | --- |
| [2D triangles][edges] | 🟢 $G$ · 🟡 Candidates above | Elementary clipped-edge integrals | General affine approach cutoff |
| [Directed 2D polygons][edges] | 🟢 $G$ · 🟡 Whole-loop candidates above | Same directed edges | Winding, holes and on-contour angles |
| [2D discs][discs] | 🟢 Model $G$ for $R/h\ge2$ · ⚪ Exact backend | At most two elliptic values $F,E$ via $R_F,R_D$ | Endpoint cancellation and cost |
| [3D tetrahedra][faces] | ⚪ Backend pending | Planar faces to elementary edges, including the combined Hessian | Separate angular tensors can need a dilogarithm. General affine quadric cutoff remains open. |
| [Oriented 3D triangle meshes][faces] | ⚪ Backend pending | Same planar faces, also reusable for planar-faced polyhedra | Solid winding and exposed-face assembly |
| [Infinite cylinders][cylinders] | ⚪ Backend pending | Off-axis complete elliptics and one Appell $F_3$ per knot. Elementary on axis. | Separate angular terms can need two more $F_3$ values. Caps and oblique cuts change endpoints. |

## Term families and dependencies

| Remaining scope | Integral to carry forward |
| --- | --- |
| Linear fields, tested loads, bulk permeable drag | Higher spatial moments $I_\alpha[W]$ of the occupancy family |
| Pressure, projection, Morris viscosity | $I_\alpha[K_1]$ with $K_1=-W_r/r$. The first and second moments give $G$ and $C$. |
| Weighted direct viscosity and torque | $L_\alpha=I_\alpha[W_{rr}]-(d-1)I_\alpha[K_1]$ |
| Projected viscosity, Hessian, active pressure and directional coverage | Angular moments, restricted domains and moving-interface integrals |
| Surface traction, torque and membrane flux | Exposed-surface moments with the requested field, test and lever weights |

[Exact equations, index ranges and deferred shifting terms](derivations/boundary-coupling-integrals.md#summary-of-the-core-moment-integrals)

[continuity]: discretization-interface.md
[sweep]: validation.md#sweeping-straight-sided-moment-candidates
[joint]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-chord-moments-20261201/README.md
[mass]: ../../warpSPHDevelopment/curvatureBoundaries/results/occupancy-accuracy-20261201/README.md
[affine]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-chord-moments-20261201/affine/README.md
[bulk]: derivations/triangle-polygon-moments.md#direct-bulk-tensor-on-complete-chords
[lap]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-flux-differences-20261201/laplacian/README.md
[independent]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-flux-differences-20261201/controls/affine/README.md
[edges]: derivations/triangle-polygon-moments.md#straight-sided-moment-inventory
[discs]: derivations/disc-moments.md#status-by-term
[faces]: derivations/polyhedral-moments.md#status-by-term
[cylinders]: derivations/infinite-cylinder-endpoints.md
