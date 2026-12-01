# Integral work plan

Update the affected row when an experiment changes its status or next action. [Geometry milestones](../PLAN.md#geometry-milestones-for-the-warp-primal-sweep) · [Interaction contract](discretization-interface.md)

## Term status for 2D triangles and directed polygon loops

🟢 Live implementation or completed check · 🟡 Research candidate or partial measurement · 🔴 Known accuracy failure · ⚪ Pending

| Term | Implementation | Accuracy on triangles and directed polygon loops | Registered CPU (FP32 / FP64) | Registered CUDA (FP32 / FP64) |
| --- | --- | --- | ---: | ---: |
| Continuity gradient $G_j$ | 🟢 Live directed-edge evaluator | 🟢 Registered rate and gradient verified against Maple | [Per-case tolerance][continuity] | [Per-case tolerance][continuity] |
| [Occupancy $\lambda=I_0[W]$][mass] | 🟡 Paired signed edge flux | 🔴 Short B7 mass recovered. Partial grazing chords and strips spanning the query still lose accuracy. | 2.09e−5 / 7.11e−14 | 1.95e−5 / 1.04e−13 |
| [Affine trace $B_{ja}$][affine] | 🟡 Triangle secants and local loop closure | 🔴 Short B7 mixed component recovered on both. An FP32 edge-length tie loses 51% of a resolved trace. | 1.08e−5 / 1.60e−14 | 1.51e−5 / 1.35e−14 |
| Affine bulk $C=B+\lambda I$ | 🟡 Rounded component assembly | 🔴 Across-query Wendland4 triangle gives $C_{yy}=-2.52\times10^{-6}$ on CPU. Direct Maple gives $+3.15\times10^{-17}$. | 1.98e−5 / 7.11e−14 | 1.95e−5 / 1.04e−13 |
| [Direct Laplacian $L_0$][lap] | 🟡 Paired derivative flux | 🟡 Short triangle and loop recovered. Largest resolved FP32 relative error on the common CPU sweep is 0.31% on a thin triangle. | 6.17e−7 / 1.90e−15 | 5.07e−7 / 1.76e−15 |

🟢 **Independent verification.** The last two columns give maximum component-relative error over six stage-0 `drivenSquare` particle rows, each evaluated on both triangles and the directed square loop, across seven kernels. The research sweep compared 134 geometries plus 21 additional thin-strip cases with Maple on CPU and CUDA. For $C$ the checker rounds the assembly of device outputs at Core precision and compares it with the direct Maple bulk integral. Solver qualification is ⚪ pending. [Per-geometry errors, throughput and GPU resources][joint] · [Sweep procedure][sweep]

**Polygon scope.** The paired calculations use complete oriented loops. A polygon CSR entry supplies one edge. The [independent-edge control][independent] on the short B7 loop still loses the mixed affine component. Per-edge loads and fields need their own checks. Polygon occupancy takes the occupied angular fraction at the query as input.

**Readiness.** Triangle $L_0$ is ready to port for a read-only consumer check when its caller is in place. The whole-loop $L_0$ result still needs verification through directed-edge adjacency. Production qualification includes the caller's physical output and complete CUDA operation. Single-threaded Warp CPU throughput is recorded for reference. [Step 13 acceptance](../PLAN.md#13-geometry-evaluators-behind-the-callers)

**Cost per clipped kernel layer.** For polynomial degree $p$, the centred occupancy and affine contractions use $O(p^2)$ arithmetic and $O(p)$ local storage. The Laplacian's merged Bernstein contraction uses $O(p^3)$ arithmetic and $O(p^2)$ local storage. The [kernel timings and compiler storage figures][joint] cover both ordinary and close-pair paths.

### Next experiments

| Term | Next calculation | Deciding case |
| --- | --- | --- |
| Occupancy | Carry the difference through the partial-chord Euler primitive. For a complete near-centre chord, combine its signed half contribution with winding before rounding. | Partially clipped Wendland6 triangle and the strip across the query. |
| Affine trace and bulk | Compare candidate base lengths using factored differences of squared lengths. Evaluate the small bulk diagonal directly from $I_{2e_y}[K_1]$. | B7 near the half-support knot and Wendland4 across the query. |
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
[joint]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-flux-differences-20261201/README.md
[mass]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-flux-differences-20261201/occupancy/README.md
[affine]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-flux-differences-20261201/affine/README.md
[lap]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-flux-differences-20261201/laplacian/README.md
[independent]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-flux-differences-20261201/controls/affine/README.md
[edges]: derivations/triangle-polygon-moments.md#straight-sided-moment-inventory
[discs]: derivations/disc-moments.md#status-by-term
[faces]: derivations/polyhedral-moments.md#status-by-term
[cylinders]: derivations/infinite-cylinder-endpoints.md
