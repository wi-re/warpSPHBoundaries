# Integral work plan

Update the affected row when an experiment changes its status or next action. [Geometry milestones](../PLAN.md#geometry-milestones-for-the-warp-primal-sweep) · [Interaction contract](discretization-interface.md)

## Term status for 2D triangles and directed polygon loops

🟢 Live implementation or completed check · 🟡 Research candidate or partial measurement · 🔴 Known accuracy failure · ⚪ Pending

| Term | Implementation | Accuracy on triangle inputs | Independent check | Max relative error across both geometries (FP32 / FP64) |
| --- | --- | --- | --- | ---: |
| Continuity gradient $G_j$ | 🟢 Live, read-only | 🟢 Within registered-case tolerance | 🟢 Maple, CPU and CUDA rate and gradient | [Per-case tolerance][continuity] |
| Occupancy $\lambda=I_0[W]$ | 🟡 CPU probe | 🔴 Negative mass on a short B7 triangle | 🟢 Maple, CPU | 2.09e−5 / 7.12e−14 |
| Affine boundary trace $B_{ja}$ | 🟡 CPU probe | 🔴 Short B7 triangle loses the off-diagonal signal | 🟢 Maple, CPU | 1.08e−5 / 1.87e−14 |
| Affine bulk tensor $C=B+\lambda I$ | 🟡 CPU assembly | 🔴 Inherits the off-diagonal error in $B$ | 🟢 Compared to direct Maple bulk moments | 1.98e−5 / 7.11e−14 |
| Direct Laplacian $L_0$, centred interval | 🟡 CPU probe | 🔴 Short Wendland6 triangle gives the wrong sign | 🟢 Maple, CPU | 4.48e−6 / 1.15e−14 |
| $L_0$, merged Bernstein trial | 🟡 CPU variant | 🟡 Same triangle's absolute error in $h^2L_0$ fell from 8.04e−6 to 1.27e−6 | 🟢 Maple, CPU | 2.58e−6 / 1.05e−14 |

The research sweep covers 128 geometries × 7 kernels per precision. Each reported error is the worst over the two individual triangles and the directed square loop, across six stage-0 `drivenSquare` particle rows and all seven kernels. CUDA and solver verification are ⚪ pending for the research candidates. [Sweep procedure][sweep] · [Joint results][joint]

### Next experiments

| Term | Next calculation | Comparison that decides the result |
| --- | --- | --- |
| [Occupancy][mass] | Factor the difference of opposite edge fluxes before summing. | Short B7 triangle gives 116% FP32 error. Rounding the exact Maple edges and summing gives 0.276%. Recheck ordinary oblique intervals and polygon holes. |
| [Affine trace][affine] | Evaluate paired edges in one local coordinate system, then assemble $C$ with $\lambda$. | Check each off-diagonal against the direct bulk moment. Measure complete-operation cost. The triangle probe runs below 1 M interactions/s for Wendland6 and B7 in both precisions and for QuinticSpline in FP64. |
| [Direct Laplacian][lap] | Give Maple the tangent endpoints and height rounded by Warp to isolate coordinate error from integration error. | Compare against exact world inputs and the rounded-edge residual (at most 8.53e−8 for the short Wendland6 triangle). Benchmark the [Bernstein trial][bernstein] before adoption. |

For kernel degree $p$, the three centred or factored candidates use $O(p^2)$ work and $O(p)$ local storage per clipped layer. The merged Bernstein trial uses $O(p^3)$ work and $O(p^2)$ storage. Polygon occupancy currently takes the local occupied angle as input.

## Geometry and analytic complexity

| Geometry | Current implementation | Exact basis for ordinary moments | Additional difficulty |
| --- | --- | --- | --- |
| [2D triangles][edges] | 🟢 $G$ · 🟡 CPU terms above | Elementary clipped-edge integrals | General affine approach cutoff |
| [Directed 2D polygons][edges] | 🟢 $G$ · 🟡 Same probes | Same directed edges | Winding, holes and on-contour angles |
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
[joint]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-moment-iterations-20261201/README.md
[mass]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-moment-iterations-20261201/occupancy/README.md
[affine]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-moment-iterations-20261201/affine/README.md
[lap]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-moment-iterations-20261201/laplacian/README.md
[bernstein]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-moment-iterations-20261201/iterations/bernstein/README.md
[edges]: derivations/triangle-polygon-moments.md#straight-sided-moment-inventory
[discs]: derivations/disc-moments.md#status-by-term
[faces]: derivations/polyhedral-moments.md#status-by-term
[cylinders]: derivations/infinite-cylinder-endpoints.md
