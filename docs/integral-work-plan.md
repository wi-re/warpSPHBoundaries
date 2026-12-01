# Integral terms across boundary geometries

Use this document to coordinate parallel derivation and numerical work within the milestones in [PLAN.md](../PLAN.md#geometry-milestones-for-the-warp-primal-sweep). The current work is CPU FP32/FP64 numerical preparation for 2D triangles and directed polygons. Solver integration, GPU qualification and the order of geometry reviews follow the main plan. [Interaction contract](discretization-interface.md)

## Term families and dependencies

Write $y=s-x_i$, $r=|y|$ and $I_\alpha[f]=\int_S y^\alpha f(r)\,dV$. The index $\alpha=0$ supplies constant contact. Increasing the field, test or torque-lever degree selects additional polynomial moments of the same family. The scalar kernel, integration measure and any domain clipping determine which new primitive is needed. [Exact coupling inventory and index ranges](derivations/boundary-coupling-integrals.md#summary-of-the-core-moment-integrals)

| Terms to track | Consumer and numerical dependency |
| --- | --- |
| $\lambda=I_0[W]$, $I_\alpha[W]$ | Occupancy, linear fields, tested loads and bulk permeable drag. Advance the weighted mass moments after the constant mass and its signed contour sum are understood. |
| $G_j=I_{e_j}[K_1]$, $C_{ja}=I_{e_j+e_a}[K_1]$, $K_1=-W_r/r$ | Constant pressure, continuity and projection use $G$. Affine coupling uses $C$. The straight-edge evaluation of $C$ needs both $B$ and $\lambda$. Check the two contributions and the assembled tensor. |
| $L_\alpha=I_\alpha[W_{rr}]-(d-1)I_\alpha[K_1]$ | Begin viscosity with the direct $L_0$. In the bulk basis $W_{rr}$ is an additional profile. An equivalent flux can compute $L_0$ directly. Unregularized Morris uses $I_\alpha[K_1]$. |
| Angular moments of $W_r/r$ and $W_{rr}$ | Projected viscosity can request one angular term on its own. The combined Hessian can have a simpler primitive than its two independent angular parts. |
| Active pressure or approach region, support and directional coverage | Clipping adds endpoints, faces or conic intersections. Track the moving-interface integral separately. |
| Surface load, torque and prescribed membrane flux | These use the exposed boundary measure. Geometry, field/test degree and lever determine the surface moments. Integrated wall shifting remains deferred in the coupling inventory. |

## Geometry and analytic complexity

| Geometry | Unrestricted mass, gradient, viscosity and field moments | Additional complexity and current scope |
| --- | --- | --- |
| 2D triangles | Finite sums of elementary straight-edge integrals. Each support knot clips at most one interval per edge. | Continuity gradient is live. The three research terms below are measured standalone. The derived general affine approach cutoff needs stable interval handling. [Triangle reductions](derivations/triangle-polygon-moments.md#straight-sided-moment-inventory) |
| Directed 2D polygons | Same local edge integrals as triangles, summed over the oriented contour. | Continuity gradient is live. Winding, holes and occupied angle matter for mass. Test per-edge, per-loop and assembled results. [Edge reuse and its limits](derivations/triangle-polygon-moments.md#5-limits-that-affect-reuse) |
| 2D discs | Elementary arc terms plus up to two incomplete elliptic values $F,E$, obtainable from Carlson $R_F,R_D$. | The live gradient uses the approved tube model on its stated domain. The exact backend needs conditioning and cost checks near arc endpoints. [Disc term inventory](derivations/disc-moments.md#status-by-term) |
| 3D tetrahedra | Closed polyhedron to oriented planar faces to elementary edge terms for the ordinary moments and assembled Hessian. | Separate angular tensors can introduce a dilogarithm. General affine approach clipping adds a quadric with an open shared basis. [Polyhedral reductions](derivations/polyhedral-moments.md#status-by-term) |
| Oriented 3D triangle meshes | Same planar-face evaluator and ordinary elementary basis, applicable to planar hexahedral and polygonal faces. | Oriented surface contributions, winding and exposed-face loads have different assembly from a sum of tetrahedral volumes. Numerical backend work is pending for both. [Sidedness and winding](derivations/polyhedral-moments.md#local-sidedness-and-solid-winding) |
| Infinite cylinders | Generic off-axis ungated moments use complete elliptics as needed and one real Appell $F_3$ value per knot. On-axis ungated terms are elementary. | Separate angular tensors can require two more $F_3$ values. Stable bounded-cost evaluation is open. Caps and oblique cuts change the endpoints. [Cylinder endpoint basis](derivations/infinite-cylinder-endpoints.md) |

## Current parallel numerical work

Each worker updates its term subsection in a focused commit when an iteration changes the evidence or the next calculation. Record the geometry, exact reduction, measured precision, unresolved counterexample and next experiment. Keep source snapshots, full error tables and rejected trials in the external evidence archive. Compare each candidate against independent Maple on the same rounded world inputs, with the query at the origin and unit support in the reference. Preserve exact profiles and geometry throughout. [Sweep and adapter instructions](validation.md#sweeping-straight-sided-moment-candidates)

### Direct Laplacian

For constant fields, $L[1]=\int_S\Delta W\,dA$ is the sum of the signed
edge fluxes on area triangles and directed polygon loops, including holes.
The Warp CPU candidate uses Core's scalar type and normalization for all
seven kernel profiles. The interval-centered chart factors out the deficit
on the clipped interval. For maximum kernel degree $p$, the finite moment
contraction costs $O(p^2)$ per clipped layer with $O(p)$ interaction-local
storage and one fixed 12-level continued fraction for the elementary atanh
remainder. Wider intervals use the linear-cost line recurrence.

The frozen candidate was checked against 896 independent Maple terms per
precision, including six registered `drivenSquare` rows at `nx=128`.
Maximum registered relative errors were $4.48\times10^{-6}$ in FP32 and
$1.15\times10^{-14}$ in FP64. Literal elementary evaluation of the remainder
failed at grazing, including FP32 NaNs. The bounded evaluator recovered
both full grazing chords and the partially clipped registered corner.

The merged Wendland Bernstein numerator reduced FP32 normalized absolute
error on the synthetic Wendland6 short triangle from $8.04\times10^{-6}$ to
$1.27\times10^{-6}$. The larger individual edge error fell from
$1.00\times10^{-5}$ to $8.40\times10^{-7}$. Summing independently rounded
Maple edges in all six orders gives $7.71\times10^{-8}$ to $8.53\times10^{-8}$
error. Changing the moment basis without merging the radial factor
increased the triangle error to $1.69\times10^{-5}$. The merged trial's
full-corpus FP32 normalized absolute maximum was $3.29\times10^{-5}$ and its
registered relative maximum was $2.58\times10^{-6}$.
[Comparison and Maple proofs](../../warpSPHDevelopment/curvatureBoundaries/results/straight-moment-iterations-20261201/iterations/bernstein/README.md)

The merged beta-weight moment table costs $O(p^3)$ work and $O(p^2)$ local
storage with the shared terminal evaluation. Compare its CPU and CUDA
cost with the centered recurrence on matched workloads before adopting
the table. To locate the residual edge error, give Maple the same
representable tangent endpoints and height as the Warp edge calculation,
then compare with the exact world-input reference and the separately
rounded edge sum. Solver assembly remains open.
[Frozen centered candidate and rounded-edge control](../../warpSPHDevelopment/curvatureBoundaries/results/straight-moment-iterations-20261201/laplacian/README.md)

### Affine boundary trace

For triangles and directed polygon loops, the dimensionless boundary term
$B_{ja}=-\int_{\partial S} y_a W n_j\,d\ell$ combines with independently
evaluated occupancy through $C_{ja}=B_{ja}+\delta_{ja}\lambda$. The Warp
CPU candidate preserves triangle orientation and polygon loop winding.
It retains the finite tangential endpoint contraction and evaluates the
transverse trace in the interval-centered rational chart. A shared
12-level Jacobi continued fraction evaluates the elementary remainder.
For kernel degree $p$ the common-denominator contraction costs $O(p^2)$
with $O(p)$ interaction-local storage. Wider spans use the live line
recurrence.

Independent Maple sweeps cover all seven kernels in FP32 and FP64,
including six stage-0 `drivenSquare` rows. The centered chart recovers
the original grazing trace. The worst registered relative errors in
$B$ were $1.08\times10^{-5}$ and $1.87\times10^{-14}$ in FP32 and FP64,
respectively. With the frozen occupancy candidate, the assembled $C$
errors were $1.98\times10^{-5}$ and $7.11\times10^{-14}$.
[Joint FP32 sweep](../../warpSPHDevelopment/curvatureBoundaries/results/straight-moment-iterations-20261201/common/joint32.csv)
· [Joint FP64 sweep](../../warpSPHDevelopment/curvatureBoundaries/results/straight-moment-iterations-20261201/common/joint64.csv)

The extreme offset cap still leaves a spurious FP32 subnormal. For the
synthetic short edge with B7, rounding each Maple edge before summation
already loses the off-diagonal signal in FP32. Warmed standalone triangle
rates fall below one million interactions per second for Wendland6 and
B7 in both precisions and for QuinticSpline in FP64. The live recurrence
control is appreciably faster on the same batch.

Test a factored difference of the paired edge fluxes in a shared local
chart against both the exact tensor and the independently rounded edges.
Check whether the change also improves resolved ordinary components.
Evaluate complete-action throughput, CUDA register use, and local
memory before selecting the chart or the experimental scale.
[Frozen candidate, Maple checks and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/straight-moment-iterations-20261201/affine/README.md)

### Occupancy

For area triangles and directed polygon loops, the dimensionless
$\lambda=\int_S W\,dA$ is the occupied-angle fraction minus the
oriented compact edge flux. A triangle supplies the fraction from its
geometry. A polygon requires winding off the contour and the local
occupied angle on it, including holes. The Warp CPU probe accepts
that value as an input. The same-side Euler interval reduction factors
out the deficit before integration. Maple verifies its finite rational
contraction and the alternative finite angular reduction. The Euler
contraction costs $O(p^2)$ for kernel degree $p$ after collecting the
profile, with $O(p)$ local storage and two fixed-depth evaluations of
elementary remainders. The remainder evaluations have separate
exact-arithmetic termination bounds. Those bounds exclude cancellation
and floating-point rounding in the assembled result.

The 896 independent Maple comparisons per precision include all seven
kernels and six stage-0 drivenSquare rows at nx=128. Maximum registered
relative errors were $2.09\times10^{-5}$ in FP32 and $7.12\times10^{-14}$
in FP64. For the partly clipped drivenSquare corner at row 14866, the
errors were at most $1.75\times10^{-7}$ and $1.08\times10^{-15}$,
respectively. The same-side interval reduction recovered the corner
signal that was lost by subtracting angular endpoint primitives. The
mixed evaluator rounded the full grazing C6 cap to its expected FP32
subnormal.

General qualification remains open. The synthetic short-edge B7
triangle returned a negative FP32 mass. Rounding and summing the
exact Maple edge fluxes gave 0.276% relative error, compared with
116% in the numerical evaluator. The closed inner-polynomial trial
restored the sign and reduced that error to 32.6%, while increasing
the error on a resolved C6 polygon and on the registered sweep.
Next, evaluate the difference of nearly coincident, oppositely
oriented fluxes directly in a shared local chart and compare against
both the independently rounded flux sum and the exact area integral.
Measure individual edge errors on resolved oblique intervals as well.
Filled-side classification, CUDA and full-action costs remain open.
[Frozen candidate, Maple checks and measurements](../../warpSPHDevelopment/curvatureBoundaries/results/straight-moment-iterations-20261201/occupancy/README.md)
