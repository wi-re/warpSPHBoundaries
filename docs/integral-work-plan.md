# Integral work plan

Update the affected row when an experiment changes its status or next action. [Geometry milestones](../PLAN.md#geometry-milestones-for-the-warp-primal-sweep) · [Interaction contract](discretization-interface.md)

## Implementation status for 2D triangles and directed polygons

All specified integrals for the surveyed polynomial wall laws have elementary reductions on straight edges. Disabling wall shifting or projecting the proposed shift adds no powered-kernel integral. A projected shift still needs contact geometry. [Derivation by consumer](derivations/boundary-coupling-integrals.md) · [Straight-sided integral inventory][edges]

| Level | What exists today |
| --- | --- |
| Solver call | 🟢 The integrated gradient $G$ runs for both geometries in the read-only δ⁺ continuity calculation. Constant-contact pressure, its central reaction and contact pressure projection reuse $G$. Their solver calls and physical checks are pending. |
| Closed-element diagnostics | 🟢 Measured all 15 scalar components of the ordinary named requests ($G,\lambda,m_1,C,L_0,L_j,L_{jk},\mathrm{tr}L_{jk}$) and all three unweighted Hessian components. [308-cell matrix including viscosity](../results/planar-w6-final/matrix.png) · [Interactive notebook](../notebooks/triangle_polygon_fields.ipynb) |
| Accuracy screening | All 308 cells are below 0.1% of peak at the $513^2$ Maple probes. 🟡 On the finer $1025^2$ triangle grid, Wendland6 $L_{xy}$ reaches 0.1055% on CPU and 0.0925% on CUDA. [Measurements and throughput](validation.md#closed-planar-component-matrix) |
| Two-sided viscosity from nearby edges | 🟢 All 56 cells (projected $P_{xx},P_{xy},P_{yy}$ and scalar Morris, two shapes, seven kernels) fall below 0.1% of field peak at the Maple probes. Largest error 0.0323%, Wendland6 $P_{xy}$ on the oblique triangle. Nearby edges supply the compact flux and the occupied angular tensor at the query. [Matrix](../results/planar-w6-final/matrix.png) · [Local-row checks](validation.md#support-local-edge-and-face-rows) |
| Individual edge diagnostics | 🟡 [130-field report](../results/planar-moment-matrix/edge/edge-report-length-1-portable.html) across 18 kernel-dependent quantities and four geometry-only quantities. The updated [isolated normal–normal Laplacian field](../results/planar-w6-final/edge-nn-before-after.png) peaks at 0.0488% across CPU and CUDA. |
| Remaining impermeable-wall evaluators | ⚪ Additional geometry is specific to positive affine pressure, approach-only viscosity, directional coverage and prescribed surface traction (see below). |
| Deferred | Permeable loads, including polynomial bulk drag, tested loads, work and membrane flux. The ordinary moments shared with impermeable walls stay in the matrix. |

The numerical work tracked here supplies geometry evaluators. The main rewrite owns the request interface, capability checks, warpSPH callers and physical qualification. Its first pressure caller can use the existing $G$ independently of the higher-moment work. Projection still needs its contact weights and a consistent pressure action, source and diagonal. [Steps 11–15](../PLAN.md#order-of-work)

On the notebook’s 513 × 513 CUDA grid for the oblique-28 triangle, Wendland6 and the Green form of the first Laplacian moment in $x$, all 263,169 queries were finite in both precisions. The maximum absolute FP32–FP64 difference was 0.059% of the FP64 field peak. At that query Maple gave 0.592118 and FP32 gave 0.590907, a 0.20% local error. This measurement applies to that component and geometry. [Reproduction and controls](validation.md#interactive-triangle-and-polygon-fields)

## Single directed edge shared by 2D triangles and polygon loops

🟡 Each row has an elementary Warp baseline, a field plot and sampled Maple comparisons. The plots exercise representative components at unit support and edge length one. Solver qualification is a separate milestone.

| Edge family | What the baseline evaluates | What remains to check |
| --- | --- | --- |
| Occupancy and kernel traces | Occupancy deficit, scalar line integral and first tangential trace. The Wendland tangential trace uses its Bernstein form. | Grazing sign and the effect on the assembled density |
| Spatial moments | Tangential mass moment, scalar Morris term, second tangential moment of $K_1$, and scalar $W_{rr}$ moment | Higher polynomial material moments for permeable loads are deferred. |
| Direct Laplacian | Constant flux, first tangential moment and scalar quadratic trace for rigid rotation | Wendland6 grazing tails. The new trace has 0.104% sampled FP32 error relative to the edge field peak and 0.0887% at the largest discrepancy on the assembled oblique-triangle grid. The individual second moments are now measured on both closed geometries. [Trace fields and measurements](validation.md#quadratic-laplacian-trace-for-planar-rigid-rotation) |
| Angular moments | Tangential diagonal of projected viscosity and the radial Hessian contribution, including a half-plane approach cut | General affine approach cuts |
| Surface, cutoff and coverage | Exposed linear surface moment, tangential cutoff trace, area share, cone trace and half-disk area share | Select physical wall intervals for traction and include all positive-pressure chords on nonconvex polygons or polygons with holes. |

Across 95 fields on the unit-length grid, six exceed 0.05% of field peak in the FP32–FP64 comparison on each device. Five use Wendland6. The sixth is the Wendland4 weighted Laplacian at 0.0516%. The local Maple percentage displayed per field is taken at the sample with the largest absolute error.

[Interactive CPU and CUDA report](../results/straight-moments/inventory/edge-report-length-1-portable.html) · [Maple comparison and reproduction](validation.md#baseline-inventory-of-straight-edge-terms)

## Earlier assembled evaluations on triangles and directed polygon loops

🟢 Live implementation or completed check · 🟡 Research candidate or partial measurement · 🔴 Failed accuracy or rules check · ⚪ Pending

| Term | Implementation review | Measured error on triangles and directed polygon loops | `drivenSquare` CPU (FP32 / FP64) | `drivenSquare` CUDA (FP32 / FP64) |
| --- | --- | --- | ---: | ---: |
| Continuity gradient $G_j$ | 🟢 Live directed-edge evaluator | 🟢 Registered rate and gradient verified against Maple | [Per-case tolerance][continuity] | [Per-case tolerance][continuity] |
| [Occupancy $\lambda=I_0[W]$][occupancy] | 🔴 Forward recurrence fails grazing accuracy. Deflated diagnostic repeats the rejected remainder. | Wendland6 at `drivenSquare` query 13491 is $4.01\times10^{-8}$ in Maple. The elementary evaluator returns $2.17\times10^{-6}$ in CPU FP32 and $1.60\times10^{-6}$ in CUDA FP32. A standalone B7 grazing chord also gives the wrong FP32 sign. [Earlier rejected evaluator][mass] | 5.32e1 / 6.30e−8 | 3.88e1 / 7.85e−8 |
| [Affine trace $B_{ja}$][affine] | 🔴 Rejected runtime Jacobi fraction | The B7 below-knot $B_{yy}$ error fell from 51% to about $10^{-6}$ relative. The small B7 across-knot $B_{xx}$ still differs by $2.50\times10^{-3}$ relative on CUDA FP32 ($1.42\times10^{-16}$ absolute). The offset-cap Wendland2 $B_{yy}$ is about 122 times its reference. | 1.08e−5 / 1.60e−14 | 1.06e−5 / 1.35e−14 |
| Affine bulk $C=B+\lambda I$ | 🔴 Depends on rejected occupancy and trace | Separate FP32 rounding erases a small diagonal even with exact inputs. | 1.98e−5 / 7.11e−14 | 1.95e−5 / 1.04e−13 |
| [Direct bulk $C$ on complete chords][bulk] | 🔴 Rejected runtime fractions in slab and cap paths | Recovers the positive Wendland4 diagonal $3.15\times10^{-17}$. Across-knot $C_{xx}$ errors reach 447% on CPU (Wendland6) and 100% on CUDA (B7) in FP32. | Complete chords only | Complete chords only |
| [Direct Laplacian $L_0$][lap] | 🔴 Rejected runtime Jacobi fraction | Largest resolved FP32 relative error on the CPU sweep was 0.31% on a thin triangle. Absolute error in $h^2L_0$ was $2.88\times10^{-10}$ on that input. | 6.17e−7 / 1.90e−15 | 5.07e−7 / 1.76e−15 |

**Measurement scope.** The last two columns are maxima over six captured stage-0 `drivenSquare` queries, two triangles and the directed square loop per query, and seven kernels. The square sides are axis-aligned and the triangulation includes a diagonal. For occupancy, query 15059 has zero signal. Three queries have maxima below $9\times10^{-5}$ and two reach $0.031$ and $0.334$. The wider sweeps include oblique, rotated, translated and thin-strip inputs. The Laplacian data cover 155 geometries including the 21 chord strips. Maple evaluates the exact binary inputs at two working precisions. The independent review reproduced occupancy on CPU and Laplacian on CPU and CUDA. [Maple oracle checks][oracle] · [Per-geometry measurements][joint] · [Sweep procedure][sweep]

**Polygon scope.** The paired calculations use complete oriented loops. A polygon CSR entry supplies one edge. The [independent-edge control][independent] on the short B7 loop still loses the mixed affine component. Per-edge loads and fields need their own checks. Polygon occupancy takes the occupied angular fraction at the query as input.

**Acceptance.** The archived evaluators in red are rejected for porting. The earlier FP32 occupancy budget $\min(3\times10^{-5},10^{-3}|\lambda|+2\times10^{-16})$ was chosen for the experiment by the implementer. It has no user approval. The oblique-28 error used 82% of that budget and a rotated strip used 84%. The reported errors remain measurement evidence. Port review requires elementary endpoint formulas and the checks in the active plan, including the caller's physical output. [Step 14 acceptance](../PLAN.md#14-geometry-evaluators-behind-the-callers)

**Tracked numerical preparation.** The shared occupancy edge evaluator uses one degree-bounded recurrence and exact radial-tail polynomials for all seven kernels. The checker calls it on normalized intervals, triangles and directed polygon loops. The grazing failure prevents qualification. The affine tangential trace now lives in `fluxbridge/edges/`. The earlier inner-spline Laplacian diagnostic remains in `scripts/straight_moments/`. [Derivation][occupancy] · [Fragment scope and reproduction](validation.md#checking-the-ported-elementary-edge-fragments)

### Runtime evaluation and cost

These rows describe the rejected archived candidates.

| Candidate | Approximation and domain selection | Measured CUDA resources per thread |
| --- | --- | --- |
| Occupancy | Two 36-stage [angular fractions][angular-code] per nonzero endpoint per layer. The grazing branch $\lvert d\rvert\ge R/2$ keeps $v\le3/4$. The [opposing chord][paired-angle-code] uses two per layer. The [Euler path][paired-euler-code] repeats real and complex 24-stage fractions per subdivision. Its local step is $x\le1/4$. Wider outer intervals with $r_{\mathrm{lo}}\ge0.7$ in layer units and $x\le369/256$ use two or four pieces. | 242–255 registers, 2,904–6,792 B local |
| Affine trace | [12-stage Jacobi fraction][affine-jacobi] on centred intervals with $\eta\le4/5$. The paired path may subdivide to reach that domain. | 254–255 registers, 1,616–3,808 B local |
| Direct bulk on complete chords | [Finite angular continued fraction for a half-angle tangent $t\le1/4$ and complementary cap using the archived occupancy and affine primitives][bulk-code]. | 193–255 registers, 464–1,032 B local |
| Direct Laplacian | [12-stage Jacobi fraction][lap-jacobi] in the centred path with $\eta\le4/5$. The archived 36-stage beta helper is present in the source bundle. The measured Laplacian reaches its multiply-add helper only. | 255 registers, 2,744–6,456 B local |

The occupancy angular fraction approximates $\,{}_2F_1(1,a;a+b;v)$ for two elementary remainders. Its [termination bound][fraction-bound] applies inside the selected domain. The repeated approximations in these evaluators fail the elementary endpoint and shared bounded evaluation requirements. On 131,072 CUDA FP64 triangle queries, occupancy reached 0.362–2.35 M interactions/s on wide partial chords and 1.23–3.15 M/s on partial grazing chords. Repeated Euler contractions dominate the wide case. Cold FP32 CUDA compilation took about four minutes. The measured local storage is compiler-reported. [Repository rules](../AGENTS.md) · [Occupancy timings][mass] · [Affine and bulk timings][joint] · [Laplacian timings][lap-timings]

### Occupancy on the matched edge grid

The rejected deflated diagnostic applied eight half-angle reductions with a degree-16 polynomial at each step, for each of two normalized remainders per endpoint. For the positive sign the remainder is $\,{}_2F_1(1,19/2;21/2;x^2)/19$, the same function used by the rejected beta fraction at these parameters. The diagnostic supplied 23 coefficients per height from Maple, so its measurements cover only the final contraction. Runtime coefficient generation and throughput were unmeasured. The eight-term polynomial remains a grazing-limit enclosure diagnostic. [Archived grid and reproduction](validation.md#checking-the-grazing-cap-and-partial-chord)

| Wendland6, CUDA, one edge at length $8h$ | FP32 | FP64 |
| --- | ---: | ---: |
| Complete chords, maximum relative error | $6.13\times10^{-7}$ | $9.95\times10^{-16}$ |
| Partial chords, maximum absolute error | $2.24\times10^{-7}$ | $5.00\times10^{-16}$ |
| Partial chords with reference magnitude above $10^{-6}$, maximum relative error | 11.5% | $1.47\times10^{-10}$ |
| Partial chords, opposite sign among 410,692 nonzero references | 11,688 | 1,536 |
| Partial chords, computed zero among the same references | 9,316 | 1,072 |

These are diagnostic measurements. The last two `drivenSquare` columns in the term table report the earlier forward recurrence. The exact interval formula removes endpoint subtraction and still has a cancellation ratio of $7.75\times10^9$ on the partial $a=7/8$ control. A scaled backward recurrence also matches the Maple oracle when supplied with exact upper moments. The direct elementary formulas for those starting moments amplify relative angle error by up to $2.19\times10^{12}$ on the complete `drivenSquare` chord. Closing with the usual low-order seeds leaves the same angle coefficient as the direct interval formula, with a flux sensitivity of $4.01\times10^6$ on this chord. A stable occupancy evaluator remains open. [Direct interval](derivations/triangle-polygon-moments.md#direct-elementary-formula-for-the-clipped-interval) · [Backward recurrence](derivations/triangle-polygon-moments.md#backward-recurrence-in-the-radial-deficit)

### Next experiments

On six captured polygon queries, the CUDA FP32 maximum raw summation-density error was 0.293 ppm of rest density for the configured Wendland4 kernel and 1.56 ppm for Wendland6, assuming $\rho_b=\rho_0$. Using the archived FP64 evaluation and rounding its output to FP32 gave 0.00757 and 0.00458 ppm respectively. The direct Wendland6 interval residual gave 0.651 ppm with FP32 contractions and high-precision Appell seeds. It retained the sign of the short rim flux, at the cost of up to 27 complex special functions per side. Ideal two-word arithmetic also loses relative accuracy on sufficiently short chords. These are raw closure diagnostics. Mixed-precision Warp throughput and time-integrated physical effects remain unmeasured. [Method and outputs](validation.md#occupancy-precision-and-density-scale)

| Term | Next calculation | Deciding case |
| --- | --- | --- |
| Occupancy | Keep the elementary baseline and measure the density impact before investing in a grazing residual. | Match the resolved single-edge signal at `drivenSquare` query 13491 and check the same full-domain grids, including short partial chords and spline knots. |
| Affine trace and bulk | Verify elementary endpoint formulas and the small diagonal before assessing a replacement. | Across-knot strip and the offset cap whose FP32 normal trace is 122 times its Wendland2 reference. |
| Direct Laplacian | Straight edges are implemented ([first target](#direct-laplacian-for-the-first-target)). Measure the viscous output through the step 13 caller; connect the measured disc term in the separate interface work. | `obstaclePair` wall viscosity. |

### Direct Laplacian for the first target

The decided wall viscosity for `obstaclePair` needs only $L_0$
([contract](discretization-interface.md#δ-wall-dependencies)). State on
2 December 2026:

- **Straight edges: implemented, not yet called by a solver.**
  `kernel_laplacian` assembles the edge flux
  [`laplacian_flux`](../src/warpSPHBoundaries/fluxbridge/edges/laplacian.py),
  $d_e\int W_r/r\,d\ell$, for a triangle (three signed edges,
  orientation-corrected) and for a directed edge, for all seven kernels.
  `require_terms` rejects an `L_0` request on discs at setup.
- **Registered check.** `tests/test_wall_laplacian.py` compares $L_0$ with
  Maple (`maple/54_wall_laplacian.mpl`) on the boundary adjacencies and
  states of real δ⁺ stages: triangle and directed-edge bodies in `openFlow`,
  `movingObstacle` and `obstaclePair`, with all seven kernels. Accuracy is
  judged on the viscous output once the step 13 caller exists.
- **Known weak spot.** In FP32, chords that only graze the support lose
  their relative accuracy (absolute error about $10^{-4}$ of the
  unit-support scale, sometimes with the wrong sign), as for the $G$ trace.
  FP64 holds. Revisit only if the viscous output points here.
  [Chord values](../results/wall-laplacian/grazing-warp.txt)
- **Throughput.** On the channel workloads of
  `scripts/bench_continuity_wall.py --term laplacian` (Wendland4, $L_0$
  contracted with the velocity), the CUDA large-batch rates are:

  | Precision | Triangles | Directed edges |
  | --- | ---: | ---: |
  | FP32 | 830–1050 M interactions/s | 540–1030 M interactions/s |
  | FP64 | 74–81 M interactions/s | 143–183 M interactions/s |

  These match the live continuity operation measured in the same run.
  [Benchmark log](../results/wall-laplacian/bench-cuda.log)
- **Disc $L_0$ still needs a frontend implementation.** The three Wendlands
  and all four splines now have factored gradient and Laplacian diagnostics.
  All seven passed the normalized sign, magnitude and tangency checks on CPU
  and CUDA in both precisions. [Fields, Maple comparisons and timings](../results/disc-moments/disc-fields.html)

## Geometry and analytic complexity

The exact basis column describes integration in real arithmetic. For the 2D occupancy, affine and Laplacian terms it means a finite combination of algebraic operations and elementary endpoint functions after clipping at kernel knots. Finite-precision stability and rules compliance are tracked in the implementation table above. [Elementary straight-edge primitives][elementary-edges]

| Geometry | Current implementation | Exact basis for ordinary moments | Additional difficulty |
| --- | --- | --- | --- |
| [2D triangles][edges] | 🟢 Read-only continuity $G$ · 🟡 Closed-element diagnostics above | Elementary clipped-edge integrals | General affine approach cutoff |
| [Directed 2D polygons][edges] | 🟢 Read-only continuity $G$ · 🟡 Simple-loop diagnostics above | Same directed edges | Winding, holes and on-contour angles |
| [2D discs][discs] | 🟢 Model $G$ for $R/h\ge2$ · 🟡 [41-component numerical inventory](../results/disc-inventory/disc-inventory.html) on seven kernels. The ten volume rows measure one requested scalar each. Quadratic Laplacian diagonals and trace reach 0.00553% of peak across both devices. [Trace field](../results/disc-inventory/disc-quadratic-laplacian-trace-Wendland6.html) Flux, tensor and surface costs are combined diagnostics. | $F,E$ and finite algebra. The tensor evaluator uses repeated-argument $R_D$ for two elementary residuals. | Wendland4 and Wendland6 use a factored tensor contraction. The largest sampled CUDA FP32 tensor error is now B7 radial Hessian $xx$ at 0.0316% of peak. General affine approach cuts and solver qualification remain open. [Domains and checks](validation.md#disc-equivalents-of-the-straight-edge-inventory) |
| [3D tetrahedra][faces] | 🟡 Ordinary moments $\lambda,G,m_1,C,L_0,L_j,L_{jk}$ and the quadratic trace measured on seven kernels for one tetrahedron and a four-tetrahedron subdivision. [Support-local solid matrix](../results/polyhedral-accuracy/tet-local-moments.html) | Finite elementary edge and face integrals. The closed-solid diagnostic visits four faces per tetrahedron. | Wendland6 $L_{xz}$ reaches 0.1250% of the ordinary-height peak on CUDA and 0.1524% on CPU for both tet representations. Shared internal faces now cancel to accumulation roundoff. [Maple and timing results](validation.md#support-local-edge-and-face-rows) · Separate 3D projected viscosity requires a dilogarithm. |
| [Oriented 3D triangle meshes][faces] | 🟡 Same ordinary matrix on an outward-wound tetrahedral skin. A separate cubical-skin control compares twelve triangles with six tetrahedra. [Closed-geometry controls](validation.md#independent-controls-for-closed-geometries) | Compact flux uses only support-intersecting faces. The nearest oriented feature supplies sidedness and incident faces give the occupied solid angle at contact. [Local-row checks](validation.md#support-local-edge-and-face-rows) | The largest sampled CUDA error is 0.1257% of ordinary peak in coplanar Wendland6 $L_{yz}$. A surface-only interaction with no candidate contributes zero. Physical loads and open surfaces remain outside these measurements. |
| [Infinite cylinders][cylinders] | 🟡 [Numerical inventory](../results/cylinder-moments/cylinder-inventory.html) for unweighted support volume, side area and integrated outward normal at general offsets. On-axis occupancy and direct Laplacian measured for all seven kernels. [Whole-ring Wendland2 gradient](../results/cylinder-gradient/cylinder-gradient.html) runs from geometry alone and has a small signed grazing residual. | Complete elliptics for the geometric rows; a divided Carlson pole and logarithmic period for the whole-ring gradient. Axial terms are elementary. | The [clipped Wendland2 gradient](derivations/cylinder-gradient-appell.md) reduces to one bounded shifted $F_3$. Geometry and final scaling are measured with that value supplied offline. Its Warp evaluator, other off-axis weighted moments, caps and oblique cuts remain open. [Validation](validation.md#infinite-cylinder-inventory) |
| [Solid capped cylinders](derivations/capped-cylinder-and-one-sided-moments.md) | 🟡 [Warp fields, rates and reference values](../results/capped-cylinder/capped-cylinder-capabilities.html). Coaxial bulk, sectors and axial strain; offset surface geometry and [constant-stress torque](derivations/capped-cylinder-stress.md), axial and mixed bulk moments, parallel/perpendicular pressure traces, support and axial cone volume. [Three ungated Wendland2 finite-solid integrals](#ungated-wendland2-finite-solid-integrals) have standalone evaluators with partial coverage. | [All 66 independent ungated bulk integrals](derivations/capped-flux-euler-export.md) at the mixed off-axis reference geometry. [Weighted side and cap references](derivations/capped-cylinder-surface.md#kernel-weighted-polynomial-fields-on-the-physical-surface) include quadratic spatial tests. Aligned pressure and approach have full [offset reference vectors](derivations/capped-cylinder-axial-restrictions.md). General tilted material cuts retain an azimuth integral. | The cap-clipped logarithmic period still has gaps at regular cap heights. Other profiles and general weighted bulk assembly remain open. [Domains and checks](validation.md#solid-capped-cylinder-capability-report) |

### Ungated Wendland2 finite-solid integrals

The standalone Warp evaluator computes the occupancy $\lambda$, transverse
query gradient $hG_x$ and direct Laplacian $h^2L_0$ at unit support. Positive
$X$ points toward the cylinder axis. Occupancy uses the support-intersection
volume and the residual flux on the side and both caps. The transverse
gradient uses the side alone. The Laplacian uses the flux of $\nabla W$ on
the side and caps. These are internal numerical operators. Capped-cylinder
consumer qualification remains open. [Warp evaluator](../scripts/cylinder_moments/capped_wendland2.py) · [Radial flux](derivations/capped-ungated-radial-flux.md) · [Side-period derivation](derivations/capped-cylinder-side-period.md)

The meridional chart shows dense Warp outputs and sparse signed Maple checks
at the same representable inputs. The [cap-clipped logarithmic period](derivations/capped-cylinder-bulk.md#standalone-warp-evaluator-for-the-cap-and-mixed-arc)
still returns NaN at regular cap heights. For every term, 2,053 of 4,899
support-intersecting chart cells are finite in FP32 and 2,041 in FP64 on both
devices. The report shows missing coverage separately from finite errors.
At 1,048,576 CUDA interactions, the attempted rates for occupancy, gradient
and Laplacian are 117, 264 and 151 million/s in FP32 and 5.30, 12.11 and 6.04
million/s in FP64. The batch returned finite values for 38.75% and 38.48%
of interactions respectively. A second workload repeats the same 1,536
chart inputs across both precisions, selected for finite results and
physical bounds on occupancy and gradient. Its respective rates are
137, 350 and 164 million/s in FP32 and 5.13, 11.25 and 5.83 million/s in FP64.
[Fields and throughput](../results/capped-cylinder/capped-cylinder-capabilities.html) · [Maple controls](../maple/capped_wendland2_reference.mpl) · [Measurement driver](../scripts/check_capped_wendland2.py)

Finite results also fail some large-radius controls. At $R/h=8$,
$d/h=8.25$ with both caps at support endpoints, CPU FP32 occupancy is
$-13.06$ against $0.16838$ from Maple. At $R/h=128$, $d/h=128.25$ on
the same signed cap interval, CPU FP64 occupancy is $-26.42$ against
$0.17216$. The report gives the gradient and Laplacian controls on those
same inputs. The geometry-only evaluator still fails these controls.
A [physical-arc formulation](derivations/capped-cylinder-side-period.md#log-moments-on-the-intersecting-arc)
has a radius-independent sensitivity bound. With four rounded Maple
moments supplied, all three Warp contractions stay below 0.002% of
their sampled peaks over 24 controls on CPU and CUDA in FP32.
Maple reduces those moments to one bounded logarithmic integral per cap
prefix and ordinary elliptic corrections. Their geometry-only Warp
evaluation remains open. [Radius sweep](../results/capped-weighted-side/occupancy-by-radius.png)

## Which operations integrate only part of an element?

Ordinary mirror viscosity integrates the whole solid within the particle support, $S=E\cap B_h(x_i)$. Kernel support clipping is already included. The registered `openFlow` case defaults to δ-SPH artificial viscosity with the approach switch off. Under the decided artificial-viscosity mirror closure its wall acceleration needs $L_0$ on $S$. All seven kernels have numerical evaluators for $L_0$ on 2D triangles, polygon loops and discs, and on 3D tetrahedra and closed oriented triangle meshes. The public Laplacian accepts the first two geometries. The δ-SPH, IISPH and DFSPH diffusion calls still use particle adjacency. ACSPH selects two-sided Monaghan–Gingold viscosity, a separate projected law when integrated literally. [Case defaults](../../warpSPH/src/warpSPH/cases/boundaries/channelFlow.py) · [Diffusion selection](../../warpSPH/src/warpSPH/modules/deltaSPH/velocityDissipation.py) · [ACSPH viscosity](../../warpSPH/src/warpSPH/modules/artificialCompressible/residual.py) · [Mirror closure](discretization-interface.md#δ-wall-dependencies)

For a Morris mirror force the scalar is $I_0[K_1]$, with $K_1=-W_r/r$. A literal Monaghan–Gingold projected force needs the angular tensor. The planar closed-loop diagnostic now measures that projected tensor independently and checks $P_{xx}+P_{yy}=-I_0[K_1]$. [Viscosity moments](derivations/boundary-coupling-integrals.md#summary-of-the-core-moment-integrals)

| Optional operation | Portion of the geometry it uses |
| --- | --- |
| Pointwise positive affine pressure | Keep the part of $S$ with $p(s)>0$. Where the pressure changes sign, $p=0$ creates a straight cut across the solid. A nonconvex polygon or a hole can split that cut into several intervals. With one constant contact pressure the sign decision applies to the whole interaction. |
| Approach-only projected viscosity | Keep points with $(v_i-u_b(s))\cdot(x_i-s)<0$. A stationary or rigid wall gives a half-plane cut through the query. An affine velocity field with strain can give a curved cut. Two-sided viscosity uses all of $S$. |
| Directional coverage | Count only the area of $S$ inside the requested angular wedge. |
| Prescribed wall traction and torque | Integrate along the physical wall within support. For a triangulated square the four outer sides carry surface load and the shared diagonal is interior. The segment moments already accept a supplied interval. Identifying which sides or portions carry the load is the remaining geometry work. |

[Exact equations, index ranges and deferred shifting terms](derivations/boundary-coupling-integrals.md#summary-of-the-core-moment-integrals)

[continuity]: discretization-interface.md
[sweep]: validation.md#sweeping-straight-sided-moment-candidates
[oracle]: ../maple/32_moment_reference.mpl
[joint]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-chord-moments-20261201/README.md
[occupancy]: derivations/triangle-polygon-moments.md#positive-radial-tails
[mass]: ../../warpSPHDevelopment/curvatureBoundaries/results/occupancy-accuracy-20261201/README.md
[angular-code]: ../../warpSPHDevelopment/curvatureBoundaries/results/occupancy-accuracy-20261201/occupancy/angular.py
[paired-angle-code]: ../../warpSPHDevelopment/curvatureBoundaries/results/occupancy-accuracy-20261201/occupancy/paired_angular.py
[paired-euler-code]: ../../warpSPHDevelopment/curvatureBoundaries/results/occupancy-accuracy-20261201/occupancy/paired_euler.py
[fraction-bound]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-moment-iterations-20261201/occupancy/README.md#bounds-on-numerical-evaluation-of-the-elementary-remainders
[affine]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-chord-moments-20261201/affine/README.md
[affine-jacobi]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-chord-moments-20261201/affine/jacobi.py
[bulk]: derivations/triangle-polygon-moments.md#direct-bulk-tensor-on-complete-chords
[bulk-code]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-chord-moments-20261201/bulk/bulk_chord.py
[lap]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-flux-differences-20261201/laplacian/README.md
[lap-jacobi]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-flux-differences-20261201/laplacian/centered_pair.py
[lap-timings]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-flux-differences-20261201/README.md#throughput-and-resources
[independent]: ../../warpSPHDevelopment/curvatureBoundaries/results/straight-flux-differences-20261201/controls/affine/README.md
[edges]: derivations/triangle-polygon-moments.md#straight-sided-moment-inventory
[elementary-edges]: derivations/triangle-polygon-moments.md#what-the-line-primitive-actually-integrates
[discs]: derivations/disc-moments.md#status-by-term
[faces]: derivations/polyhedral-moments.md#status-by-term
[cylinders]: derivations/infinite-cylinder-endpoints.md
