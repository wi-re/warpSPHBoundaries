# Integral work plan

Update the affected row when an experiment changes its status or next action. [Geometry milestones](../PLAN.md#geometry-milestones-for-the-warp-primal-sweep) · [Interaction contract](discretization-interface.md)

## Implementation status for 2D triangles and directed polygons

All specified integrals for the surveyed polynomial wall laws have elementary reductions on straight edges. Disabling wall shifting or projecting the proposed shift adds no powered-kernel integral. A projected shift still needs contact geometry. [Derivation by consumer](derivations/boundary-coupling-integrals.md) · [Straight-sided integral inventory][edges]

| Level | What exists today |
| --- | --- |
| Solver call | 🟢 The integrated gradient $G$ runs for both geometries in the read-only δ⁺ continuity calculation. Constant-contact pressure, its central reaction and contact pressure projection reuse $G$. Their solver calls and physical checks are pending. |
| Closed-element diagnostics | 🟡 The [interactive notebook](../notebooks/triangle_polygon_fields.ipynb) assembles occupancy, both gradient components, the direct Laplacian and its two first spatial moments on a triangle or simple polygon loop. It compares radial moments and Green’s identity for the first Laplacian moments. |
| Individual edge diagnostics | 🟡 The 95 plotted fields cover 13 representative quantities on seven kernels plus four geometry-only quantities. The family table below identifies the components and domains exercised. |
| Remaining evaluator work | ⚪ Complete and check the requested tensor components and higher moments for affine fields, viscous torque and polynomial permeable loads. Restricted laws also need active and exposed intervals, including new cut edges, hole boundaries and the general affine approach cut. |

The numerical work tracked here supplies geometry evaluators. The main rewrite owns the request interface, capability checks, warpSPH callers and physical qualification. Its first pressure caller can use the existing $G$ independently of the higher-moment work. Projection still needs its contact weights and a consistent pressure action, source and diagonal. [Steps 11–15](../PLAN.md#order-of-work)

On the notebook’s 513 × 513 CUDA grid for the oblique-28 triangle, Wendland6 and the Green form of the first Laplacian moment in $x$, all 263,169 queries were finite in both precisions. The maximum absolute FP32–FP64 difference was 0.059% of the FP64 field peak. At that query Maple gave 0.592118 and FP32 gave 0.590907, a 0.20% local error. This measurement applies to that component and geometry. [Reproduction and controls](validation.md#interactive-triangle-and-polygon-fields)

## Single directed edge shared by 2D triangles and polygon loops

🟡 Each row has an elementary Warp baseline, a field plot and sampled Maple comparisons. The plots exercise representative components at unit support and edge length one. Solver qualification is a separate milestone.

| Edge family | What the baseline evaluates | What remains to check |
| --- | --- | --- |
| Occupancy and kernel traces | Occupancy deficit, scalar line integral and first tangential trace. The Wendland tangential trace uses its Bernstein form. | Grazing sign and the effect on the assembled density |
| Spatial moments | Tangential mass moment, scalar Morris term, second tangential moment of $K_1$, and scalar $W_{rr}$ moment | Other tensor components, rotated assembly and field contractions |
| Direct Laplacian | Constant flux and first tangential moment | Weighted Wendland6 has the largest grid disagreement, 0.596% of its field peak |
| Angular moments | Tangential diagonal of projected viscosity and the radial Hessian contribution, including a half-plane approach cut | Complete tensor and general affine approach cuts |
| Surface, cutoff and coverage | Exposed linear surface moment, tangential cutoff trace, area share, cone trace and half-disk area share | Exposed-interval selection, winding and contributions from new cut edges |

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
| Direct Laplacian | Straight edges are implemented and checked; FP32 grazing chords lose relative accuracy ([first target](#direct-laplacian-for-the-first-target)). Measure the viscous output through the step 13 caller; derive a disc term separately. | `obstaclePair` wall viscosity, then the thin Wendland4 triangle and directed-edge polygon. |

### Direct Laplacian for the first target

The decided wall viscosity for `obstaclePair` needs only $L_0$
([contract](discretization-interface.md#δ-wall-dependencies)). State on
2 December 2026:

- **Straight edges: implemented, not yet called by a solver.**
  `kernel_laplacian` assembles the edge flux
  [`laplacian_flux`](../src/warpSPHBoundaries/fluxbridge/edges/laplacian.py),
  $d_e\int W_r/r\,d\ell$, for a triangle (three signed edges,
  orientation-corrected) and for a directed edge, for all seven kernels.
  `require_kernel_laplacian` rejects discs at setup.
- **Registered check.** `tests/test_wall_laplacian.py` evaluates $L_0$ on
  the boundary adjacencies and states of real δ⁺ stages: triangle and
  directed-edge bodies in `openFlow`, `movingObstacle` and `obstaclePair`,
  with all seven kernels on the first stage. Maple forms each value from
  the separate area moments $I_0[W_{rr}]$ and $I_0[K_1]$
  (`maple/54_wall_laplacian.mpl`). The check passes on CPU and CUDA in FP32
  and FP64, at 2.5% or less of a rounding-model tolerance. That tolerance
  is about 3% of $C/h^2$ for Wendland6 in FP32, so FP64 is the run that
  separates formula errors.
- **Grazing chords.** Wendland6 at $d=7/8$ over the complete chord is the
  case the derivation flagged. The other chords below extend it to the same
  failure:

  | Chord (support units) | FP64 relative error | FP32 result |
  | --- | --- | --- |
  | $d=7/8$, complete | $1.4\times10^{-9}$ | 120% relative error, $6.5\times10^{-5}$ absolute |
  | $d=63/64$, complete | $5\times10^{-3}$ | $-1.1\times10^{-4}$ against exact $-1.3\times10^{-11}$ |
  | $d=1/2$, from $s=443/512$ to the rim | only roundoff-level absolute accuracy (exact value $-1.8\times10^{-24}$) | $2.4\times10^{-10}$, wrong sign |

  Wendland4 and B7 lose their FP32 relative accuracy on the same chords. So
  the deficit form does not avoid the grazing cancellation. FP32 errors stay
  within about $10^{-4}$ of the unit-support scale, matching the inventory
  grid's 0.022% of peak. This is the behaviour of the live $G$ trace and of
  the occupancy evaluator rejected above. The physical consequence is
  decided by the viscous output of the step 13 caller on `obstaclePair`.
  [Inputs and outputs](../results/wall-laplacian/grazing-warp.txt)
- **Throughput.** On the channel workloads of
  `scripts/bench_continuity_wall.py --term laplacian` (Wendland4, $L_0$
  contracted with the velocity), the CUDA large-batch rates are:

  | Precision | Triangles | Directed edges |
  | --- | ---: | ---: |
  | FP32 | 830–1050 M interactions/s | 540–1030 M interactions/s |
  | FP64 | 74–81 M interactions/s | 143–183 M interactions/s |

  These match the live continuity operation measured in the same run.
  [Benchmark log](../results/wall-laplacian/bench-cuda.log)
- **Discs: derivation work, separate.** The exact reduction is elliptic
  ([disc moments](derivations/disc-moments.md#status-by-term)) and has no
  evaluator. The live tube-map placeholder covers only $G$. Both obstacle
  layouts of `obstaclePair` contain a circle.

## Geometry and analytic complexity

The exact basis column describes integration in real arithmetic. For the 2D occupancy, affine and Laplacian terms it means a finite combination of algebraic operations and elementary endpoint functions after clipping at kernel knots. Finite-precision stability and rules compliance are tracked in the implementation table above. [Elementary straight-edge primitives][elementary-edges]

| Geometry | Current implementation | Exact basis for ordinary moments | Additional difficulty |
| --- | --- | --- | --- |
| [2D triangles][edges] | 🟢 Read-only continuity $G$ · 🟡 Closed-element diagnostics above | Elementary clipped-edge integrals | General affine approach cutoff |
| [Directed 2D polygons][edges] | 🟢 Read-only continuity $G$ · 🟡 Simple-loop diagnostics above | Same directed edges | Winding, holes and on-contour angles |
| [2D discs][discs] | 🟢 Model $G$ for $R/h\ge2$ · ⚪ Exact backend | At most two elliptic values $F,E$ via $R_F,R_D$ | Endpoint cancellation and cost |
| [3D tetrahedra][faces] | 🟡 Coplanar Wendland6 CUDA FP32 error is 0.0516% of the [isolated edge field peak](../results/polyhedral-face/edge-fields.html) and 0.0454% of the [assembled first moment’s vector peak](../results/polyhedral-face/tet-moments.html). The grazing tail loses local accuracy. | [Seven edge integrals](derivations/polyhedral-moments.md#seven-edge-integrals-for-the-wall-requests) cover density, affine fields and direct viscosity through quadratic torque. Measured tet outputs are $G,L_0,m_1$. Physical loads remain unmeasured. | Circular volume count is elementary. Separate projected viscosity uses the dilogarithm. [Axial slab cut verified, general affine cutoff open](derivations/polyhedral-moments.md#affine-approach-with-axial-symmetry). |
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
