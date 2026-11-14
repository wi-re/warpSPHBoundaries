# Primal consumer and units contract (A0)

This matrix freezes the required work for the analytic sweep. It does not grant
support to an unqualified cell. Source manifests in benchmark receipts pin the
dirty checkout, fixtures, and reproduction command. The initial control is
`8e03502` plus the frontend cleanup; it is not the historical native provider.

## Source inventory

Read-only downstream inspection used warpSPH revision
`de1ad655d061251a8356eb902bdd11f13aa10aaf` and warpSPHCore revision
`eea63bdb4d03e8975180eb3243811c55e2146029`. Relevant warpSPH sources under
`src/warpSPH/modules/analyticBoundary/` are `wallTerms.py`, `density.py`,
`fluxbridgeDensity.py`, `detector.py`, `shifting.py`, `continuity.py`,
`pressureLoads.py`, `wallViscosity.py`, `wallMoments.py`,
`viscosityCalibration.py`, `noPenetration.py`, and `contactImpulse.py`.
These are consumer specifications, not runtime dependencies. Their old
SceneBoundary imports are intentionally broken by the cutover. The retained
library specifications are `scene/provider.py`, `scene/cover.py`,
`scene/viscosity.py`, `scene/tensile.py`, and FluxBridge's `contract.py`,
`field_plan.py`, `material_plan.py`, `material.py`, and `affine.py`.

The contraction design lineage is `b2f4cf4`, `7c798f3`, and `639cf92`:
[historical description](fluxbridge-operators.md#shared-prepared-polynomial-contractions),
[archived tests](../legacy/removed-evaluator-tests/test_prepared_fields.py),
[prepared assembly](../src/warpSPHBoundaries/native/tet_preparation.py), and
[matched benchmark](../scripts/bench/native_material_bench.py). Their quadrature,
correction buffers, wider preparation, and native dispatch are not reused.

## Mathematical requests

Write `y=s-x`, support `h`, dimension `d`, and measure dimension `m`.
`Request(alpha, derivative)` is the integral of `y**alpha` times the indicated
**query-coordinate kernel derivative**, holding `y**alpha` fixed in that
derivative. Its units are `L**(|alpha|-|derivative|+m-d)`. Differentiating the
complete weighted integral additionally differentiates `y**alpha`. Cartesian
monomials are ordered by total degree, descending first-axis exponent within a
degree (`monomials`). Hessians use symmetric `(i,j)` with `i<=j` in `baseline`;
field tensor components use NumPy row-major flattening.

| Consumer | Required primal quantities and sign | Units for bulk `m=d` | Coverage requirement |
|---|---|---|---|
| Density/pressure | `lambda=int W`, `G=int grad_x W`, `m1=int y W`, `Cov[a,j]=int y[a] grad_x[j] W`; hydrostatic load `a1[a] Cov[a,j]` | 1, L^-1, L, 1 | C2/C4/C6/cubic; per-element identity and deterministic query sums |
| Kernel jets | Moments through degree 9, gradients and Hessians through order 2 | L^(degree-order) | All four kernels; knot/face/vertex/containment limits |
| Polynomial fields | Element-local P0/P1/P2/P3 Lagrange or Bernstein; products through degree 9; scalar/vector/tensor contraction | field units times L^-order | Independent discontinuous traces; same translated weights for physical transpose |
| Naive Laplacian viscosity | `int Delta W=sum_j int d_jj W` (fluid-side floor value positive) | L^-2 | C2/C4 consumed; C6/cubic require explicit checks; no parity claim for other viscosity laws |
| Morris / alpha no-slip moment closure | Morris `K=W'(r) r/(r^2+eta^2 h^2)` times identity; alpha `(W'/r) yhat tensor yhat`; moments of the supplied wall-distance polynomial through order two and Morris first moment | L^(k-2) for a distance moment of order k | Analytic canonical implementation missing. Preserve eta, moving local frames and closure semantics; kernel Hessians do not implement these laws. Historical numerical tables are not production dependencies. |
| Barecasco cover | Gradient of normalized 2D cone `3(1-r/h)/(pi h^2)`; consumer multiplies `-nw*pi*h^3/3` | L^-1 | Distinct profile, not a kernel Hessian |
| Barecasco count | Unweighted solid area inside support and inside a supplied angular wedge | L^2 | Distinct geometry clipping/axis input; full-disk area alone insufficient |
| Tensile shift | `T=(1/5) int grad_x(W^5)=int W^4 grad_x W`, into the solid | L^(-4d-1) | Missing runtime; prior evaluator rejected and removed. C2/C4 consumed; exact profile specification, no fitted profile |
| Point material | PSD `D`, skeleton `us`, `A=int D W`, `b=int D us W`, `F=-mass*(A u-b)`; element test reactions; `mass*int (u-us)^T D (u-us) W` | D: T^-1; F: M L T^-2; dissipation: M L^2 T^-3 | P0–P3 controls, degree-nine real products, force/work balance |
| Supplied affine material | `u(s)=u_i+L_i(s-x_i)`, force, gradient load, reactions, dissipation and forcing | gradient load: M L^2 T^-2 | Supplied reconstruction's physical transpose; force, work and torque identities |
| Contact/load/state | Signed distance positive in fluid, normal into fluid, hit/body IDs, pose/motion/periodic context | distance L, unit normal | Separate geometry contract; not supplied by occupancy or integral gradients |

An explicit 3D surface measure has `m=2`: every bulk integral above gains
`L^-1`. Bulk resistance is rejected on that measure; a surface constitutive law
needs its own definition. Solver pressure clamps, porosity equations, velocity
reconstruction, viscosity closures and rigid-body integration stay downstream.

## Frozen error and work gates

`tests/fixtures/fluxbridge-v1.json` is the independent 70-digit reference for
the four kernels, degree-nine moments, and kernel jets. Preserve the original
scaled budget `max(abs(value-reference)/(1+abs(reference))) <= 1e-5` in FP32
and `1e-10` in FP64. Initial failures are regressions, not accepted cells.
Dimensionless errors are evaluated at support one; scaling tests separately
verify physical units. Numerical oracles live only in tests/validation scripts.
Use refined oracle differences to report uncertainty, not to change budgets.
Material tests additionally require force balance, nonnegative dissipation,
physical transpose work, and affine torque at the corresponding precision.

## Preparation, ownership and performance

Immutable compilation owns geometry, exact static profile/request dependencies,
coefficients and translation metadata. Batches own bounded per-interaction
scratch, moments/weights, output pairs, forward and reverse adjacency, and query
outputs. Every action overwrites scratch and recomputes query-dependent values.
No pointer-based completed-integral cache is permitted. A new geometry snapshot
requires recompilation. A changed polynomial degree/layout requires recompilation;
same-layout coefficient updates must be explicit. Frozen batches require
repreparation after changed queries/supports/periodic geometry unless a qualified
device update operation explicitly rebuilds or validates their candidate set.

Prune requests to the union needed by the compiled field; deduplicate analytic
dependencies and translate each weight once per interaction. Do not allocate
translation-term-by-component scratch. Ordinary FP32/FP64 applies to geometry,
queries, supports, search, profiles, contractions, reductions and outputs. Wider
BVH/query preparation is an open cell until source and generated-code audits pass.

`scripts/bench/fluxbridge_primal.py` records cold/static preparation, host search,
batch preparation, warm action, explicit readback, launch/API allocation counters,
and owned storage. Separate stage timings are recorded where exposed. Use
identical workloads, dtype, outputs, candidate rows and fixture budgets before
comparing times. CPU and CUDA execution are separate receipts. Query sweeps are
1/32/128/2048/32768; high-degree actions are bounded by measured storage. Record
all raw samples and exact source hashes outside the checkout. Python API counters
alone do not establish native allocator/driver inactivity. Device events,
generated-code audits and changed-input graph replay remain distinct gates.

Complete the analytic term set before focusing on a single failed cell. Keep
implementation and qualification status separate as the Warp coverage sweep
continues in geometry order; compare required schemes before choosing targeted
fixes. A failed accuracy/work/lifetime cell remains unqualified at the unchanged
budget. Coverage progress does not imply A1 acceptance.

The actual [operator baseline](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/operator-baseline-20261114/operator-baseline.md)
uses C2 timing workloads; other-kernel timing sweeps remain open. Small batches
are latency evidence, while GPU throughput uses large query-count sweeps and
separate single-element/distributed-element material layouts. The failing
execution audit linked from the handoff inventories CPU numerical assembly,
FP32 promotion and material readbacks. No NumPy, SciPy, CPU Torch or indirect
CPU-library substitution is permitted in an accepted canonical execution path.
Prepared material timings end at per-query power; host total-dissipation and
reconstruction-transpose assembly are not included or qualified by those rates.
All four kernels have independent frozen triangle accuracy checks. Thin
and rotated FP32 P3 application failures remain unaccepted. The field
`differential` helper still builds separate derivative batches. Peak allocator
reservation, angular wedge/contact/body state and broader moving-search gates
are not established by the current stage counters or complete-candidate path.

The attempted W^5 continuation was rejected and removed. Nested beta evaluation
cost seconds per interaction; expanded endpoints had catastrophic errors. W^5
has no current runtime implementation in either precision. Its request and
exact static profile definition express required mathematics only. Every runtime
request rejects before compilation/device allocation. The term script reports
missing implementation and exits nonzero; independent oracles and historical
failure receipts remain available. Morris/alpha no-slip moments are also missing;
the naive Laplacian is not a substitute. These gaps must survive scheme comparisons.
