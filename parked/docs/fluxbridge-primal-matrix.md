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
archived tests (`legacy/removed-evaluator-tests/test_prepared_fields.py` at tag `pre-cleanup-20261128`),
prepared assembly (`legacy/retired-runtime/native/tet_preparation.py` at tag `pre-cleanup-20261128`), and
matched benchmark (`legacy/retired-drivers/scripts/bench/native_material_bench.py` at tag `pre-cleanup-20261128`). Their quadrature,
correction buffers, wider preparation, and native dispatch are not reused.

## Mathematical requests

Polygons supply ordinary and powered moments, support-sector area and closest
contact through the canonical typed path. Fixed fields cover P0–P3 ordinary
values, gradients, Hessians and physical coefficient loads. Compact and
single-axis spanning periodic polygons support winding, sectors, physical
contact, first-weight W⁵ jets and constant fields on all four kernels.
All four kernels support periodic constant-resistance point work, compact A/b and
body torque in its authored source tile. [C6 and cubic qualification](../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-c6-cubic-material-20261126/README.md) Compact occupied polygons have additional
field degrees by kernel. The [2D closeout matrix](../parked/plan-fluxbridge-2d-closeout.md)
records the public geometry, field and material domains and outstanding rows.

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
| Naive Laplacian viscosity | `int Delta W=sum_j int d_jj W` (fluid-side floor value positive) | L^-2 | The triangle Hessian diagonal sum has independent C2/C4/C6/cubic checks. The warpSPH triangle mirror-viscosity force and reaction currently select C2/C4/C6. Cubic also passes the shared physical contraction on its raw output. The triangle solver binding still guards cubic. [Laplacian controls](../../warpSPHDevelopment/curvatureBoundaries/results/triangle-naive-laplacian-20261124/README.md) |
| Morris / alpha no-slip moment closure | Morris `K=W'(r) r/(r^2+eta^2 h^2)` times identity; alpha `(W'/r) yhat tensor yhat`; moments of the supplied wall-distance polynomial through order two and Morris first moment | L^(k-2) for a distance moment of order k | Morris's six and alpha's twelve Cartesian moments have analytic zero-workspace implementations. Fixed C2 free/no-slip reflection, geometric quadratic balance and Morris's CSR-local complement model are implemented. The published thin alpha fixture passes relative budgets. Circular turning frames and moving-body assembly remain outside the fixed-tank consumer. [Current contract](fluxbridge-incompressible.md). |
| Barecasco cover | Gradient of normalized 2D cone `3(1-r/h)/(pi h^2)`; consumer multiplies `-nw*pi*h^3/3` | L^-1 | Disc cone components are available on the canonical evaluator. |
| Barecasco count | Unweighted solid area inside support and inside a supplied angular wedge | L^2 | Disc support and wedge area are public. With actual CPU/CUDA particle search and wedge counts, the circular wall/free-surface fixture selects the same one surface site in both precisions. [Solver replay](../../warpSPHDevelopment/curvatureBoundaries/results/barecasco-cover-selected-precision-20261124/README.md) [Disc directional controls](derivations/fluxbridge-disc-scalar.md#barecasco-cone-gradient-and-sector-area) |
| Tensile shift | `T=(1/5) int grad_x(W^5)=int W^4 grad_x W`, into the solid | L^(-4d-1) | Triangle Sun/Michel shifting consumes the unweighted C2/C4/C6 gradient, scaled by 1/5. The cubic solver selector is guarded. Triangle P0 scalar, gradient and Hessian and x/y scalar first moments cover all four kernels in both precisions. The triangle raw evaluator covers weights through degree nine for scalars, gradients and Hessians in both precisions. [Powered term scope](derivations/fluxbridge-power5-terms.md) |
| Point material | PSD `D`, skeleton `us`, `A=int D W`, `b=int D us W`, `F=-mass*(A u-b)`; element test reactions; `mass*int (u-us)^T D (u-us) W` | D: T^-1; F: M L T^-2; dissipation: M L^2 T^-3 | P0–P3 controls, degree-nine real products, force/work balance |
| Supplied affine material | `u(s)=u_i+L_i(s-x_i)`, force, gradient load, reactions, dissipation and forcing | gradient load: M L^2 T^-2 | Supplied reconstruction's physical transpose; force, work and torque identities |
| Fixed-obstacle Michel characteristic | Maximum of the absolute ghost-relative velocity projected onto directions reaching occupied material within support | L/T | The fixed periodic C2 disc and square merge this speed into warpSPH's fluid maximum using live moments and the exact shape. Both slip laws pass in FP32/FP64 on CPU/CUDA. [Registered wake and work checks](fluxbridge-delta-simulation.md#fixed-periodic-obstacles) |
| Contact/load/state | Signed distance positive in fluid, normal into fluid, hit/body IDs, pose/motion/periodic context | distance L, unit normal | Disc contact supports local and rigid queries, including nearest hit outside support, body/feature tie rules and velocity at the hit. A static compact periodic consumer can request signed distance, normal and feature without allocating unused hit-point and velocity outputs. [Disc contact controls](../../warpSPHDevelopment/curvatureBoundaries/results/disc-contact-20261124/README.md) · [Registered compact bodies](../../warpSPHDevelopment/curvatureBoundaries/results/stokes-array-fluxbridge-20261126/README.md) |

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
coefficients and translation metadata. Raw query actions own query outputs and reuse the search adjacency. Direct
actions compute and consume interaction quantities inside the kernel. Other
qualified actions use bounded workspace. Explicit collection returns caller-owned
pair values. Field coefficient loads that reuse complete-pair weights require
explicit transpose preparation. [Storage by action](fluxbridge-fields.md)
No pointer-based completed-integral cache is permitted. A new geometry snapshot
requires recompilation. A changed polynomial degree/layout requires recompilation;
same-layout coefficient updates must be explicit. Frozen batches require
repreparation after changed queries/supports/periodic geometry unless a qualified
device update operation explicitly rebuilds or validates their candidate set.

Prune requests to the union needed by the compiled field; deduplicate analytic
dependencies and translate each weight once per interaction. Do not allocate
translation-term-by-component scratch. Ordinary FP32/FP64 applies to geometry,
queries, supports, search, profiles, contractions, reductions and outputs.
The published device path uses the [Core particle hash](fluxbridge-search.md).

The original A0 driver `scripts/bench/fluxbridge_primal.py` recorded host search
for the historical control. Current comparisons time device preparation, particle
hashing, boundary search, warmed action and explicit readback separately.
[Search workloads and costs](fluxbridge-search-cost.md) Separate stage timings are recorded where exposed. Use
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

The [current operator baseline](fluxbridge-cost-stability.md) and
[whole-path execution acceptance](fluxbridge-execution.md) supersede the initial
A0 costs and foundation failures. F1–F6 are closed in the published current
triangle domain, including both precisions/devices, complete physical assembly,
bounded workspace and allocator peaks. The triangle W⁵ sweep is closed within its
raw and bound degree limits. Fixed C2 delta-SPH area meshes with authored
exterior sides support Laplacian mirror and physical Morris mirror viscosity. Circular turning-normal no-slip is a separate disc
consumer. [Fixed triangle solver comparison](fluxbridge-delta-simulation.md#fixed-triangle-mesh-in-delta-sph) Triangle sector-area
assembly is now available through the [direct analytic path](fluxbridge-direct-triangles.md).
[Authored triangle exterior sides](derivations/fluxbridge-polygon-domain.md#area-meshes-with-authored-exterior-sides)
supply signed distance, normal, feature and support-overlap flags. The
[rigid-body action](fluxbridge-frontend.md#entry-point-body-sets-and-named-terms)
selects the nearest surface across finite nonperiodic bodies and supplies world
hit, normal, wall velocity, feature and body ID. Framed triangle bodies select
periodic hit images for compact solids and for one-axis spanning tiles with
paired cut sides. Directed polygons support compact and spanning contact
with the same image and cut conventions. The
point-material action with a constant skeleton integrates force and torque
for P0–P3 resistance and C2/C4/C6/cubic
on resident and streamed triangles, including moving frames and spanning periodic
source tiles. Supplied-affine work requires a position-reproducing P1–P3 test
basis. Broader conditioning and full downstream scheme parity remain
qualification work.

The rejected W^5 beta-series/expanded-endpoint algorithms remain removed. The
[Triangle extension](derivations/fluxbridge-power5-terms.md) provides P0 scalars,
gradients and Hessians for all four triangle kernels and mixed ordinary/powered
bundles. All four also support the [linear scalar weights](derivations/fluxbridge-power5-first-moments.md),
raw scalars and kernel derivatives with weights through degree nine in both precisions. Alpha's raw moments
and the C2 fixed-wall action now have separate [numerical/storage/cost checks](fluxbridge-incompressible.md).
Morris has its own regularized profile. Public discs supply additive C2 mass,
query gradient and Hessian, normalized cone gradient, and unweighted support
and sector areas through typed geometry, Core search and the shared evaluator.
The C2 trace supplies the mirror Laplacian. The exterior, containment and
update controls cover CPU and CUDA. The [2D closeout matrix](../parked/plan-fluxbridge-2d-closeout.md)
gives the current disc field, contact and viscosity domains, including the six C2
Morris moments and their remaining cost checks.
[Disc accuracy and throughput](derivations/fluxbridge-disc-scalar.md)
