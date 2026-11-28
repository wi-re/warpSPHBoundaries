# FluxBridge consumer frontend

FluxBridge is the canonical frontend for SPH boundary integrals, polynomial
fields and material actions. **The active backend is Warp. Native porting is
later work.** This is a breaking cleanup: the Scene provider bridge, numerical
quadrature routes and competing shape-specific evaluator exports are removed
from the frontend, without compatibility aliases or fallback dispatch.

Retained native boundary primals and their VJP/JVP are
[semi-legacy references](../parked/NATIVE_PORT_PLAN.md), outside installed discovery.
Their old temporary-storage/preparation choices are not the future port target.
Required Warp primals must first work and be qualified for all 2D geometries:
triangles, polygons and discs. Native and AD work remain deferred under the
[root plan](../PLAN.md).

## Repository ownership

**curvatureBoundaries computes analytic boundary terms; warpSPH selects and
assembles them for a fluid scheme.** Specialized terms follow the same split.

| curvatureBoundaries | warpSPH |
|---|---|
| Kernel/profile definitions, analytic primitives, moments and kernel derivatives, including Morris/projected viscosity and W^5 | Required request bundle, scheme coefficients and physical viscosity/pressure/shifting closures |
| Cone/support/sector integrals and geometric distance/normal/feature results | Fluid-neighbor contributions, surface masks/thresholds, normal-source selection and contact policy |
| Shared geometry/search, units/domain guards, polynomial/material contractions and physical transposes | Time integration, pressure iteration, convergence decisions and solver state |

A term used by only one scheme still belongs here if it computes an analytic
solid-domain quantity. Add it through the canonical geometry/request pipeline,
with independent numerical checks and explicit units; do not duplicate its
integration formula in the solver. Scheme-specific assembly belongs in warpSPH
even when it consumes several such terms together. Generic field/material
actions remain library operations; they do not choose a fluid solver's policy.
A consumer that fuses wall terms into its own kernels uses the public term set
`warpSPHBoundaries.terms`. It holds Warp functions of one (query, element)
pair whose kernel coefficients come from `warpSPHBoundaries.kernels`; the
caller passes geometry, the shifted query and the support only:

- `terms.triangle(precision, kernel)`: occupancy, gradient, Laplacian,
  covariance, hydrostatic actions, cone gradient, sector area, directional
  extent and Morris contractions for one triangle (w2, w4, w6);
- `terms.point(precision, kernel)`: the kernel shape, its slope and C₂ for
  every table kernel, in either precision. Solvers use warpSPHCore's kernel
  for point values; this serves wall actions that run in a precision Core was
  not compiled for;
- `terms.sums(precision, lanes, device=...)`: compensated adjacency reductions
  for element and body loads. Groups of 4, 8 or 32 lanes reduce across a CUDA
  warp and require a CUDA device; CPU launches use one lane.

Moving and fixed bodies enter through `BodySet`; see the
[entry point](#entry-point-body-sets-and-named-terms).

`Geometry.discs(centres, radii, solid='outside')` represents the occupied
exterior of one circular cavity. Use the same `DeviceSearch` and evaluator,
field or material actions as for occupied interiors. The search uses the
circle boundary's finite geometry. A support wholly outside the cavity
receives the complete solid-support moments, including when the interior
adjacency row is empty. The cavity's contact normal points toward the fluid.
The input is a single physical enclosure in a nonperiodic domain.

## Current foundation and execution

The [root plan](../PLAN.md) sets the order of work and review stops. The
[foundation record](../parked/FLUXBRIDGE_FOUNDATION_PLAN.md) describes the
earlier checks behind the material and execution results below.
The [material action](fluxbridge-direct-material.md) defaults to original device
controls. Optional `precompute=True` retains only centred D*us coefficients (56
scalars/element at P3/P3), using the same bounded analytic moment producer and
physical contractions. Full product fields require explicit
`prepare_fields_device()`; compilation/actions never build those packs.
Cubic/W2/W4/W6 point/affine terms and compact A/b use finite edges and clipped
circle arcs, with the existing bounded query/exterior coordinate selection.
Both modes pass the original FP32 conditioning matrix and retained ordinary W6
witness on CPU/CUDA. Current four-profile P3 scaling passes accuracy; the former
29.41 GiB affine prepared batch is reduced to 1.81 GiB on identical owner roots.
The [current operator baseline](fluxbridge-cost-stability.md) closes F5 for the published current triangle consumer domain, with CPU/CUDA FP32/FP64 accuracy, throughput and storage tables.
The [archived handoff](../parked/HANDOFF.md) records the implementation and
qualification scope at that checkpoint.

The [constant-triangle consumer comparison](fluxbridge-consumer-baseline.md)
connects local field/material evaluation through explicit warpSPH fluid actions,
including producer/search costs. It reports passing concentrated cells and
unqualified distributed body-couple cells separately; it does not accept every
triangle term or automatically register new solver closures.

**The F1–F6 results cover the domains published at that checkpoint.** See [whole-path execution and allocator peaks](fluxbridge-execution.md). F1
construction/ownership is accepted under the [typed ownership contract](fluxbridge-ownership.md).
The five former host-processing consumer wrappers now reject or require typed
resident inputs. Differential physical transposes use the deprecated field
chain (see below). See [device consumers](fluxbridge-device-consumers.md)
for the exact contract, checks, performance and limits. The source audit permits the compiler-table uploader to copy from host to
device. The downstream rigid wall passes particle spacing, viscosity and packing
through that helper. This construction path violates the resident-input contract.
[Survey evidence](../../warpSPHDevelopment/curvatureBoundaries/results/repo-survey-20261128/README.md#27-how-the-multi-body-checkpoint-passed).

P0–P9 vector CUDA joint differential actions now reduce loads locally by
triangle before atomic assembly. P9 uses measured 32-thread blocks; other degrees
use 256. The public batch/stream API is unchanged. CPU, other field layouts and
standalone transposes retain their existing Warp execution strategies. See the
[grouped scope, accuracy, work and measured tradeoff](fluxbridge-grouped-coo.md).
CUDA vector/all-six-jet batches now [reuse two polynomial channels](fluxbridge-channel-storage.md)
across forward, joint and standalone physical transpose calls. P9 global analytic
storage falls 688→468 scalars/worker, with no private polynomial vector; the
original bounded pool ceiling is retained. CPU and other field layouts keep
their existing strategies.


The current [W^5 term extension](derivations/fluxbridge-power5-terms.md) provides
P0 scalars, gradients and Hessians for the four triangle kernels in both
precisions. All four also accept the two [linear scalar weights](derivations/fluxbridge-power5-first-moments.md)
and [raw weighted derivatives and higher scalar weights](derivations/fluxbridge-power5-terms.md#raw-linear-weighted-gradients).
Raw scalars and kernel derivatives reach degree nine for all four
triangle kernels in both precisions.
Under the default CUDA PTX compiler, the C6 FP64 constant and linear
scalar bundles use zero compiler-local bytes on the qualified raw, field
and physical-load paths. Larger mixed bundles have separate resource
measurements. [Costs and source-pinned scope](fluxbridge-cost-stability.md#fifth-power-term-extension)

## Target geometries

| Dimension | Geometry | Intended measure / role |
|---|---|---|
| 2D | Triangle area meshes | Area integrals and element-local fields/materials |
| 2D | Polygon boundary meshes | Integrals over the enclosed solid, with holes/complements where supported |
| 2D | Discs | Additive C2, C4, C6 and cubic occupancy, gradients and Hessians in the stated arc domains, cone gradient, full support area and directional sector area |
| 3D | Tetrahedral volume meshes | Volume integrals and element-local fields/materials |
| 3D | Triangle boundary meshes | Enclosed-solid integrals for closed skins; explicit surface integrals have distinct units |
| 3D | Cylinders | Implicit solid geometry; verify implicit integration against mesh controls |

The target is one geometry/request contract for every downstream consumer.
Geometry specialization belongs inside the evaluation implementation. There is
no separate supported plane/sphere/shell or weighted-disc-quadrature family.
Capped versus infinite cylinders and any open-surface constitutive law must be
specified as geometry/physical contracts, not inferred by an evaluator.

The current fixed C2 tank consumer connects generic delta+, the named
[Sun-2017 preset](fluxbridge-delta-simulation.md#sun-2017-preset), IISPH and all
three DFSPH variants. [ACSPH](fluxbridge-acsph.md) now connects pressure evolution, signed momentum,
AC-2L wall smoothing and the complete unshifted pseudo-time step. Requested contact
geometry and Michel shifting are connected; wider pressure/contact combinations
retain the explicit qualification limits in the ACSPH contract.

## Numerical contract

- Evaluation must be analytic. No boundary, area, volume or profile quadrature,
  sampled integration, fitted quadrature profiles, or numerical fallback is
  permitted in production implementations. Independent validation oracles may
  use numerical integration; they are not runtime dependencies.
- Target ordinary `precision="float32"` or `"float64"` throughout geometry,
  search/classification, profiles, reductions, contractions and products.
  Exact static coefficient construction is separate. Wider per-query preparation
  is an implementation gap, not permission to advertise uniform FP32.
- Paired floats are not a selectable frontend mode. An exceptional future use
  requires demonstrated downstream error and measured cost, explicit agreement,
  and a narrowly documented scope. Cancellation fixtures alone are insufficient.
- Unsupported combinations raise errors. Backend/geometry choice must not
  change the numerical policy, silently promote, drop outputs or choose an old
  evaluator. Existing physical units and conditioning/domain guards remain.
- Canonical execution includes preparation, updates and physical assembly. It
  must not convert precision, transfer material data from GPU to CPU, use NumPy
  or assemble numerical terms on the CPU. Avoid device synchronizations;
  diagnostics/readback must be explicit and outside resident actions. SciPy,
  CPU Torch, shims and indirect CPU numerical helpers are also prohibited.
  Small shape/index metadata operations are acceptable; use `.shape` and Python
  integers where possible. This does not exempt physical data arithmetic.
  Independent validation oracles are separate from production execution.
- Minimize intermediate lifetimes and allocate only requested, consumed data.
  Hundreds of global scratch scalars per interaction "just in case" are
  prohibited. Compare register-local state, bounded tile workspace and bounded
  recomputation using matched accuracy, full action throughput, memory and
  register/occupancy/spill measurements; local arrays may spill. Global retention
  needs an explicit consumer/lifetime and measured benefit. Do not default to
  gigabytes of dedicated scratch when lower storage gives comparable or better
  performance; a small slowdown does not establish necessity. See foundation rule 11.

## Current implementation

Low-order raw C2/C4/C6 triangle requests now use the
[direct query-local analytic path](fluxbridge-direct-triangles.md), without
an integration plan, retained pair results or analytic workspace. Selection is
internal to the existing Evaluator; no precompute/method switch was added.
Triangle support-sector areas use the existing caller-owned sector API.
Higher moments, other profiles, cubic spline and polynomial/material consumers
retain their qualified analytic paths; this does not port the worktree's
scheme-specific closure assembly into the library.

Triangle area meshes specialize the shared frontend with exact collected Green
profiles, reusable moments and translated weights. Typed polygon domains now
share those finite edge primitives, with compact edge search and device winding.
Historical generic implementations for other geometries do not qualify their
canonical execution: 3D typed preparation/search still has no accepted analytic
integration path. All six target families are not complete. In particular:

- FP64 analytic moments and existing polynomial field/material actions remain.
- W^5 has the four-kernel P0 request matrix, raw scalars through degree nine
  and raw derivatives through degree nine in both precisions,
  with zero explicit analytic workspace
  for powered-only requests. Complete FP32 scalar degree families reach nine
  for all four kernels. See the [FP32 scalar request limits](derivations/fluxbridge-power5-terms.md#fp32-scalar-request-limits).
  See the [current numbers](fluxbridge-cost-stability.md#fifth-power-term-extension).
- The independent frozen triangle jets pass the unchanged FP32/FP64 budgets for
  C2/C4/C6/cubic, including degree nine. Both material modes pass the fixed
  conditioning matrix and ordinary W6/body-couple regressions on CPU/CUDA, with
  consolidated FP64 checks. See the [current costs/errors](fluxbridge-cost-stability.md),
  [consumer matrix](fluxbridge-primal-matrix.md) and
  [collected derivation](derivations/fluxbridge-triangle-collection.md).
  This does not complete the missing analytic triangle terms. F6 execution
  acceptance is documented separately in [the execution contract](fluxbridge-execution.md).
- The four remaining expected failures in the older fixture suite concern 3D
  cells. They are deferred failures, not accepted support.
- Host-input geometry/query/field/material construction, the wider host-prepared
  BVH and promoting adjacency are removed. Only matching typed Warp construction
  is accepted; unsupported geometry rejects without a numerical fallback.
- For discs, use `Geometry.discs(centers, radii)` with scalar Warp arrays of
  shape `(E,2)` and `(E,)` in the same precision on the same device. Pass
  that snapshot to `DeviceSearch` with the Core particle grid, then to
  `Evaluator(geometry, [Request((0,0))], kernel="w2", precision=precision, device=device, search=search)`.
  Use `prepare_device` and `launch` as for triangle mass. The output is the
  dimensionless sum of the occupied C2 mass for each intersecting disc.
  Overlapping elements contribute separately and can sum above one. A single
  disc enclosing the whole support contributes exactly one; external tangency
  contributes zero. `Request((0,0),(j,))` returns the component along query
  axis `j` of the C2 occupancy gradient (L⁻¹). `Request((0,0),(i,j))`
  returns a symmetric C2 query Hessian entry (L⁻²). Its trace gives
  the mirror-viscosity Laplacian. Noncentric C2 gradients and Hessians use
  `0.125 ≤ radius/support ≤ 16`. Enclosing and disjoint contributions have zero
  derivatives. Centred contributions have zero gradient and an isotropic
  Hessian, including centred discs with `0.125 ≤ radius/support < 1`.
  `Request((0,0), profile="support")` returns unweighted physical overlap
  area (L²). `Request((0,0),(j,), profile="cone")` returns one component of
  the normalized linear-cone gradient (L⁻¹). Both profiles are independent
  of kernel selection. Mass, derivatives and support area share the query
  and pair traversal. For directional area (L²), use
  `batch.sector_area_device(axes,half_angles,out)` with a caller-owned scalar
  output and typed planar axes. Half-angles range from zero to π. The zero and
  full sectors also accept a zero axis. The action uses the current disc
  adjacency, including overlapping contributions separately. Partial overlaps
  require `0.125 ≤ radius/support ≤ 16`.
  For any of the four kernels, requests with `alpha=(1,0)` or `(0,1)`
  return the first moment (L) or its kernel-gradient moment (dimensionless)
  when one derivative axis is supplied. Two derivative axes return a first
  Hessian moment (L⁻¹). The position factor is measured from the query.
  Positive noncentric first Hessian moments use
  `0.125 ≤ radius/support ≤ 16` for C2 and
  `1 ≤ radius/support ≤ 16` for C4, C6 and cubic.
  Degree-zero disc fields take one constant coefficient per authored disc.
  They use the same ordinary C2 requests for resident, streamed or
  caller-owned contraction and physical coefficient loads.
  Degree-one fields use the monomials `1, x-c_x, y-c_y` about each disc
  centre. All four kernels support values, first derivatives and the
  underlying first spatial moments over `0.125 ≤ radius/support ≤ 16`
  for noncentric partial and wholly contained small discs. Physical
  coefficient transpose uses the same resident and streamed contractions.
  Linear fields also support symmetric Hessians, Laplacians and
  physical coefficient loads over each kernel's first Hessian domain.
  Degree-two C2, C4, C6 and cubic fields support values, first derivatives,
  symmetric Hessians, Laplacians and their physical coefficient transpose.
  Positive noncentric quadratic interactions require `1 ≤ radius/support ≤ 16`.
  The second query derivative acts on the kernel with the authored
  polynomial held fixed.
  Degree-three physical fields use all four kernels' third spatial
  moments for values, gradients, Hessians, Laplacians and physical
  coefficient loads in the same resolved domain.
  Point materials take one constant PSD resistance tensor per disc.
  Constant skeleton controls use any of the four kernels, including the
  kernel-specific first moments for world torque. These kernels also
  support affine skeleton controls in the same disc-centred monomials.
  For an affine skeleton, the reaction holds its net force
  and two first traction moments. Body loads use those moments for
  world torque. Compact resistance and forcing need moments through
  degree one, while affine-skeleton power and traction moments inherit
  the resolved second-moment domain.
  The nonperiodic `AffineResistanceMaterial` also consumes the supplied
  local fluid velocity gradient for all four kernels. It returns the base force and its physical gradient
  load along with the same reaction and power fields. Use the caller's
  reconstruction transpose to complete particle force assembly.
  Nonperiodic quadratic and cubic skeleton controls use one constant
  PSD tensor per disc and six or ten physical monomials about its
  centre. All four kernels support point or affine fluid reconstruction,
  work, reaction coefficient loads, body force and torque, and compact
  resistance/forcing. Positive noncentric pairs use
  `1 ≤ radius/support ≤ 16`. Compact resistance/forcing uses the
  skeleton's degree. Work and coefficient loads use twice that degree.
  All four kernels support the unweighted fifth-power occupancy with
  units `L^-8` on noncentric `1 ≤ radius/support ≤ 16`, with exact
  centred and enclosure limits. Occupancy and the fifth-power gradient
  can share a request bundle. First Cartesian fifth-power moments and
  their kernel gradients use the same noncentric domain and exact limits.
  They have units `L^-7` and `L^-8`, respectively. The Cartesian cross
  moment `Request((1,1), profile="kernel_power5")` has units `L^-6`
  and uses the same noncentric domain. First weighted fifth-power
  Hessians return symmetric kernel derivatives in `L^-9` for all four
  kernels in both precisions. The unweighted C2
  fifth-power query gradient supports clipped arcs,
  wholly contained discs and exact zero limits. The C4, C6 and cubic fifth-power
  query gradients use resolved noncentric discs and may be bundled with
  occupancy and the ordinary pressure gradient. The unweighted fifth-power
  Hessians for all four kernels use noncentric `1 ≤ radius/support ≤ 16`
  and units `L^-10`. They include exact centred and support-enclosure
  limits. Wendland reuses the fifth-power gradient, and cubic integrates
  the radial and tangential flux across the spline knot. C4, C6 and cubic ordinary
  occupancy, gradients and Hessians may be requested alone or bundled
  over `0.125 ≤ radius/support ≤ 16`. The clipped and wholly contained
  small-disc arcs use the same output units and signs as resolved discs.
  The cubic evaluation includes its internal half-support knot.
  Centred occupancy and the isotropic Hessian use their exact limits.
  The Hessian trace gives the mirror Laplacian. An enclosing disc
  contributes unit mass exactly.
  `Request(alpha, profile="viscosity_alpha")` gives the degree-two
  projected-viscosity tensor for C2, C4, C6 and cubic, with units `L^-2`.
  All four kernels also give the first and second Cartesian moments.
  Their total degrees three and four have units L⁻¹ and L⁰. Noncentric
  supports use 0.125 ≤ radius/support ≤ 16 on either side of the circle,
  including small discs wholly inside support. Centred and enclosure
  limits are exact. The requests can share a batch with occupancy and
  pressure gradient. A wall velocity law with a normal that varies
  over the circular solid requires different weightings.
  `Request(alpha, profile="viscosity_morris")` gives the regularized
  Morris Cartesian moments through degree two for all four kernels.
  The physical denominator uses h²/400, with units L^(degree−2).
  Noncentric supports use 0.125 ≤ radius/support ≤ 16 on both sides,
  at the authored surface, and for small discs wholly inside support.
  The cubic kernel splits at its half-support knot. Exact centred and
  enclosure limits apply to all four.
  [Disc viscosity checks](../../warpSPHDevelopment/curvatureBoundaries/results/disc-weighted-viscosity-parity-20261125/README.md)
  To move or resize discs, call `geometry.update_device(centers, radii)`, then
  `search.rebuild_device()` and refresh the batch. A compact disc may also use
  a framed periodic search, with the authored circle strictly inside a half
  period of the frame origin along every periodic axis. The existing search
  image capacity and support-bound rules apply. Integral and sector queries
  sum their intersecting images. Compact periodic physical fields through
  degree three use the authored image coordinates for values, gradients,
  Hessians and coefficient loads in the respective spatial moment domains.
  Wendland C2, C4, C6 and cubic constant point materials provide force,
  reaction, work, compact A/b and source-tile torque about the supplied world
  centre. The periodic material contract requires a constant resistance and
  skeleton velocity, with point fluid velocity in the local frame. It uses
  the same radius/support domains as the corresponding ordinary moments.
  `contact_device` returns signed distance, outward normal and the selected
  disc row independently of integral adjacency on nonperiodic search.
  Body-set contact also returns the body, the wall velocity at the hit and
  the selected whole-period image. Signed distance and support overlap refer to the selected
  circle, including in intersecting geometry. The batch check retains the
  latest integral, local contact and sector diagnostics on the current
  adjacency.
  [Rigid contact and feature ownership](#entry-point-body-sets-and-named-terms)
  · [Compact periodic disc checks](../../warpSPHDevelopment/curvatureBoundaries/results/disc-periodic-compact-parity-20261125/README.md)
  · [Periodic point material checks and scaling](../../warpSPHDevelopment/curvatureBoundaries/results/disc-periodic-constant-material-parity-20261126/README.md)
  [Disc mass, derivatives, sector area and measured costs](derivations/fluxbridge-disc-scalar.md)
- Full wall-profile, contact/load, motion/periodicity and first-order-product
  parity for downstream solvers still needs the shared consumer matrix.
- Previously qualified native compact polygon work is retained implementation
  evidence for a later port. It is not a canonical backend or an alternate route.

## Entry point: body sets and named terms

`warpSPHBoundaries.BodySet` and `warpSPHBoundaries.Evaluator` are the only
entry point for wall terms. The per-geometry `fluxbridge.evaluate.Evaluator`
and `fluxbridge.device_search.DeviceSearch` below are internal; the deprecated
field/material chain still uses them.

**Bodies.** `Body(geometry, centre=(x, y), orientation=theta, moving=False)`
keeps its reference geometry in body coordinates, with the origin at the
centre of mass. Its world geometry is `c + R(theta) x`. A fixed wall is a body
that never moves; a wall authored in world coordinates is a fixed body at the
zero pose. `BodySet(bodies, domain_min=, domain_max=, periodic=(bool, bool))`
merges bodies of one geometry kind (triangles, directed edges, discs) into one
world geometry with one search, and keeps per body the centre, rotation,
linear velocity and angular velocity. An authored spanning tile and a circular
cavity are single-body geometries; a spanning tile cannot move, and a cavity
requires a nonperiodic domain and must contain every other solid (status 11).

**Updates are explicit.** `bodies.update_device(poses, velocities)` takes
`(M,3)` arrays `(x, y, theta)` and `(vx, vy, omega)` for the `M` moving bodies
in body order and rewrites their world geometry. `evaluator.update_device(world_positions, supports)`
snapshots the particles of the current Core grid and follows moved bodies.
Nothing updates on tensor identity. Launching on geometry that moved after the
last evaluator update fails closed (status 7).

**Terms by name.** `Evaluator(bodies, terms, kernel=, particle_grid=, cell_width=, support_bound=, actions=())`
prepares only the named terms; `evaluator[name]` is an `(N,)` or `(N,k)` view of
the last launch. `warpSPHBoundaries.evaluator.components(name)` lists the
requests in component order; moments are about the query point.

| Term | Components |
| --- | --- |
| `occupancy` | scalar |
| `gradient` | d/dx, d/dy |
| `hessian` | xx, xy, yy |
| `first_moment_gradient` | (x, d/dx), (x, d/dy), (y, d/dx), (y, d/dy) |
| `cone_gradient` | normalized cover cone, d/dx, d/dy |
| `support` | support measure |
| `power5_gradient` | W⁵ gradient, d/dx, d/dy |
| `alpha_viscosity` | viscosity_alpha moments of degree 2 |
| `alpha_viscosity_moments` | viscosity_alpha moments of degree 2..4 |
| `morris` | Morris profile, degree 0 |
| `morris_moments` | Morris profile, degrees 0..2 |

Unsupported term, geometry and kernel combinations raise at construction.

**Actions.** `contact` writes `evaluator.contact`: signed distance (positive
in fluid), unit normal into fluid, the feature row in its body's own geometry,
the body id, the rigid wall velocity `v + omega x (p - c)` at the contact
point, the whole-period image of the selected feature and `solid_support`.
The smallest absolute distance wins, then the lower body id.
`sector_area_device(axes, half_angles, out)` and
`directional_speed_device(axes, out)` work on world axes. The rigid actions
(Wendland C2): `rigid_gradient_device(controls, out, packing=, mode=)` contracts
each body's integrated gradient and its torque about the centre with `(B,3)`
controls (`forward`, `quadratic`) or `(N,)` weights (`transpose`);
`rigid_moments_device(direction, out, body=, packing=)` writes `(N,6)` rows
`(Gx, Gy, T_G, Ax, Ay, T_A)`; `rigid_morris_device(out, body=, packing=)` writes
Morris rows for the queries whose contact selected that body. Call `contact_device()`
after each launch before requesting Morris rows or directional speed. Pair terms use
the source-image query `q - shift`; torques use the lever `q - shift - c`.
Physical scalars such as `packing` are ordinary launch arguments.
`positive_affine()` returns the unilateral-pressure functions, plan and edges
of a single nonperiodic convex polygon container with Wendland C2. Its six
pressure moments have their own plan.

**Periodic domains.** Queries are wrapped into the domain and elements are
imaged by whole periods; a support spans at most half a period. Compact
polygons take their winding number and sector area over the relevant
whole-period images derived from each body’s world bounds. The particle grid
and body domain must agree on both endpoints and periodic axes. Nothing is expressed in a body frame per query.

**Search storage.** Element-cell tasks, periodic images and query-element
pairs are counted, scanned and sized like Core's particle CSR
(`radiusSearchOnCompactHashMap`): each sizing pass reads its scanned total
and applies Core's `CapacityPolicy`. With `rigid_gradient`, the sorted element
adjacency supplies one row per interacting query and body. Forward and
quadratic products traverse query rows. The transpose traverses the same
coefficients in stable body order. Rebuilds grow, reuse or shrink the row
buffers according to the policy.

**Status.** Every launch and action joins its device status into one sticky
status. Solvers call `evaluator.check()` once per step at a fixed point; it
raises the decoded message and clears the status. Outputs of a failed launch
are NaN until then.

## Construct and prepare

For a polygon domain use `Geometry.polygon(edges, solid="inside"|"outside")`
with typed directed edges of shape `(E,2,2)`: outer loops CCW, holes CW.
Use the same `DeviceSearch` and `Evaluator` as for triangle areas. No polygon
facade, host orientation repair or triangulation is involved. Raw requests
support the ordinary four kernels. The C2/C4 P0 W^5 extension supplies the
current tensile terms. Nonperiodic polygons support cubic and C6 P0 W⁵
values, gradients and Hessians, including the documented mixed ordinary
requests. Compact and spanning periodic polygons pass the corresponding
unweighted value, gradient and symmetric Hessian checks. Prepared batches write caller-owned sector areas
with `sector_area_device(axes, half_angles, out)` and signed contact data with
`contact_device(distance, normal, feature)`. See the
[mathematics, winding/closure contract, storage and explicit exclusions](derivations/fluxbridge-polygon-domain.md).
Fixed polygon fields supply one physical polynomial about a typed planar
origin. `FieldEvaluator` supports P0–P3 values, gradients, Hessians and
prepared coefficient loads for values, as well as value products through
degree nine. Nonperiodic fields support resident windows and changes to
the geometry frame. Field components and derivative axes are local.
On a nonperiodic polygon, `ResistanceMaterial` with
`velocity_degree=0` accepts one constant resistance tensor and skeleton
velocity to compute point force, reaction, dissipated power, compact A/b and
distributed body torque. The point action and body loads also support
rigid frames and resident windows. Periodic polygon fields and wider
polygon material actions remain open.
[Field and periodic polygon contracts](derivations/fluxbridge-polygon-domain.md)
The [first complete C2 delta+ simulation](fluxbridge-delta-simulation.md) now
runs through one-second impact on CUDA in both types, with previous-wall
aggregate agreement and the remaining individual-particle differences reported.

Geometry, fields, materials and queries require contiguous Warp buffers in the
selected scalar type/device. Lists, NumPy vertices, dictionary fields and host
query preparation are rejected. See the [ownership table](fluxbridge-ownership.md)
for exact layouts, snapshots, updates, invalidation and stream lifetimes.

There is no backend argument: Warp is the only implementation. There are no
`method`, `nodes`, `preparation` or `conditioning` selectors. Native and paired
precision reject explicitly. Evaluators require a matching prepared `DeviceSearch`;
`search="host"`/`"device"` strings cannot select another preparation path.

### Typed triangles using the existing particle hash

For triangle meshes already on a Warp device, `Geometry(vertices, 2)` accepts
contiguous scalar `(elements, 3, 2)` FP32/FP64 arrays. It owns a same-type snapshot;
orientation, facets, bounds, basis origins and conditioning are prepared on the
selected device. Queries use the same coordinate frame; no implicit recentering
or precision conversion occurs.

Pass the caller's existing **nonperiodic, current** Core compact particle hash:

```python
from warpSPHBoundaries.fluxbridge import Geometry, DeviceSearch, Evaluator, Request

# vertices, queries, supports, cell_width and support_bound are device arrays.
# queries: (N,) vec3/vec3d, z=0; scalar supports: (N,).
# cell_width and support_bound: (1,), same scalar dtype/device as vertices.
geometry = Geometry(vertices, 2)
search = DeviceSearch(
    geometry, particle_grid=particle_grid,
    cell_width=cell_width, support_bound=support_bound,
    device=vertices.device,
)
evaluator = Evaluator(
    geometry, [Request((0, 0))], search=search,
    precision=geometry.precision, device=vertices.device,
)
batch = evaluator.prepare_device(queries, supports)
batch.launch()                     # output stays in batch.values on device
# After rebuilding the caller's particle grid in the same buffers:
batch.update_device(changed_queries, changed_supports)
batch.launch()
batch.check()                      # explicit synchronizing diagnostic
```

`DeviceSearch` borrows `sortedPositions`, `sortedSupports`, `sortIndex`,
`hashTable`, `sortedCellTable`, `qMin` and `numCells` in the existing
`warpSPHCore.radiusSearch.compactHash` layout. Warp arrays and exact-type
zero-copy Torch views are accepted. Core's existing position projection is reused;
no global precision change, Core builder or native dispatch is hidden inside
FluxBridge. Preserve buffer addresses/layout and particle count. Numerical domain,
width and support-bound changes require explicit producer/search rebuilds, as
specified in [the search contract](fluxbridge-search.md). Keep the producer owner alive and order producer
writes before Warp consumption using the caller's stream/event dependencies.
The adapter introduces no device-wide synchronization.
Preparation/update reject a changed borrowed address, shape, stride, dtype,
device or status binding before device work; exact aliases are allowed. A graph
retains the bindings recorded at capture: Python rebinding cannot retarget an
already captured graph. Recreate the search, batches and graphs together.

Static tasks cover each **whole triangle's** support-expanded AABB. Device
count/scan/fill builds query-major element-sorted CSR and stable reverse CSR.
Capacities bound element-cell tasks and query-element pairs, not the all-pairs
product. Live counts and overflow status stay on device. Invalid/stale grids,
invalid inputs or overflow invalidate the entire action with NaNs; `check()`
explains the failure. Geometry/grid changes require rebuilding search. Ordinary
periodic candidates, same-layout coordinate updates and body-local rigid frames
are tested on CPU/CUDA in both types. Bodies move through `BodySet`, which
rewrites their world geometry from the body frames; searches run on world
geometry and never transform queries. Cell indices are int32;
per-axis counts above 2^24 in FP32 or int32 maximum in FP64 reject explicitly.

Packed `PolynomialField` device coefficients have shape
`(elements, monomial_count, components...)`, explicit `degree`, and the same
scalar dtype/device. The monomial order is `monomials(2, degree)`; powers are
relative to geometry.origins, the same-type triangle centroid for either
winding. This replaces the first-vertex convention; supplied raw monomial
coefficients must use that origin. There is no automatic rebasing. Shared field actions
and coefficient transposes consume the same resident CSR. `basis` and
`from_controls` prepare P0–P3 Lagrange/Bernstein fields on device. Controls have
shape `(elements, simplex_basis_count, components...)`. Device `product` accepts
the default componentwise product or explicit `"outer"`, matrix-vector
`"matmul"` and vector `"dot"`; arbitrary host callbacks are rejected. Products
retain full monomial layouts through degree nine.

`ResistanceMaterial` and `AffineResistanceMaterial` accept same-type device
controls. Geometry inverses, transforms, PSD checks, products and packing run in
Warp; only exact symbolic coefficients/index schedules are compiled on host.
`compiled.update_device(resistance_controls, skeleton_controls)` rebuilds its
independent snapshot and contraction coefficients without allocation/readback.
`material.update_device(...)` changes the source model only. Controls must keep
their degree/shape/device/type; changes require rebuilding the model. The field
operation `update_controls_device` changes that control field alone; separately
constructed products/evaluators are snapshots and must be rebuilt. Invalid
controls gate every material output, including empty query rows; a valid update
recovers without rebuilding search. Status inspection remains explicit.

Explicit query/adjacency and compiled coefficient updates advance device integer
generations in stream order, also on graph replay. Saved moments/weights,
field results and material actions retain only their dependency generations.
Saved stage error status remains invalid until that stage reruns successfully;
a valid owner update alone cannot resurrect a failed saved buffer.
Physical transposes, body loads and reconstruction loads reject stale results
with status 7 and NaN outputs; rerun the producing action to recover. Two batches
sharing adjacency invalidate independently. Coefficient-only updates preserve
valid coefficient-transpose weights, but invalidate field/material values.
`check()` diagnoses stale completed results explicitly; updates do not rewrite
every previously returned array. Use the producer's update methods: writing its
owned buffers directly bypasses this lifetime contract. Cross-stream users must
order updates and consumers with their own stream/event dependencies.

F3 preparation passes for current typed 2D triangles: the strict P3 FP32
products now meet unchanged budgets using the centred basis; all degree
combinations through nine and changed-input guards pass CPU/CUDA. Affine
preparation packs live products once. See [field/material preparation](fluxbridge-fields.md)
for the coefficient convention, original before/after errors, directly readable
cost/storage tables and remaining F4–F6 limits. Older integral-conditioning
receipts are not requalified by these pointwise checks.
Point/affine device actions now validate finite velocity/gradient and finite
nonnegative masses; coefficient transposes validate finite loads and finite
nonnegative volumes. Invalid inputs gate all action outputs, including disjoint
rows, through separate device status; valid subsequent calls recover without
rebuilding search or coefficients. Metadata mismatches reject before mutation.
`material_batch.check()` explicitly inspects both integration and last-action
status; it is not part of resident execution. Field batches similarly inspect
the last physical transpose status through `check()`.

After `apply_device`, `material_batch.dissipation` is a same-precision device
array of shape `(1,)`, the deterministic sum of per-query `power`. Its units
are `M L^2 T^-3` (dissipation rate), not time-integrated energy. The retained
reduction hierarchy needs 4113 scalars at 1,048,576 queries (16,452 bytes FP32,
32,904 bytes FP64, including the scalar result). Existing return tuples are
unchanged. Material actions recompute this scalar on every call, including
empty/invalid actions; warmed actions and graph replay allocate nothing.
Bounded query-window streaming is removed. The core evaluator allocates no
per-interaction scratch workspace, so there is nothing to chunk; requests that
needed one are rejected at construction (PLAN.md step 3). Fields and materials
are deprecated and keep their own workspace until they are ported.

For a typed affine material batch, finish the physical velocity-reconstruction
loads with the existing `pullback_gradient` frontend:

```python
batch.apply_device(velocity, masses, velocity_gradient)
pullback_gradient(batch, transpose_action, out=particle_force, status=status)
```

The caller supplies the same linear reconstruction `G` used to produce
`velocity_gradient = G(velocity)`. Its resident callable
`transpose_action(gradient_load, out, status)` must overwrite all of `out` with
`G^T gradient_load`, preserve upstream nonzero status, and launch only same-type
device work without allocation/readback/synchronization. The helper adds the
base force in place: `particle_force = batch.force + G^T batch.gradient_load`.
The gradient load already includes mass. Do not multiply by mass again or choose
a different reconstruction for the transpose. This is physical load assembly,
not AD, and FluxBridge does not install a velocity reconstruction or solver.

`out` is a caller-owned contiguous selected-real `(queries, 2)` Warp array;
`status` is a separate int32 `(1,)` device array. Neither may overlap retained
batch arrays or each other. Metadata rejects before mutation and the material
action must have run first. The helper preserves upstream action status, records
5 for nonfinite physical inputs and 6 for nonfinite/nonrepresentable assembled
forces, and gates all output forces to NaN on failure. Inspect this caller-owned
status explicitly; `batch.check()` still checks the material action alone.
Each call refreshes status, so valid subsequent inputs recover. Empty batches
copy status without invoking the callback. Four launches for the measured
single-kernel transpose (three guards/assembly plus the callback) and one device
status copy need no extra global scratch. The output itself temporarily holds
the transferred load. The old host-result overload rejects. Both ordinary
material batches and prepared streams supply device gradient loads to this
helper; periodic/frame/body-load composition is covered by regression checks.

For material reactions, `batch.prepare_body_loads(element_body, body_count,
torque=True)` prepares a batch-bound device reduction. `element_body` is a
contiguous int32 `(elements,)` Warp array of indices into the caller's body
ordering. Each element belongs to exactly one row, including elements with no
current query interactions. Polygon point materials supply one ownership row
for the whole domain, including its holes, with shape `(1,)`. The output
convention matches `SceneReaction`:
force `(bodies,2)` in world components and torque `(bodies,)` about the body's
world-space centre. Rows can follow `Scene.bodies`; `Body.bodyId` is a label,
not an implicitly dense index. No Scene/provider adapter, host state packing or
separate geometry evaluator is introduced.

```python
loads = batch.prepare_body_loads(element_body, body_count)
batch.apply_device(velocity, masses, velocity_gradient)  # affine example
body_force, body_torque = loads.apply_device(body_centers)
# If ownership changes, rebuild it in the same retained arrays:
loads.update_device(changed_element_body)
loads.apply_device(changed_body_centers)
loads.check()  # explicit synchronizing diagnostic
```

Centres are same-type/device `(bodies,2)` Warp arrays; strided read-only views
are allowed. Changing a centre changes the torque reference point; it does not
move geometry or update search. Unframed batches use world geometry/reactions.
Framed batches retain local
geometry/reactions and return world forces and moments about the supplied world
centres. Ordinary periodic and spanning source-tile conventions are supported in
2D; see [frames and periodic walls](#entry-point-body-sets-and-named-terms). 3D body loads remain
unsupported. The reduction sums element nodal reactions; it does
not weight them by mass a second time. Force units are `M L T^-2`, torque units
`M L^2 T^-2`. P1–P3 Lagrange tests reproduce position and supply torque.
For P0 force only, request `torque=False` and call `loads.apply_device()`
after the material action. For a resident or streamed point material with a
constant skeleton and P0–P3 resistance, request torque and call
`loads.apply_device(body_centers, velocity=velocity, masses=masses)`.
Wendland C2/C4/C6 and cubic spline support this path. The call refreshes
the force from those inputs and integrates the first
spatial moment of the same distributed force about each supplied centre.
For framed batches, supply material-local velocity components and world-space
body centres. A periodic batch integrates the torque on the chosen source tile
using the image shift saved by the search. Streamed loads consume each
window before its adjacency is overwritten. Supplied-affine work requires a
P1–P3 test basis to reproduce position.

Ownership updates invalidate prior body loads even if the ID array keeps
the same address. An eager call or replay of a captured load action refreshes
the device status. `loads.check()` then reads the status from that execution.

Preparation snapshots ownership and groups element rows stably using device
integer sorting/scans. Updates rebuild these arrays without allocation or
readback. Ordinary actions reuse ownership, read current reactions/centres and
reduce at most 128 elements per worker chunk, then bounded partial-load chunks.
Two reused floating buffers hold only requested force/torque components; no
query-pair data or nodal-position array is retained. Empty body rows overwrite
outputs with zero. Reductions taking only reactions require the material
action to have run first. Wrong metadata
rejects before mutation; invalid ownership/centres/reactions record status 5,
nonrepresentable reductions 6, and upstream action errors are preserved.
Nonzero status gates all body outputs to NaN; valid updates/actions recover.
`loads.status` is separate from material status and checked by `loads.check()`.

Qualification is finite: exact-rational/independent-sum reduction checks and
geometric-centre complete-action fixtures pass in both types. A synthetic fixture
with interleaved ownership and every torque centre at the world origin fails
around 2e-5 against 1e-5 in FP32, dominated by inherited nodal material errors.
That failed diagnostic has no established representative body workload and does
not define a general support gate. That historical fixture does not qualify
moving state; current framed and periodic source-tile reductions have separate
checks in the frame contract. Keep measured failures visible with their actual
workload scope.

### Device producer through the existing Core factory

Core's `makeHashMapSlots` selects its typed Warp specialization when given a
Warp radius array and typed device domain parameters:

```python
from warpSPHCore.dataTypes import DomainDescription
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots

domain = DomainDescription(low, high, periodic_flags, 2)
slots = makeHashMapSlots(query_count, domain, radius_bound, device=vertices.device)
particle_grid = slots.update_device(particle_positions, supports)
# Pass particle_grid, slots.hCell and slots.radius to DeviceSearch above.
# Rebuild these same slots after moving particles, before batch.update_device.
```

`low/high` are scalar `(2,)` arrays; `radius_bound` is `(1,)`; positions are
`(N,2)` and supports `(N,)`, all in the selected dtype/device. Periodic flags
are device bool `(2,)`. Periodic search requires explicit opt-in/capacity and
support below half each periodic extent; see [the search contract](fluxbridge-search.md).
Parameters are owned
snapshots. Cell width/counts and particle/cell/hash preparation run on device;
all sort/scan scratch is retained. Core's existing `buildFixed` and `GraphedBuild`
entry points also specialize these slots. No Torch numerical operation or host
scalar extraction is introduced. FluxBridge joins the producer's device status
before traversing its output. Producer failures invalidate the complete action.

The current device-parameter Core producer/search checks include 2D/3D and
ordinary periodic images. Older particle consumers expecting a host `hCell`
remain outside this contract. Body-local frames use this same world producer,
with explicit same-type query conversion; no second particle hash is built.
No native implementation was added. The old host/Torch-input builder still uses
host readbacks/NumPy/wider calculations and eager temporaries; it is not a fallback
for the typed producer. The
[typed-producer comparison](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-typed-producer-20261114/typed-producer.md)
includes its cost as an explicitly unaccepted matched control. Independent host
fixtures in `validation/particle_hash.py` remain oracles, never runtime producers.

### Bounded triangle device actions

`prepare_device(queries, supports, pair_capacity=...)` owns query/support snapshots
and sparse forward/reverse adjacency from the supplied current particle hash.
Capacity bounds query-element pairs; it need not reserve the all-pairs product.
Insufficient capacity gates device status/live counts/outputs; `check()` reports
it explicitly. The old dense host-geometry preparation branch is removed.

`batch.update_device` reuses those buffers and invalidates saved results through
device generations. Every complete launch recomputes moments and weights. Fields
provide `transpose_device(loads, volumes, out)` into caller-owned storage.
Same-layout coefficient/material updates reuse retained storage; type/device/
shape/layout changes require reconstruction. These are physical primal actions,
not AD. See the [ownership contract](fluxbridge-ownership.md) for failures,
shared adjacency, graph replay, explicit stream ordering and source lifetimes.
Pure triangle W⁵ P0 scalar/Hessian requests reduce over forward adjacency by
default and retain zero pair results. `transpose=True` enables the collected
pair results for these resident requests.

For triangle W⁵, `Evaluator.bind_device(adjacency)` accepts fifth-power
scalars, gradients and Hessians through degree nine for C2/cubic, eight
for C4 FP32, seven for C4 FP64 and six for C6. These limits include
the pure powers and their coefficient loads. Raw fifth-power bundles
may include
ordinary kernel jets through cubic weights, the first cone derivatives
and the unweighted support value.
`interpolate_device` contracts
constant element coefficients of shape `[E,C]` into `[N,R,C]` results.
`transpose_device` applies the physical volume-weighted coefficient load to
`[E,C]` using explicitly prepared reverse adjacency. Both actions recompute
the same local weights as the raw path. Higher admitted weights use the
raw action.

### Device differential and local response

`FieldEvaluator(field, differential=True, hessian=True, ...)` compiles one union
of interpolation, gradient and symmetric Hessian requests for typed 2D triangles.
`prepare_device(...)` returns a reusable batch; `batch.launch()` returns device
arrays under `interpolation`, `gradient`, `hessian`, `laplacian`, plus `divergence`
and scalar 2D `curl` for vector fields. Omitting `hessian=True` requests only the
first derivatives. These are physical kernel derivatives, not AD.

Moments are computed once per interaction. Translation and field contraction
consume them immediately, using at most 8 MiB on CPU or 128 MiB on CUDA for
reusable primitive/moment workspace. CUDA uses a coalesced column layout and
at most two blocks per SM; low degrees allocate less than the ceiling. Only
requested field jets survive per interaction for deterministic
query reduction. No global translated-weight or relative-coordinate array is
retained. Differential forward batches omit reverse CSR and its sort by default.
Prepare with `transpose=True` only when physical coefficient loads are needed;
that enables reverse CSR. The default physical sum uses no global correction
pack; the measured compensated alternative remains a private experiment.
Ordinary field/material batches retain the reverse indices used by their
physical transposes/reactions. Output arrays
preserve field shape. `hessian` uses selected-type Warp
`mat22` elements with shape `(N,) + field.shape`, avoiding Warp's four-dimensional
array limit; each element carries its final two derivative axes. Other outputs
use scalar elements, with gradient's final axis of length two.

The existing `differential(field, queries, supports, pair_capacity=..., ...)`
function also dispatches typed inputs to this device action. This one-shot call
allocates preparation; retain a `FieldEvaluator` batch for warmed reuse. Returned
arrays keep that preparation alive. A differential batch prepared with
`transpose=True` accepts `transpose_device(loads, volumes, out)`, where `loads`
is a dictionary containing any subset of its result names and typed result
layouts. Missing loads are zero. This computes physical polynomial coefficient
loads, including both Hessian off-diagonal entries, not geometry AD. Moments and
translated weights are shared across components; the reduction has one writer
per element and no floating atomics or per-pair coefficient-load pack. See
[device consumers](fluxbridge-device-consumers.md) for work/units and measurements.
Three-dimensional integration/consumers remain unsupported. Existing periodic
and moving-frame paths remain regression coverage.

`local_response(D, velocity, forcing, dt, out=(y, B), status=status, ...)` accepts
same-type device `D: (N,2,2)`, velocity/forcing `(N,2)` and `dt: (1,)`. Caller-owned
outputs are `y: (N,2)` and mobility `B: (N,2,2)`; status is device `int32 (1,)`.
It computes `B=(I+dt D)^-1`, `y=B(velocity+dt forcing)` with selected-type scaled
algebra. Its extra branches target synthetic D/dt ranges reaching dt*D=1e60;
those ranges have no linked application requirement and do not justify this
complexity or a general stiffness qualification. See the design audit in HANDOFF.
Resistance has units `T^-1`, forcing `L T^-2`, timestep `T`, mobility is
dimensionless and output velocity `L T^-1`. No timestep-integrated energy is
implied. Strided read-only views over packed material integrals are accepted;
inputs and outputs must not overlap. Shapes/dtypes reject before mutation;
device status 5 reports invalid physical inputs, 6 nonrepresentable results.
Either gates all outputs to NaN; valid subsequent inputs recover. Device 3D
response remains unsupported. Explicit status readback is the caller's diagnostic.
Host-input differential/response branches reject before numerical work. They
are not fallbacks for typed device inputs. Small-batch launch tuning is deferred.

### Extra triangle profiles

`Request(..., profile="cone")` uses the normalized 2D cover cone;
`profile="support"` without derivatives gives unweighted support-clipped area.
`profile="kernel_power5"` uses the [analytic term extension](derivations/fluxbridge-power5-terms.md)
for 2D triangles. Scalars, gradients and Hessians cover all four kernels in FP32
and FP64. All four kernels accept `alpha=(1,0)` and `(0,1)` without
derivatives in mixed powered and ordinary batches. A raw fifth-power bundle
can combine scalar weights through degree nine and fixed-weight kernel
derivatives through degree nine for all four kernels in both precisions.
Both precisions admit every scalar weight through degree nine.
The action reduces resident adjacency by default,
with zero retained pair weights. Explicit `transpose=True` retains the
legacy raw pair cache for unweighted jets and linear scalars. An advanced
powered raw bundle can include ordinary P0/P2 jets, P1 scalars and gradients,
cone gradients or unweighted support area for all four kernels.
The local ordinary plan shares edge intermediates and contracts each
distinct requested output. Other ordinary weighted jets raise
`NotImplementedError` during construction. Repeated or reordered requests
retain their declared output order.
Required units remain `L^(degree-order-4d)` for bulk integrals; a P0 gradient is
`int grad_x(W^5)`, one fifth of which is the tensile vector. The prior rejected
nested beta-series/expanded-endpoint evaluators remain removed. There is no
alternate facade, numerical fallback, precision promotion or AD implementation.
`profile="viscosity_alpha"` supplies the projected-viscosity tensor and its
degree-2..4 Cartesian moment union on 2D triangles and polygons, without kernel
derivatives; its units are `L^(degree-4)`. It contracts shared finite edge
primitives directly into requested results with zero analytic workspace.
See the [derivation](derivations/fluxbridge-alpha-viscosity.md) and
[fixed-wall incompressible integration](fluxbridge-incompressible.md).
`profile="viscosity_morris"` supplies the six regularized scalar/first/second
moments in 2D, with `eta²=0.0025*h²`, no query derivatives and units
`L^(degree-2)`. It shares two finite scalar endpoint primitives and elementary
angular recurrences, with zero analytic workspace. See the
[Morris derivation and planar no-slip balance](derivations/fluxbridge-morris-viscosity.md).
The fixed-tank consumer now assembles both laws' geometric quadratic no-slip
balance and Morris's CSR-local discrete-complement correction, with explicit
coverage/passivity rules. Circular turning frames and moving-body kinematics
are outside that consumer's contract.
Support-indicator derivatives and extra profiles on other geometries fail
explicitly. Triangle support-sector area is available through `sector_area_device`.
A nonperiodic triangle mesh with explicitly authored exterior sides supports
`contact_device` for distance, geometry-frame normal, boundary feature and
optional solid overlap. Body-set contact returns the nearest surface across
all bodies, breaking exact ties by body id, with whole-period images on
periodic axes ([entry point](#entry-point-body-sets-and-named-terms)). See the
[boundary-side contract](derivations/fluxbridge-polygon-domain.md#area-meshes-with-authored-exterior-sides).
Spanning triangle tiles can supply `periodic_seams` to identify paired cut
sides for nearest physical contact on one periodic axis. The solver receives
the world hit, fluid-facing normal, translation velocity and authored feature
row. [Spanning tile contract](#entry-point-body-sets-and-named-terms)

## Fields and permeable material actions

Use `PolynomialField` / `FieldEvaluator` for polynomial contraction and transpose.
`ResistanceMaterial` / `AffineResistanceMaterial` describe resistance and supplied
skeleton motion, then compile to the shared analytic material contractions:

```python
from warpSPHBoundaries.fluxbridge import ResistanceMaterial

# geometry, controls, queries and physical inputs are matching typed Warp arrays.
material = ResistanceMaterial(
    geometry, resistance_controls, skeleton_controls,
    resistance_degree=3, velocity_degree=3,
)
compiled = material.compile(precision=geometry.precision, device=geometry.device, search=search)
batch = compiled.prepare_device(queries, supports, pair_capacity=capacity)
batch.apply_device(velocity, masses)
integrals = batch.prepare_integrals_device()  # borrows the prepared adjacency
A, b = integrals.launch()                    # A=integral(D W), b=integral(D us W)
```

Maintain Cartesian moments, kernel gradients/Hessians, field interpolation and
transpose, work-consistent force/reaction/dissipation and supplied-affine
loads. The downstream matrix must additionally account for density/pressure,
viscosity/Laplacian, cover/W^5 tensile profiles, units, first-order products,
body loads/contact and buffer ownership/replay. Matching just baseline channels
is insufficient. Bulk resistance and surface laws have different measures and
units; do not silently apply one to the other. A pressure/porosity solver and
scheme closures belong to the consuming solver.

## Removed consumer routes

`SceneBoundary` and its module are removed. Scene/Body, representations, poses
and periodic geometry remain reusable geometry abstractions, but evaluation
has no dependency on their old provider machinery. Downstream provider imports
must break and be ported explicitly; no forwarding provider is supplied.

The tag `pre-cleanup-20261128` retains the historical execution sources under
`legacy/retired-runtime/`, including the old native backend, paired implementation,
shape-specific Warp evaluators, Scene providers/fused evaluation and old edge
device backends. The same tag retains their tests. Scene retains geometry,
poses and kinematics. Shared exact kernel definitions and
independent reference mathematics remain available.

`warpSPHCore` is an explicit runtime dependency for the shared typed producer
and distance functions. The removed `native`/`legacy` extras cannot install an
alternate boundary backend. Downstream old provider objects and the old
`wallRepresentation='analytic'` case selector reject explicitly. The supported
case selector is `fluxbridge`; particle boundaries keep their separate physical
model. Unsupported geometry or physics does not choose either model implicitly.

Shape-specific `SolidEvaluator`, `PolygonEvaluator`, `BoxEvaluator`,
`RadialEvaluator`, `PlanarEvaluator`, `CircleEvaluator`, `CylinderEvaluator`,
all disk/shell quadrature evaluators, their specialized workspaces and old
Warp-function aliases are no longer exported by FluxBridge or its explicit
Warp implementation namespace. New work must extend the shared analytic path,
not restore these as aliases or add another facade.

The legacy inventory (`legacy/README.md` at tag `pre-cleanup-20261128`) and
the [archived Warp handoff](../parked/handoffs/fluxbridge-warpsph-port.md)
document the retired numerical and native evaluators.
