# Boundary discretization interface

This is the contract between warpSPH and `warpSPHBoundaries.fluxbridge` for
non-particle boundary bodies. It covers placement, adjacency, evaluation,
term requests, the operations that use them, and body loads. Derivations,
numerical studies and test procedures live elsewhere and are linked where
they apply: [coupling integrals](derivations/boundary-coupling-integrals.md),
[straight-sided moments](derivations/triangle-polygon-moments.md),
[disc moments](derivations/disc-moments.md),
[polyhedral moments](derivations/polyhedral-moments.md),
[validation](validation.md) and the [plan](../PLAN.md).

**Live state.** The Warp δ⁺-SPH and DualSPHysics schemes in warpSPH
assemble wall terms for admitted element-only rosters. Physical qualification
of those configurations is open. A mixed roster keeps the
sampled walls authoritative and exposes its element rows as probes.
The same element callers supply continuity, pressure, mirror viscosity,
exterior shift projection and the local contact-normal impulse. The
pressure and viscosity callers also supply element reactions.

On the CRK experiment branch, a gas-only B7 column uses two single-face
interval bodies. The [continuous extension](derivations/crk-live.md)
requires stationary faces. Reflected gas also admits
[constant-velocity pistons](derivations/crk-piston.md). The
[2D experiment](derivations/crk-planar-live.md) uses reflected gas with
stationary or translating element bodies and excludes rotation. Both
dimensions require a nonperiodic domain and exclude mixed sampled and
element rosters. Sampled walls remain the default. The registered 2D
cases fail containment.

## Ownership

| Owner | Responsibility |
| --- | --- |
| warpSPHCore | Particle search, adjacency and its sizing conventions, pair operators, kernel definitions and point evaluation, lattice factors, linear algebra, precision, periodic arithmetic and device status conventions. Fluid and sampled-wall neighbours share the existing particle operation. |
| `warpSPHBoundaries.fluxbridge` | Place world elements from the consumer's poses, search particles against elements, evaluate requested analytic terms and geometric contact quantities, and perform shared polynomial and material contractions. Formulas stay in their geometry subfolders, with geometry dispatch behind `evaluate`. |
| Existing warpSPH operation modules | Choose analytic terms, supply live fields and body-dependent coefficients, and assemble particle and element results into the operation's physical output. Density, pressure, dissipation and other numerical policies stay with their existing owners. |
| warpSPH runner and rigid-body code | Roster and body state, stage lifetime, acceptance, per-stage load reduction by body, integrator weighting and body motion. |

Each operation contract records its call site, evaluation frequency and
dependencies, inputs and outputs with units, which representation owns each
body, assembly order, lifetime, reactions and acceptance.

## Discretizations and placement

warpSPH owns each `RigidBody`, its pose, the roster and integration. A
body's `discretization` field is empty for sampled particles. Otherwise it
holds a `Discretization(kind, points, radii=None, exposed_edges=None)` that
this library defines and interprets:

- rest points are contiguous `(elements, K, d)` arrays relative to the
  body's centre of mass, as Warp arrays or Torch tensors on the simulation
  device at Core's precision;
- for `intervals`, each filled 1D interval starts with its gas-facing
  endpoint and ends at its solid back endpoint;
- `triangles`: three vertices per filled triangle. A signed surface contact
  request requires one device `uint8` mask per triangle. Bits 0, 1 and 2
  identify the exposed sides AB, BC and CA;
- `polygons`: start and end of each directed edge, with the solid on its
  left. Bounded solids have counter-clockwise outer loops and clockwise holes;
- `discs`: one centre per circle and a separate vector of signed radii. A
  positive radius fills the circle. A negative radius occupies its exterior
  in a nonperiodic domain. The magnitude is the geometric radius in both cases.

`ElementGroups(bodies, device=...)` takes the roster
(`state.rigidBodies`) and builds one world-space group per kind across all
bodies of that kind. Each group stores one body row per element. Inside a
kind, elements are contiguous per body in roster order. All groups share
the ambient dimension `d`, and transforms are `(d + 1) × (d + 1)`.
`groups.update(transforms)` places the elements from the contiguous batch
of transforms of the state's `bodyPoses` rows (warpSPH's
`getTransformationMatrix`). The group buffers stay at fixed addresses
across updates. A roster or element topology change requires new groups
and lists.

## Boundary adjacency

`fluxbridge.BoundaryAdjacency` holds the particle-to-element lists of every
non-particle discretization:
- `bodies`, the roster it was built for;
- their `ElementGroups`;
- `lists`, one `ElementAdjacency` (Core CSR) per discretization;
- `status`, the lists' device status.

It sits beside Core's particle adjacency as
`WeaklyCompressibleSystem.boundaryAdjacency` and is carried to the next
stage and step the same way. Core's `AdjacencyList` is unchanged. Schemes
without a boundary adjacency reject a roster with element bodies before the
first step.

warpSPH's `buildBoundaryAdjacency(state, domain, priorAdjacency,
verletScale=...)` is the boundary search. The δ⁺-SPH step calls it in
region 01, beside Core's `buildVerletList`. Before the first step, the
runner places the element groups with `placeElementBodies(state)`, a
boundary adjacency without lists, checks them (PLAN step 12) and keeps it
as the system's boundary adjacency; the first search reuses its groups and
builds every list. Neither search takes the
other's lists or validity flags. It places the elements at the state's body
poses and reuses each prior list that still covers the stage.

Its host reads are bounded. Eagerly, it reads its own lists' validity flags
once per call that has prior lists, rejects invalid input and
rebuilds stale lists. A list built eagerly reads its total candidate count
through Core's `buildCSROffsets`, and Core's capacity policy sizes the
column buffer from it. Reusing a valid list skips that read. The runner
combines the lists' eager build status with its existing per-step read.
Under graph capture, the lists are kept and their flags go through
warpSPH's `StepDecision`; a stale result reruns the step eagerly.
`boundaryGraphKey` joins the right-hand-side graph key, so a new element
buffer or particle order triggers recapture.

### Adjacency and update lifetime

Each discretization keeps its candidate search in this library and exposes
Core's CSR row contract. Rows are query particles, with offsets and counts.
Columns are live element rows of the group, with padding outside the live
range. The CSR is particle-major: a particle's row lists the elements it
touches.

`build_adjacency(groups[kind], positions, supports, domain, ...)` returns a
Core CSR in `result.csr`. Build outside graph capture, when no prior list
exists or its validity check fails.
- `verlet_scale` multiplies the per-query radii at build time (default one).
- `capacity` uses Core's `CapacityPolicy`; `None` sizes the column array
  exactly.
- `prior` passes the preceding result to reuse its capacity.
- `inPlace=True` with unchanged row and column capacities overwrites the
  prior CSR and its snapshots.

The bounds tree is temporary build workspace.

A list stays valid while its build margin covers particle displacement,
support growth and element motion, including rotation. A row stays covered
if its displacement plus its current support and the maximum element
displacement fit inside its build radius. The element bound uses all
vertices and one periodic translation per body; elements are convex, so
this bounds the whole element. A roster, topology, query ordering or domain
change invalidates the affected list.

Before consuming a list, place the current geometry and call
`result.stale_flag(positions, radii, domain, ...)`, which returns a
one-element device tensor. Supply the same host integer `ordering_key` at
build and use, and change it when particle rows are reordered.
- `STALE` requires a rebuild at the caller's normal boundary.
- `INVALID`, in `result.status` or the flag, rejects the stage through the
  runner's status decision.

A replay that used a stale or invalid list is discarded before its results
are committed. Status and flags stay on the device.

**Periodic axes.** Limit each element's extent to half the period `L`,
measured in a continuous chart. The only periodic operation is Core's
minimum-image displacement from the query to the midpoint of the element's
world-space bounds. Overlap tests, terms, levers and rigid wall velocities
all use the resulting query in the body's chart, and no image is selected.
`element extent + 2 × inflated support < L` guarantees a unique candidate
overlap. Multiple overlapping images need supports comparable to the period
and are out of scope.

## Evaluating interactions

The scheme passes one Warp kernel per discretization to
`BoundaryAdjacency.evaluate` with the stage's positions, supports and
domain, its device inputs and its device outputs. The kernel receives a
dimension-typed view of the CSR and current geometry, `InteractionRows1D`
for intervals and `InteractionRows` for planar operators. By default it
runs one thread per particle. A reduction that assigns work by element
can launch one thread per element with `by_element=True` and consume the
same particle-major CSR. In either launch the particle's row has
`interaction_count(rows, particle)` candidates. `element_interaction`
resolves each one:

- `active`, whether the element overlaps the live support;
- `element` and `body`, the element row and its body row;
- `query`, the particle moved into the element's chart by Core's
  minimum-image displacement;
- `centre`, the body centre in the same chart. `query − centre` is the lever
  of a reaction.

A failed stage has no usable interactions (`interaction_count` is zero).

**Row order and body runs.** Each group stores a body's elements
contiguously, body after body in roster order. `ElementGroup.body_offsets`
bounds those runs, with empty runs for other bodies. The search walks the
bounds tree left first over leaves in
element order, so a row lists its candidates in ascending element order
and each body's candidates form one run.

**Contact geometry.** `body_contact(rows, particle, first)` scans the run
that starts at candidate `first` and returns the run's `body`, the
candidate index `end` after the run, and `offset = x^c_ib − x_i` from the
query to the body's closest point. Each element is measured in its own
chart. When the body overlaps the support, its closest point lies in the
support and its element is in the run. The closest point of each element
(`element_contact_offset`) is:

| Discretization | Closest point to `x_i` |
| --- | --- |
| triangle (filled) | `x_i` inside the triangle; otherwise the nearest of the three clamped edge projections (`ab`, `bc`, `ca` on a tie) |
| directed edge | the clamped projection on the edge: the closest contour point |
| disc (filled) | `x_i` inside the disc; otherwise `c + R (x_i − c)/‖x_i − c‖` |
| disc (cavity) | `x_i` outside the circle; otherwise `c + R (x_i − c)/‖x_i − c‖`. At the centre the evaluator chooses the point on the positive x-axis. |

The per-body directed-edge evaluator uses the local oriented contour to
distinguish an exterior query from one inside the solid within reach of
that contour. In the latter case the occupied-set contact is the query
itself, as for filled triangles and discs. The signed surface request
still returns the contour distance and normal for that contact.

The [pressure caller](#δ-pressure-force-plan-step-13) makes two passes over
each body's run. The first pass finds one contact point for the whole
body and records where its run ends. The caller extrapolates pressure to
that point. The second pass uses the shared pressure coefficient with
each overlapping element's own `G` and records its reaction. Both passes
use slots in the same CSR row. The continuity and viscosity callers
evaluate their terms in a single pass over the row.

Body kinematics come from the state. Poses reach the kernel through
`InteractionRows.poses`, which `buildBoundaryAdjacency` fills from
`bodyPoses`. Velocities are the state's integrated `(B, 3)`
`bodyVelocities = (v_x, v_y, ω)`, passed as an operation input. This adds
no host read, and the library stores no body state.

Each operation evaluates its terms once per interaction and applies its
body coefficients while the element's body is known. It keeps no global
per-interaction storage. Fluid contributions are summed along the
particle's row in the thread, which is deterministic.

## Term requests (PLAN step 11)

The interface was accepted on 3 December 2026. Triangles, directed edges
and discs expose `G` (`kernel_gradient`), `C − λI`
(`kernel_affine_trace`), `L_0` (`kernel_laplacian`), `m_1`
(`kernel_first_moment`) and `L_j` (`laplacian_first_moment`).
Discs also expose the continuum Morris weight `I_0[K_1]` (`morris_weight`).
Triangles, directed edges and discs expose `λ` (`kernel_occupancy`) for
Wendland C2 and C4, the Barecasco cover vector and occupied sector area. [Step 14 checks](validation.md#planar-first-moments-and-c2-occupancy)

**Setup check (PLAN step 12).** `fluxbridge.Term` names each requested
contraction that has an evaluator behind the shared entry point. Each
discretization declares its `TERMS` and any narrower kernel coverage in
`TERM_KERNELS`. The default kernel set comes from `LAYERED_KERNELS`.
`require_terms(bodies, terms, kernel, domain)` decides on the host, from
the roster's discretizations, and rejects with `NotImplementedError` a term
a populated discretization does not evaluate, another kernel, or an element
dimension other than the Core domain's. Every evaluated term covers every
element size and query support, so no support-domain check exists. Disc
terms cover radii smaller than the query support.

The runner's per-step read covers maximum speed and boundary-search
status. A non-finite continuity rate reaches the velocity check through
the density and pressure updates, potentially on a later stage or step.

An operation declares a set of typed bulk moment entries or named contractions
from the table below. A scalar entry is `(profile, α)`. The profile selects
`W`, `K_1`, `W_rr` or the assembled Laplacian `K_Δ` and `α` is a tuple
of `d` non-negative Cartesian exponents. Named contractions select the
vector, symmetric tensor or trace components specified below. The stage
supplies the domain, query, support and kernel through the shared interface.
Field and material coefficients use the same query-centred frame as the
moments. A request selects the entries its contraction consumes. A scalar
request produces one result. The evaluator may form a named contraction
directly. For a contraction or explicit subset, it computes only the
components needed for that request. Shared endpoints
and moments are local to that request and interaction. Any retained output
must name its consumer, layout and lifetime in the operation contract.
Setup checks the requested profile, indices and integration domain for
the discretization. Surface laws use a surface measure and require their
own explicit term.
[Coupling inventory](derivations/boundary-coupling-integrals.md#summary-of-the-core-moment-integrals)

### Interval terms for 1D CRKSPH

`Term.CRK_MOMENTS` admits B7 on `intervals`. These terms use Core's signed
CRK displacement `r = x − s` and a support `H` supplied by the caller.
`interval_occupancy` returns the geometric B7 integral `I0`.
`interval_support_integrals` returns `(I0, U)`, where `U` is the integral
of the absolute query gradient in inverse length units. `interval_moments`
also returns `I1`, `I2` and `D0`, `D1`, `D2`. `Ik` integrates
`r^k W(r; H)` in length measure and has units Lᵏ. `Dk` is the spatial
derivative of the full moment at fixed support and endpoints, in units
Lᵏ⁻¹. When the solid lies to one side of the query, `U = |D0|`.

Build and validate the list with a radius covering both query and source
supports plus any support iterates that reuse it. The supplied live
query support defines `hit.active`. An operation using source support can
iterate every candidate and supply that radius to the term, which clips
the finite interval and returns zero for an empty intersection. The
geometry terms use length measure alone. The consumer supplies the
continued gas state and chooses its number, mass and volume factors.
[B7 derivation and reference](derivations/crk-intervals.md)

**Two-dimensional gas images.** Request `Term.reflected_image` before constructing the
adjacency for a positive single-disc obstacle or a clockwise rectangular
container with four connected directed edges. The rectangle can enclose
one positive disc or one strictly convex counter-clockwise polygon.
For two polygon bodies supply the container first. The two loops share
one polygon group and CSR. The rectangle uses a nonperiodic domain.
Before search, pass the placed `ElementGroups` to
`evaluate` with `validate_reflection` and a shared zeroed scalar output.
It accumulates the maximum penetration depth across groups. A crossed
centre remains a signed query and donor. Invalid geometry and a query
at the disc centre with no radial normal set the shared invalid status.
The physical support can reach or exceed the disc radius. The radial
donor chart is unchanged. `image_count` and `image_geometry`
enumerate a disc's radial map, a container plane and its ending corner,
or a convex obstacle plane. Only the container uses a double reflection.
`reflect_image(geometry, donor, rows, support)` returns the image position in the
query chart, its outward normals for slip and its effective area multiplier.
The multiplier includes the [polygon partition](derivations/crk-planar-live.md#convex-polygon-obstacles)
on a convex obstacle. It is one on container walls and
$(R-d)/(R+d)$ for a radial reflection of a donor at signed gap $-R<d<R$
from a disc of radius $R$. The warpSPH operation owns field reflection and
the choice of gather and scatter supports. The map clips the image before
evaluating finite-edge shares. It may consume candidates outside the query support.
`reflection_search_support` takes the depth as input and accumulates the
maximum required real-pair reach in a copy of the physical supports for Core
search and reuse checks. For the combined polygon group, search elements
to three times the maximum trial support plus twice the penetration depth.
Subtract the depth from the image geometry distance
before early clipping. See [signed search bounds](derivations/crk-planar-live.md#signed-contact-and-search-coverage).
Analytic pressure assembly still requests
`kernel_gradient` independently of image enumeration.
[Disc reach and radial map](derivations/crk-disc-reach.md)

### Boundary term conventions

**Conventions for every term.**

| Item | Value |
| --- | --- |
| Query and frame | Query `x_i = hit.query`, in the element's chart, the same chart as `hit.centre`. Components are along the world axes. `y = s − x_i` points from the query to the source point `s`, and `r = ‖y‖`. |
| Dimension | `d` from Core's domain, fixed per discretization (`_ELEMENT_LAYOUTS`). |
| Kernel and support | The case's simulation kernel `W(r) = C_d h_i^{-d} k(r/h_i)` at the query support `h_i` (gather): Wendland2/4/6 and the cubic, quartic, quintic and B7 splines. Other Core kernels are rejected at setup. With equal wall and fluid supports this is the sampled `SuperSymmetric` pair. |
| Radial profiles | `W`, `K_1 = −W_r/r`, `W_rr` and `K_Δ = W_rr − (d−1)K_1`. `K_1 ≥ 0` for these kernels. |
| Domain and measure | `S = E ∩ B(x_i, h_i)` with geometric area (2D) or volume (3D). The geometric volume weight matches a sampled volume weight when the samples represent that same volume. Triangles and tetrahedra are filled elements. The signed disc radius selects the occupied side of its circle. For boundary-only geometries, volume moments are defined on the solid side of the oriented loops or shell. |
| Moment | `I_α[K] = ∫_S y^α K(r) dV` for a multi-index `α`. |
| Unit support | `I_α[K] = h_i^{sum(α)−ℓ} Î_α[K]`, with `ℓ = 0` for `W` and `ℓ = 2` for `K_1`, `W_rr` and `K_Δ`. Evaluators work at unit support and restore the power. |

**Contractions.** Units are those of the restored physical value. The last
column gives the scalar entries in the definition. A direct evaluator for
the contraction may use an equivalent analytic reduction.

| Request | Definition | Units | Components | Scalar entries |
| --- | --- | --- | --- | --- |
| `G`, gradient (exists) | `G = ∫_S ∇_i W dV = −∫_{∂E∩B} W n_E dS`, with `G_j = I_{e_j}[K_1]` | L⁻¹ | `d` | `(K_1, e_j)` |
| `λ`, occupancy | `I_0[W]` | 1 | 1 | `(W, 0)` |
| Morris weight | `I_0[K_1] = ∫_S −W_r/r dV` | L⁻² | 1 | `(K_1, 0)` |
| `m_1`, first value moment | `(m_1)_a = I_{e_a}[W]` | L | `d` | `(W, e_a)` |
| `C`, affine gradient | `C_ja = I_{e_j+e_a}[K_1]`, symmetric | 1 | `d(d+1)/2` | `(K_1, e_j+e_a)` |
| `C − λI`, boundary trace of `C` (exists) | `C_ja − δ_ja λ = −∫_{∂E∩B} y_j W n_a dS`, since `K_1 y_a = −∂_a W` and `W(h_i) = 0`. Symmetric for a filled element; a directed edge's share is not | 1 | `d²` | `(K_1, e_j+e_a)`, `(W, 0)` |
| `L_0`, direct Laplacian | `I_0[W_rr] − (d−1) I_0[K_1] = ∫_S Δ_i W dV` | L⁻² | 1 | `(W_rr, 0)`, `(K_1, 0)` |
| `L_j`, first Laplacian moment | `I_{e_j}[W_rr] − (d−1) G_j` | L⁻¹ | `d` | `(W_rr, e_j)`, `(K_1, e_j)` |
| `L_ja`, second Laplacian moment | `I_{e_j+e_a}[K_Δ] = I_{e_j+e_a}[W_rr] − (d−1) C_ja`, symmetric | 1 | `d(d+1)/2` | `(W_rr, e_j+e_a)`, `(K_1, e_j+e_a)` |
| `tr(L_ja)`, trace of second Laplacian moment | `∫_S r² K_Δ dV` | 1 | 1 | `(K_Δ, 2e_j)` summed over `j` |

The sign of `G` uses the negative outward-normal flux. A shared scalar
entry such as `(K_1, e_j)` for `G` and `L_j` needs at most one evaluation
per interaction. A trace request returns one scalar.

**Consumers.**

| Consumer | Request | Per-interaction contribution | Reaction |
| --- | --- | --- | --- |
| δ⁺ continuity, region 13 | `G` | `dρ_i/dt += ρ_i (v_i − u_b(x_i)) · G`, with `u_b(x_i) = v_b + ω_b × ℓ` and `ℓ = x_i − c_b` | none (mass rate) |
| δ⁺ pressure force, region 14 | `G` | `a_i += −(1/ρ_i) p_iE G` | per element, pressure channel, central |
| IISPH and ordinary DFSPH projection | `G` | The projection supplies the pressure and rate coefficients at each operator application | per element, at the accepted pressure if the scheme requests loads |
| Affine (hydrostatic) pressure | `G`, `C` | `−(1/ρ_i)(p_iE G + C g_p)` | per element, central |
| Direct viscosity | `L_0` for constant velocity force. Add `L_j` for affine velocity force or constant velocity torque. Affine velocity torque also needs `L_ja` or its trace for planar rigid rotation. | `a_i += ν[(u_0 − v_i) L_0 + B L]`, with `L = (L_j)` | per element, non-central |
| Summation density | `λ` for constant density | `ρ_b λ` | none |
| Linear field and gradient | `λ`, `m_1`, `G`, `C` | For `f = f_0 + g·y`, value is `f_0 λ + g·m_1` and kernel gradient is `f_0 G + Cg` | keep element ownership for tested loads |
| Bulk drag | `λ`, `m_1` for constant resistance and affine relative velocity | `−m_i D_b(w_0 λ + B m_1)` | distributed reaction and work can require higher indices |

For direct viscosity, set `b = u_0 − v_i`. With reaction
`F = −m_i ν(b L_0 + B L)`, its torque about the body centre is
`ℓ × F − m_i ν[Σ_j (e_j × b)L_j + Σ_ja (e_j × B e_a)L_ja]`. Here
`e_j` denotes the Cartesian basis vector. In 2D the cross product is a
scalar and rigid rotation reduces the second sum to `ω_b tr(L_ja)`. In
3D it is a vector and the rotation contribution is
`tr(L_ja) ω_b − (L_ja) ω_b` with `(L_ja)` the second-moment tensor.
[Distributed torque derivation](derivations/boundary-coupling-integrals.md#3-boundary-force-torque-and-work-in-either-scheme)

For products of fields, add the exponents of the factors before requesting
the value moment. Two affine trial and test factors can need
`(W, e_j+e_a)`. In bulk drag, resistance degree `q`, relative-velocity
degree `p` and test degree `t` require value moments through `q+p` for
net force, `q+p+t` for tested load, `q+p+1` for gradient load and
`q+2p` for dissipation. Request only the indices needed by the declared
field and material layouts and contract them with the supplied coefficients.
These are term definitions. Geometry and degree coverage are checked at setup.
[Field products](derivations/boundary-coupling-integrals.md#4-linear-element-fields-and-their-loads) ·
[Material products](derivations/boundary-coupling-integrals.md#5-permeable-bulk-material)

### Volume moments on boundary-only geometry

The directed-edge or oriented-face CSR supplies the boundary within the
support. The compact trace for `G` needs only those pieces. Other volume
moments can also need the integral of their angular weight over the solid
directions at the query. For a strictly exterior query this correction is
zero. If the support is wholly inside the solid, its boundary row can be
empty while `λ = 1` and `C = I`. At the contour the correction uses the
solid angle with the requested angular weight.

Directed edges use the local wall convention. An empty contour row
gives zero for exterior fluid. Penetration deeper than the support is a
containment failure, outside the local wall and impulse scope. The
continuity-density update in `obstaclePair` uses `G` alone.
For each body with edges in range, the first active edge adds the occupied
angle divided by `2π` to kernel occupancy. For sector area it adds
`h²/2` times the angle shared by the solid directions and the requested
sector. All active edges contribute the compact radial tail flux or the
sector-clipped area correction. These signed shares must be summed over
the body. The cover vector needs only the outward normal times the line
integral of `h − r` over the portion of each edge in support.

Full-domain bulk support for a boundary-only discretization needs solid
classification even for queries with an empty boundary row. A consumer
that needs interior bulk moments can use a filled discretization, whose
existing particle-to-element search tests overlap with the solid. A
boundary-only evaluator would need the occupied directions from its geometry
when applying the compact reduction, or the full oriented contour or shell
for the regular reduction. Keep this dependency with the geometry evaluator.
For the compact reduction, the evaluator would have to find a containing
body even with an empty row and apply the correction once in the same
moment accumulation. The correction has body ownership. A request
for a physical per-volume-element load needs volume elements. The
current boundary-only CSR cannot supply the correction on its own, so
full-domain boundary-only bulk requests needing it remain unsupported.
[Compact and regular fluxes](derivations/triangle-polygon-moments.md#from-the-radial-primitive-to-straight-edges)

### Projection ownership

Ordinary DFSPH already calls the IISPH pressure acceleration, rate and
pressure operator. The common element input is the integrated gradient
`G`, with the volume weight of the selected projection. For the fixed-wall
IISPH contact closure the wall acceleration contribution is
`−(q_i/d_i² + q^c_iE) G` and the normalized rate contribution is `v_i·G`,
where `q_i = p_i/ρ_0` and `d_i = ρ_i/ρ_0`. The projection owns the trial
contact pressure and any prescribed wall motion in the source. Compose the
fluid and wall terms in the same pressure acceleration and rate, then use
that operator for the diagonal and the accepted acceleration. The density
and divergence solves retain their own source terms and timestep factors.

The DFSPH Band pressure-boundary variant uses sampled wall rows as pressure
unknowns in the solve. Non-particle element requests for that variant are
unsupported. [Projection derivation](derivations/boundary-coupling-integrals.md#2-pressure-projection-with-a-contact-closure) ·
[DFSPH solver](../../warpSPH/src/warpSPH/modules/dfsph/solver.py) ·
[Band pressure-boundary geometry](../../warpSPH/src/warpSPH/modules/dfsph/pressureBoundaries.py)

### Gradient request by discretization

The same `Term.kernel_gradient` request returns `G_iE` in inverse length
units. For a filled element, integration by parts gives the negative
outward-normal flux of `W` through its boundary. The support boundary adds
zero because `W(h_i) = 0`. On a boundary mesh each oriented piece supplies
its share of that flux for the solid enclosed by the contour or shell.

| Discretization | `G_iE` supplied for one interaction | Pressure load owned by the primitive |
| --- | --- | --- |
| 2D triangle area mesh | Negative sum of the outward fluxes over the three edges within support. | Two force components and one torque about the body centre for the triangle's area. |
| 2D directed polygon | `−∫_{edge∩B} W n dℓ` with the solid on the edge's left and `n` pointing out. | Two force components and one torque for the edge's share of the solid load. |
| 3D tetrahedral volume mesh | Negative sum of the outward fluxes over the four faces within support. | Three force components and three torque components about the body centre for the tetrahedron's volume. |
| 3D oriented triangle boundary mesh | `−∫_{face∩B} W n dS` with the normal of the outward-oriented shell. | Three force components and three torque components for the face's share of the solid load. |

In region 13, warpSPH sums `ρ_i (v_i − u_b(x_i)) · G_iE` over the
particle's row into one continuity rate. In region 14, the Step 13 pressure
caller will use the same request and sum `−p_iE G_iE / ρ_i` into the fluid
acceleration. It keeps the primitive and body indices through
`F_iE = (m_i/ρ_i) p_iE G_iE`
and `τ_iE = ℓ × F_iE`, then reduces the primitive loads by body. The body
velocity and lever use the same periodic chart as `G_iE`. A boundary-mesh
load is a contribution to the body's bulk pressure load. A local surface
traction uses its own surface request.

The live frontend admits the 2D entries. The 3D entries specify the same
solver call sites and require three-component angular velocity and the
3D pose, transform and load layouts from the Body→Geometry migration.
[Straight-sided reduction](derivations/triangle-polygon-moments.md) ·
[Polyhedral reduction](derivations/polyhedral-moments.md)

## Operations

### δ⁺ wall dependencies

An element body can own a δ⁺-SPH step only when every place where sampled wall
rows take part has an element counterpart. The table lists those places and what
earlier working implementations used for them:

- the parked analytic δ⁺ consumer (warpSPH tag `pre-park-20261129`,
  `5092c76:parked/warpSPH-consumer/README.md`). It ran
  the periodic channel, the fixed disc and square wakes, the rolling tank,
  polygon-walled dam breaks and compact moving bodies, with C2 kernels;
- omniSPH (triangle walls, `simulation/fluidMechanics.cpp`);
- openMaelstrom (signed-distance volume boundaries,
  `utility/SPH/boundaryFunctions.h`).

PLAN steps 13 and 15 work through the rows.

| δ⁺ region | Sampled wall rows provide | Parked analytic δ⁺ | omniSPH / openMaelstrom | Element counterpart |
| --- | --- | --- | --- | --- |
| 01 search | wall rows in Core's adjacency | boundary search | triangle lists per cell | `BoundaryAdjacency` (live) |
| 02–06 density, mDBC, Dirichlet, EOS | density, velocity and pressure of the wall rows | none: no wall rows; `λ` only where a summation density is used | `λ` added to the summation density | none for continuity density. Wall pressure becomes the contact pressure (region 14) |
| 08 free surface and `L_i` | wall rows fill the support in the Barecasco cone count, neighbour count and covariance | cone-weighted gradient, clipped support area and sector area; `C` added to the fluid covariance before the pseudo-inverse | openMaelstrom: boundary value and gradient in surface detection | cone coverage and clipped areas ([derivation](derivations/boundary-coupling-integrals.md#cone-coverage-and-directional-count)) and `C`. Active for filled triangles, directed polygons and discs with C2 or C4 and LambdaGrad normals |
| 09–11 ∇ρ, density diffusion | the default Fourtakas variant sums fluid pairs and uses no fitted gradients. The renormalized δ-SPH variant sums fluid pairs with gradients computed using the sampled wall rows | uses the wall-completed `L_i`; no wall term in density diffusion | — | `L_i` row above for a configuration using renormalized δ-SPH diffusion |
| 12 velocity diffusion | wall rows with mDBC velocities | `L_0` (Hessian trace) with a mirror closure along the nearest normal (free slip) or the full relative velocity (no slip); Morris and projected variants with moments | omniSPH: per-body tangential friction from `λ` and the normalized `ΣG` | the parked mirror closure (decided, below): `L_0` for artificial viscosity, the Morris integral for Morris viscosity |
| 13 continuity (and `drift_rates`) | wall rows in the pair sum | `2ρ_i v_i · G` (free-slip mirror) on fixed walls; rigid moments on moving bodies | omniSPH projection: `ΣG` in `α_i`, `−Δt v_i·G` in the source | `G` with the rigid `u_b` (live, agreed). The parked mirror used twice the normal relative velocity |
| 14 pressure | wall-row pressure | `(p⁺ + s p) G + ρ_0 g · C` (hydrostatic through `C`), clamped | omniSPH: symmetric form with wall density `ρ_0` and a contact-centred MLS fit per particle and triangle in the density solve; openMaelstrom similar | `G` with the per-body Taylor pressure and the configured δ⁺ pair form (decided, below) |
| 19 and finalize: no-penetration, shifting | wall normals and wall rows in the concentration | nearest normal and distance for no-penetration and bounce; shift from `G` plus the `W⁵` gradient, then a near-wall Taylor remap of `p` and `v` | openMaelstrom: signed-distance normal removes the normal velocity | ordered exterior shift projection and optional contact-normal impulse (see below) |
| loads | per wall row | separate pressure and viscous body loads | per-body atomic sums | element load section (step 13) |

Beyond `G`, the working implementations needed `λ`, `C`, `L_0`, the cone
coverage and clipped areas, and the contact geometry (closest point,
normal, distance). Tensile shifting also needs `T`. `m_1` and the Laplacian
moments only appear for affine fields, drag and distributed torque.

**First target (decided 2 December 2026).** Fixed obstacles in a closed or
periodic domain, starting with the registered `obstaclePair` (two circles,
or a circle and a square with `circleBox`). It is fully periodic, driven by
mean-flow forcing, and runs with `freeSurface=False` and no gravity. That
turns off free-surface detection and the hydrostatic `C` pressure correction.
The selected Antuono pressure form still switches on negative query
pressure.

The target uses `G` for continuity and per-body contact
pressure, `L_0` for artificial mirror viscosity, ordered contact-normal
projection for transport shifting, and signed local surface geometry
for the fallback impulse. The staged shift applies the existing solver law
to its particle stencil before contact projection. Wall completion of its
concentration gradient remains deferred.
[Fluid-only stencil checks](../tests/test_pressure_wall.py)

**Straight-edge tensile gradient.** For a Wendland C4 triangle or a Wendland C2 or C4 polygon
edge with support radius $H$, write $W=Cw(r)/H^2$ with $r=|x-y|/H$ and $w(0)=1$. The shared
`kernel_tensile_gradient` returns the inverse-length vector
$$
T=\int_{\Omega_b}\left(\frac{W}{W(0,H)}\right)^4\nabla_x W\,dy
=-\frac{C}{5H}\sum_e n_e\int_{e/H} w(r)^5\,ds .
$$
Here $s$ is dimensionless arclength on the clipped edge and $n_e$ points
out of the solid. A directed polygon edge returns its single summand. This follows
from differentiating $W^5$ and using
$\nabla_x W=-\nabla_y W$. The circular support arc contributes zero.
The consumer can therefore complete a shift proportional to
$[1+R(W/W_{\rm ref})^4]\nabla W$ with
$G+R[W(0,H)/W_{\rm ref}]^4T$. Its density weight and displacement
scaling belong to the solver. The periodic triangle and open tank experiments apply this
sum before scaling the displacement.

`edges/tensile_trace.py` writes $w^5$ in the Bernstein basis of $r$ and
$1-r$, whose coefficients are all positive, and contracts it with exact
moments in one of two charts. An interval whose Euler coordinates $x=r+s$
differ by at most a factor of 32 uses the Euler chart on the interval
itself. There $r$ and $1-r$ are quadratics over a linear denominator.
Two fixed twelve-stage Stieltjes fractions seed the outward recurrences
for the scaled moments. Longer intervals combine endpoint primitives
from the foot of the perpendicular. A primitive uses the Euler chart for
$r+|s|\le32d$ and an elementary logarithm otherwise. Symmetric endpoints
share their primitive. This costs at most two seed pairs per clipped edge,
hence at most six per triangle. No wall term calls the general Gauss evaluator.
[Reduction and truncation bounds](derivations/triangle-polygon-moments.md) ·
[Independent triangle and floor references](../maple/72_triangle_tensile_shift.mpl)

**Disc tensile gradient.** For Wendland C2 and C4, a disc returns the same
$T$ along the query's direction from the centre. A cavity (negative radius)
returns its opposite, since $T$ over the whole support vanishes. Other
kernels are rejected at setup. The fifth powers have degrees 25 and 40.
The angular weight raises the degrees of $w^4w'/r$ from 23 and 38 to
27 and 42. `disc_tensile_flux` contracts the weighted polynomials in a
positive Bernstein basis against the shared Carlson arc moments.
[Exact disc reduction](derivations/circle-boundary.md#fifth-power-wall-shift-for-the-two-dimensional-cylinder-wake) ·
[Carlson series](derivations/disc-wendland6.md#a-single-generating-integral-for-the-polynomial-weights) ·
[Maple reference](../maple/73_disc_tensile_shift.mpl) ·
[Registered-disc test](../tests/test_disc_tensile_gradient.py)

Comparing element and sampled walls in `obstaclePair` exercises assembly
and containment under the same compact periodic forcing. The registered
low-blockage cylinder wake uses a larger domain and streamwise Dirichlet
seam buffers. The parked low-blockage disc and square wakes also used
Michel shifting and its wall terms. These are separate physical references.
[Setup limits](../../warpSPH/src/warpSPH/runner/runner.py)

**Wall viscosity (decided 2 December 2026).** Use the parked mirror closure
that produced the wake vortex streets and drag values (parked
`fluxbridgeDevice.py`, kernels `viscosity` and `morris_viscosity`). The
wall acts as a mirror ghost. With no slip, the ghost velocity mirrors the
relative velocity `v_i − u_b(x_i)`, which doubles it. With free slip, only
the component along the contact normal `n_ib` is mirrored. The wall term
follows the case's fluid viscosity law:

- *Artificial viscosity* (`obstaclePair`, `alpha = 0.01`; the earlier
  α/mirror wakes):

      a_i = −2 (ρ_0 ν_α / ρ_i) L_0 (v_i − u_b(x_i)),   ν_α = α c (h_i / 2) / 8,

  where `h_i` is the compact support radius. It needs only `L_0`,
  i.e. the scalar entries `(W_rr, 0)` and `(K_1, 0)`.
  For a fixed disc, the signed `L_0` can be negative even on the fluid
  side of the contour. In that band this closure adds kinetic energy
  to a particle with nonzero relative velocity. See the registered
  [signed disc calculation](../maple/66_disc_wall_viscous_power.mpl).
- *Morris viscosity* (the later Morris/mirror wakes):

      a_i = −4 ν I_0[K_1] (v_i − u_b(x_i)).

  The factor 4 is the doubled ghost velocity times Morris's density ratio
  `(ρ_i + ρ_j)/ρ_i = 2`. `−I_0[K_1] = ∫_S x_ib · ∇_i W / r² dV` is the
  unregularized Morris integral. The disc evaluates its radial primitive with
  the existing factored circular area moments and restores the physical
  factor `1/h²`.

Neither variant carries a regularization or a lattice calibration (decided
2 December 2026). The parked wakes used the sampled operator's
`η² = 0.0025` and a static Morris lattice factor for Wendland2 at
`n_h = 4`. Whether either is needed, and what further work follows, is
decided from the runs.

`L_0` is available through the triangle, directed-edge and factored disc
evaluators. The artificial mirror caller adds acceleration to the stage
dissipation for constant and no-slip element walls in an element-only
roster. The physical Morris caller uses `morris_weight` for discs under
the same mirror conditions. Other physical viscosity laws and other
discretizations for Morris require their own evaluated wall terms at setup.
[Laplacian coverage](../results/consistency-audit/history/integral-work-plan.md#direct-laplacian-for-the-first-target)

The reaction force is the opposite of `m_i a_i` per element. The artificial
mirror caller returns its two force components in the viscous element load
section. The section has a third component only for operators with an
evaluated torque. Distributed viscous torque needs the first moments
`L_j` (or the Morris equivalent). [Reactions](#reactions)

The read-only **affine direct-Laplacian** caller takes a velocity Jacobian
`D_ab = ∂v_a/∂x_b`. For each straight-sided body it uses the plane at the
closest surface point `b`. With normal projector `N = nnᵀ`, tangent
projector `P = I − N`, and wall-relative velocity Jacobian `Dᵣ`, its
solid-side trace and Jacobian are `(0, DᵣN)` for no slip. For free slip they
are `(P[v_i − u_b(x_i) + Dᵣ(b − x_i)], PDᵣP + NDᵣN)`. These are the odd and
even extensions of an affine field satisfying the respective planar wall
conditions. Restore the rigid velocity after reflection. With `q` the
resulting solid-side velocity evaluated at `x_i` and `Dₛ` its Jacobian, the
wall contribution is

$$a_i = \frac{\rho_0\,\nu_\alpha}{\rho_i}\big[(q-v_i)L_0+D_s L_1\big],
\qquad \nu_\alpha=\frac{\alpha c (h_i/2)}{8}.$$

`L_1` is centred at the query. The straight-edge evaluator forms both
moment contractions from one recurrence over each clipped chord. The
reflection is exact for one planar face
and a compatible affine field. At a corner, the closest-surface plane is a
local approximation. The affine caller is evaluated separately from the
time step during qualification.

The two-sided **projected** request uses the same pair direction as the
particle artificial viscosity. For $y=s-x_i$, a solid-side affine relative
velocity $b+By=u_s(s)-v_i$ gives the contracted wall quantity

$$-\int_S \frac{W_r(r)}{r^3}\,y\,[y\cdot(b+By)]\,dA.$$

The caller multiplies this by $\rho_0\alpha c (h_i/2)/\rho_i$, with
mirrored density $\rho_s=\rho_i$. This is the unregularized continuum
form of the two-sided pair kernel. The fluid kernel retains its
$10^{-14}h_i^2$ denominator shift. For the affine extension the caller
reflects the field anchored at the particle, including the evaluation
point. It applies odd relative velocity for no slip and reflects only the
normal component for free slip. Zero Jacobian recovers constant reflected
velocity about a stationary wall.

The projected contraction requests both symmetric angular moments via
`Term.projected_affine`. In unit-support coordinates their compact radial
primitives are $w(r)$ at spatial degree two and
$r w(r)+\int_r^1 w(q)\,dq$ at degree three. Both share one clipped chord
and radial recurrence per edge and kernel layer. A filled triangle adds
the occupied-direction contribution for interior and exact-contour
queries. Pair forces are central, so the reaction torque uses the lever
from the body centre to the fluid query. This request currently supports
filled triangles with the two-sided artificial law. Directed polygons
also need the occupied-direction terms assembled across their edge
row before the operator can be enabled for them.

**No-penetration at an element wall.** The primary wall terms must contain
the fluid in ordinary operation. The contact-normal impulse is a geometric
fallback for exceptional contacts. The caller in
`modules/mdbc/elementWall.py` runs in the existing once-per-step
`impulse` placement (`mdbcNoPenShiftMode`).
For each body whose exposed surface intersects the particle support and
whose signed gap `d_ib = (x_i − x^c_ib) · n_ib` is below `Δx/4`:

    Δv_i = −f(d_ib) min(0, (v_i − u_b(x^c_ib)) · n_ib) n_ib,
    f(d) = 3 − 4 clamp(1/2 + d/Δx, 1/4, 1).

The sampled and element kernels share the ramp. The per-body increments
are summed into `elementWallImpulse` on the finalized system, in velocity
units. For an element-only roster, the existing impulse placement applies
this correction and reports it in the step diagnostics. The impulse uses
the closest point on the exposed solid boundary,
its outward normal, and its signed gap. The surface query is distinct
from the occupied-set contact used by pressure at and inside a filled body.
For filled tessellations, that boundary excludes interior partition edges.
For example, the exposed boundary of a square tiled by two triangles is
its four sides. The shared diagonal is inside the solid, even when it is
closer to the query than any of the four sides. Triangles and polygons
share the oriented contour reduction. Triangle edges are oriented with
the solid on the left using the winding of their owning triangle.
At a vertex on the contour the normal bisects the incident outward
normals. Where different surface points are equally near, the reduction
selects one. The radial evaluator supplies the outward normal of a single
disc per body. The setup check requires the triangle exposure masks and
rejects composite disc bodies for this request.

The existing impulse runs after the configured transport shift. Its
element adjacency must be valid at the shifted positions. When both
callers evaluate, finalization checks the existing list once with the
support enlarged by the magnitude of the applied shift. Both evaluations
use the live support at their own positions. For polygons,
the existing directed-edge list supplies the nearest exposed edge wherever
the contour lies within the particle support. The signed gap and outward
normal are needed for those local contacts, including shallow interior
contacts. Penetration beyond a full support radius is a containment failure
in qualification. It is outside the local impulse's recovery scope.
For qualification, compare containment with the fallback disabled. Report
signed crossings separately from exterior particles inside the impulse band,
and count applied velocity corrections from the step's diagnostic.

The [exact signed-contact controls](../maple/63_signed_wall_contact.mpl)
use the `obstaclePair` circle and square at their configured scale. They
check exterior, on-surface and interior points, the impulse cutoff and
recession, and a point nearer the triangle partition than the exposed wall.
The impulse reference includes rigid wall velocity at the contact point.

**Representation of the target obstacles.** With `wallRepresentation=elements`,
`obstaclePair` clips the initial fluid lattice with the same solid SDFs as
the sampled case and puts its discs or directed square boundary in the
existing rigid-body roster. The `elementDiscs` and `elementCircleBox`
variants select this representation and default to `mdbcNoPenShiftMode=off`.
An explicit solver override enables the fallback for its separate checks.
Setup checks availability of the
configured surface, density, transport and contact operations.
[End-to-end results](../results/step15/)

**Shifting at an element wall.** The exterior normal projection in
`modules/shifting/elementWall.py` visits each body whose elements overlap
the live particle support. In the order
of the existing discretization and body runs, it removes the part of the
shift pointing into that body using `s ← s − min(0, s·n_ib) n_ib`. An
exterior query takes `n_ib = (x_i − x^c_ib)/|x_i − x^c_ib|` from the existing
per-body pressure contact. A zero contact offset has no direction, so the
projected shift is zero there. The checks reproduce the specified ordered
operation on exterior fluid. The signed geometry supplies the normal for
the separate contact impulse.

Shifting runs at finalization on the accepted positions, so it needs a
boundary adjacency valid there. As in PLAN step 7, that is the reused list
after its validity check, or a rebuilt one. Neither stage changes the
treatment of periodic seams, which shift like the interior.

After `shiftTransport` restores the unshifted accepted positions, finalization
places the elements at the accepted poses and checks the existing lists.
The caller takes the computed shift and returns `elementWallShift` on the
finalized system, an `(N, 2)` tensor in length units. An element-only
roster applies the projected shift. A mixed probe roster applies the
original shift and retains the projection as a diagnostic. Whole-step CUDA
replay returns its own copy and uses the runner's existing decision check
for stale lists.

### δ⁺ continuity

| Owner | Entry point |
| --- | --- |
| this library | `fluxbridge.kernel_gradient(rows, particle, hit, kernel)` (Warp), resolved at setup by `fluxbridge.require_terms(bodies, (Term.kernel_gradient,), kernel, domain)` |
| warpSPH | `modules/momentum/elementWall.py`: `requireContinuityWall(state, config)`, which requests `CONTINUITY_TERMS = (Term.kernel_gradient,)`, and `continuityWallRate(boundary, state, domain, kernel)` |
| warpSPH | `runner._requireElementBodies` rejects other schemes after the initial conditions and checks the roster again after checkpoint restore and its case hook. `runner._requireElementTerms` calls `requireContinuityWall`, places the groups with `placeElementBodies` and keeps them for the first search |
| warpSPH | Region 13 evaluates a separate element rate for the stage. `drift_rates` checks the boundary adjacency at its configuration and passes it to `computeMomentum` for an element-only roster |
| warpSPH | `_deltaSPH_rhs` returns `(update, adjacency, state, boundaryAdjacency, continuityWallRate, pressureWallAcceleration, viscosityWallAcceleration, stageLoads)` when elements are present |

**Form.** The sampled operation is
`dρ_i/dt = −ρ_i Σ_j V_j (v_j − v_i) · ∇_i W_ij`. For each element body `b`
in the support:

    dρ_i/dt |_wall = −ρ_i Σ_b (u_b(x_i) − v_i) · G_b(x_i),
    u_b(x) = v_b + ω_b × (x − c_b).

`∇_i W` is parallel to `y`, so the rotational part integrates exactly to
`ω_b (ℓ × G_b)`. The rigid velocity is needed only at the query.
[Derivation](derivations/boundary-coupling-integrals.md#1-wcsph-with-contact-pressure-held-constant-on-each-element-set)

| Item | Value |
| --- | --- |
| Call site | Region 13 of `_deltaSPH_rhs` for the stage rate, and `drift_rates` with the drift velocity when `timeCentredContinuity` is active in the integrator |
| Inputs | positions, supports, densities `ρ_i` (kg/m²), velocities `v_i` after region 05, `bodyVelocities` |
| Output | `dρ/dt` in kg m⁻² s⁻¹, summed over all element bodies and discretizations into a separate rate per query |
| Wall velocity | The rigid `u_b` for every wall BC type, the impermeability condition. Near a flat wall `G` is normal, so this matches the normal component of the mDBC free-slip and no-slip velocities (agreed). |
| Assembly | Added to the particle continuity rate for an element-only roster |
| Lifetime | Evaluated per stage. A rejected stage discards it through the existing decision path. No host read. |
| Reactions, retained intermediates | none |

**Representation ownership.** For the active target, density evolves by
continuity, pressure uses the per-body Taylor value, and the supported
diffusion, transport and contact operations are checked at setup. The
mixed-roster probes still show the element rate separately from the
accepted sampled update.

**Evaluation and checks.** Triangles and polygons share one directed-edge
kernel trace ([derivation](derivations/triangle-polygon-moments.md),
[`edges/kernel_trace.py`](../src/warpSPHBoundaries/fluxbridge/edges/kernel_trace.py)).
Discs use the [factored circular arc reduction](#disc-terms).
[`tests/test_continuity_wall.py`](../tests/test_continuity_wall.py) adds
triangle, polygon and disc bodies to `openFlow`, `movingObstacle`,
`drivenSquare` and `obstaclePair`. It compares `G` and the returned rate
with [`maple/27_continuity_wall.mpl`](../maple/27_continuity_wall.mpl) on the
same inputs, in FP32 and FP64 on CPU and CUDA. It covers all seven kernels
at the first stage, periodic seams and rotation. Its tolerance is
`ε (C/h)(6 · steps · Σ|c| + 8 L/h)`, with `L` the domain extent. The step count is
the kernel degree plus four for discs and the kernel degree for straight sides.
Throughput: `scripts/bench_continuity_wall.py`.

### δ⁺ pressure force (PLAN step 13)

**Mirrored wall.** With `elementMirrorPressure=true` and the unrenormalized
fluid sum (`pressureForceTerm=nonConservative`), the element pressure is
$2p_i$. For an element with integrated gradient $G$, the acceleration is
$-2p_i G/\rho_i$ and the continuity rate is
$2\rho_i (v_i-u_b(x_i))\cdot G$. The time-centred density drift uses the
same rate with its own velocities. The rigid reaction is the opposite
fluid force. Relative wall work cancels against compression work per
particle. Hydrostatic rest also requires the discrete fluid force, the
wall force and gravity to sum to zero.

**Surface support.** The cover vector integrates the unit vector
from source to query over the occupied disk. The sector axis points from
the query towards the prospective free surface. The supplied sine and
cosine are for the sector half-angle in $[0,\pi]$. A zero axis requests
the full disk. Both outputs have units of area. The consumer divides by
the nominal particle area $\Delta x^2$ to complete the particle cover and
counts. It adds $C=(C-\lambda I)+\lambda I$ to the fluid covariance
before computing the LambdaGrad normals. Barecasco classification and mask
dilation use the combined support.

The first pass calls `support_integrals` once and receives occupancy,
cover vector, total area and the affine trace $C-\lambda I$, in that order.
On a disc, occupancy, cover and both principal trace components share
one set of centred Carlson moments. Only the first four coefficients are needed for the
unit-vector integral. The second pass uses `sector_area` with the axis
from the combined particle and wall cover. For a circular cavity, subtract
the disc area from the requested sector and reverse the cover vector.

In support units put the query at the origin and the disc centre at
$(d,0)$ with radius $R$. The area integral has boundary flux
$(y\cdot n)/2$. The support rim contributes half its retained angle,
and radial cuts contribute zero. On the upper half of the solid rim
$y=(d-R\cos p,R\sin p)$ the primitive is
$R(Rp-d\sin p)/2$. For an inward-axis sector from zero to $a$ in
$[0,\pi]$, retain the part satisfying $R\sin(a+p)\le d\sin a$.
This removes at most one interval from the rim in the upper half-plane.
Reflection and subtraction of the two endpoint integrals handle arbitrary
axes and sectors wider than a half-plane. Multiply by $h^2$ for area.

**Trace of `G`.** The sampled operator in
`modules/pressure/_warp_surfaceAware.py` gives
`a_i = −(1/ρ_i) Σ_j (m_j/ρ_j) p_ij ∇_i W_ij`. The element closure uses
geometric volume and a contact pressure `P^c_ib` per fluid particle and
body (below). An element adds `a_iE = −(1/ρ_i) p_iE G_iE`. The pair
pressure takes the same `pressureForceTerm` form with `P_j → P^c_ib`:

| Form | `p_iE` |
| --- | --- |
| `conservative` | `P^c_ib − P_i` |
| `nonConservative` | `P^c_ib + P_i` |
| `Antuono` | `P^c_ib + P_i` if `P_i ≥ 0` or `i` is on the surface, else `P^c_ib − P_i` |
| `i` / `j` | `P_i` / `P^c_ib` |
| `symmetric` | `(P^c_ib/ρ_0² + P_i/ρ_i²) ρ_i ρ_0`, with the rest density `ρ_0` as the wall density (decided 3 December 2026, as omniSPH) |

Every form is constant on the body for a query, so it factors out of the
element integral. The outer `−1/ρ_i` cancels the query density in the
symmetric coefficient, giving `−ρ_0 (P^c_ib/ρ_0² + P_i/ρ_i²) G_iE`.
In the sampled operator, `V_j = m_j/ρ_j` and the same cancellation give
`−m_j (P_j/ρ_j² + P_i/ρ_i²) ∇_i W_ij` per neighbour.

`pressureForceRenormalized` defaults to false. An explicit request applies
the sampled operator's gated matrix `L_i` along the row and returns
`−(1/ρ_i) p_iE L_i G_iE`. It requires active surface detection with
`LambdaGrad` or `Maronne` normals, which supply the covariance inverse.
Setup rejects an element request without those inputs. Renormalized
pressure leaves the sampled and element pressure loads unmeasured. The
distributed reaction and its additional torque requirements are given below.

| Owner | Entry point |
| --- | --- |
| this library | `fluxbridge.kernel_gradient` and `fluxbridge.body_contact` ([contact geometry](#evaluating-interactions)), resolved at setup by `require_terms` |
| warpSPH | `modules/pressure/elementWall.py`: `requirePressureWall(state, config, schemeConfig)` and `pressureWallAcceleration(boundary, state, config, schemeConfig, pressureGradients, stageLoads, renormalizationState)`. The pressure caller shares the sampled Warp pair-pressure function |
| warpSPH | `runner._requireElementTerms` checks pressure and continuity before boundary search. The two callers share the setup domain check for their common `G` request |
| warpSPH | Region 14 of `_deltaSPH_rhs` computes `∇P_i = computeGradRhoL(..., renormalizationState_, field=pressures)` and calls `pressureWallAcceleration` after `computePressureForceSurfaceAware`. The returned stage contributions are listed under [continuity](#δ-continuity) |

| Item | Value |
| --- | --- |
| Call site | Region 14, once per Runge–Kutta stage, eagerly or inside the captured RHS graph |
| Inputs | positions, supports, kinds, masses, densities, pressures, `surfaceIndicators` (Antuono switch), the stage's `∇P_i`, `ρ_0` (`symmetric`) and the gated `L_i` (renormalized force) |
| Output | `(N, d)` acceleration in m s⁻², summed over all element bodies and discretizations. Non-fluid rows receive zero. Uncorrected pressure also writes element reactions |
| Evaluation | One thread per particle visits its row body by body: `body_contact` gives `x^c_ib − x_i`, then every active element of the run adds `p_iE G_iE`. Only fluid rows act |
| Lifetime | Per stage. No host read and no per-interaction storage |
| Assembly | Added to `dvdt_pressure` for an element-only roster |

**Contact pressure (decided 2 December 2026).** One contact point and one
extrapolated pressure per particle and body:

    x^c_ib = closest point of body b to x_i,
    P^c_ib = P_i + ∇P_i · (x^c_ib − x_i).

- *Contact point.* For an exterior query, if a body overlaps the support,
  its closest point lies within the support. Find it over the body's
  elements in the existing CSR row. Use the displacement from the query
  in the selected element's periodic chart. Either minimizer is valid if
  the computed distances tie at Core precision. For a filled element
  containing the query, the closest point is the query itself. The
  directed-edge reduction uses the oriented local surface sign to
  implement the same convention for interior contacts in reach of the
  contour.
- *Gradient.* `∇P_i` is warpSPH's renormalized gradient
  `computeGradRhoL(..., L, field=pressures)` over the particle adjacency. It
  uses the stage matrix when supplied. With `L=None`, the existing
  operation computes covariance. The resulting gradient is shared by all
  body contacts for that fluid particle in the stage.
- *Use.* `P^c_ib` is the contact pressure of every element of body `b` for
  this query. The common coefficient keeps interior triangle edges and split
  polygon edges cancelling for the selected contact pressure.
- *Model.* This is the δ⁺ per-body Taylor closure. It uses the fluid
  particle's own pressure and a gradient from its existing particle
  neighbourhood. In omniSPH's default triangle path, each triangle has
  its own contact point. `calculateBoundaryPressureMLS` gathers fluid
  samples within `h_i` of that point, starts from their kernel-weighted
  mean pressure and adds a linear correction about their weighted
  centroid using a 2 × 2 pseudo-inverse. The implementation uses
  kernel-area weights for the pressure moment and unweighted outer
  products for the matrix. `computeBoundaryPressure(true)`
  applies the fit to the current density-solve iterate, clamps pressure
  to nonnegative values and uses the symmetric force. Step 13's
  `symmetric` option uses the same density factors with the Taylor
  pressure. The registered checks use the Antuono form and pass
  extrapolated pressure through the configured pair law without an
  omniSPH-style clamp.
  [omniSPH source](../../omniSPH/simulation/fluidMechanics.cpp)

  Integrating the same Taylor field over the solid gives
  `P_i G + C ∇P_i` and requires qualified `C`.

**Reaction.** The element's load from query `i` is the opposite of the
fluid's term, `F_iE = −m_i a_iE = (m_i/ρ_i) p_iE G_iE`. With `p_iE` constant
on the element and `∇_i W ∥ y`, every contribution acts along a line
through `x_i`. The torque about the body centre is therefore exactly
`τ_iE = ℓ × F_iE`, a scalar in 2D. For a filled triangle or tetrahedron,
`F_iE` is the force on that element's volume. For a directed edge or mesh
face, it is the piece's share of the boundary reduction: the body sum is
exact, but the piece is not a local surface traction.

Under a renormalized force the distributed reaction
`(m_i/ρ_i) p_iE L_i K_1 y` is not central. With `y = s − x_i` its torque is
`ℓ × F_iE + (m_i/ρ_i) p_iE Σ_ab C_ab (e_a × L_i e_b)`. Writing
`C = λI + B` with `B = C − λI` (`B_ab = −∫ y_a W n_b dS`), the `λ` part is
`λ (L_yx − L_xy) = 0` for the symmetric `L_i` (Core's spectral inverse), so

    τ_iE = ℓ × F_iE + (m_i/ρ_i) p_iE [(L_i Bᵀ)_yx − (L_i Bᵀ)_xy],

The candidate needs `G` and `B`, with the expensive geometry and kernel
endpoints shared across both requests. A directed edge supplies its share
of `B`. The added term can survive even for symmetric `L_i`, so this
distributed torque does not in general equal the opposite torque of the
fluid point force. Enabling this load requires a torque convention, a
shared evaluator and registered-case qualification for both force and
torque. The pressure caller leaves it unmeasured.

**Accumulation (decided 2 December 2026).** Reactions sum over the particles
touching an element, the transposed direction of the particle-major CSR.
They are added into the element load section with device atomics, with no
transposed list. Atomic sums are not run-to-run deterministic. Element and
body loads are therefore compared within a summation-order tolerance, of
order `n ε Σ|F_iE|` for `n` contributions, in replay and eager comparisons.
Fluid outputs and sampled-row loads stay bitwise. Loads only measure, so the
variation never reaches the simulated state.

**Checks.** [`tests/test_pressure_wall.py`](../tests/test_pressure_wall.py)
adds triangle, polygon and disc bodies to `openFlow`, `movingObstacle`,
`drivenSquare` and `obstaclePair` and observes the region 14 call and the
step's return. [`maple/61_pressure_wall.mpl`](../maple/61_pressure_wall.mpl)
evaluates on the same inputs, including the step's `∇P_i`: the closest point
of each body in closed form, `G` per element, and the acceleration with the
step's pair form, on stratified rows of every stage. On the last stage
(the fluid starts at rest) it covers every fluid row in reach of an element
and gives each element's reaction and each body's opposite fluid force and
torque about its centre. The step's own outputs balance: the fluid's total
element-wall force cancels the element bodies' total reaction. A disc's
central torque is checked as an absolute residual and reported against the
body's torque scale. The same module checks that `obstaclePair`'s sampled
updates, loads and fields are bitwise unchanged by element probes, that a
`drivenSquare` CUDA replay matches eager element and body loads within
`2 n ε Σ|F_iE|`, with everything else bitwise. The Maple runs use the
cases' configured pressure form (Antuono). Separate opt-in runs check the
renormalized acceleration and load coverage. The staged Maple reference
takes the step's gradient as input and leaves sampled wall rows in the
`AllToAll` particle stencil. A second check prescribes an affine pressure
on the frozen fluid rows of both `obstaclePair` variants. It checks the
gradient against the known field, then checks the constant-contact
acceleration against Maple. The production gradient is still evaluated
from the stage's evolving pressure field. The symmetric and renormalized
accelerations still need independent reference qualification.
[Fluid-only stencil checks](../tests/test_pressure_wall.py)
The `C − λI` term itself is checked in
[`tests/test_affine_trace.py`](../tests/test_affine_trace.py).

### Disc terms

Every disc term is one function in `discs/` behind the shared entry point.
Discs are wired through placement, search, dispatch, the warpSPH operations,
the registered-case probes and the benchmark. Check standalone and joint
requests against the same independent area moments.

The gradient `disc_kernel_gradient` (`discs/terms.py`) evaluates the
factored Carlson arc reduction (`discs/factored.py`) for every radius and
query position, including `openFlow`'s one-support obstacle. Its Maple
reference is the exact elliptic arc result of `MomentReference`
([`maple/27_continuity_wall.mpl`](../maple/27_continuity_wall.mpl);
[disc moments](derivations/disc-moments.md)).

`disc_affine_trace` gives `C − λI` as a standalone request. The pressure
caller uses only `G`. With `â` from the disc centre to the query, `b̂ ⊥ â`,
`d = |x − c|/h`, `ρ = |R|/h`, `a = |d − ρ|`, `b = d + ρ`, `r` the query
distance in supports and `L = r² − a²`, reflection leaves

`C − λI = −sign(R) (C₂/d²) [I_a â âᵀ + I_b b̂ b̂ᵀ]`,
`I_a = ∫ w (2d(ρ − d) − L)(2dρ − L) du`,
`I_b = ∫ w (r − a)(r + a)(b − r)(b + r) du`,

over the half-angle `u` at the centre. `factored.disc_trace_moments`
contracts each kernel layer with these linear factors in the gradient's
Carlson measure. On $[a,q]$ with half-width $h_0$ and midpoint $m$,
form $b-m$ as $(b-q)+h_0$. On a complete arc this retains $h_0$ even
when $b$ and $m$ round to the same radius.
A concentric query gives `−sign(R) π C₂ ρ² w(ρ) I`.
[`tests/test_affine_trace.py`](../tests/test_affine_trace.py) compares it
on registered disc cases with the area moments `I_{e_j+e_k}[K_1]` and
`I_0[W]` in [`maple/62_affine_trace.mpl`](../maple/62_affine_trace.mpl).
The Couette cavity checks the exterior disc.

## Body loads

Each right-hand-side evaluation of a scheme that supplies body loads owns one
`StageLoads` from `newStageLoads(state)` (warpSPH `rigidBody/loads.py`),
zeroed for that evaluation:

- `bodies`, `(B, C, 3)`: force x and y in N and torque about the body centre
  in N m, per channel `BodyLoadChannel.pressure`, `viscous` and `gravity`.
  Values are per unit depth in 2D; this is the planar packing of a
  `d`-component force and a torque.
- `measured`, `(B, C)`: whether some operation evaluated the force on that
  body in the channel. For an element torque, check the section's width.
- `walls`: for each channel measured on sampled wall rows, the `(P, d)`
  force per row, allocated by `wallForces(loads, state, channel)` on first
  use, in `SampledWallRows` order.
- `elements`: for each channel measured on elements, a
  `{discretization: (E, components)}` load per element in the boundary
  adjacency's element order. It has force x and y and, when evaluated,
  torque about the body centre in its third component. The body packing
  keeps its third slot even for a force-only element channel.
  `elementLoads` allocates the section and marks the force measured.

`withRoster(state, bodies, ...)` sets a roster together with its
`SampledWallRows`. That holds the sampled bodies' wall, ghost and placed
rows body after body, each row's owner, each body's row count (zero for
element bodies), the rest levers and the sampled bodies' roster rows. It is
built once. Attach, layout permutation and restore go through it, and a
roster set without it is rejected at the first evaluation.

`reduceStageLoads(loads, state, boundary)` sums each body's rows with warpSPH's
`segment_sum` over the prepared row counts. Torques are `(x_b − c) × F_b`,
from the lever `R(θ) r_b` of each sample's rest position. Element sections
use Core's Warp segmented reduction with the group's fixed body offsets
and identity element indices. It adds directly into the body channel.
Element torques are already about the body centre. For an element-only
roster, measured pressure and viscous loads come from the terms applied
to the fluid. Loads are a step
return: a rejected evaluation discards them with its update. They add no
host read. Replay validation compares coverage, sampled loads and solver
outputs bitwise. For atomic element load channels it compares finiteness
patterns at capture validation. The registered-case tests check element
and body force and torque against physical summation bounds on accepted
replays.

Channels in the δ⁺-SPH step (other schemes supply no loads and reject
dynamic bodies before the first step):

- **Gravity.** `computeGravity(..., bodyLoads=loads.bodies)` adds each
  dynamic body's weight `m g`, with no torque, under uniform directional
  gravity. Prescribed bodies take no weight. Dynamic bodies under
  point-source or potential-field gravity are rejected.
- **Pressure.** `computePressureForceSurfaceAware(..., stageLoads=loads)`
  measures the force on each sampled wall row. A fluid particle `f` takes
  `a_f = −(1/ρ_f) Σ_b V_b p_fb ∇_f W_fb` from wall row `b`, with its own pair
  pressure `p_fb`. The force on `b` is the opposite of `m_f a_f`. warpSPH
  evaluates it with the existing operator at the wall rows over their fluid
  neighbours (`FluidToBoundary`, `nonConservative` form). The query pressure
  is `P_b`, the reference pressure is the fluid's share of `p_fb`, and the
  result is multiplied by `m_b`. With the `symmetric` form or a
  renormalized force (`pressureReactionAvailable`), the channel stays
  unmeasured and the fluid solve is unchanged. An element body's pressure
  load is its elements' reactions
  ([δ⁺ pressure force](#δ-pressure-force-plan-step-13)).
- **Viscous.** The element artificial mirror caller returns the force
  opposite to its fluid contribution. It fills the two force components.

Pressure and viscous channels measure; they never move a body.
`bodyRates(state, loads.bodies)` gives a dynamic body `dv/dt = F_g / m` and
`dω/dt = τ_g / I` from the gravity channel alone. A prescribed body uses its
stage acceleration. Two-way coupling and body–body interactions are out of
scope.

**Wall acceleration.** Before each δ⁺-SPH stage,
`setBodyAccelerations(state, gravityConfig, t)` sets the state's `(B, 3)`
`bodyAccelerations = (a_x, a_y, α)` at the stage time, which is a device
tensor (PLAN step 9). The value is `g` for a dynamic body,
`prescribedAcceleration(t)` for a prescribed body that has one, and zero
otherwise. It reads nothing from the device. Placement gives each sampled
wall and ghost row `a + α J r − ω² r`, which the default `english2025` mDBC
density reads. Finalization sets the accepted state's accelerations at the
accepted time before placing its walls. It then reapplies prescribed
Dirichlet velocities on the placed rows only
(`enforceDirichlet(..., fields=('velocities',), rows=...)`).

**Checks.** Body loads and kinematics are checked by
- [`tests/test_wall_acceleration.py`](../tests/test_wall_acceleration.py):
  closed-form rigid wall kinematics;
- [`tests/test_body_loads.py`](../tests/test_body_loads.py): exact
  trajectories from [`maple/29_body_trajectory.mpl`](../maple/29_body_trajectory.mpl);
- [`tests/test_pressure_loads.py`](../tests/test_pressure_loads.py): Newton's
  third law per body.

All three run on CPU and CUDA in FP32 and FP64.

### Reactions

A reaction derives from the same interaction the fluid uses and is added to
the primitive that receives it: a sampled wall row or an element. A central
term (each contribution parallel to the separation between query and wall
point) has torque `(x_i − c) × F` exactly. A non-central term supplies the
analytic first moment of its traction, and its contract says so.

## Source layout

- `fluxbridge/adjacency/`: CSR construction and its search and validity
  kernels.
- `fluxbridge/elements/`: placement.
- `fluxbridge/types/`: boundary records and Warp layouts.
- `fluxbridge/math/`: general helpers, including the shared truncated-power
  table of the simulation kernels.
- Shape-specific integrals live in `triangles/`, `polygons/` and `discs/`,
  and each shape's closest point in its `contact.py`. `fluxbridge/contact.py`
  dispatches the closest point and scans a body's run.
- Straight-edge integrals shared by triangles and polygons live in
  `fluxbridge/edges/`, one module per integral family with all its
  components and orders. As evaluators are adopted, occupancy goes in
  `occupancy.py`, affine traces in `affine_trace.py` and Laplacian fluxes in
  `laplacian.py`. The segment closest point shared by triangles and
  directed edges reuses the segment projection in `math/bounds.py`.
