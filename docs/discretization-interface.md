# Body discretization and SPH interactions

warpSPH owns each `RigidBody`, its pose, the body roster, and integration.
The body's internal `discretization` field is empty for sampled particles.
An attached non-particle discretization is defined and interpreted by
`warpSPHBoundaries`. Sampled bodies supply the wall terms used by the solver.
Element bodies currently supply a read-only δ⁺ continuity rate.

## Particle and element contributions

The particle state and its Core adjacency already include fluid and sampled
wall rows. Core's particle operation selects the applicable kinds and
evaluates those interactions together. For density, the existing
`computeDensities` call already accepts a wall contribution in density
units and adds it before the shared density correction.

A non-particle discretization supplies one world-space element group per
kind across all bodies of that kind. The group stores one body-row index
per element, corresponding to particle body ownership. Use the frontend
body roster to map stable body IDs to those rows. Use the same transform
for every element of a body.

Assign a `Discretization(kind, points, radii=None)` to the body's
`discretization` field. Rest points are contiguous `(elements, K, 2)` arrays
relative to the body's centre of mass. Use `triangles` with three vertices,
`polygons` with the start and end of each directed edge (the solid on its
left, so closed solids run counter-clockwise), or `discs` with one
centre and a separate vector of radii. Supply Warp arrays or Torch tensors
on the simulation device at Core's precision.

`ElementGroups(bodies, device=...)` takes the rigid-body roster of
warpSPH's particle state (`state.rigidBodies`). On setup and after a pose
changes, call `groups.update(transforms)` with the contiguous
`(bodies, 3, 3)` batch of transforms of the state's `bodyPoses` rows
(warpSPH's `getTransformationMatrix`). The group indices follow that roster, including
rows for sampled bodies. The group buffers stay at fixed addresses across
updates. A roster or element topology change requires new groups and lists.

For an operation such as density, warpSPH selects the needed terms and
provides the current particle positions and supports, the domain and kernel,
and the prepared element groups. The library evaluates the requested raw
terms once per populated discretization against its adjacency. It writes
device contributions with declared units into the operation's existing
outputs or requested term buffers. The scheme applies its coefficients
and performs the final assembly. The intended granularity is one evaluation
dispatch per discretization, with search and reductions following the
operation's storage and lifetime requirements.

For a reaction load, the interaction identifies the element's body row and
the lever from the body's centre of mass to the query, both in the body's own
transform chart. A load-producing operation records signed force and torque
about that centre in its channel of the evaluation's [body load](#body-loads).
The integrator advances body kinematics from gravity or prescribed motion.
A density-only operation needs only particle output.

### Boundary adjacency

`warpSPHBoundaries.fluxbridge.BoundaryAdjacency` holds the
particle-to-element lists of every non-particle discretization: the roster
`bodies` it was built for, their `ElementGroups`, one `ElementAdjacency`
(Core CSR) per discretization in `lists`, and the lists' device `status`.
A non-particle body is an ordinary entry in the particle state's
`rigidBodies`, with its pose and velocity in the state's integrated
`bodyPoses` and `bodyVelocities`. The boundary adjacency sits beside Core's
particle adjacency, as `WeaklyCompressibleSystem.boundaryAdjacency`, and is
carried to the next stage and step the same way; Core's `AdjacencyList`
is unchanged. Schemes without a boundary adjacency reject such a roster
before the first step.

warpSPH's `buildBoundaryAdjacency(state, domain, priorAdjacency,
verletScale=...)` is the boundary search. The δ⁺-SPH step calls it in its
search region, beside Core's `buildVerletList`, which is called the same way
with or without element bodies. Neither search takes the other's lists or
validity flags. The boundary search places the elements at the state's body
poses and returns the boundary adjacency, reusing each prior list that still
covers the stage. Eagerly it reads the validity flags of its own lists, one
host read per call with a prior adjacency, rejects invalid input and
rebuilds the stale lists. Each list built eagerly calls Core's
`buildCSROffsets` to read its total candidate edge count on the host.
Core's capacity policy uses that count and the prior capacity to size the
column buffer. Reusing a valid list skips the count read. The runner combines
the lists' eager build status with its existing time and speed read before publishing the integrator result
or calling case hooks. During graph capture it keeps the lists and submits
the flags through warpSPH's `StepDecision`; a stale result reruns the step
eagerly. `boundaryGraphKey` joins the right-hand-side graph key, so a new
element buffer or particle order triggers recapture.

The scheme passes the boundary operation's Warp kernels by discretization
to `BoundaryAdjacency.evaluate` with the stage's positions, supports and
domain. Each receives an `InteractionRows` view of
Core CSR and the current geometry. Iterate `interaction_count` candidates
and use `element_interaction` to check live support. It supplies the body
row, the query moved into the body's chart by Core's minimum-image
displacement, and the centre in that chart. The
operation writes into the scheme's declared device outputs. A failed
stage has no usable interactions. warpSPH assembles loads with
`reduceStageLoads` for the sampled path, and the integrator advances the
state's body poses per stage.

## Adjacency and update lifetime

The `fluxbridge/adjacency/` package holds CSR construction and its Warp
search and validity kernels. The `fluxbridge/elements/` package holds the
element placement code. General math helpers, including the shared
truncated-power table of the simulation kernels, live in `fluxbridge/math/`,
and boundary records and Warp layouts live in `fluxbridge/types/`.
Shape-specific integrals live in their geometry's subfolder
(`triangles/`, `polygons/`, `discs/`). The straight-edge integrals that
triangles and polygons share live in `fluxbridge/edges/`. Give each
integral family one module and keep all its spatial components and orders
together. The live scalar kernel trace and its normal flux share
[kernel_trace.py](../src/warpSPHBoundaries/fluxbridge/edges/kernel_trace.py).
The clipped-layer recurrence they use lives in
[line_moments.py](../src/warpSPHBoundaries/fluxbridge/edges/line_moments.py).
As evaluators are adopted, place occupancy in `occupancy.py`, affine
boundary traces in `affine_trace.py` and Laplacian fluxes in `laplacian.py`.
Triangle and polygon evaluators import the same edge functions.

The host takes Core's `DomainDescription`. Warp search and interactions use
Core's `domainData` and minimum-image displacement. Bounds, point
placement, and motion checks take their dimension from the geometry and
domain. The registered discretizations and interaction layouts are planar.

Keep the geometry-specific candidate search under its discretization in
this library. Use Core's shared infrastructure wherever it applies.
Expose the same CSR row contract as particle adjacency: query particle
rows, offsets and counts, live element columns and padding kept outside
the live range. Element columns refer to the group's world-element rows.
Keep geometry-specific search inputs with the group.

Build candidates with a conservative margin and evaluate them using current
positions, supports and element poses. Reuse the list while that margin
still covers particle displacement, support growth, and element motion.
The element bound includes rotation as well as translation. A roster,
element topology, query ordering or domain change invalidates the affected
list. Each list has its own rebuild boundary, set by its validity check;
capacity and in-place ownership follow Core's rules. A captured graph
requires stable buffer addresses until a rebuild and recapture. Under capture
the validity decision is deferred to the runner's step check. The
implementation must account for both geometry and particle motion within
every stage that consumes the list.

`build_adjacency(groups[kind], positions, supports, domain, ...)` returns a
Core CSR in `result.csr`. Build outside graph capture, when no prior list
exists or its validity check fails. `verlet_scale` multiplies the per-query
radii at build time and defaults to one. `capacity` uses Core's
`CapacityPolicy`; pass
`None` for an exactly sized column array. Pass the preceding result as
`prior` to reuse its capacity. With `inPlace=True` and unchanged row and
column capacities the result overwrites the prior CSR and its snapshots.
The bounds tree is temporary build workspace. Its ranges follow the
authored element order while CSR columns always identify the world rows.

After placing the current geometry, pass the current positions, radii and
domain to `result.stale_flag(...)` before consuming the list. Supply the
same host integer `ordering_key` at build and use, changing it when the
particle rows are reordered. Recapture when the ordering changes or a
captured input array is replaced. A row stays covered if its displacement plus
its current support and the maximum element displacement fit inside its build radius.
The element bound uses all vertices and one periodic translation per
body. Each element is convex, so the vertex bound covers the full element.

Build status and validity flags stay on the device. A build with
`INVALID` in `result.status` must be rejected via the runner's status
decision. `stale_flag` returns a one-element Torch tensor for the existing
deferred replay decision. `STALE` requires rebuilding at the caller's
normal boundary, and `INVALID` requires correcting bad input. Discard a
replay that used a stale or invalid list before committing its results.

For a periodic axis of extent `L`, measure an element's extent in a
continuous chart and limit it to `L/2`. The only periodic operation is
Core's minimum-image displacement from the query to the element. Overlap
tests, terms, levers and rigid wall velocities all use the resulting query in
the body's chart; no image is selected. Qualify the first search on
ordinary seam crossings in
registered cases at their configured resolutions.

For reference, `element extent + 2 × inflated support radius < L` is
sufficient for unique candidate overlap along a periodic axis. The
minimum-image displacement is taken relative to the midpoint of the element's
world-space bounds.
Multiple overlapping images require support radii comparable to the
period and are outside the first qualification pass.

## Operation contracts

### Ownership

| Owner | Responsibility |
| --- | --- |
| warpSPHCore | Particle search, adjacency and its sizing conventions, pair operators, kernel definitions and point evaluation, lattice factors, linear algebra, precision, periodic arithmetic and device status conventions. Fluid and sampled-wall neighbours share the existing particle operation. |
| `warpSPHBoundaries.fluxbridge` | Place world elements from the consumer's poses, search particles against elements, evaluate requested analytic terms and perform shared polynomial and material contractions. Formulas stay in their geometry subfolders, with geometry dispatch behind `evaluate`. |
| Existing warpSPH operation modules | Choose analytic terms, supply live fields and body-dependent coefficients, and assemble particle and element results into the operation's physical output. Density, pressure, dissipation and other numerical policies stay with their existing owners. |
| warpSPH runner and rigid-body code | Stage lifetime, acceptance, per-stage load reduction by body, integrator weighting and body motion. |

Each operation contract records its call site, evaluation frequency and
dependencies, inputs and outputs with units, which representation owns each
body, assembly order, lifetime and acceptance, and reactions, following
[PLAN.md](../PLAN.md) steps 11 and 13. Reactions report force and torque about the
body centre. A central pair term (each contribution parallel to the
separation between the query and the wall point) has torque
`(x_i − c) × F` exactly. A non-central term supplies the analytic first
moment of its traction, and its contract says so.

### Term requests (PLAN step 11)

Status: contract for review. Only `G` exists (`kernel_gradient`, 2D). The
request type and its setup check are added in step 12; callers in step 13.

An operation requests analytic terms by name. A request is the set of
contractions the operation applies. The geometry evaluates the scalar moments
those contractions need once per interaction, shares them between the
requested contractions, and returns only the requested components. The
derivations are in the
[coupling inventory](derivations/boundary-coupling-integrals.md#summary-of-the-core-moment-integrals).

**Conventions for every term.**

| Item | Value |
| --- | --- |
| Query and frame | Query `x_i = hit.query`, Core's minimum-image position in the element's chart, the same chart as `hit.centre`. Components are along the world axes. `y = s − x_i` points from the query to the source point `s`, and `r = |y|`. |
| Dimension | `d` from Core's domain, fixed per discretization (`_ELEMENT_LAYOUTS`). |
| Kernel and support | The case's simulation kernel `W(r) = C_d h_i^{-d} k(r/h_i)` at the query support `h_i` (gather): Wendland2/4/6 and the cubic, quartic, quintic and B7 splines. With equal wall and fluid supports this is the sampled `SuperSymmetric` pair. |
| Radial profiles | `W`, `K_1 = −W_r/r` and `W_rr`. `K_1 ≥ 0` for these kernels. |
| Domain and measure | `S = E ∩ B(x_i, h_i)` with geometric area (2D) or volume (3D). This is the sampled wall volume `m_j/ρ_j` at rest density. Triangles, tetrahedra and discs are filled elements. A directed polygon edge or an oriented mesh face supplies its piece of the solid's boundary reduction, so only a closed loop or shell sums to a volume integral. |
| Moment | `I_α[K] = ∫_S y^α K(r) dV` for a multi-index `α`. |
| Unit support | `I_α[K] = h_i^{|α|−ℓ} Î_α[K]`, with `ℓ = 0` for `W` and `ℓ = 2` for `K_1` and `W_rr`. Evaluators work at unit support and restore the power. |

**Contractions.** Units are those of the restored physical value. "Raw
entries" are the `(profile, index)` moments a geometry must provide.

| Request | Definition | Units | Components | Raw entries |
| --- | --- | --- | --- | --- |
| `G`, gradient (exists) | `G_j = I_{e_j}[K_1] = ∫_S ∇_i W dV = −∫_{∂E∩B} W n_E dS` | L⁻¹ | `d` | `(K_1, e_j)` |
| `λ`, occupancy | `I_0[W]` | 1 | 1 | `(W, 0)` |
| `m_1`, first value moment | `(m_1)_a = I_{e_a}[W]` | L | `d` | `(W, e_a)` |
| `C`, affine gradient | `C_ja = I_{e_j+e_a}[K_1]`, symmetric | 1 | `d(d+1)/2` | `(K_1, e_j+e_a)` |
| `L_0`, direct Laplacian | `I_0[W_rr] − (d−1) I_0[K_1] = ∫_S Δ_i W dV` | L⁻² | 1 | `(W_rr, 0)`, `(K_1, 0)` |
| `L_j`, first Laplacian moment | `I_{e_j}[W_rr] − (d−1) G_j` | L⁻¹ | `d` | `(W_rr, e_j)`, `(K_1, e_j)` |

`G` points from the query into the solid. Requesting `L_j` with `G`
evaluates `(K_1, e_j)` once.

**Consumers.** Each consumer applies its coefficient per interaction while the
element's body is known. It sums the fluid contribution per particle into its
operation's existing output.

| Consumer | Request | Per-interaction contribution | Reaction |
| --- | --- | --- | --- |
| δ⁺ continuity, region 13 | `G` | `dρ_i/dt += ρ_i (v_i − u_b(x_i)) · G`, with `u_b(x_i) = v_b + ω_b × ℓ` and `ℓ = x_i − c_b` | none (mass rate) |
| δ⁺ pressure force, region 14 | `G` | `a_i += −(1/ρ_i) p_iE G` | per element, pressure channel, central (below) |
| Projection (IISPH/DFSPH) | `G` | `−(q_i/d_i² + q^c_iE) G` in the pressure action, `v_i · G` in the rate, at each operator application | per element, at the accepted pressure |
| Affine (hydrostatic) pressure | `G`, `C` | `−(1/ρ_i)(p_iE G + C g_p)` | per element, central |
| Direct viscosity | `L_0`, `L_j` | `a_i += ν[(u_0 − v_i) L_0 + B L]` | per element; the torque is non-central and needs the first moments ([section 3](derivations/boundary-coupling-integrals.md#3-boundary-force-torque-and-work-in-either-scheme)) |
| Summation density, linear fields, drag | `λ`, `m_1`, `C` | `ρ_b λ`; affine field weights; `−m_i D_b(w_0 λ + B m_1)` | drag: per element |

**Trace of `G` through the δ⁺ pressure force.** The sampled operator in
`modules/pressure/_warp_surfaceAware.py` gives
`a_i = −(1/ρ_i) Σ_j (m_j/ρ_j) p_ij ∇_i W_ij`. With the sum over wall rows
replaced by the element integral and a contact pressure `P^c_iE` constant on
each body for this query (below), an element adds `a_iE = −(1/ρ_i) p_iE G_iE`. The
pair pressure `p_iE` takes the same `pressureForceTerm` form with
`P_j → P^c_iE`:

| Form | `p_iE` |
| --- | --- |
| `conservative` | `P^c_iE − P_i` |
| `nonConservative` | `P^c_iE + P_i` |
| `Antuono` | `P^c_iE + P_i` if `P_i ≥ 0` or `i` is on the surface, else `P^c_iE − P_i` |
| `i` / `j` | `P_i` / `P^c_iE` |
| `symmetric` | needs a contact density `ρ^c`; no element form |

The `symmetric` form and a renormalized force (`L_i G`) leave the element
pressure channel unmeasured, exactly as `pressureReactionAvailable` does for
sampled rows. Whether the fluid term is offered for them is a step 12
capability. The fluid contribution is added in region 14 next to
`computePressureForceSurfaceAware`. Until step 15 it stays read-only beside
`dvdt_pressure`.

**Reaction and ownership.** The element's load from query `i` is the negative
of the fluid's term, `F_iE = −m_i a_iE = (m_i/ρ_i) p_iE G_iE`. With `p_iE`
constant on the element and `∇_i W ∥ y`, every contribution acts along a
line through `x_i`. The torque about the body centre is therefore exactly
`τ_iE = ℓ × F_iE`, a scalar in 2D and three components in 3D. The element adds
`F_iE` and `τ_iE` into its row of the operation's element load section
(pressure channel). Inside each kind, element rows are contiguous per body in
roster order (`ElementGroups`). warpSPH reduces the section by body with a
segment sum over the host-known element counts per body, as it does for
`SampledWallRows`. For a filled triangle or tetrahedron, `F_iE` is the exact
force on that element's volume. For a directed edge or mesh face, it is that
piece's share of the boundary reduction. Its body sum is exact, but the piece
value is not a local surface traction.

**Contact pressure (decided 2 December 2026).** One contact point and one
extrapolated pressure per particle and body:

    x^c_ib = closest point of body b to x_i,
    P^c_ib = P_i + ∇P_i · (x^c_ib − x_i).

- *Contact point.* It is the minimum over the body's elements in the
  particle's CSR row. Any element of the body within the support puts the
  body's closest point within the support too, so the row's elements
  suffice. A query inside the solid has `x^c_ib = x_i`. The closest point is
  a geometric contact quantity of this library, evaluated over the existing
  boundary adjacency without a new search or global per-interaction storage.
- *Gradient.* `∇P_i` is warpSPH's renormalized gradient
  `computeGradRhoL(..., L, field=pressures)` over the particle adjacency,
  with the matrix `L_i` that region 08 already computes. This is one inverse
  per particle, shared by every body the particle touches.
- *Use.* `P^c_ib` is the `P^c_iE` of every element of body `b` for this
  query. A common coefficient keeps interior triangle edges and split
  polygon edges cancelling, so the result does not depend on how the body is
  divided into elements.
- *Model.* This follows the earlier omniSPH and openMaelstrom approach.
  Concave bodies and bodies with holes have their own tradeoffs, as every
  closure does. The exact integral of the same affine field,
  `P_i G + C ∇P_i`, needs no contact point. It becomes available once `C`
  is qualified.

**Element load accumulation (decided 2 December 2026).** The CSR is
particle-major. Fluid sums run along a particle's row and stay deterministic.
Reactions sum over the particles touching an element, which is the transposed
direction. They are added into the element load section with device atomics,
with no transposed list. Atomic sums are not run-to-run deterministic.
Element and body loads are therefore compared within a summation-order
tolerance, of order `n ε Σ|F_iE|` for `n` contributions, in replay and eager
comparisons. Fluid outputs and sampled-row loads stay bitwise. Loads only
measure, so the variation never reaches the simulated state.

**Same request in 3D (no evaluator yet).** The request, the call sites and
the contributions above are unchanged; only the component counts follow `d`.

- *Tetrahedral volume mesh* (four points per element): `G_E` is a 3-vector
  over the clipped tetrahedron, reduced to oriented faces and then edges
  ([polyhedral derivation](derivations/polyhedral-moments.md)).
  `F_iE` has three components, and `τ_iE = ℓ × F_iE` has three.
- *Oriented triangle boundary mesh* (three 3D points per face):
  `G_face = −∫_{face∩B} W n dS`. A closed outward-oriented shell defines the
  solid by winding ([local sidedness](derivations/polyhedral-moments.md#local-sidedness-and-solid-winding)).
  Per-face loads are boundary-reduction pieces, as for directed edges.
- *Continuity*: `u_b(x_i) = v_b + ω_b × ℓ` with a three-component `ω_b`.
- *Outside this library*: the roster state is planar today: `(B, 3)` poses
  and velocities, 3 × 3 homogeneous transforms and `(B, C, 3)` loads. In 3D
  the same contract needs `(B, 6)` velocities, 4 × 4 transforms and
  `(B, C, 6)` loads (force and torque). `ElementGroups` already sizes
  transforms as `d + 1`. These state shapes come with the Body→Geometry
  builder, not with a new body abstraction.

### First operation: δ⁺-SPH continuity wall term

Status: implemented for 2D triangles, directed polygon edges and discs
with Core's simulation kernels (Wendland2/4/6 and the cubic, quartic,
quintic and B7 splines). The δ⁺-SPH step evaluates it in situ and
read-only: the rate is kept beside `drhodt` and not added to it. It is
checked against Maple on the registered cases (PLAN step 5). Discs use the
approved tube-map model (below). They are defined for radii of at least two
supports. `openFlow`'s obstacle (radius = one support) is outside that
domain. The setup check does not yet test the radius, so its read-only rate
is NaN and the step is accepted; rejection at setup is PLAN step 12.

| Owner | Entry point |
| --- | --- |
| this library | `fluxbridge.kernel_gradient(rows, particle, hit, kernel)` (Warp), resolved by `fluxbridge.require_kernel_gradient(kinds, kernel, dim)` at setup |
| warpSPH | `modules/momentum/elementWall.py`: `requireContinuityWall(bodies, config)`, and `continuityWallRate(boundary, state, domain, kernel)`, which reads the state's `bodyVelocities` |
| warpSPH | `computeMomentum(..., boundaryAdjacency=None)` adds the wall rate inside the operation module; both call sites (region 13, `drift_rates`) leave it off until every wall role of the step exists |
| warpSPH | `runner._requireElementBodies` checks `requireContinuityWall` for the roster before any step |
| warpSPH | `deltaSPH_step` region 01 runs the boundary search beside the particle search; `_deltaSPH_rhs` region 13 returns the rate as `(update, adjacency, state, boundaryAdjacency, continuityWallRate, bodyLoads)`; the step returns the last three with rigid bodies, the two element entries `None` without element bodies |

**Call site.** Region 13 of `_deltaSPH_rhs`, beside the particle
`computeMomentum` call.
It is evaluated once per Runge–Kutta stage (`rungeKutta2`: twice per step),
eagerly or inside the captured RHS graph. `WeaklyCompressibleSystem.drift_rates`
calls the same `computeMomentum` when `timeCentredContinuity` is on.
Activating the element term requires the wall rate at both call sites. All four registered probe cases
(`openFlow`, `movingObstacle`, `drivenSquare`, `obstaclePair`) run δ⁺-SPH.
Their obstacles use `BCType.constant`, so the sampled wall particles carry
the rigid velocity `v_b + ω_b × (x − c_b)` from `updateBodyParticlesWCSPH`.
The channel walls default to `BCType.freeSlip`. For those walls, region 04
(`computeBoundaryVelocities`) replaces the wall-particle velocity with an
mDBC mirror of the fluid's relative velocity that keeps the wall's normal
component.

**Particle form.** The sampled operation is
`dρ_i/dt = −ρ_i Σ_j V_j (v_j − v_i) · ∇_i W_ij` with difference gradients.

**Element form.** For each body `b` overlapping the query support,

    G_b(x_i) = ∫_{solid_b ∩ support_i} ∇_x W(x_i − y, h_i) dy
    dρ_i/dt |_wall = −ρ_i Σ_b (u_b(x_i) − v_i) · G_b(x_i),
    u_b(x) = v_b + ω_b × (x − c_b).

`∇_x W(x_i − y)` is parallel to `x_i − y`, so the rotational part integrates
exactly to `ω_b (l × G_b)` with lever `l = x_i − c_b`. The rigid velocity is
needed only at the query, and no first moment is required. For a compact
kernel, `G_b = −∫_{∂solid_b ∩ support_i} W n ds`. Area triangles, directed
edges and discs therefore share one boundary term, with interior triangle
edges cancelling.

| Item | Value |
| --- | --- |
| Analytic term | `G` (2-vector, 1/m), one per element interaction, contracted with its body's rigid velocity relative to the query velocity before summing |
| Kernel and support | The case kernel at the query support `h_i`, any of Core's simulation kernels: Wendland2 in `openFlow` (inherited from `dambreak`), Wendland4 in the obstacle cases. HOCT4, Poly6, Spiky, Gaussian, B8 and the viscosity, cohesion and adhesion kernels are not simulation kernels and are rejected at setup. This matches the sampled SuperSymmetric pair when wall and fluid supports are equal, as in the registered cases |
| Particle fields | positions, supports, densities `ρ_i` (kg/m²), velocities `v_i` after region 05 |
| Body fields | `v_b`, `ω_b` from the roster state that the element poses were refreshed from, as one `(B, 3)` device input (see below) |
| Output | Read-only `dρ/dt` in kg m⁻² s⁻¹, summed over all element bodies and discretizations into a separate rate per query |
| Reactions | none (mass rate) |
| Retained intermediates | none: `G` is contracted with the body velocity as soon as the element's body is known |

**Wall velocity (agreed).** The term uses the rigid velocity `u_b` for every
wall BC type, the impermeability condition of the continuity equation. Near
a flat wall, `G` is normal, so this matches the normal component of the mDBC
free-slip and no-slip velocities. They differ only where `G` has a
tangential part.

**Representation ownership.** Until step 15 each element body is a separate
roster entry beside the case's sampled bodies, which stay authoritative. The
element body is placed, searched and advanced with the step, and its
continuity rate is evaluated in region 13, but it contributes nothing to the
step: the rate is a step return and not part of `drhodt`. Before a non-particle body can own a δ⁺-SPH step, it
also needs its roles in mDBC density (03), boundary velocities (04), free
surface detection (08), gradρ and diffusion (09–12), pressure force (14) and
the no-penetration shift (19).

**Assembly.** Once active, added directly to the particle continuity rate
in region 13 and in `drift_rates`, without normalization. The body coefficient `u_b(x_i)` is applied per element while
its body row is known.

**Lifetime.** Inputs change every stage, so `G` is evaluated per stage over
the stage's boundary adjacency. A rejected stage discards the result
through the existing decision path. No host read is added.

**Evaluation.** Every simulation kernel is a sum of truncated powers
`c (R − q)^n_+`. Wendland profiles are expanded in `u = 1 − q`, and B7's
centre polynomial equals its four powers continued below the first knot.
On the chord `r < R` of each knot radius, the moments of `u = R − r` follow
by parts:

    T_k = ([s u^k] + k R T_(k−1) − k d² U_(k−1)) / (k + 1)
    U_k = R U_(k−1) − T_(k−1)
    T_0 = [s],  U_0 = [asinh(s/|d|)]

Each radius evaluates its endpoint quantities once, including one
logarithm per endpoint. The degree is at most 11 (Wendland6). Expanding
`(R − r)^n` binomially in moments of `r` cost up to 1e-3 relative in FP32
for Wendland6, so it is not used. Against Core's point evaluation along
test segments, the shifted moments reach about 5e-12 in FP64 (the sampling
limit) and between 1e-7 and 5e-6 in FP32, worst for Wendland6. Ratios are
cast divisions (`scalar_t(5.0) / scalar_t(3.0)`) because Warp evaluates
arithmetic on Python float literals at single precision.

**Qualification (PLAN step 5).** Covered by `tests/test_continuity_wall.py` and
`maple/27_continuity_wall.mpl`. The test adds triangle, polygon and disc
bodies to the rosters of `openFlow`, `movingObstacle`, `drivenSquare` and
`obstaclePair` and runs the registered cases. It only observes the
boundary adjacencies, rates and step returns the scheme computes. The added bodies follow the sampled
obstacles' prescribed velocities through the case's `postStep`. On CPU and
CUDA in FP32 and FP64 it compares `G` and the wall rate against Maple on the
same representable inputs, and checks that each rate is the one the step
returns. On the first stage of each case it also
compares `G` for all seven simulation kernels on the same rows and elements.
Maple writes each profile as Core's kernel code does: factored Wendland
products, clamped and minimum powers, and B7's centre branch. It splits each
edge at the knots and derives every piece's antiderivative itself. The
tolerance is `ε (C/h)(6 · degree · Σ|c| + 8 L/h)`, where `L` is the domain
extent. The test covers periodic seams and the rotating obstacle. It fails if
the rotational sign or the normal orientation is flipped, or if a single
spline or Wendland coefficient is changed. The
comparison against the sampled wall's contribution and the throughput sweep
(`scripts/bench_continuity_wall.py`) are reported separately.

### Disc term: approved tube-map model

The derivation, error bounds and radius limits are worked out in
[derivations/circle-boundary.md](derivations/circle-boundary.md).

**Swap point.** The disc term is a placeholder until the derivation research
settles on a sound term. Discs are wired through every shared path. The term
itself is the single function `disc_kernel_gradient` in `discs/terms.py`,
reached through `kernel_gradient`. A new implementation changes:

- the body of `disc_kernel_gradient`, along with its stated domain and
  unsupported-radius handling;
- the disc branch of `tubeGradient` in `maple/27_continuity_wall.mpl`,
  which is the acceptance reference for the model in use;
- this section and the derivation note.

Dispatch, the warpSPH operation, the registered-case probes and the
benchmark stay as they are.

**Approval.** On 29 November 2026 the user approved replacing the exact disc
term with the tube-map expansion of order `N = 5`, for discs of radius at
least 2 supports. The approval records that an exact, well-conditioned form
is not feasible for now and is worth revisiting. Acceptance is agreement
with Maple's own derivation of the same expansion. The FP32 thresholds the
library sets for exact terms do not all apply to this model term; FP32 is
qualified best effort against that reference.

**Model.** For a disc of radius `ρh` and a query at distance `Ah` from its
centre, the term is radial: `g = −(C ρ/h) ∫ k(r) cos φ dφ` over the arc
inside the support, with `r² = A² + ρ² − 2Aρ cos φ`. With `w = √b sin(φ/2)`,
`b = 4Aρ` and `a = (A − ρ)²`, this is exactly the straight-edge integral at
distance `√a`, weighted by the tube-map Jacobian:

    g = −(C/h) √(ρ/A) ∫ k(√(a + w²)) f(w²/b) dw
    f(z) = (1 − 2z)(1 − z)^(−1/2) = 1 − 3/2 z − 5/8 z² − 7/16 z³ − 45/128 z⁴ − 77/256 z⁵ − …

The model keeps `f` through `z⁵`. Its coefficients decrease in magnitude,
so the truncation is at most `|f₆| z⁶/(1 − z)` relative to the
straight-edge magnitude, with `|f₆| = 273/1024` and
`z ≤ 1/(4ρ(ρ − 1))` for any query whose support reaches the surface. At
the domain limit ρ = 2 this bound is 1.2e-6 (3e-7 for exterior queries).
Smaller discs return NaN in the read-only rate. PLAN step 12 covers setup
rejection and routing live violations through the existing device status
and runner step decision.

**Evaluation.** Each kernel layer `c_k (R − r)^k_+` is integrated over its
full chord `|w| ≤ √(R² − a)`, where `u = R − r` vanishes at both ends. The
moments of `w²ⁿ u^k` follow the straight-edge recurrence with an even
weight and no endpoint terms (`discs/terms.py`). The kernel layers come from
the shared table `math/kernel_layers.py`, which the edge integrals also use.

**Measured.**
- **Model truncation.** Against the exact arc it is 6e-12 relative at
  ρ = 2 and 1e-16 at ρ = 4, far inside the bound, because the kernel
  vanishes towards the end of the chord, where `z` is largest. The test
  checks this against Maple's exact arc as a diagnostic.
- **Implementation against the model.**
  - FP64: 1e-13 to 1e-15.
  - FP32: about 8e-7 for Wendland2, 5e-6 for B7 and 5e-5 for Wendland6.

  The weighted recurrence loses precision as the power rises: at weight
  `w²`, the error at degree 11 is about 8e-4 of the profile scale, damped
  by `b⁻¹ ≤ 1/8`.

**Why the exact form was set aside.** The exact arc integral is elliptic.
Two closed forms were measured against a high-precision reference for
queries within one support of the surface:

- **Carlson R_F/R_D bases with an r-moment recurrence.** For Wendland4,
  the error relative to max |g| grows with ρ:

  | ρ | FP32 | FP64 |
  | --- | --- | --- |
  | 0.5 | 5e-4 | 8e-13 |
  | 2 | 0.5 | 9e-10 |
  | 4 | 70 | 1e-7 |
  | 16 | — | 7e-3 |

  Discs wholly inside the support are fine in FP64. FP32 fails at every
  size.
- **A shifted recurrence in the angle.** It solves each higher moment from
  terms of size `b`.

The parked implementation documented the same failure and used
geometry-dependent series charts, now excluded. A stable exact form would
need a recurrence that keeps the straight-edge recurrence at leading order
and carries the weight exactly.

### Body-velocity input

The kernel reads per-body poses from `InteractionRows.poses`, which
`buildBoundaryAdjacency` fills with the transforms of the state's
`bodyPoses` rows. The velocities are the state's `(B, 3)` integrated
`bodyVelocities = (v_x, v_y, ω)`, passed directly as an operation input to
`evaluate`. This adds no host read. The
boundary library stores no body state.

### Body loads

Each right-hand-side evaluation of a scheme that supplies body loads owns one
`StageLoads`, from `newStageLoads(state)` in warpSPH `rigidBody/loads.py`,
zeroed for that evaluation:

- `bodies`, `(B, C, 3)`: force x and y in N and torque about the body centre
  in N m, per channel `BodyLoadChannel.pressure`, `viscous` and `gravity`
  (per unit depth in 2D; the planar packing of a `d`-component force and a
  torque);
- `measured`, `(B, C)`: whether some operation evaluated that body's
  channel. An unmeasured zero is not a load: in a mixed roster the pressure
  of an element body stays unmeasured while the sampled bodies' is measured;
- `walls`: for each channel an operation measures on sampled wall rows, the
  `(P, d)` force on each row, allocated by `wallForces(loads, state, channel)`
  on first use, in the order of the roster's `SampledWallRows`. A particle
  stores no torque of its own.

`withRoster(state, bodies, ...)` sets a roster together with its
`SampledWallRows`: the wall, ghost and placed rows of the sampled bodies body
after body, the owner of each row, each body's row count (zero for element
bodies), the rest levers and the sampled bodies' roster rows. It is built
once; attach, layout permutation and restore go through it, and a roster set
without it is rejected at the first evaluation.

Element bodies have no primitive section yet; it is added with the first
element operation that writes a reaction, as a force and a torque about the
body centre per element, for the channels it produces.

`reduceStageLoads(loads, state)` sums the rows of each body into its load
with warpSPH's `segment_sum` over the prepared row counts, force and torque
`(x_b − c) × F_b` from the lever `R(θ) r_b` of each sample's rest position. The
sums are run-to-run deterministic, so a replayed graph reproduces them
bitwise. Pair forces are central, so applying a pair's reaction at the
wall sample gives its exact torque. The loads are a step return: a rejected
evaluation discards them with its update and nothing keeps them between
evaluations. They add no host read.

The pressure and viscous channels measure what the fluid exerts on a body.
`bodyRates(state, loads.bodies)` gives a dynamic body `dv/dt = F_g / m`
and `dω/dt = τ_g / I` from the gravity channel alone. A prescribed body
uses its stage acceleration, which defaults to zero. Two-way coupling,
reaction-dependent acceleration and body–body interactions are out of scope.

Only the δ⁺-SPH step supplies loads:

- **Gravity.** `computeGravity(..., bodyLoads=loads.bodies)` adds each
  dynamic body's weight `m g`, with no torque about the centre of mass, under
  uniform directional gravity. A prescribed body takes no weight and need not
  carry a mass. Dynamic bodies under point-source or potential-field gravity
  are rejected.
- **Pressure.** `computePressureForceSurfaceAware(..., stageLoads=loads)`
  measures the force the fluid exerts on each sampled wall row. A fluid
  particle `f` takes `a_f = −(1/ρ_f) Σ_b V_b p_fb ∇_f W_fb` from wall row `b`,
  with the pair pressure `p_fb` of its own form; under the default `Antuono`
  switch that is `P_b + s_f P_f`, with the fluid particle's switch `s_f`. The
  wall row's own evaluation switches on the wall pressure instead, so it is not
  the reaction. The force on `b` is the opposite of `m_f a_f`,
  `F_b = −V_b Σ_f V_f p_fb ∇_b W_bf`: the existing operator evaluated at the
  wall rows over their fluid neighbours (`FluidToBoundary`) in the
  `nonConservative` form, with query pressures `P_b` and reference pressures
  `s_f P_f`, times `m_b`. The `conservative`, `nonConservative`, `i` and `j`
  forms map the same way. The `symmetric` form and a renormalized pressure
  force have no wall-row pair pressure (`pressureReactionAvailable`); with
  them the pressure channel stays unmeasured and the fluid solve runs as
  without bodies.
- **Viscous.** No contribution yet.

ACSPH, IISPH and DFSPH supply no load. The runner rejects dynamic bodies
there, before the first step.

Before each δ⁺-SPH stage, `setBodyAccelerations(state, gravityConfig, t)`
sets the state's `(B, 3)` `bodyAccelerations` `(a_x, a_y, α)` at the stage
time: the weight `g` of a dynamic body, the `prescribedAcceleration(t)` of a
prescribed body that carries one, zero otherwise. It reads nothing from the
device. It runs before the right-hand side, outside its graph, and inside a
whole-step graph, where the stage time is a device tensor at the run's
precision (PLAN step 9); `drivenSquare` evaluates its swing with `torch.cos`
on it. Placement then gives each sampled wall and
ghost row its body's acceleration `a + α J r − ω² r`, which the default
`english2025` mDBC density reads, and `bodyRates` advances a prescribed body
with the same `a`. Finalization sets the accepted state's accelerations at
the accepted time before placing its walls, and then applies prescribed
Dirichlet velocities again on the placed wall and ghost rows only
(`enforceDirichlet(..., fields=('velocities',), rows=...)`). `drivenSquare`
prescribes its swing this way. The other schemes do not set the field and
reject accelerating bodies.
[`tests/test_wall_acceleration.py`](../tests/test_wall_acceleration.py)
checks the wall rows against these rigid kinematics in closed form for a
falling body with and without spin and for `drivenSquare`, at every stage and
in every accepted state; `drivenSquare`'s accepted motion must also follow
`A cos(ω t)` within the integrator's truncation error.

[`tests/test_body_loads.py`](../tests/test_body_loads.py) runs
`movingObstacle` and `obstaclePair` with dynamic bodies and gravity on CPU and
CUDA in FP32 and FP64. It compares every accepted pose, velocity and gravity
load with the exact constant-acceleration solution of
[`maple/29_body_trajectory.mpl`](../maple/29_body_trajectory.mpl), and checks
that the measured pressure impulse would have left that trajectory if it moved
a body. [`tests/test_pressure_loads.py`](../tests/test_pressure_loads.py)
checks Newton's third law in the registered cases on CPU and CUDA in FP32 and
FP64: at each body, the measured force and torque about its centre equal minus
the force the fluid receives from that body's wall rows, which the existing
pressure operator gives when it is evaluated at the fluid particles with only
those wall rows as boundary neighbours.

### Reactions

Wall reaction terms measure loads. A reaction derives from the same
interaction used on the fluid and is added to the primitive that receives
it. Step 13 adds the element force and torque section to the stage loads.
The operation consumes the existing interaction adjacency and keeps element
ownership for warpSPH's reduction by body.
