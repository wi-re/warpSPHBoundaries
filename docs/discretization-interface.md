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

**Live state.** Sampled bodies supply every wall term the solver uses.
Element bodies (triangles, directed polygon edges, discs) are placed,
searched and advanced with the δ⁺-SPH step, and supply a read-only
continuity rate. Element pressure and reactions are specified below for
PLAN step 13.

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
holds a `Discretization(kind, points, radii=None)` that this library defines
and interprets:

- rest points are contiguous `(elements, K, d)` arrays relative to the
  body's centre of mass, as Warp arrays or Torch tensors on the simulation
  device at Core's precision;
- `triangles`: three vertices per filled triangle;
- `polygons`: start and end of each directed edge, with the solid on its
  left, so closed solids run counter-clockwise;
- `discs`: one centre per disc and a separate vector of radii.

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
region 01, beside Core's `buildVerletList`. Neither search takes the
other's lists or validity flags. It places the elements at the state's body
poses and reuses each prior list that still covers the stage.

Its host reads are bounded. Eagerly, it reads its own lists' validity flags
once per call that has a prior adjacency, rejects invalid input and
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
domain, its device inputs and its device outputs. Each kernel runs one
thread per particle and receives an `InteractionRows` view of the CSR and
the current geometry. It iterates `interaction_count(rows, particle)`
candidates, and `element_interaction` resolves each one:

- `active`, whether the element overlaps the live support;
- `element` and `body`, the element row and its body row;
- `query`, the particle moved into the element's chart by Core's
  minimum-image displacement;
- `centre`, the body centre in the same chart. `query − centre` is the lever
  of a reaction.

A failed stage has no usable interactions (`interaction_count` is zero).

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

Status: contract for review. Only `G` exists (`kernel_gradient`, 2D). The
request type and its setup check come in step 12, and callers in step 13.

An operation requests analytic terms by name. A request is the set of
contractions the operation applies. The geometry evaluates the scalar
moments those contractions need once per interaction, shares them between
the requested contractions, and returns only the requested components.
[Coupling inventory](derivations/boundary-coupling-integrals.md#summary-of-the-core-moment-integrals)

**Conventions for every term.**

| Item | Value |
| --- | --- |
| Query and frame | Query `x_i = hit.query`, in the element's chart, the same chart as `hit.centre`. Components are along the world axes. `y = s − x_i` points from the query to the source point `s`, and `r = |y|`. |
| Dimension | `d` from Core's domain, fixed per discretization (`_ELEMENT_LAYOUTS`). |
| Kernel and support | The case's simulation kernel `W(r) = C_d h_i^{-d} k(r/h_i)` at the query support `h_i` (gather): Wendland2/4/6 and the cubic, quartic, quintic and B7 splines. Other Core kernels are rejected at setup. With equal wall and fluid supports this is the sampled `SuperSymmetric` pair. |
| Radial profiles | `W`, `K_1 = −W_r/r` and `W_rr`. `K_1 ≥ 0` for these kernels. |
| Domain and measure | `S = E ∩ B(x_i, h_i)` with geometric area (2D) or volume (3D). This corresponds to the sampled wall volume `m_j/ρ_j` at rest density. Triangles, tetrahedra and discs are filled elements. A directed polygon edge or an oriented mesh face supplies its piece of the solid's boundary reduction, so only a closed loop or shell sums to a volume integral. |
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

**Consumers.**

| Consumer | Request | Per-interaction contribution | Reaction |
| --- | --- | --- | --- |
| δ⁺ continuity, region 13 | `G` | `dρ_i/dt += ρ_i (v_i − u_b(x_i)) · G`, with `u_b(x_i) = v_b + ω_b × ℓ` and `ℓ = x_i − c_b` | none (mass rate) |
| δ⁺ pressure force, region 14 | `G` | `a_i += −(1/ρ_i) p_iE G` | per element, pressure channel, central |
| Projection (IISPH/DFSPH) | `G` | `−(q_i/d_i² + q^c_iE) G` in the pressure action, `v_i · G` in the rate, at each operator application | per element, at the accepted pressure |
| Affine (hydrostatic) pressure | `G`, `C` | `−(1/ρ_i)(p_iE G + C g_p)` | per element, central |
| Direct viscosity | `L_0`, `L_j` | `a_i += ν[(u_0 − v_i) L_0 + B L]` | per element; the torque is non-central and needs the first moments ([section 3](derivations/boundary-coupling-integrals.md#3-boundary-force-torque-and-work-in-either-scheme)) |
| Summation density, linear fields, drag | `λ`, `m_1`, `C` | `ρ_b λ`; affine field weights; `−m_i D_b(w_0 λ + B m_1)` | drag: per element |

### Same request in 3D

The request, call sites and contributions are unchanged; only the component
counts follow `d`. No 3D evaluator exists yet.

- *Tetrahedral volume mesh* (four points per element): `G_E` is a 3-vector
  over the clipped tetrahedron, reduced to oriented faces and then edges
  ([polyhedral derivation](derivations/polyhedral-moments.md)). `F_iE` and
  `τ_iE = ℓ × F_iE` have three components each.
- *Oriented triangle boundary mesh* (three 3D points per face):
  `G_face = −∫_{face∩B} W n dS`. A closed outward-oriented shell defines the
  solid by winding
  ([local sidedness](derivations/polyhedral-moments.md#local-sidedness-and-solid-winding)).
  Per-face loads are boundary-reduction pieces, as for directed edges.
- *Continuity*: `u_b(x_i) = v_b + ω_b × ℓ` with a three-component `ω_b`.
- *Outside this library*: the roster state is planar today. It has
  `(B, 3)` poses and velocities, 3 × 3 transforms and `(B, C, 3)` loads.
  3D needs `(B, 6)` velocities, 4 × 4 transforms and `(B, C, 6)` loads. These
  shapes come with the Body→Geometry builder, not with a new body
  abstraction.

## Operations

### δ⁺ continuity (live, read-only)

| Owner | Entry point |
| --- | --- |
| this library | `fluxbridge.kernel_gradient(rows, particle, hit, kernel)` (Warp), resolved by `fluxbridge.require_kernel_gradient(kinds, kernel, dim)` at setup |
| warpSPH | `modules/momentum/elementWall.py`: `requireContinuityWall(bodies, config)` and `continuityWallRate(boundary, state, domain, kernel)` |
| warpSPH | `runner._requireElementBodies` calls `requireContinuityWall` for the roster before any step |
| warpSPH | `computeMomentum(..., boundaryAdjacency=None)` adds the wall rate inside the operation module when it is given; both call sites (region 13, `drift_rates`) leave it off until every wall role of the step exists |
| warpSPH | `_deltaSPH_rhs` returns `(update, adjacency, state, boundaryAdjacency, continuityWallRate, stageLoads)` with rigid bodies; the two element entries are `None` without element bodies |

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
| Call site | Region 13 of `_deltaSPH_rhs`, beside the particle `computeMomentum`, once per Runge–Kutta stage, eagerly or inside the captured RHS graph. `drift_rates` calls the same `computeMomentum` when `timeCentredContinuity` is on; activation needs both call sites. |
| Inputs | positions, supports, densities `ρ_i` (kg/m²), velocities `v_i` after region 05, `bodyVelocities` |
| Output | Read-only `dρ/dt` in kg m⁻² s⁻¹, summed over all element bodies and discretizations into a separate rate per query |
| Wall velocity | The rigid `u_b` for every wall BC type, the impermeability condition. Near a flat wall `G` is normal, so this matches the normal component of the mDBC free-slip and no-slip velocities (agreed). |
| Assembly | Once active, added to the particle continuity rate without normalization |
| Lifetime | Evaluated per stage. A rejected stage discards it through the existing decision path. No host read. |
| Reactions, retained intermediates | none |

**Representation ownership.** Until step 15, each element body is its own
roster entry beside the case's sampled bodies, which stay authoritative.
The element body is placed, searched and advanced with the step, but its
rate is not part of `drhodt`. Before a non-particle body can own a δ⁺-SPH
step, it also needs its roles in these regions:
- mDBC density (03);
- boundary velocities (04);
- free-surface detection (08);
- gradρ and diffusion (09–12);
- pressure force (14);
- the no-penetration shift (19).

**Evaluation and checks.** Triangles and polygons share one directed-edge
kernel trace ([derivation](derivations/triangle-polygon-moments.md),
[`edges/kernel_trace.py`](../src/warpSPHBoundaries/fluxbridge/edges/kernel_trace.py)).
Discs use the placeholder [below](#disc-terms).
[`tests/test_continuity_wall.py`](../tests/test_continuity_wall.py) adds
triangle, polygon and disc bodies to `openFlow`, `movingObstacle`,
`drivenSquare` and `obstaclePair`. It compares `G` and the returned rate
with [`maple/27_continuity_wall.mpl`](../maple/27_continuity_wall.mpl) on the
same inputs, in FP32 and FP64 on CPU and CUDA. It covers all seven kernels
at the first stage, periodic seams and rotation. Its tolerance is
`ε (C/h)(6 · degree · Σ|c| + 8 L/h)`, with `L` the domain extent.
Throughput: `scripts/bench_continuity_wall.py`.

### δ⁺ pressure force (PLAN step 13)

**Trace of `G`.** The sampled operator in
`modules/pressure/_warp_surfaceAware.py` gives
`a_i = −(1/ρ_i) Σ_j (m_j/ρ_j) p_ij ∇_i W_ij`. Replace the sum over wall rows
by the element integral, with a contact pressure `P^c_ib` per particle and
body (below). An element then adds `a_iE = −(1/ρ_i) p_iE G_iE`. The pair
pressure takes the same `pressureForceTerm` form with `P_j → P^c_ib`:

| Form | `p_iE` |
| --- | --- |
| `conservative` | `P^c_ib − P_i` |
| `nonConservative` | `P^c_ib + P_i` |
| `Antuono` | `P^c_ib + P_i` if `P_i ≥ 0` or `i` is on the surface, else `P^c_ib − P_i` |
| `i` / `j` | `P_i` / `P^c_ib` |
| `symmetric` | needs a contact density; no element form |

The `symmetric` form and a renormalized force (`L_i G`) leave the element
pressure channel unmeasured, as `pressureReactionAvailable` does for sampled
rows. Whether the fluid term is offered for them is a step 12 capability.
The fluid contribution is computed in region 14 next to
`computePressureForceSurfaceAware`. It stays read-only beside
`dvdt_pressure` until step 15.

**Contact pressure (decided 2 December 2026).** One contact point and one
extrapolated pressure per particle and body:

    x^c_ib = closest point of body b to x_i,
    P^c_ib = P_i + ∇P_i · (x^c_ib − x_i).

- *Contact point.* It is the minimum over the body's elements in the
  particle's CSR row. If any element of the body is within the support, the
  body's closest point is too, so the row's elements suffice. A query inside
  the solid has `x^c_ib = x_i`. The closest point is a geometric contact
  quantity of this library, evaluated over the existing boundary adjacency.
  It needs no new search and no global per-interaction storage.
- *Gradient.* `∇P_i` is warpSPH's renormalized gradient
  `computeGradRhoL(..., L, field=pressures)` over the particle adjacency. It
  uses the matrix `L_i` that region 08 already computes: one inverse per
  particle, shared by every body the particle touches.
- *Use.* `P^c_ib` is the contact pressure of every element of body `b` for
  this query. The common coefficient keeps interior triangle edges and split
  polygon edges cancelling, so the result does not depend on how the body is
  divided into elements.
- *Model.* This follows the earlier omniSPH and openMaelstrom approach.
  Concave bodies and holes have their own tradeoffs, as every closure does.
  The exact integral of the same affine field, `P_i G + C ∇P_i`, needs no
  contact point. It becomes available once `C` is qualified.

**Reaction.** The element's load from query `i` is the opposite of the
fluid's term, `F_iE = −m_i a_iE = (m_i/ρ_i) p_iE G_iE`. With `p_iE` constant
on the element and `∇_i W ∥ y`, every contribution acts along a line
through `x_i`. The torque about the body centre is therefore exactly
`τ_iE = ℓ × F_iE`, a scalar in 2D. For a filled triangle or tetrahedron,
`F_iE` is the force on that element's volume. For a directed edge or mesh
face, it is the piece's share of the boundary reduction: the body sum is
exact, but the piece is not a local surface traction.

**Accumulation (decided 2 December 2026).** Reactions sum over the particles
touching an element, the transposed direction of the particle-major CSR.
They are added into the element load section with device atomics, with no
transposed list. Atomic sums are not run-to-run deterministic. Element and
body loads are therefore compared within a summation-order tolerance, of
order `n ε Σ|F_iE|` for `n` contributions, in replay and eager comparisons.
Fluid outputs and sampled-row loads stay bitwise. Loads only measure, so the
variation never reaches the simulated state.

### Disc terms

Every disc term is one function in `discs/` behind the shared entry point.
Discs are wired through placement, search, dispatch, the warpSPH operations,
the registered-case probes and the benchmark. Replacing a disc term changes
only these:
- the function body, with its stated domain and unsupported-radius handling;
- its Maple acceptance reference;
- its derivation note.

The live gradient `disc_kernel_gradient` (`discs/terms.py`) is a
placeholder, the approved order-five tube-map model
([derivation and approval](derivations/circle-boundary.md)). It is defined
for disc radii of at least two supports and returns NaN below. `openFlow`'s
obstacle (one support) is outside that domain. Its read-only rate is NaN
and the step is accepted until PLAN step 12 rejects it at setup. The
working direction is the exact reduction with shared Carlson endpoint values
([disc moments](derivations/disc-moments.md)).

## Body loads

Each right-hand-side evaluation of a scheme that supplies body loads owns one
`StageLoads` from `newStageLoads(state)` (warpSPH `rigidBody/loads.py`),
zeroed for that evaluation:

- `bodies`, `(B, C, 3)`: force x and y in N and torque about the body centre
  in N m, per channel `BodyLoadChannel.pressure`, `viscous` and `gravity`.
  Values are per unit depth in 2D; this is the planar packing of a
  `d`-component force and a torque.
- `measured`, `(B, C)`: whether some operation evaluated that body's
  channel. An unmeasured zero is not a load.
- `walls`: for each channel measured on sampled wall rows, the `(P, d)`
  force per row, allocated by `wallForces(loads, state, channel)` on first
  use, in `SampledWallRows` order.
- Element section (step 13): a force and a torque about the body centre per
  element, for the channels its operation produces.

`withRoster(state, bodies, ...)` sets a roster together with its
`SampledWallRows`. That holds the sampled bodies' wall, ghost and placed
rows body after body, each row's owner, each body's row count (zero for
element bodies), the rest levers and the sampled bodies' roster rows. It is
built once. Attach, layout permutation and restore go through it, and a
roster set without it is rejected at the first evaluation.

`reduceStageLoads(loads, state)` sums each body's rows with warpSPH's
`segment_sum` over the prepared row counts. Torques are `(x_b − c) × F_b`,
from the lever `R(θ) r_b` of each sample's rest position. Element sections
(step 13) reduce the same way over the per-body element counts. Loads are a step
return: a rejected evaluation discards them with its update. They add no
host read.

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
  unmeasured and the fluid solve is unchanged.
- **Viscous.** No contribution yet.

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
- Shape-specific integrals live in `triangles/`, `polygons/` and `discs/`.
- Straight-edge integrals shared by triangles and polygons live in
  `fluxbridge/edges/`, one module per integral family with all its
  components and orders. As evaluators are adopted, occupancy goes in
  `occupancy.py`, affine traces in `affine_trace.py` and Laplacian fluxes in
  `laplacian.py`.
