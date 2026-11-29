# Body discretization and SPH interactions

warpSPH owns each `RigidBody`, its pose, the body roster, and integration.
The body's internal `discretization` field is empty for sampled particles.
An attached non-particle discretization is defined and interpreted by
`warpSPHBoundaries`. The frontend carries it as data. At present sampled
bodies are the supported runtime path.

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
`polygons` with the start and end of each directed edge, or `discs` with one
centre and a separate vector of radii. Supply Warp arrays or Torch tensors
on the simulation device at Core's precision.

`ElementGroups(bodies, device=...)` takes the frontend's rigid-body roster.
On setup and after a pose changes, call `groups.update(transforms)` with the
contiguous `(bodies, 3, 3)` batch of live transforms from warpSPH's
`getTransformationMatrix`. The group indices follow that roster, including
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
the world-space lever from the body's centre of mass in the same periodic
image as the application point. The scheme supplies the signed force and its
time weighting. warpSPH uses its existing load accumulator and pose
integrator. A density-only operation needs only particle output.

### Scheme-facing stage

`warpSPH.evaluation.elementBoundary.ElementBoundary` owns element lists
for a fixed roster. Refresh its poses from the accepted roster before
evaluating stages or replaying a graph. Use its `graphKey` with the
existing graph key so a new element buffer or particle order triggers
recapture.

`prepareStage` takes the live particle state and the scheme's existing
Core particle search. The search callable accepts `forceRebuild`. Eager
reuse packs the element flags into the usual particle validity read.
Graph capture submits the flags through warpSPH's `StepDecision`, and a
stale result reruns the step eagerly. The runner combines eager build
status with its existing time and speed read before publishing the
integrator result or calling case hooks. A guarded eager step samples
speed from that result. The runner applies its queued body updates only
after the checks pass. A standalone caller can read `ElementStage.flags`
at its acceptance boundary.

The scheme passes the boundary operation's Warp kernels by discretization
to the stage's `evaluate`. Each receives an `InteractionRows` view of
Core CSR and the current geometry. Iterate `interaction_count` candidates
and use `element_interaction` to check live support. It supplies the body
row, the query in the selected image and the centre in that chart. The
operation writes into the scheme's declared device outputs. A failed
stage has no usable interactions. Load assembly and integration use
warpSPH's `accumulateBodyLoads` and `advanceBodies` at acceptance.

## Adjacency and update lifetime

The `fluxbridge/adjacency/` package holds CSR construction and its Warp
search and validity kernels. The `fluxbridge/elements/` package holds the
element placement code. Shared math lives in `fluxbridge/math/`, and
boundary records and Warp layouts live in `fluxbridge/types/`.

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
list. Follow the existing Core rebuild boundary, capacity policy and
in-place ownership rules. A captured graph requires stable buffer addresses
until the normal rebuild and recapture boundary. Reuse the existing deferred
step decision for list validity. The implementation must account for both
geometry and particle motion within every stage that consumes the list.

`build_adjacency(groups[kind], positions, supports, domain, ...)` returns a
Core CSR in `result.csr`. Build outside graph capture at the particle-search
rebuild boundary. `verlet_scale` multiplies the per-query radii at build
time and defaults to one. `capacity` uses Core's `CapacityPolicy`; pass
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
continuous image and limit it to `L/2`. Use Core's periodic arithmetic and
the same image for testing overlap, evaluating the term and forming the
torque lever. Qualify the first search on ordinary seam crossings in
registered cases at their configured resolutions.

For reference, `element extent + 2 × inflated support radius < L` is
sufficient for unique candidate overlap along a periodic axis. The search
selects the image using the midpoint of the element's world-space bounds.
Multiple overlapping images require support radii comparable to the
period and are outside the first qualification pass.
