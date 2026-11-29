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

## Adjacency and update lifetime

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

For a periodic axis of extent `L`, measure an element's extent in a
continuous image and limit it to `L/2`. Use Core's periodic arithmetic and
the same image for testing overlap, evaluating the term and forming the
torque lever. The extent limit bounds search complexity. It alone does not
ensure unique overlap: a length-`0.4 L` segment from `0` to `0.4 L` and
its next image both meet a support of radius `0.35 L` centred at `0.7 L`
along the segment. A sufficient separation condition on a periodic axis is
`element extent + 2 × support radius < L`. The periodic acceptance checks
must cover the distinction before an implementation relies on image uniqueness.
