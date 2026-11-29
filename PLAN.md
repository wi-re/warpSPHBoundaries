# Plan — boundary interactions from transforms, adjacency and the pipeline

This is the only active plan. Everything under [parked/](parked/) is
historical, including the previous plan
([PLAN-2026-11-29.md](parked/PLAN-2026-11-29.md)) and all parked code: read it
for derivations and reference, never as instructions. Survey evidence lives
in the external archive
[repo-survey-20261128](../warpSPHDevelopment/curvatureBoundaries/results/repo-survey-20261128/README.md)
and the [parallel-logic survey](../warpSPHDevelopment/curvatureBoundaries/results/parallel-logic-survey-20261129/README.md).

## Goal

Boundary interactions that work the same way for every geometry, body and
case before any physics is added. Rigid-body poses place every body's
boundary elements in one world-space state, adjacency connects particles to
those elements, and one pipeline evaluates interactions over that adjacency.
Only when this works consistently across geometries and cases do integrals,
forces, fields, materials, wall laws and closures return from `parked/`.

## Where we are (29 Nov 2026)

- The whole library is parked (user direction 29 Nov). The package holds only
  its version. Integrals, forces, fields, materials, wall laws, closures,
  `scene/`, the old bodies, search and evaluator are under `parked/`.
- warpSPH's analytic-wall consumer is parked. Requests for analytic walls
  fail at setup. Sampled particle walls, mDBC ghosts, prescribed rigid-body
  motion and sampled pressure operators stay active.
- warpSPHCore stays on `main` as it is. The step 4b Core commit `87b071c`
  is not used.
- Review the frontend rigid-body contract before starting the element builder.
  The shared planar pose update accepts explicit per-body forces and torques.
  Registered solver paths currently advance prescribed bodies.

## Decisions

- A body is one physical object with one discretization and a rigid pose.
  Its pose places its elements in one global world-space state, as every
  body's boundary particles exist together in the domain. Interactions see
  only world space. The pose matters only for building that state and for
  the rigid-body integration at the end of the step.
- Use warpSPH's existing `RigidBody` pose and transform for the element
  builder. warpSPH owns pose integration and load accumulation. Solvers
  supply signed reaction forces, the lever from each body's centre of mass
  in the interaction's world-space image, and the step weighting.
- Element types may use different searches (e.g. a BVH for triangle and mesh
  elements, a radius search for discs). Every search writes the same
  adjacency structure in world space. Do not force boundary elements into
  Core's particle–particle search, and do not repeat what Core already
  implements.
- In a periodic domain no boundary element is longer than L/2; periodic
  channel walls use elements of at most L/3 that close through the period.
  There are no cut lines, seams, image selection or closure terms.
- One precision: everything compiles at Core's `scalar_t`, with no precision
  factories, precision-keyed compilation or per-object precision arguments.
- warpSPHCore is used as it is and is not changed. warpSPH changes only as
  the consumer. If an existing implementation lacks a capability, report it.
- No host NumPy/Torch implementations, no compliance harness, no per-case,
  per-solver or per-fixture guard or code path.
- Work stays on `codex/fluxbridge-frontend`; warpSPH is edited directly on
  its working branch.

## Order of work

Each step ends with tests green and a review stop.

1. **Park.** Library code, tests, notebooks and docs moved to `parked/`.
   The [warpSPH consumer](parked/warpSPH-consumer/README.md) is parked.
   Analytic-wall requests fail at setup. Review the removal before step 2.
2. **World-space element state.** Bodies with one geometry each (directed
   edges, triangle area meshes, discs), poses read from warpSPH's live
   `RigidBody` objects, one world-space element state for all bodies.
3. **Adjacency.** Particle–element adjacency in one structure for every
   element type, with sizing and an update cycle consistent with Core's
   particle adjacency.
4. **Interaction pipeline.** How a consumer evaluates world-space
   interactions over that adjacency and returns per-particle and per-body
   results to warpSPH, including the per-body loads its rigid-body
   integration consumes.
5. **Consistency across geometries and cases.** Fixed, moving, multiple and
   periodic bodies of every 2D geometry, in registered warpSPH cases,
   checked against independent references (e.g. exact brute-force
   element–support tests in world space).
6. **Physics returns** from `parked/`, one piece at a time, through the
   pipeline. Order to be set when step 5 is accepted.
