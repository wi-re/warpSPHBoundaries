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

- The boundary library places grouped world-space elements and builds Core
  CSR adjacency for 2D triangles, directed polygon edges and discs.
  See the [interaction contract](docs/discretization-interface.md).
  Integrals, forces, fields, materials, wall laws and closures remain parked.
- warpSPH's analytic-wall consumer is parked. Requests for analytic walls
  fail at setup. Sampled particle walls, mDBC ghosts, prescribed rigid-body
  motion and sampled pressure operators stay active.
- warpSPHCore stays on `main` as it is. The step 4b Core commit `87b071c`
  is not used.
- The frontend carries the discretization on `RigidBody`. The shared
  planar pose update accepts explicit per-body forces and torques.
  Registered solver paths currently advance prescribed bodies.
- The shared runner checks element stage status in eager and replayed
  steps before accepting results and scheduled poses.
- Registered channel, spinning-obstacle and driven-body probes compare
  triangles, directed edges and discs against Maple at the cases' configured
  resolutions. The registered obstacle pair also checks two discs and
  mixed discretizations contributing to the same fluid rows in the gap.
  Review step 5 before any wall physics returns.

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
- Keep sampled walls and fluid particles in the existing particle operation.
  For each non-particle discretization, group all its world-space elements
  and use a particle-to-element CSR with Core's sizing and lifetime
  conventions. Keep the candidate search and analytic evaluator in that
  discretization's subfolder in this library.
- Limit each element's extent to half the period along each periodic axis.
  Periodic channel elements close through the period. Qualify periodic
  searches on seam crossings in registered cases at their configured resolutions.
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
   `RigidBody` objects, one world-space element group per discretization.
   Every element maps to its owning body row.
3. **Adjacency.** One particle–element adjacency per non-particle
   discretization. All lists share the same layout, sizing policy and update
   lifecycle. Geometry searches may use different candidate algorithms.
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
