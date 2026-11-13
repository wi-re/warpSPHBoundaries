# warpSPH migration kickoff

Work in `/home/lu26029/dev/warpSPH`. Use the exact boundary Git revision supplied
with this handoff from `/home/lu26029/dev/curvatureBoundaries` on
`codex/fluxbridge-frontend`; record both repositories' actual revisions and dirty
state before editing. Preserve unrelated work. Do not reset either checkout.

Read applicable repository instructions, the current frontend handoff/plan, and
these boundary documents at the pinned revision:

- `AGENTS.md`, `HANDOFF.md`, `docs/fluxbridge-frontend.md`.
- `legacy/README.md` and the owning numerical/native contracts as needed.

FluxBridge is the canonical evaluation API; native is its default backend and
Warp is explicit. Scene/Body, poses, representations, kinematics and periodic
geometry remain maintained and scheme-independent. Native implementation code
and independent references remain required. Do not retire the Scene model.

Implement the first bounded frontend migration, not just a plan:

1. Trace `src/warpSPH/boundary/provider.py::buildBoundaryProvider`, its callers,
   backend configuration and actual consumed outputs. Switch provider construction
   to `warpSPHBoundaries.fluxbridge.SceneBoundary` in the qualified scope.
2. Preserve backend selection and representation policy. The current factory
   selects polygon boxes only when both frontend and boundary backends are native;
   otherwise it uses table boxes. Pass `backend` and `box_mode` explicitly where
   needed to retain that behavior, including mixed stacks. Do not mutate process
   environment inside an evaluation or add silent fallback/promotion.
3. Audit type, copy and state assumptions. In particular,
   `evaluation/nativeLayout.py::_validate_provider` currently requires an exact
   old provider type. Explicitly allow `SceneBoundary.provider_type()` alongside
   the qualified old type. Do not replace the guard with acceptance of arbitrary
   subclasses. Test layout/config copies, body binding and restart behavior.
4. Compare against the existing provider using identical geometry, state,
   precision and physical settings. Cover wall channels, hydrostatic contractions,
   contact/distance, body loads, motion/periodicity, replay/rebuild/restart and
   first-order AD in the scope the consumer actually supports. Start with CPU;
   qualify available CUDA separately under existing GPU coordination rules.
   Keep kernel execution, import freedom and installed-no-Warp gates distinct.
5. Run an existing supported analytic simulation through the migrated path and
   its matched control. Report scopes and limits, commit the frontend change,
   then identify the next bounded evaluation-internals migration.

The bridge still delegates to existing Scene evaluation/provider machinery. A
construction-only migration is not a new integral implementation, a performance
gain, universal scheme/geometry support, or porous pressure integration. W moments
and Hessians do not replace wall-viscosity, cone or W⁵ tensile profiles. Preserve
physical normalization, body IDs/reactions and buffer/AD lifetimes. Circle and
infinite-cylinder evaluators are canonical FluxBridge operators, but that does
not imply every existing Scene representation automatically routes to them.

If the frontend needs a missing boundary capability, isolate and report the
library change rather than copying a new implementation into warpSPH. Deletion
of old evaluation paths follows complete downstream migration and qualification.

Boundary validation before handoff: 23 CPU frontend/layering passes; 734 selected
backend/reference passes, 73 skips and 16 expected failures; four canonical
2D/3D FP32/FP64 installed cases without Warp/Core or import blockers. No new
CUDA/performance qualification accompanies this handoff.
