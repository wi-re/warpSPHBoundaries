# Parked plans

Earlier plans, the former status handoff, handoff briefs and the F1–F6 foundation plan, parked on
28 November 2026 when [PLAN.md](../PLAN.md) became the only active plan.
They remain useful for derivations, design history and earlier measurements.
They are not instructions: where one disagrees with `PLAN.md`, `PLAN.md` wins.

| File | Former location | Content |
|---|---|---|
| [PLAN-2026-11-27.md](PLAN-2026-11-27.md) | `PLAN.md` | previous roadmap pointer |
| [PLAN-2026-11-29.md](PLAN-2026-11-29.md) | `PLAN.md` | slim-FluxBridge plan, steps 1–10 (steps 1–3 done, step 4 not accepted); superseded by parking |
| [HANDOFF.md](HANDOFF.md) | root | former status handoff (superseded by the survey; not reliable) |
| [FLUXBRIDGE_FOUNDATION_PLAN.md](FLUXBRIDGE_FOUNDATION_PLAN.md) | root | F1–F6 execution foundation gates |
| [NATIVE_PORT_PLAN.md](NATIVE_PORT_PLAN.md) | root | native/AD deferral policy |
| [plan-fluxbridge-analytic.md](plan-fluxbridge-analytic.md) | `docs/` | geometry order, primal/native/VJP/JVP phases |
| [plan-fluxbridge-2d-closeout.md](plan-fluxbridge-2d-closeout.md) | `docs/` | 2D closeout queue and solver coverage notes |
| [plan-fluxbridge-acsph.md](plan-fluxbridge-acsph.md) | `docs/` | ACSPH packages 1–3 |
| [plan-porous-coupling.md](plan-porous-coupling.md) | `docs/` | permeable material and porous coupling design |
| [plan-exact-wall-laplacian.md](plan-exact-wall-laplacian.md) | `docs/` | exact wall Laplacian study |
| [plan-wall-evaluation.md](plan-wall-evaluation.md) | `docs/` | retired `sim/` solver speed work |
| [handoffs/](handoffs/) | `docs/handoffs/` | earlier agent kickoff briefs |

## Parked code (29 November 2026)

At the user's direction the whole library was parked so the repository can be
rebuilt from rigid-body transforms, adjacency construction and the interaction
pipeline. Nothing here is installed, imported or tested. Physics returns from
here only through PLAN.md.

| Path | Former location | Content |
|---|---|---|
| [src/warpSPHBoundaries/](src/warpSPHBoundaries/) | `src/warpSPHBoundaries/` | FluxBridge integrals, fields, materials, wall-law helpers, search, bodies, evaluator, term set, kernel table, `scene/` |
| [tests/](tests/) | `tests/` | library tests and exact mpmath/rational edge oracles |
| [docs/](docs/) | `docs/` | frontend contract, operator reports and derivations |
| [notebooks/](notebooks/) | `notebooks/` | edge demos |
