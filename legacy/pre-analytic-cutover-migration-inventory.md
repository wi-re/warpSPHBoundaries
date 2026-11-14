# Superseded migration policy

This described preserving a bridge and old entry points. The current user direction explicitly removes them. Read [the active contract](../docs/fluxbridge-frontend.md).

# Legacy consumer interfaces

**The supported starting point is [FluxBridge](../docs/fluxbridge-frontend.md).**
Everything listed here is deprecated as a consumer entry point. Implementations
remain in their existing source locations while warpSPH migrates; copying or
moving them now would break imports, shared preparation and independent tests.

| Old consumer path | Replacement | Retained purpose |
|---|---|---|
| Root `value`, `gradient`, `moment`, preparation and oracle exports | `warpSPHBoundaries.reference` for checks; `fluxbridge.Evaluator` for applications | Compatibility aliases emit `DeprecationWarning` |
| `warpSPHBoundaries.native.*` evaluator imports | Same evaluator from `fluxbridge`, with `backend="native"` (default) | Maintained C++/CUDA backend and old callers |
| Direct FluxBridge execution modules, e.g. `.evaluate`, `.fields`, `.material` | Package-level FluxBridge constructors with `backend=...` | Warp implementation; explicit access through `fluxbridge.backends.warp` |
| Package-level Warp device factories such as `solid_functions` | `fluxbridge.backends.warp.solid_functions` | Backend-specific device composition; old aliases warn |
| `scene.AnalyticBoundary` as a new integration target | `fluxbridge.SceneBoundary` | Qualified compatibility engine until each consumer migrates |
| Older Scene evaluation orchestration, e.g. `sceneOperation`/`precompute`/`pairMoments`, and alternative provider entry points | Use FluxBridge operators or the provider adapter | Existing evaluation behavior until callers migrate |
| Direct `edge`, `curvbound`, `mesh3d` consumer APIs | FluxBridge for evaluation; `reference` for numerical checks | Shared plan compilers and independent reference algorithms |
| Legacy table/tier selection | Explicit qualified FluxBridge geometry/method | Compatibility/model studies; FP32 table restrictions remain |

Deprecation does not mean every retained algorithm is obsolete. Native backend
code, exact polynomial preparation, independent oracles, and explicit curvature
models remain useful. No numerical method or precision guard was removed.
Internal compatibility imports do not emit blanket module warnings; root/device
aliases warn at access. This avoids warning on every maintained backend import.

**Scene geometry is not deprecated.** `Scene`, `Body`, poses, representations,
body kinematics and periodic geometry are reusable library abstractions. They
describe the physical geometry independently of a fluid scheme. Their supported
imports remain under `warpSPHBoundaries.scene`; FluxBridge consumes their geometry
through adapters. The deprecated part is the competing evaluation/provider
orchestration, not the scene model. Boundary-condition closures and time
integration remain in warpSPH.

No removal release is scheduled yet. Before physical cleanup:

1. Migrate warpSPH imports and provider construction to FluxBridge, then replace
   remaining Scene evaluation internals consumer by consumer, retaining its
   reusable geometry/body model.
2. Verify consumed channels, physical scaling, body IDs/reactions, periodicity,
   contact, cache ownership, replay/restart and first-order derivatives.
3. Integrate material resistance explicitly into the relevant solver; a wall
   provider is not a porous-flow solver.
4. Check downstream source and installed wheels for old imports.
5. Remove compatibility paths only after their callers are migrated. Extract
   shared preparation/reference dependencies before deleting any old module.

Historical material:

- [Pre-unification interface audit](consumer-interface-audit.md).
- [Previous native integration handoff](native-integration-handoff.md).
- [Previous README and mathematical background](background.md).
