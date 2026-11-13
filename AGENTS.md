# Consumer architecture

- Start with `docs/fluxbridge-frontend.md` and `HANDOFF.md`.
- `warpSPHBoundaries.fluxbridge` is the canonical evaluation frontend. It defaults to
  native execution; select `backend="warp"` explicitly for reference comparisons.
- Scene/Body, poses, geometry representations, kinematics and periodic geometry
  are maintained reusable abstractions, not deprecated and not a solver scheme.
- Native implementation code is maintained under `native/`. Direct evaluator
  imports there, old Scene/edge evaluation paths and direct FluxBridge execution-module
  imports are deprecated compatibility paths; see `legacy/README.md`.
- Do not recommend an old import path or create another competing facade.
- `fluxbridge.SceneBoundary` is a transition bridge backed by the existing Scene
  evaluation/provider machinery. Do not describe it as a completed modern solver
  migration or interpret that migration as removal of the Scene geometry layer.
- Keep numerical references and shared preparation; deprecation is about public
  entry points, not permission to delete implementation dependencies.
- Preserve method/precision guards, physical units and qualified AD scopes.
  Backend choice does not authorize fallback, promotion or a new physical model.
- Tests/benchmarks comparing against Warp must select Warp explicitly. Do not
  accidentally compare native against itself after changing package exports.
- Physical cleanup follows complete downstream migration, installed-consumer
  checks and explicit dependency removal. Historical plans are reference material.

- Native compact polygon `precision` selects the whole evaluation dtype. Do not
  restore mixed topology/output precision, implicit FP64 reductions or paired
  FP32 arithmetic. Wider exceptions require demonstrated application error and
  measured cost; adversarial cancellation alone does not establish necessity.
  Both precisions use analytic power/log integrals. Never silently introduce
  quadrature, sampled integration, a fallback or another evaluation method.
  Discuss method changes and obtain explicit agreement before implementing them.
  Refresh CUDA/downstream qualification rather than reusing old source receipts.
