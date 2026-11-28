# Historical sources and removed consumer routes

Start new work at [FluxBridge](../docs/fluxbridge-frontend.md) and
[parked/HANDOFF.md](../parked/HANDOFF.md). Warp analytic evaluation is the active contract;
native porting is deferred. This directory is outside the installed package.

Retained native boundary primals and VJP/JVP are **semi-legacy references**;
their storage/preparation design is not the future port contract. See the
[native inventory](retired-runtime/native/README.md) and
[current phase gate](../parked/NATIVE_PORT_PLAN.md). Required Warp primals for all 2D
geometries must be complete and qualified before native or AD work. Earlier
[native plan](pre-analytic-native-port-plan.md),
[native APIs](pre-analytic-native-primal.md) and
[roadmap](pre-analytic-roadmap.md) are historical snapshots only.

- [Retired runtime engines](retired-runtime/README.md): the historical native
  backend, paired arithmetic, specialized Warp evaluators, edge device engines,
  Scene providers and fused evaluation. Their original source is preserved for
  mathematical provenance; their former installed module names do not resolve.
- `retired-backend-tests/`: historical tests of those removed execution APIs.
  Canonical FluxBridge tests, reusable geometry tests, regression fixtures and
  independent numerical-reference checks remain active.

- [Removed quadrature implementations](removed-quadrature-implementations/README.md):
  numerical disk/cylinder/shell, conditioned-boundary and tetrahedral routes.
  No installed shims or method selectors forward here.
- [Retired evaluator tests](removed-evaluator-tests/README.md): old numerical,
  paired and shape-specific facade contracts, outside the active suite.
- [Deferred native tests](deferred-native-tests/README.md): historical native
  implementation gates and Scene probes; not current consumer qualification.
- [Previous handoff](pre-analytic-cutover-handoff.md) and
  [previous frontend](pre-analytic-cutover-frontend.md): implementation history.
- [Previous migration policy](pre-analytic-cutover-migration-inventory.md):
  superseded promises to preserve a Scene transition bridge and old defaults.

`SceneBoundary`, native backend dispatch, competing evaluator exports and
quadrature/paired selectors are removed, not deprecated aliases. Downstream
imports should fail and be ported directly. Do not add forwarding adapters or
restore dependencies to run historical tests.

Reusable Scene/Body geometry, exact preparation, analytic source generators and
independent numerical references remain library material. Their presence does
not make old evaluation APIs supported. Independent quadrature oracles are for
validation only and are not runtime dependencies of canonical evaluation.
