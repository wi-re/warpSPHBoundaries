# Historical sources and removed consumer routes

Start new work at [FluxBridge](../docs/fluxbridge-frontend.md) and
[HANDOFF.md](../HANDOFF.md). Warp analytic evaluation is the active contract;
native porting is deferred. This directory is outside the installed package.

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
