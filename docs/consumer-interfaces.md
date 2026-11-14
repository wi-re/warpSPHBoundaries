> Historical audit, superseded by [the Warp analytic contract](fluxbridge-frontend.md). Native defaults, Scene bridging and numerical-method options described below are removed from the active frontend.

# Consumer entry points

Use [the unified FluxBridge frontend](fluxbridge-frontend.md). It provides shared
geometry, requests, fields and materials with `backend="native"` by default or
explicit `backend="warp"`.

Use `fluxbridge.SceneBoundary` for the warpSPH transition provider and
`warpSPHBoundaries.reference` for independent numerical checks.

Older paths are [deprecated compatibility interfaces](../legacy/README.md).
The [pre-unification audit](../legacy/consumer-interface-audit.md) records the
exports and downstream imports that motivated consolidation; its old default
and routing descriptions are historical, not the current API.
