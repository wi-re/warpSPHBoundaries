# Native C++/CUDA boundary port

Started 8 November 2026. Index: [PLAN.md](PLAN.md). Branch:
`codex/native-cpp-cuda`, isolated from snapshot `25f4207` on main.

Port numerical kernels to native C++/CUDA with Torch orchestration. Preserve the
Warp reference backend, algorithms, precision policies and existing tolerances.
The current FluxBridge `func_native` code is still Warp execution; it is a useful
reference, not a completed C++/CUDA backend. No solver/ACSPH/AD expansion.

| Phase | State | Gate |
| --- | --- | --- |
| B0 exact plan / edge-channel foundation | Qualified subset, 2026-11-08 | Native monomial and stable Chebyshev edge channels; CPU/CUDA FP32/64, existing golden fixtures and independent numerical references; negative topology, origin/cutoff/degeneracy and selective channels. |
| B1 legacy scene provider | Pending | Native table generation, fused wall evaluation, moments, cover/cones/contact and supported representation/search routes. Complete independent provider checks before frontend integration. |
| B2 broader standalone operators | Pending | Port accepted FluxBridge/solid/polygon/radial/material/search contracts in dependency order, reusing their own fixtures and transposes where applicable. |
| B3 runtime and installation | Pending | Native imports and execution without Warp imports; independently install a native build without Warp. Preserve an explicitly selected Warp reference. |
| B4 frontend integration | Later | Remove analytic-provider kernel escapes only after standalone qualification; qualify accepted steps/rebuild/graphs/restart in the frontend. |

Launch freedom, import freedom and installation without Warp are separate gates.
B0's opt-in native API is eager/forward-only and does not yet select production
scene dispatch. Default/registered Warp paths remain unchanged. Native plan
compilation reuses exact Fraction algebra; independent oracles remain separate.

Validation sources: `tests/fixtures/edge2d_golden.json` (40-digit values),
`edge/core.py` plus independent polar quadrature, `edge/np2d.py`,
`tests/edge/test_warpbc_stable.py` and existing scene/FluxBridge suites.
Use fresh extension caches and sequential CUDA jobs. Record exact commands,
source/library pins, failures and timings outside the checkout under
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/`.

## Qualified increment B0 — 8 November 2026

Opt-in `warpSPHBoundaries.native.edge_channels` now executes monomial and
stable Chebyshev plans in shared C++/CUDA arithmetic. Independent golden,
Warp parity, inactive/degenerate/selective-channel, stream, live-registry and
no-Warp-import execution gates passed on CPU/CUDA FP32/64: **103 passed,
2 CPU-only stream skips** including the precision-policy and eight legacy
regressions. See [native API and validation](docs/native-edge.md).

Evidence: `/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-edge-20261108-r1`.
This qualifies this operator subset only. No production Scene dispatch,
installed execution without Warp, derivative or graph-capture claim.

## NEXT — B1 production provider dependencies

Follow `scene.provider.aggregate -> FusedWall._add_box -> scene.boxTables ->
EdgeSoup.moments`. Native edge arithmetic removes the first encountered
operator dependency but is not yet wired into that path. Qualify complete table
construction (including indicator/moment assembly), fused evaluation, and
representation/search dependencies against the existing standalone Scene
fixtures before selecting native provider dispatch. Keep B2/B3 independent:
legacy imports and metadata still require Warp. Do not resume historical solver
NEXT entries in HANDOFF.md. Meshless AD, solve adjoints, ACSPH and dynGPUSPH are
deferred.
