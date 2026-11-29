# Parked warpSPH analytic-wall consumer (29 November 2026)

At the user's direction, the analytic (FluxBridge) wall consumer was parked
while warpSPHBoundaries is rebuilt from body transforms, adjacency and the
interaction pipeline (see [PLAN.md](../../PLAN.md)). It was moved out of
warpSPH so that no analytic-boundary code remains there. Nothing here is
imported, installed or tested. Paths mirror their former warpSPH locations.

- `src/warpSPH/modules/analyticBoundary/`: the FluxBridge wall adapter
  (`fluxbridgeDevice.py`), wall terms, stages, detector, plate loads, Morris
  closure and rigid triangle helpers.
- `src/warpSPH/modules/artificialCompressible/`: the ACSPH FluxBridge step,
  AC-2L wall smoothing, contact-grid wall policy and the resident residual
  kernel split out of `wp_residual.py`.
- `src/warpSPH/caseUtils/`: wall body and projection-wall setup.
- `src/warpSPH/cases/boundaries/`: the wall-only cases (cylinder wake, Stokes
  array, periodic channel, compact obstacle).
- `src/warpSPH/wallConfiguration.py`: `hasFluxBridgeWall`.
- `tests/` and `scripts/`: the wall tests, benchmark and gradcheck scripts.
  The historical DFSPH scaling driver used a parked analytic contour for the
  contact-pressure rows of its sampled-wall comparison.

Analytic-boundary code inside warpSPH's shared scheme and module files was
removed rather than moved. The full previous warpSPH tree is at its tag
`pre-park-20261129`; warpSPH before any analytic-boundary work is `932b4adb`.
