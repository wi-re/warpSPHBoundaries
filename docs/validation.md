# Validation and external evidence

Canonical execution is `warpSPHBoundaries.fluxbridge` on Warp. The retired native,
paired, Scene-provider and specialized evaluator backends are outside installed
discovery. Missing features reject; historical implementations are not substitutes.

## Current checks

- [Execution acceptance](fluxbridge-execution.md): preparation, query updates,
  integration, contractions and physical assembly with host numerical operations,
  transfers, casts and synchronization blocked; warmed reuse and allocator peaks.
- [Operator accuracy and cost](fluxbridge-cost-stability.md): finite CPU/CUDA
  FP32/FP64 acceptance inventory, unchanged 1e-5/1e-10 operator budgets, measured
  rates and explicit unsupported cells. Failures are not accepted support.
- [Frontend](fluxbridge-frontend.md): typed inputs, changed-input ownership and
  lifetime guards, units and current geometry/consumer boundaries.
- [Solver integration](fluxbridge-incompressible.md) and [ACSPH](fluxbridge-acsph.md):
  physical-model-specific simulation qualification, crossings, convergence and
  remaining restrictions. A passing wall operator does not qualify a whole solver.

Run from the repository root with the matching Core source installed:

```bash
python -m pytest tests/test_fluxbridge_frontend.py tests/test_backend_retirement.py
python -m pytest tests/fluxbridge
```

Tests parameterize available CPU/CUDA targets and ordinary precisions. CUDA must
be visible to the process to qualify GPU execution; a skipped target is not a
pass. The old native/Scene tests live under `legacy/retired-backend-tests/`, outside
active collection. Numerical regression fixtures and shipped package data remain.

## Independent references

`warpSPHBoundaries.reference` and validation oracles are separate from production
integration. They may use quadrature, host numerical libraries or wider arithmetic;
canonical geometry, preparation and execution may not. Historical curvature and
fitted-table references are explicitly reference tools, not selectable backends.
The browser laboratory is an independent reference viewer. Its retired local
native/numerical wall provider and API routes have been removed.

The historical validation guide (`legacy/pre-backend-retirement-validation.md` at tag `pre-cleanup-20261128`)
describes retired investigations. Its old execution commands are not current
reproduction instructions and must not be repaired by restoring old loaders.

## Evidence location

Keep generated measurements, JSON receipts, logs, images, videos and source
snapshots outside this checkout. The default is
`../warpSPHDevelopment/curvatureBoundaries/`; use `WARPSPH_DEVELOPMENT_ROOT` or a
study driver's explicit output option. See the external
[development archive](../../warpSPHDevelopment/curvatureBoundaries/README.md).
Keep current status in the [root plan](../PLAN.md) and detailed results in the archive.
Exact source hashes and commands distinguish current measurements from historical
results. Native allocator peaks, retained intermediates and total driver memory
are distinct measurements. Denied hardware counters must be reported explicitly.
