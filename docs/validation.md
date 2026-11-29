# Validation and external evidence

## Current checks

From the library root, use a Python environment with the matching
warpSPHCore installed. Tests run at Core's process precision; set
`warpSPHCore_PRECISION=float64` for the FP64 run.

```bash
python -m pip install -e '.[test]'
python -m pytest tests
warpSPHCore_PRECISION=float64 python -m pytest tests
```

The parked integral and wall-law suites, their exact references and the
Maple drivers are under [parked/](../parked/) and [maple/](../maple/). They
are not part of the current checks.

## Evidence

Store generated measurements, JSON receipts, logs and snapshots in
`../warpSPHDevelopment/curvatureBoundaries/` or `WARPSPH_DEVELOPMENT_ROOT`,
never in this checkout. The
[survey](../../warpSPHDevelopment/curvatureBoundaries/results/repo-survey-20261128/README.md)
records the configurations tested before the repository was parked. Earlier
`scripts/bench/`, `legacy/` and `tests/fluxbridge/` paths are at tag
`pre-cleanup-20261128`.
