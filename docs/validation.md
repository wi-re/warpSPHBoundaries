# Validation and external evidence

## Current checks

The active boundary package contains only its version. To verify the
installed package, import it and read that version.

```bash
python -m pip install -e '.[test]'
python -c 'import warpSPHBoundaries; print(warpSPHBoundaries.__version__)'
```

The parked integral and wall-law suites, their exact references and the
Maple drivers are under [parked/](../parked/) and [maple/](../maple/). They
are not part of the current checks.

The sampled-wall and ghost-particle tests live in [warpSPH](../../warpSPH).
Run those from the warpSPH checkout to check the consumer after parking.

## Evidence

Store generated measurements, JSON receipts, logs and snapshots in
`../warpSPHDevelopment/curvatureBoundaries/` or `WARPSPH_DEVELOPMENT_ROOT`,
never in this checkout. The
[survey](../../warpSPHDevelopment/curvatureBoundaries/results/repo-survey-20261128/README.md)
records the configurations tested before the repository was parked. Earlier
`scripts/bench/`, `legacy/` and `tests/fluxbridge/` paths are at tag
`pre-cleanup-20261128`.
