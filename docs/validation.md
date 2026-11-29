# Validation and external evidence

## Current checks

The active tests cover world-space placement and particle-to-element
adjacency. Run in the warp environment with CUDA available to exercise
the replay check alongside the CPU and CUDA overlap tests.

```bash
python -m pip install -e '.[test]'
warpSPHCore_PRECISION=float32 python -m pytest -q -p no:cacheprovider
warpSPHCore_PRECISION=float64 python -m pytest -q -p no:cacheprovider
maple -q maple/25_element_adjacency.mpl
```

The Maple script evaluates the exact rational overlap expectations in
`tests/test_adjacency.py`. The integral and wall-law suites remain under
[parked/](../parked/).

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
