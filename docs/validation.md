# Validation and external evidence

## Current checks

The active tests cover world-space placement, particle-to-element adjacency
and the shared element stage on registered warpSPH cases. Run in the
warp environment with CUDA available to exercise the replay check
alongside the CPU and CUDA overlap tests.

```bash
python -m pip install -e '.[test]'
warpSPHCore_PRECISION=float32 python -m pytest -q -p no:cacheprovider
warpSPHCore_PRECISION=float64 python -m pytest -q -p no:cacheprovider
maple -q maple/25_element_adjacency.mpl
```

The Maple script evaluates the exact rational overlap expectations in
`tests/test_adjacency.py`. The integral and wall-law suites remain under
[parked/](../parked/).

The registered-case checks also require the sibling warpSPH checkout on
the Python path and Maple on `PATH` or at `MAPLE_BIN`. They run at the cases'
configured resolutions and compare world placements, live overlaps,
owning bodies and periodic levers on selected particle rows against
`maple/26_registered_geometry.mpl`. The channel has multiple triangle or
polygon bodies alongside its fixed disc. The moving-obstacle and driven
square cases use their existing box or circle options to check rotation,
periodic seams and translation. These short probes retain the cases'
sampled walls for the fluid equations. The multi-disc group has an exact
library test and a registered flow case.

`obstaclePair` drives streamwise flow through a periodic box with two fixed
obstacles side by side. At `nx=128` the gap is six particle spacings wide.
The default uses two circles. Run `warpsph-run obstaclePair --upperObstacle box`
for the circle and square, also available as the `circleBox` configuration
variant. The geometry checks compare two discs, a disc with directed edges,
and a disc with an area mesh against Maple. They check the sum from all
geometry dispatches on the same fluid particles in the gap.

`tests/test_continuity_wall.py` qualifies the first boundary operation, the
δ⁺-SPH continuity wall term on triangle probe bodies. It evaluates the term
read-only at the scheme's region-13 `computeMomentum` call in `openFlow`,
`movingObstacle` and `drivenSquare`, and compares it against
`maple/27_continuity_wall.mpl` on the same inputs. Throughput comes from
`scripts/bench_continuity_wall.py`, run once per precision and device; its
results go to the external archive.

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

See the [registered geometry results](../../warpSPHDevelopment/curvatureBoundaries/results/registered-geometry-20261129/README.md)
for the CPU, CUDA and replay receipts and the
[obstacle-pair results](../../warpSPHDevelopment/curvatureBoundaries/results/registered-obstacle-pair-20261129/README.md)
for the same-type and mixed-discretization checks.
