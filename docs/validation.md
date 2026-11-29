# Validation and external evidence

## Current checks

From the library root, use a Python environment with the matching warpSPHCore
installed. The test extra supplies pytest, Torch and mpmath. The suite includes
an isolated wheel install and exercises typed search, occupancy, fields and
material forces. The frontend tests compare Warp occupancy and both gradient
components with the exact edge reference on the same representable inputs.

```bash
python -m pip install -e '.[test]'
python -m pytest tests
bash maple/run_edge.sh
```

The Maple driver uses `~/maple2026/bin/maple` by default. Set `MAPLE` to
another executable if needed. It verifies the straight-edge primitives,
half-plane export, moment recurrences and the circular boundary trace used by
the downstream pressure tests. The independent rational and mpmath edge
references live in [tests/oracles](../tests/oracles). The wheel test exercises the installed frontend. The reference tests evaluate
the Maple-derived closed forms on the same representable inputs.

With the sibling warpSPH checkout and its development dependencies installed,
run the physical wall tests from the library root. They cover pressure and
viscosity loads, angular response, contact geometry, periodic images, shifting
and mixed-body continuity. CUDA tests report skips when CUDA is unavailable.
Set `FLUXBRIDGE_TEST_DEVICE=cuda:0` to run the square load test on the GPU.
For a registered solver or mixed-body pytest case that takes its precision
from Core at import time, prefix the pytest command with
`warpSPHCore_PRECISION=float64` to exercise FP64.

```bash
python -m pytest ../warpSPH/tests/fluxbridge/test_square_coupling.py \
  ../warpSPH/tests/fluxbridge/test_fixed_periodic_channel.py \
  ../warpSPH/tests/fluxbridge/test_fixed_obstacle_michel.py \
  ../warpSPH/tests/fluxbridge/test_rotating_rigid_wall.py
```

## Registered-case smoke

The runner lives in warpSPH (`scripts/validation/smoke_cell.py`, tested by
`tests/test_smoke_cell.py`) beside the case registry and `RunResult` it checks.
Run a single cell from the warpSPH checkout. The case registry name, particle precision and step count precede the usual case options.
Supply each required diagnostic with `--require-output`. The verdict checks
the accepted step count, divergence, all four particle tensors (positions,
velocities, densities and pressures), and each requested diagnostic on every
accepted step. It prints JSON on the last line and exits nonzero on failure.
A finite result alone does not measure solver accuracy.

```bash
cd ../warpSPH
python scripts/validation/smoke_cell.py cylinderWake float32 3 \
  --scheme deltaSPH --kernel Wendland2 --nx 150 --device cpu \
  --no-cudaGraph --no-plot --no-store --no-show --no-video --no-progress \
  --require-output dragCoefficient --require-output liftCoefficient
```

The survey launchers in the external archive (`results/repo-survey-20261128/matrix/`)
select each case's setup and required diagnostics and call the warpSPH runner.
Use a fresh external output directory for each run. The defaults are three
eager CUDA steps in FP32. Set `DEVICE`, `PRECISION`, `STEPS` or `PYTHON` to
override them. Each launcher exits nonzero if any of its cells fails.

```bash
survey=../warpSPHDevelopment/curvatureBoundaries/results/repo-survey-20261128/matrix
out=../warpSPHDevelopment/curvatureBoundaries/results/my-smoke
DEVICE=cpu bash "$survey/one.sh" dambreak deltaSPH Wendland2 "$out"
bash "$survey/run_matrix.sh" "$out/matrix"
bash "$survey/extra.sh" "$out/follow-up"
```

## Evidence and historical commands

Store generated measurements, JSON receipts, logs and snapshots in
`../warpSPHDevelopment/curvatureBoundaries/` or `WARPSPH_DEVELOPMENT_ROOT`.
The [survey](../../warpSPHDevelopment/curvatureBoundaries/results/repo-survey-20261128/README.md)
records the tested configurations and physical failures. The [root plan](../PLAN.md)
tracks current work. Older operator, cost, residency and solver reports describe
the revisions they measured. Their retired `scripts/bench/`, `legacy/` and
`tests/fluxbridge/` paths are available in the library at tag
`pre-cleanup-20261128`. ACSPH failures remain documented there and in the
[pressure investigation](fluxbridge-acsph-pressure.md).
