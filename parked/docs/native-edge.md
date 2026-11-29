# Native edge channels — first C++/CUDA increment

> Semi-legacy historical reference. The described native boundary API is no
> longer installed. Its old storage and derivative designs are not current
> support or the future port target. See [native status](../parked/NATIVE_PORT_PLAN.md)
> for the mandatory full-2D Warp primal gate and later phase ordering.

The opt-in `warpSPHBoundaries.native` API executes nine dimensionless 2D
edge-local moment/gradient channels with native CPU and CUDA kernels. It reuses
the exact rational channel compiler used by the Warp reference. All numerical
execution is in `native/csrc/edge.h`, shared by the C++ and CUDA launchers;
Torch owns allocations and stream dispatch. Existing Warp defaults and operator
contracts remain in place. Snapshot `25f4207` saves the original standalone
simulation work; development is isolated on `codex/native-cpp-cuda`.

```python
from warpSPHBoundaries.native import EdgePlan, edge_channels

plan = EdgePlan('w2', device='cpu', precision='float64')
channels = edge_channels(
    [0], [0], [[.1, .2]], [1.], [[0., -.5], [0., .5]], [[0, 1]],
    'w2', plan=plan,
)
```

`edge_channels` accepts NumPy/Torch geometry, integer topology, and an explicit
CPU/CUDA device. Use `device='cuda:0'` on both the plan and the call for CUDA.
The result is a Torch `[pair_count, 9]` float64 tensor (or NumPy with
`as_torch=False`); the arithmetic uses the selected FP32/64 precision before
that final conversion. Body indicator contributions and physical-unit scaling
are the caller's responsibility, as with the legacy edge-local API.

Absent an explicit precision, follow an already locked Core precision,
otherwise the configuration/environment and the existing boundary default
FP64. FP32 defaults to stable `(8, 6)` Chebyshev/Gauss; FP64 defaults to monomial
antiderivatives. `stable=False` or `(nodes, panels)` selects a route explicitly.
The native module's `STABLE_KERNELS` registry is independent and live; an
explicit plan takes precedence. `channels=(0, 3, 8)` zeros unselected outputs.
Negative edge IDs are inactive and do not read their query index. Zero-length
edges return zero. Invalid live topology, nonfinite geometry and nonpositive
supports fail eagerly. Inputs are made contiguous; plans retain CUDA constants
safely across streams and cache eviction.

This first API is eager and forward-only. It rejects AD inputs and capture;
FEM, second channels, complete Scene/provider dispatch, shape derivatives,
meshless AD and solve adjoints remain later work. The old FluxBridge
`func_native` paths are Warp device functions, separate from this C++ backend.

## Independent qualification

Fresh caches were built for CPU and CUDA. All four device/precision contexts
passed the standalone edge suite, then the compiler extraction passed eight
focused legacy Warp regressions. A separate fresh-process policy test confirmed
that an already locked native Core FP32 setting remains the boundary default
without importing Warp. Total: **103 passed, 2 skipped** (CPU CUDA-stream checks).

| Gate | Result |
| --- | --- |
| Independent 40-digit golden fixtures | 87 element geometries × cubic/w2/w4/w6 × default and stable `(16,8)` × all nine channels in each context. Mesh fixture records are outside this subset. |
| Existing reference parity | w2/w4/quintic/b7, monomial and stable `(8,6)` / `(16,8)`, random pairs, zero-length and inactive edges. |
| Runtime contract | Selective channels, strides, empty pairs, invalid input, explicit AD rejection, registry updates/plan precedence and nondefault CUDA stream. |
| Warp launch freedom | Warp launch entry points reject calls during native reference comparisons. |
| Import freedom | Fresh interpreter rejects every `warp` import and executes the native operator, separately in all four contexts. |
| Wheel source contents | Source wheel includes C++/CUDA/header files for runtime compilation. |
| Installed execution without Warp | **Pending**: package metadata still requires Warp and no isolated no-Warp installation was qualified. |

Golden budgets are unchanged: FP64 first three channels `1e-12`, gradient
channels `1e-11`; FP32 value `5e-7`, first moments `2e-7`, gradient channels
`2e-6`. Worst absolute error across the tested golden channels was
`1.059e-6` in FP32 and `1.802e-12` in FP64, within the respective channel
budgets. Pair parity uses the established `4e-5` FP32 / `5e-10` FP64 relative
and absolute bounds. These finite checks do not establish a universal error
bound or a performance claim.

One initial FP32 golden assembly failed at an almost-on-edge query because the
older NumPy divided-ray indicator rounded a crossing away. Native and Warp
edge contributions already agreed. The test now assembles the body term using
the documented SurfaceRep half-open winding predicate with the same rounded
cross products as the edge jumps. Golden data, numerical kernels, settings and
tolerances were not changed. The failing run and diagnostic probe are retained.
The initial build also needed Ninja on PATH; it was an environment setup issue.

## Reproduce

Run from the boundaries checkout, using the existing Torch/CUDA environment.
Install Ninja (the `native` extra supplies it), a C++ compiler, and CUDA toolkit
for GPU builds. A CPU-only build does not require a CUDA compiler. The build
mode locks on the first native call in each interpreter. Start with a new
`TORCH_EXTENSIONS_DIR` for qualification; do not overwrite loaded libraries.

```bash
export PATH=/tmp/warpsph-build-tools/bin:/home/lu26029/miniconda3/envs/warp/bin:$PATH
export PYTHONPATH=src:/tmp/warpsph-native-frontend-core/src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MAX_JOBS=2
# CPU: repeat in separate interpreters with float32 and float64.
export WARPSPHBOUNDARIES_NATIVE_BUILD=cpu CUDA_VISIBLE_DEVICES=''
export TORCH_EXTENSIONS_DIR=/tmp/boundaries-native-new-cpu
export BOUNDARIES_TEST_PRECISION=float64 warpSPHCore_PRECISION=float64
python -m pytest tests/native/test_edge.py -q
python -m pytest tests/native/test_precision_policy.py -q
# CUDA: restore normal device visibility, repeat both precisions sequentially.
unset CUDA_VISIBLE_DEVICES
export WARPSPHBOUNDARIES_NATIVE_BUILD=cuda BOUNDARIES_TEST_DEVICE=cuda:0
export TORCH_EXTENSIONS_DIR=/tmp/boundaries-native-new-cuda TORCH_CUDA_ARCH_LIST=12.0
python -m pytest tests/native/test_edge.py -q
# Legacy extraction check, in its own process at default FP64:
unset BOUNDARIES_TEST_DEVICE BOUNDARIES_TEST_PRECISION
export warpSPHCore_PRECISION=float64
python -m pytest tests/edge/test_warpbc.py tests/edge/test_warpbc_stable.py \
    -k 'all_supported_kernels_on_random_pairs or registry_semantics' -q
```

Actual logs/JUnit, per-channel observations, source and binary hashes, build
inputs, failed-run diagnostics and commands are archived outside the checkout:
`/home/lu26029/dev/warpSPHDevelopment/core/experiments/boundaries-native-edge-20261108-r1`.
The existing standalone simulation/round snapshot and the full unrelated suite
were not requalified by this increment. Follow [parked/NATIVE_PORT_PLAN.md](../parked/NATIVE_PORT_PLAN.md)
for production provider/table assembly next; frontend integration follows its
standalone qualification.
