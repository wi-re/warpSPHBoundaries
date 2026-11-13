# warpSPHBoundaries — FluxBridge

FluxBridge computes SPH kernel integrals over geometric boundaries and material
volumes, including moments, kernel derivatives, polynomial fields and resistance
coupling. It is the **canonical consumer API**, with native C++/CUDA execution by
default and an explicit Warp backend.

Start with [the frontend guide](docs/fluxbridge-frontend.md). For current work,
read [HANDOFF.md](HANDOFF.md); for numerical/backend limits, read
[NATIVE_PORT_PLAN.md](NATIVE_PORT_PLAN.md).

## Install and evaluate

```bash
pip install -e '.[native,test]'
# Optional Warp backend: pip install -e '.[warp]'
```

Native JIT execution needs a C++ compiler and Ninja; CUDA additionally needs the
corresponding toolchain. No Warp/Core runtime is required for covered standalone
native operators.

```python
from warpSPHBoundaries.fluxbridge import Geometry, Evaluator, baseline

geometry = Geometry([[[0., 0.], [2., 0.], [0., 2.]]], dimension=2)
evaluator = Evaluator(
    geometry, baseline(2), backend="native", device="cpu",
    method="conditioned_boundary", precision="float32", compact=True,
)
batch = evaluator.prepare([[0.2, 0.2]], supports=1.)
batch.launch()
values = batch.numpy()
```

Use the same frontend with `backend="warp"` for Warp evaluation. Shared
`PolynomialField`, `ResistanceMaterial` and `AffineResistanceMaterial` models
support backend selection without changing their physical definitions.
Solid/polygon evaluators expose persistent `.simulation(...)` workspaces.
See [material and simulation usage](docs/fluxbridge-frontend.md).

Native execution does not imply universal speedups, ordinary FP32 support for
every method, or complete AD. General analytic, conditioned numerical and
specialized geometry families have distinct precision/accuracy contracts.
Unsupported combinations report their limits; there is no silent fallback.

## warpSPH integration

`fluxbridge.SceneBoundary(scene, backend="native")` provides the transition
wall-provider entry point, defaulting to polygon boxes. It preserves the
qualified Scene wall/contact/body contract while consumers migrate. This
adapter still uses the existing Scene evaluation machinery; the full solver migration and explicit
pressure/porosity coupling remain subsequent work. See
[the integration contract](docs/fluxbridge-frontend.md#hook-into-warpsph).

## Compatibility and references

Scene/Body, poses and geometry representations remain supported under
`warpSPHBoundaries.scene`; they describe bodies independently of any SPH scheme.
FluxBridge evaluates their geometry through adapters.

Old root integral exports, direct native evaluators, older Scene/edge evaluation paths, and direct
FluxBridge execution-module imports are deprecated consumer paths. They remain
available while downstream callers migrate. Start at the
[legacy inventory](legacy/README.md) when maintaining an existing caller.

Independent numerical references are maintained through
`warpSPHBoundaries.reference`; backend code and shared plan compilers remain
required implementation machinery. Physical cleanup follows downstream migration.
The [documentation index](docs/README.md), [validation guide](docs/validation.md)
and [historical mathematical background](legacy/background.md) retain derivations
and evidence. The optional `boundary-lab` visualizer is a diagnostic tool.

Generated studies and benchmark evidence live outside this checkout, following
the validation guide. No symbolic regeneration is required to use shipped data.
