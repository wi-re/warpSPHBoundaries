# warpSPHBoundaries — FluxBridge

FluxBridge evaluates SPH boundary integrals, polynomial fields and material
work through a shared **Warp analytic frontend**. Native porting is deferred.

The target geometries are 2D triangle area meshes, polygon boundary meshes and
discs; 3D tetrahedral volume meshes, triangle boundary meshes and cylinders.
Implementations must use analytic integration and ordinary FP32/FP64. Quadrature
and paired arithmetic are not selectable consumer alternatives.

The active plan and current status are in [PLAN.md](PLAN.md); the interface
contract is in [docs/fluxbridge-frontend.md](docs/fluxbridge-frontend.md).
The [validation guide](docs/validation.md) gives the test and registered-case
smoke commands. Earlier plans and handoffs are kept in [parked/](parked/).

```bash
pip install -e '.[test]'
```

```python
from types import SimpleNamespace
import warp as wp
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
from warpSPHBoundaries.fluxbridge import Geometry, DeviceSearch, Evaluator, Request

device, real = "cpu", wp.float32
geometry = Geometry(wp.array([[[0., 0.], [2., 0.], [0., 2.]]],
                             dtype=real, device=device), dimension=2)
positions = wp.array([[0.2, 0.2]], dtype=real, device=device)
supports = wp.ones(1, dtype=real, device=device)
domain = SimpleNamespace(dim=2,
    min=wp.array([-2., -2.], dtype=real, device=device),
    max=wp.array([4., 4.], dtype=real, device=device),
    periodic=wp.zeros(2, dtype=bool, device=device))
slots = makeHashMapSlots(1, domain, supports, device=device)
grid = slots.update_device(positions, supports)
search = DeviceSearch(geometry, particle_grid=grid, cell_width=slots.hCell,
                      support_bound=slots.radius, cell_capacity=64, device=device)
requests = [Request((0, 0)), Request((0, 0), (0,)), Request((0, 0), (1,))]  # occupancy and its gradient
evaluator = Evaluator(geometry, requests, precision="float32", device=device, search=search)
queries = wp.array([[0.2, 0.2, 0.]], dtype=wp.vec3, device=device)
batch = evaluator.prepare_device(queries, supports, pair_capacity=1)
batch.launch()
values = batch.numpy()  # Explicit diagnostic readback.
```

Use `PolynomialField` / `FieldEvaluator` for shared polynomial contractions and
transposes, and `ResistanceMaterial` / `AffineResistanceMaterial` for material
work and reaction actions. A fluid pressure/porosity solver remains downstream.

The Scene provider bridge and competing specialized evaluator exports are
removed, without compatibility forwarding. Scene/Body, poses and geometry
representations remain reusable abstractions. Retired native, paired, Scene and
shape-specific execution sources are deleted (git tag `pre-cleanup-20261128`).
Core is a runtime dependency for the shared typed search. Reference values come
from the Maple derivations in `maple/`.
