# warpSPHBoundaries — FluxBridge

FluxBridge evaluates SPH boundary integrals, polynomial fields and material
work through a shared **Warp analytic frontend**. Native porting is deferred.

The target geometries are 2D triangle area meshes, polygon boundary meshes and
discs; 3D tetrahedral volume meshes, triangle boundary meshes and cylinders.
Implementations must use analytic integration and ordinary FP32/FP64. Quadrature
and paired arithmetic are not selectable consumer alternatives.

Read [the contract and current gaps](docs/fluxbridge-frontend.md) and
[HANDOFF.md](HANDOFF.md). Public 2D discs provide Wendland C2 occupancy and
physical support-overlap area on CPU and CUDA. Disc derivatives, fields,
materials and curved-wall actions remain open, along with the 3D primal sweep.
The [implementation plan](docs/plan-fluxbridge-analytic.md) starts with 2D
triangle Warp primals and gates every geometry on accuracy and performance.

```bash
pip install -e '.[test]'
```

```python
from types import SimpleNamespace
import warp as wp
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
from warpSPHBoundaries.fluxbridge import Geometry, DeviceSearch, Evaluator, baseline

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
                      support_bound=slots.radius, cell_capacity=64)
evaluator = Evaluator(geometry, baseline(2), precision="float32", search=search)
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
shape-specific execution sources live under `legacy/retired-runtime/`, outside
the installed package. They have no import shim, selector or fallback.
Core is a runtime dependency for the shared typed search; native and legacy
installation extras are removed. Independent validation references remain under
`warpSPHBoundaries.reference`; their optional dependencies use `.[reference]`.
