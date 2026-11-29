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
from warpSPHBoundaries import Body, BodySet, Evaluator
from warpSPHBoundaries.fluxbridge import Geometry

device, real = "cpu", wp.float32
wall = Geometry(wp.array([[[0., 0.], [2., 0.], [0., 2.]]],
                         dtype=real, device=device), dimension=2)
positions = wp.array([[0.2, 0.2]], dtype=real, device=device)
supports = wp.ones(1, dtype=real, device=device)
domain = SimpleNamespace(dim=2,
    min=wp.array([-2., -2.], dtype=real, device=device),
    max=wp.array([4., 4.], dtype=real, device=device),
    periodic=wp.zeros(2, dtype=bool, device=device))
slots = makeHashMapSlots(1, domain, supports, device=device)
grid = slots.update_device(positions, supports)
bodies = BodySet([Body(wall)], domain_min=domain.min, domain_max=domain.max)
terms = Evaluator(bodies, ("occupancy", "gradient"), particle_grid=grid,
                  cell_width=slots.hCell, support_bound=slots.radius)
terms.update_device(positions, supports).launch()
terms.check()                       # once per step: raises the decoded status
gradient = terms["gradient"]        # (N, 2) Warp view, 1/m
```

A body keeps its geometry in body coordinates about its centre of mass; a
moving body takes new poses and velocities through `bodies.update_device`, and
the evaluator follows on its next `update_device`. A fixed wall is a body that
never moves. Contact, sector area, directional speed and the rigid-body
actions are requested with `actions=(...)`.

The field/material chain (`PolynomialField` / `FieldEvaluator`,
`ResistanceMaterial` / `AffineResistanceMaterial`) is deprecated until it is
ported onto interaction-local terms (PLAN.md step 6). A fluid pressure/porosity
solver remains downstream.

The Scene provider bridge and competing specialized evaluator exports are
removed, without compatibility forwarding. Scene/Body, poses and geometry
representations remain reusable abstractions. Retired native, paired, Scene and
shape-specific execution sources are deleted (git tag `pre-cleanup-20261128`).
Core is a runtime dependency for the shared typed search. Reference values come
from the Maple derivations in `maple/`.
