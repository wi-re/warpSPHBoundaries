# warpSPHBoundaries — FluxBridge

FluxBridge evaluates SPH boundary integrals, polynomial fields and material
work through a shared **Warp analytic frontend**. Native porting is deferred.

The target geometries are 2D triangle area meshes, polygon boundary meshes and
discs; 3D tetrahedral volume meshes, triangle boundary meshes and cylinders.
Implementations must use analytic integration and ordinary FP32/FP64. Quadrature
and paired arithmetic are not selectable consumer alternatives.

Read [the contract and current gaps](docs/fluxbridge-frontend.md) and
[HANDOFF.md](HANDOFF.md). This target is not yet fully implemented: analytic
implicit discs/cylinders, uniform FP32 and complete consumer parity remain work.
The [implementation plan](docs/plan-fluxbridge-analytic.md) starts with 2D
triangle Warp primals and gates every geometry on accuracy and performance.

```bash
pip install -e '.[test]'
```

```python
from warpSPHBoundaries.fluxbridge import Geometry, Evaluator, baseline

geometry = Geometry([[[0., 0.], [2., 0.], [0., 2.]]], dimension=2)
evaluator = Evaluator(geometry, baseline(2), precision="float64", device="cpu")
batch = evaluator.prepare([[0.2, 0.2]], supports=1.)
batch.launch()
values = batch.numpy()
```

Use `PolynomialField` / `FieldEvaluator` for shared polynomial contractions and
transposes, and `ResistanceMaterial` / `AffineResistanceMaterial` for material
work and reaction actions. A fluid pressure/porosity solver remains downstream.

The Scene provider bridge and competing specialized evaluator exports are
removed, without compatibility forwarding. Scene/Body, poses and geometry
representations remain reusable abstractions. Retained native/legacy sources
are implementation evidence, not alternative canonical paths. Independent
validation references remain under `warpSPHBoundaries.reference`; optional
reference/legacy dependencies are installed separately.
