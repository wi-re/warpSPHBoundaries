# warpSPHBoundaries

Boundary interactions for warpSPH, built in Warp at warpSPHCore's precision.

The repository is being rebuilt from its foundations: rigid-body poses that
place every body's boundary elements in one world-space state, adjacency
between particles and those elements, and the pipeline through which
interactions are evaluated. Rigid-body integration stays in warpSPH. The
target geometries are 2D triangle area meshes, polygon boundary meshes and
discs, then 3D tetrahedral meshes, triangle boundary meshes and cylinders.

The live planar evaluators serve the δ⁺-SPH continuity, pressure and
viscosity callers. The integrated analytic floor fails the constant-pressure
balance check, and element obstacles fail containment in the registered wake.
[Active plan](PLAN.md) · [Interface contract](docs/discretization-interface.md) ·
[Validation commands](docs/validation.md)

```bash
pip install -e '.[test]'
```
