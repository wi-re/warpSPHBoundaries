# warpSPHBoundaries

Boundary interactions for warpSPH, built in Warp at warpSPHCore's precision.

The repository is being rebuilt from its foundations: rigid-body poses that
place every body's boundary elements in one world-space state, adjacency
between particles and those elements, and the pipeline through which
interactions are evaluated. Rigid-body integration stays in warpSPH. The
target geometries are 2D triangle area meshes, polygon boundary meshes and
discs, then 3D tetrahedral meshes, triangle boundary meshes and cylinders.

Analytic integrals, forces, fields, materials, wall laws and closures are
parked under [parked/](parked/) and return only once the pipeline works
consistently across geometries and cases. The active plan is
[PLAN.md](PLAN.md); [docs/validation.md](docs/validation.md) gives the test
commands and where generated evidence is stored.

```bash
pip install -e '.[test]'
```
