# warpSPHBoundaries

Analytic boundary interactions for warpSPH, built in Warp at warpSPHCore's
precision.

## New features in 0.2.1

- **Planar analytic walls.** The shared `warpSPHBoundaries.fluxbridge` API
  places rigid-body elements and searches particle-to-element neighbors
  for filled triangles, directed polygons, and signed discs. It evaluates
  geometry-specific kernel integrals and contact quantities, including
  Wendland C2 occupancy on discs. [Interface contract](docs/discretization-interface.md)
- **Weakly compressible wall terms.** Warp
  δ⁺-SPH and DualSPHysics use analytic continuity, pressure, and mirror
  viscosity terms in supported element-only configurations. The constant-pressure
  floor balance and wake obstacle containment checks still fail.
  [Validation and benchmarks](docs/validation.md)
- **Opt-in compressible wall demos.** warpSPH uses the library's B7 interval
  moments and reflected-gas geometry for CRKSPH. Registered examples cover
  1D boxes and translating pistons, plus 2D nonperiodic rectangular
  containers with an optional isolated disc or strictly convex polygon
  obstacle. Reflected analytic walls also have experimental consumers in
  CompSPH, Monaghan SPH, PESPH, GSPH, MFM, and MFV.
  [Run the paired wall demos](https://github.com/wi-re/warpSPH/blob/main/docs/crk-analytic-wall-model.md#run-a-sampled-and-analytic-pair) ·
  [Compressible wall derivations](docs/derivations/crk-applications.md)
- **Current limits.** Sampled walls remain the default for compressible
  runs. The reflected demos require a nonperiodic domain and exclude
  rotation and mixed sampled and element rosters. Gas can cross the wall
  surface in 2D shock tests. Three-dimensional analytic evaluators remain
  in development. [Active plan](PLAN.md)

## Install from source

For the compressible demos, use the [matched solver and Core revisions](https://github.com/wi-re/warpSPH#install).
To install this checkout with its test dependencies, run the following command.

```bash
python -m pip install -e '.[test]'
```
