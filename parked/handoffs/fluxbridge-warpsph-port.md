# Warp analytic implementation and consumer port kickoff

Read [parked/HANDOFF.md](../HANDOFF.md), [the current consumer contract](../../docs/fluxbridge-frontend.md)
and applicable repository instructions. Record actual revisions/dirty state.
Follow the [ordered plan](../plan-fluxbridge-analytic.md). The immediate work
package is A0 (consumer/performance baseline), then A1 (2D triangle Warp primals).
Continue the Warp primal sweep through polygons, discs, tetrahedra, triangle
meshes and cylinders. Native primals, VJPs and JVPs are separate later sweeps;
do not start derivative implementations now. Reuse the permeable operator's
shared moment/translated-weight/contraction structure, not its quadrature.

Implement the shared fast analytic Warp path for the six target geometries:
2D triangle area meshes, polygon boundary meshes and discs; 3D tetrahedral
volume meshes, triangle boundary meshes and cylinders. Native porting is later.

Use one geometry/request/field/material contract. No quadrature, sampled
integration, numerically fitted integral profiles or fallback evaluators.
Use ordinary FP32/FP64 throughout runtime geometry/search/integration/assembly.
Paired arithmetic is not a public option; any necessary exception needs
application evidence, measured cost and explicit agreement.

SceneBoundary has been removed, intentionally breaking provider construction.
Do not restore it, add another adapter to the legacy evaluator, forward removed
keywords, or silently select native/paired/quadrature execution. Scene geometry,
poses and body kinematics remain reusable inputs, not an evaluation dependency.

Audit actual downstream outputs before advertising support: W moments and
kernel derivatives, polynomial field/transposes, resistance/affine work and
reactions, physical viscosity/Laplacian, cover/W^5 tensile profiles, contact/body
loads, first-order products, motion/periodicity and storage/replay lifetime.
Surface laws and bulk material volumes have different units. Preserve closures
and physical models; the library does not supply a pressure/porosity solver.

Current generic Warp analytic code has FP32 conditioning/high-order and wider
preparation/search gaps. Analytic implicit disc/cylinder code is missing. Fill
those gaps in the shared implementation. Old native receipts do not qualify it.
Run independent CPU accuracy/work/AD gates and CUDA/replay gates where possible;
report remaining gaps instead of changing method, precision or tolerances.
