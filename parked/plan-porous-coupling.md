> Current implementation direction is [Warp analytic FluxBridge](../docs/fluxbridge-frontend.md): six target geometries, ordinary FP32/FP64 and no runtime quadrature or paired-mode selectors. Native porting is deferred; older method/backend checkpoints below do not override that contract.

The [ordered analytic implementation plan](plan-fluxbridge-analytic.md) controls
library delivery: triangles -> polygons -> discs -> tetrahedra -> triangle
meshes -> cylinders, with a complete Warp primal sweep before native primal,
VJP and JVP sweeps. The physical coupling/solver scope below remains separate.

# Flux boundaries and porous material coupling

Current integration priorities are owned by [the roadmap](../PLAN.md) and
[the native port plan](NATIVE_PORT_PLAN.md). This document retains the
material model, ownership boundaries and application acceptance requirements.

The library provides analytic and explicitly conditioned geometric integrals,
material contractions, adjacency and bounded native evaluation. The dedicated
C2/C4 solid-simplex bundles and their first static-wall consumer contract are
documented in [the solid-simplex handoff](handoffs/solid-simplex-wcsph.md).
Kernel integral checks alone do not qualify a fluid solver or an effective
porous model. Ordinary solid-wall integration has no porous prerequisite.

Keep raw FP32, protected FP32 and FP64 capabilities explicit. Existing precision
budgets, model guards and unsupported moving-body, reaction and higher-order
paths remain governed by their API documentation and independent tests.

## Resolved fibres and effective porous materials

Keep two complementary descriptions in scope. A resolved fibre array has
impermeable individual fibres and fluid in the gaps; the geometry generates the
resistance. It needs no prescribed permeability law or porous density model.
An effective material replaces many fibres by a continuum with a permeability
tensor. In the creeping-flow regime, with a representative averaging volume and
adequate separation from the macroscopic scale, aligned fibres can produce
anisotropic permeability. The tensor also depends on packing and connectivity,
not orientation or porosity alone. See the cylinder-array and aligned-fibre
references below.

For a transversely isotropic aligned bundle with unit fibre direction `a`, use
the comparison form

```text
K = K_parallel a a^T + K_perp (I - a a^T).
```

General packings require a full symmetric permeability tensor. A square or
hexagonal array of circular cross sections can be isotropic within its transverse
plane even though the three-dimensional bundle distinguishes axial and
transverse flow. A two-component 2D disk simulation measures transverse response;
an additional axial velocity formulation on the cross section or a 3D case is
required to measure longitudinal response.

The resolved and effective cases form a validation bridge: measure permeability
from converged flux-boundary cell problems, then test the porous implementation
against that response. Do not apply an additional effective resistance for the
same resolved fibres, which would count their drag twice. Low Reynolds number
and averaging assumptions must be checked before making a Darcy comparison.

## Repository ownership and dependencies

| Work | Location | Dependency on main warpSPH development |
|---|---|---|
| Analytic moments, derivatives, FEM weights and material contractions | `warpSPHBoundaries` | None; use a pinned compatible `warpSPHCore` for shared conventions where needed |
| Warp device functions, batch wrappers, adjacency, reductions and benchmarks | `warpSPHBoundaries` | None; inputs are explicit arrays and structs |
| Small matrix, constitutive and supplied-operator algebra tests | `warpSPHBoundaries` | None; these are verification harnesses, not another SPH solver |
| Resistance-aware projection and porous density/continuity changes | warpSPH, later integration branch | Requires the maintained incompressible solver contracts |
| Solid disk/cylinder arrays, channel/insert cases and solver regression comparisons | warpSPH, after handoff | Uses the settled case runner and timestep pipeline; solid cases do not depend on a porous model |
| Deformable skeleton, saturation and capillary models | Later application work | Requires additional physical models and solver integration |

Do not edit the main warpSPH checkout or shared Core/Integrator installations
during the independent stages. Do not copy its pressure solvers into this
repository. Preserve the existing `edge` to `scene` layering; new mesh and
coupling modules must also remain importable without warpSPH. Extend the
layering checks recursively when those modules are introduced.

## References and their role

1. **Böttcher, Jeske, Westhofen and Bender (2025), Implicit Incompressible
   Porous Flow using SPH.** [arXiv](https://arxiv.org/abs/2504.07739),
   [version 2 full text](https://arxiv.org/html/2504.07739v2),
   [publication DOI](https://doi.org/10.1145/3763325).
   Use version 2, revised 5 December 2025, as the pinned reference. Its porous
   density estimates, pressure treatment and implicit interaction forces are
   the principal comparison for a later porous solver. It represents both
   phases with particles; replacing solid sums by mesh integrals is a new
   discretization to derive and test, not an equivalence supplied by the paper.
   Its drag law is not assumed to be identical to the permeability-based law
   below. Reproduce the reference's parameter conventions before comparing it.
2. **Thirumalaisamy, Khedkar, Ghysels and Bhalla (2023), An effective
   preconditioning strategy for volume penalized incompressible/low Mach
   multiphase flow solvers.** [Paper](https://doi.org/10.1016/j.jcp.2023.112325).
   Reference for incorporating implicit resistance into both the pressure
   equation and velocity correction. Its discretization is not SPH; derive the
   corresponding discrete response for the chosen warpSPH solver.
3. **Kostorz and Esmail-Yakas (2021), Semi-analytical smoothed-particle
   hydrodynamics correction factors for polynomial kernels and piecewise-planar
   boundaries.** [Paper](https://doi.org/10.1002/nme.6771).
   Prior exact radial-kernel integration and SPH normalization/gradient work.
4. **Petkova, Laibe and Bonnell (2018), Fast and accurate Voronoi density
   gridding from Lagrangian hydrodynamics data.**
   [Paper](https://doi.org/10.1016/j.jcp.2017.10.024).
   Prior analytic polyhedral integration for conservative SPH-to-cell transfer.
5. **Winchenbach and Kolb (2025), Solving Boundary Handling Analytically in
   Two Dimensions for Smoothed Particle Hydrodynamics.**
   [Paper](https://arxiv.org/abs/2507.21686).
   Reference for higher-order polynomial triangle fields and FEM coupling.
6. **Sangani and Acrivos (1982), Slow flow past periodic arrays of cylinders
   with application to heat transfer.**
   [Paper](https://doi.org/10.1016/0301-9322(82)90029-5).
   Reference for transverse periodic cylinder-array flow and drag. Use its
   specified averaging and driving conventions when relating drag to permeability.
7. **An analytical model for the longitudinal permeability of aligned fibrous
   media (2012).**
   [Paper](https://www.sciencedirect.com/science/article/pii/S0266353812002102).
   Reference for longitudinal flow and the distinction between axial/transverse
   permeability and bundle orientation.

Exact integration itself is established prior work. Assess any contribution
around the weighted operators, numerical conditioning, efficient evaluation
and verified porous coupling, rather than claiming the first analytic SPH
mesh integral.

## Operator and material contract

Freeze this contract before implementing new device APIs:

- Use `y = source - query`, with `h` the support radius. State physical units,
  support scaling and kernel dimension at the API boundary. Start with Wendland
  C2/C4/C6 and the cubic spline, matching the current reference.
- Distinguish 2D area elements, 3D tetrahedral volumes, closed 3D boundary meshes
  and open 3D surface triangles. Surface measures need their own units and
  membrane constitutive laws. An open surface does not define porous bulk volume.
- Support straight-sided geometry with polynomial fields. Higher-order fields
  do not imply curved isoparametric geometry support.
- Supply interpolation, density/occupancy, kernel gradient, divergence, curl,
  first/second moments, kernel Hessian and Laplacian, and their FEM-weighted
  contractions. Specify index ordering and which field is differentiated.
  The 2D twelve stored moments and 3D twenty-two stored moments are baseline
  contracts; the additional Hessian entries and derived display quantities must
  not be confused with independent stored moments.
- Map actual viscosity, pressure and shifting consumers to their radial profiles,
  including `W'/r`, Laplacian profiles and requested kernel powers. A generic
  Laplacian is not automatically equivalent to every SPH viscous operator.
  Regularized rational profiles need their own derivation or an explicitly
  approximate contract; do not advertise polynomial closure for those by default.
- Keep derivatives of the complete weighted integral distinct from integrals
  of kernel derivatives. Basis coefficients in query-centred coordinates also
  depend on the query. Add derivative and transpose actions required by each
  matrix-free consumer; do not imply arbitrary shape adjoints are already done.
- Implement scalar, vector and tensor polynomial coefficients, including
  discontinuous fields across elements. Start with P0/P1, then P2/P3.
  Derive the degree needed by each contraction: resistance degree `q`, velocity
  degree `p`, and test degree `r` require moments through `p+q+r`. Three cubic
  factors can require degree nine, beyond the current viewer's channels and
  finite high-order reference checks.
- Keep exact geometry integrals, analytic integrals of approximate models,
  truncated expansions, coefficient tables and numerical quadrature separately
  identified. Browser implementations are comparison tools, not Warp acceptance.
- Use an explicit coverage matrix. Every exposed method must support every
  quantity in its advertised contract within stated geometry/validity limits;
  otherwise withhold that method from that contract. Do not silently substitute
  a different model or drop an output.

For the first simplified constant-density resistance model, define

```text
a_drag = -D (u - u_s),       D = nu K^(-1)
```

Here `K` has units of length squared and `D` has units of inverse time.
Porosity factors and the distinction between intrinsic and superficial velocity
must be derived for the later porous model, rather than inserted into this
baseline by analogy. Polynomial `K` generally has a nonpolynomial inverse;
store polynomial resistance for exact drag contractions, or identify the
inverse approximation explicitly. Averaging `K` and then inverting it is a
different model from averaging resistance.

Require symmetric positive semidefinite resistance and admissible porosity.
Nodal positivity alone does not guarantee positivity of higher-order Lagrange
fields. Choose a bounded/positive representation, such as suitable Bernstein
control coefficients, or provide a verified admissibility check. Keep free
fluid (`D=0`) and impermeable-wall treatment explicit.

## Stage 5 Handoff after incompressible solver work settles

- [ ] Translate the selected density/continuity identities from Böttcher et al.
  (2025), v2, into candidate mesh-weighted solid-fraction/porosity terms. Derive
  and test their Jacobian and transpose with supplied velocities before entering
  a maintained solver. Replacing sums by integrals does not itself establish the
  full pressure formulation. This item is explicitly deferred from Stage 3 by
  the user's pressure/porosity scope instruction.

Prepare an integration note naming the tested library revision, compatible Core
version, fixtures, supported degrees, performance results, and unresolved cases.
Agree an adapter contract against the then-current warpSPH interfaces. This
stage may require revising the candidate algebra from Stage 3.

- [ ] Choose one maintained incompressible route for the first integration.
- [ ] Pass the ordinary solid flux-boundary cases first: planar channel,
  confined cylinder/disk, periodic cylinder array and a moving/rotating disk
  where the solver supports it. Include pressure, viscosity, continuity,
  shifting/near-wall handling and force/torque reactions. These cases must work
  with porous coupling disabled and must not wait for pore-volume accounting.
  Reuse the maintained `stokesArray` and `periodicChannel` cases as seeds after
  the interfaces settle; existing results do not validate the new operators.
- [ ] Include implicit resistance mobility in the pressure operator, final
  velocity correction, diagonal/preconditioner and wall/source terms as required
  by that route. Re-derive timestep factors and pressure units consistently.
- [ ] Retain an explicit/split baseline for convergence comparisons; do not
  equate stable local damping with an accurate pressure-coupled scheme.
- [ ] After the solid gates, run fixed, saturated resistance cases. Then add pore-volume-aware
  density and continuity using the derived model and the 2025 paper as a
  comparison. Account for material interfaces and shifting consistently.
- [ ] Run the maintained incompressible regression suite before extending to
  other schemes. Put all simulation cases and timestep orchestration in warpSPH.

**Exit:** stable, converged pressure/flux results and solver regressions, not
merely a plausible animation. This is the first stage that modifies warpSPH.

## Application validation sequence

1. Solid flux boundaries: planar channel, confined disk/cylinder and periodic
   arrays, including wall loads and mesh/special-form comparisons. Sweep radius
   relative to support and particle spacing, inter-fibre gap resolution and
   periodic images. Use confined or periodic references for 2D creeping flow;
   do not use an unbounded single-cylinder Stokes drag as a finite reference.
2. Uniform stationary material: exact scalar and tensor velocity relaxation,
   driven terminal response, drag reaction and dissipation.
3. Fully periodic uniform resistance: isolate pressure/drag coupling and sweep
   timestep relative to the resistance relaxation time.
4. Channel with a porous insert: pressure drop, flux, interface behaviour and
   convergence against an independent solution of the same continuum model.
5. Layered and rotated anisotropic material: series/parallel transport limits
   where applicable, continuous normal flux and discontinuous coefficients.
6. Manufactured polynomial material fields: preserve the same field under
   retriangulation/subdivision; compare analytic, quadrature and point sampling
   at matched fluid resolution, separating model and discretization errors.
7. Resolved-to-effective fibre comparison: obtain transverse permeability from
   periodic flux-boundary disk arrays using independent driving directions,
   measure off-diagonal response and test tensor rotation. Add axial cell flow
   or 3D fibres for longitudinal permeability. Preserve the distinction between
   superficial cell-average and intrinsic fluid-average velocity, and between
   a mean pressure gradient and a body force applied only to fluid. Convert the
   existing case's dimensionless drag coefficient to dimensional permeability
   with those conventions; its variable named `K` is not itself permeability.
   Repeat across packing fraction and anisotropic arrangements, then compare
   the coarse material's pressure drop and flux against the resolved reference.
8. Repeat the accepted 2D sequence in 3D with tetrahedra. Compare different
   volume decompositions and compatible closed-surface representations only
   where the field assumptions permit boundary-only evaluation.
   Three-dimensional cylinder/fibre geometry needs its own integration model
   or a converged mesh representation; the 2D disk evaluator is not a 3D
   cylinder integral. Keep any cylinder/tube approximation explicit.

Use a small independent continuum reference before interpreting material
parameters physically. Permeability, porosity, effective viscosity and velocity
conventions must match that reference. Saturation fronts, capillary rise,
deformable sponges, nonlinear Forchheimer drag and evolving permeability are
later extensions; each adds operators and validation beyond the fixed saturated
material contract.

## Development evidence

The former chronological checkpoints are retained in Git `eedafb96f01ba4728b71952a5e4bf11f97b2d90c:parked/plan-porous-coupling.md`.
Work packages, raw receipts and shared-J/K campaign prototypes are archived
outside this source checkout under `warpSPHDevelopment/curvatureBoundaries/`.
Normal tests and documentation require no external campaign data.
