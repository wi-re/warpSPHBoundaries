# Analytic boundary integration

The frontend analytic provider supplies solid kernel moments and geometric contact
information to scheme-owned wall closures. Geometry evaluation does not supply a
universal wall condition: each consumer determines the channels it uses, their
stage time, support/density convention, pressure and viscous terms and body loads.

## Evaluation frontend and construction

`boundary.provider.buildBoundaryProvider` constructs
`warpSPHBoundaries.fluxbridge.SceneBoundary`. Scene/Body, poses, geometry
representations, kinematics and periodic geometry remain maintained,
scheme-independent abstractions. FluxBridge is the evaluation frontend; native
and Warp are execution backends. This transition bridge still delegates to the
existing Scene evaluation machinery; construction does not introduce new
integral algorithms or a performance improvement.

Boundary execution follows `WARPSPHBOUNDARIES_BACKEND` (default `warp`),
independently of `WARPSPH_FRONTEND_OPERATORS`. The factory explicitly selects
polygon boxes only when both are `native`; all other pairs retain table boxes.
Configure the process stack before importing Scene/Core. The bridge's native
backend and polygon defaults do not override this consumer policy.

Initialization, lattice calibration and periodic-channel calibration all use
this factory. Delta-SPH consumes the full wall bundle (`lam`, `G`, `Cov`,
`cover`, `lap`, `tens`), hydrostatic `a1g1`/moment contractions, cone/direction
queries, kinematics and signed-distance/contact outputs. Existing incompressible
consumers retain their separate moment/pressure contracts. Physical scaling and
closures remain in warpSPH, including wall mass, rest density, support factors,
pressure clamps and pressure/viscous body reactions. Porous pressure coupling is
separate.

Native layout/config copies and checkpoint geometry validation accept exactly
the old `AnalyticBoundary` and `SceneBoundary.provider_type()` classes.
Unqualified subclasses still require an explicit adapter. The provider's
layout copy shares Scene geometry and kernel layouts, and clears the optional
mutable FluxBridge density workspace. Integrated body views, live binding and
fresh position/support evaluations retain their existing ownership rules.
Higher-order AD and whole analytic-step CUDA graph capture are not implied.

## Lean wall density through FluxBridge

`computeWallDensity` evaluates the solid W integral with the canonical native
`fluxbridge.PolygonEvaluator.box(..., bundle='wcsph', laplacian_activity=True)` for up to 64 stationary
`BoxRep` bodies (or the FP64 convex-surface scope below), with no periodic
geometry, explicit host support and the native polygon provider policy. It supports Wendland C2/C4 in the provider's existing qualified
FP32/FP64 compute precision. The body-local evaluator uses four segments and an
exact `4 * particle_count` pair-capacity bound. Scene continues to supply live
rigid-frame transforms; changing a pose does not recompile local geometry.
The polygon operator retains its existing protected FP32 arithmetic and FP64
classification storage; this slice does not qualify ordinary-only FP32 geometry
integration or change fluid/bookkeeping precision.

The physical result remains
`massDensity * analyticWallMass * sum_b(integral_solid W)` in particle mass storage
precision. No pressure, viscosity, contact law or porous-flow coupling changes.
Density, pressure moments and mirror viscosity share this bounded workspace.
The wall stage upgrades once to the extended bundle with explicit normalized-cone
units; projection-only consumers retain the smaller bundle. Smaller requests
reuse an existing extended workspace without downgrading it.

All selected requests preserve the existing BoundaryToFluid query-kind mask.
Boundary/ghost query rows produce zero channels and products; the standalone
geometry operator remains independent of particle kinds. Wall-cache keys retain
kind tensor identity/version and solid policy.

Density outputs own their storage. First-order reverse and forward products use
the polygon workspace's public density VJP for unit loads as the pointwise
query/support Jacobian. Owned snapshots preserve interleaved evaluation and
backward lifetimes; Scene transforms carry pose products. The consumer adds no
integral or geometric-derivative implementation. Higher-order AD rejects.
Live box-shape controls retain Scene's existing derivative route.

Workspace keys retain local geometry inputs and track their versions, query
count, compute precision, kernel and device. Motion eligibility has a separate
key: replacing stationary zero-rate tensors rechecks motion without rebuilding
unchanged geometry. Changed geometry/count rebuilds;
layout/config copies clear mutable workspace ownership, and restart recreates
it from geometry. Every selected eager update calls `check()` before returning,
so invalid geometry/support/capacity and preparation errors propagate without
switching evaluation paths. Workspace and derivative snapshots retain the 1-GiB
budget.

Moving/dynamic bodies, other representations/providers, mixed execution stacks,
table boxes and implicit host support retain the existing Scene path.
Component capture selects the polygon workspace only for a warmed geometry/motion
cache hit inside `collectStepDecisions()`, with fixed input storage. Otherwise it retains Scene. Each update
owns a snapshot of its status and required pair count; a later update of the
same workspace cannot erase an earlier failure. `GraphedIntegratorStep` consumes
those decisions before materializing/accepting the replay, raising the existing
invalid-input or capacity error. No automatic fallback/retry follows an operator
failure. Eager calls without a collector still call `check()` immediately.
The decisions retain workspace ownership, and reject changed geometry/scope or
replaced pose storage before accepting a replay. In-place query/support/pose
updates are supported. Changed-input component replay, failure/recovery and
acceptance ordering are qualified separately from whole-step graph admission.
Whole integrator capture retains Scene, including its existing free-slip replay
rejection, until integrated rigid-state rebinding is qualified.

## Shared W moments through FluxBridge

The declared native static geometry scope now evaluates all six W channels:
`lam`, world-frame `G`, and symmetric world-frame `Cov`. Projection geometry in
IISPH and all DFSPH entries consumes this canonical snapshot. Delta-SPH uses it
for wall completeness, continuity, pressure/gradient moments and hydrostatic or
viscous-pressure contractions. Scheme closures, contact and body reactions keep
their previous definitions and stage timing.

The boundary workspace exposes first-order query/support Jacobians and forward/
reverse products. The frontend owns snapshots and composes the maintained Scene
pose transforms, including the rotation of G and both Cov indices. Density and
pressure consumers share the same geometry/workspace. Live shape controls and
unported geometry/motion/capture policies retain Scene evaluation. Higher-order
AD remains unsupported.

Delta-SPH evaluates W, Laplacian, first moment and normalized cover in one
canonical update. It explicitly requests only retained W⁵ tensile evaluation and
contact geometry through `SceneBoundary.profiles`. No old W, cone or viscosity
profile group is prepared in this qualified scope. Projection entries request
no retained profile aggregate. Construction-only bitwise tests
explicitly retain old evaluation; separate modern controls use their existing
numerical budgets, including the matched FP64 reference for FP32 normal-pressure
trajectory sensitivities.

## Shared mirror viscosity through FluxBridge

All five supported analytic entries select the canonical physical Laplacian in
the same bounded box scope. The ordinary mirror law, artificial/physical
coefficient, approach-only option, free/no-slip/zeros policies, fluid mask,
sequential body accumulation and pressure/viscous reaction separation are
unchanged. The separate Morris moment closure is not replaced. Delta-SPH reuses
an owned Laplacian snapshot from its wall stage; its old aggregate request now
sets `laplacian=False`. Projection viscosity makes no old aggregate request.

The boundary operator includes kernel normalization and each query h^-2. The
frontend explicitly multiplies by `(query_h/common_support)**2` to preserve the
existing mirror closure's common-support convention for unequal/live supports.
It never applies the old `lap_factor` to a canonical value. First-order products
use the public Laplacian Jacobian, owned for interleaved backward/forward calls;
Scene supplies live pose transforms. Geometry versions and snapshot budgets
retain the same guards as W products.

Free-slip normal coverage uses an owned raw boundary-flux activity snapshot
before normalization/narrowing, even when the ordinary FP32 physical output is
zero or the row is nonfluid. This isolated FP64 guard metadata does not widen
ordinary channel/closure arithmetic. Failure statuses remain per evaluation and
reach the accepted-step checkpoint. Warmed component replay is qualified; whole
integrator capture and unsupported geometry/motion retain their previous route
and restrictions. Removing the old profile request is not a new integral
algorithm or a measured whole-solver performance gain.

## Shared cover, first moment and selective profiles

The bounded wall stage uses the extended polygon bundle with
`cover_mode="gradient"`. Its normalized cone gradient matches the detector's
existing channel before the existing common-support area factor is applied.
It is evaluated directly, avoiding an h² area intermediate followed by h^-3
rescaling. The physical first moment is rotated with the same live Scene frame.
Both have owned first-order query/support/pose products. A combined snapshot
updates geometry once and shares W/Laplacian/extra products at that stage.

The wall packet preserves its consumed W-group-zero moment queries (`lam`,
`g0`, `cov`, `m1`, `a1g1`), including the required a1 field guard. Other requests
reject explicitly. Rotating-body XSPH and other motion scopes retain Scene;
qualified static first-moment values do not widen motion admission. The separate
Morris closure and higher moments are unchanged.

`SceneBoundary.profiles(..., profiles=('tens',))` prepares only the remaining
stable W⁵ profile. Cone-area/directional-extreme queries delegate to that
aggregate's existing Scene topology, with their original FP64 geometric
contracts. This removes unused W/cone/viscosity coefficient plans from the
qualified stage, without deleting their implementations or references. The
W⁵ plan remains required by its actual tensile consumer; general W derivatives
do not replace it. No new integral algorithm or whole-solver speedup is claimed.

## Consumer-specific retained preparation

`evaluateWall(..., profiles=())` explicitly omits tensile evaluation while
retaining the canonical wall snapshot and Scene contact geometry. The default
retains tensile data for compatibility. Cached supersets serve smaller requests;
a missing requested profile causes a fresh evaluation. Query/geometry/version
and AD lifetime rules apply to both choices.

Pressure, momentum, density, surface/contact, viscosity and friction-only
consumers request no tensile profile. The RHS wall stage also omits it when
shifting is disabled, has zero iterations or selects no shifting. Sun/Michel
shifting and the implicit shifting fallback explicitly retain tensile data.
The fallback's potential use is preserved. Retained geometry/motion/capture
routes still use their full Scene request; this does not change their policy.

The geometry-only bridge request builds no edge coefficient plan and skips an
empty contraction. This removes optional initialization from consumers that do
not need it; the W⁵ stable plan remains required where requested. The ordinary
closures and timestep/admission guards are unchanged.

## Static polygon-box body groups

The shared canonical adapters qualify one through 64 native 2D static bodies,
each with one exact BoxRep or a qualified FP64 SurfaceRep below, fixed local
shape, no periodic geometry and nondynamic zero-rate motion. All bodies must
qualify together, including precision, and rigid-body representations must
match Scene order exactly. A stack with any unqualified body retains Scene.
More than 64 bodies, moving/dynamic bodies and live shapes retain Scene. This
qualification applies to shared contracts across all five supported entries;
it does not enable another scheme or change a closure.

The cap of 64 qualifies one complete portable mirror-stage descriptor group;
it is a frontend migration limit, not a backend body-count limit. Larger scenes
retain Scene. Component controls cover 3 and 64 bodies, and matched complete
simulations/restart cover a contributing third body across all five schemes.
Four explicit negative controls preserve projection motion rejection.

Each box owns an exact 4N-capacity local workspace; qualified surfaces own
edge_count*N. This is an exact capacity bound for the complete fixed loop.
Scene still computes local
queries and rigid kinematics; canonical outputs are transformed in that body's
frame and concatenated in Scene order. Density sums those body contributions.
Pressure, viscosity, contact and reaction loads preserve their per-body meaning.
The single-body path avoids an additional concatenation/reduction.

Geometry/version, count, kernel, device and precision keys select local storage;
a shape change replaces only that body's workspace. Motion eligibility is
separate from local geometry ownership. Config/layout copies and restart clear
the stack cache. A stack preflight checks the combined base allocations through
public metadata-only `simulation_bytes`, then checks all active workspaces,
missing derivative companions and owned/combined snapshots before any update.
The existing per-body resource and version guards remain in force.

Collected/captured evaluations own one status/overflow snapshot per body per
query. Every guard freezes the complete stack and checks all bodies' geometry,
order, motion and pose storage. A later successful update cannot erase an earlier
body failure. Fixed-input component replay allows in-place poses/queries/supports;
whole-integrator capture retains Scene and its existing restrictions.

CPU/CUDA matched four-step controls and complete restart span all five entries,
default and disabled shifting, and a second box that contributes to the fluid.
Local independent products cover both poses, query/support, pressure/viscous loads
and contact. Actual two-body hydrostatic/normal trajectory products use the same
first-order scope and FP32/matched-FP64 budgets as the one-body controls. The two-body derivative fixture uses a small positive initial pressure, captured
in identical rounded inputs, to avoid the max(P,0) kink at exactly zero pressure.
AD at that tie retains its existing selected-branch derivative; a centred finite
difference crosses branches. The failed zero-pressure screens remain in the
receipts. No production clamp, guard or tolerance changed. These
short controls do not qualify long-horizon inverse design or a new performance
claim. Required W⁵/contact preparation and its retirement ledger remain below.

## Migration matrix and dependency retirement

Port evaluation contracts across their consumers, then advance the shared
contract. The five supported analytic entries have matched tiny complete-run
and restart controls; this does not widen their physical admission limits.
All entries construct `SceneBoundary` with the existing backend/box policy.

| Scheme entry | Density W integral | Pressure/frame contract | Viscosity | Additional wall work |
|---|---|---|---|---|
| delta-SPH | Canonical W snapshot feeds completeness; continuity evolution unchanged | Canonical G/Cov and contractions; Scene contact/frame and scheme closures retained | Canonical Laplacian feeds the unchanged mirror closure; separate Morris moment closure retained | Canonical normalized cover/first moment; explicit retained W⁵ plus Scene cone-area/extrema; motion/rotation scopes retained |
| IISPH | Canonical density in the declared static geometry/precision scope | Canonical projection G/Cov; contact and gravity closure unchanged | Canonical Laplacian / unchanged mirror closure | Existing solve/pressure policy retained |
| DFSPH | Same canonical density contract | Canonical G/Cov in shared geometry; DF/divergence and density solves unchanged | Same canonical Laplacian / mirror closure | Existing order and pressure histories retained |
| DFSPH Predictor | Same canonical density contract | Canonical G/Cov at its actual projection stages | Same canonical Laplacian / mirror closure | Predictor-first order retained |
| DFSPH Shift | Same canonical density contract, including post-drift queries | Canonical G/Cov at original and shifted positions | Same canonical Laplacian / mirror closure | Density-position solve and velocity resampling retained; this is not delta-SPH's tensile shift |
| ACSPH | Analytic route remains rejected | Needs physical pseudo-time pressure/transport closures | Needs its own qualified closure | Surface/shifting and stage coupling must be established first |
| Compressible / CRKSPH / MFM / MFV | Analytic route remains rejected | Geometry alone does not specify EOS, energy or boundary fluxes | Scheme-specific closure required | Planar reflection/piston controls precede curved-wall cases |

Band-2018 DFSPH pressure unknowns still require sampled walls. The migration
does not enable that option for analytic geometry. Porous pressure coupling
also remains separate.

The following ledger records lazy work, not a request to remove shared numerical
implementations or reference code. A dependency retires from a consumer only
after all its channels, units, products and lifecycle behavior are replaced.

| Lazy initialization / owner | Remaining reason | Condition for dropping it from migrated consumers |
|---|---|---|
| Legacy W edge coefficient/device plans (`native.edge.EdgePlan`, provider lean/full layouts) | Unported geometry/motion/capture scopes only | All five qualified eager entries bypass this plan; preserve references and unported scopes. |
| Registered `lw2`/`lw4` profile and its coefficient plan | Unported geometry/motion/capture scopes only | Retired from all five qualified entries through canonical physical Laplacian/products and pre-narrowing coverage activity. Preserve the reference and fallback scopes. The public `wcsph` primal Laplacian is already in physical inverse-length-squared units; never apply the old `lap_factor` again. |
| Cone profile coefficient plan | Unported detector geometry/motion/capture scopes | Retired from the qualified detector channel through explicit normalized-cone values/products. Scene cone-area/extrema geometry remains a separate required query. |
| W⁵ tensile profile/plan | Sun/Michel shifting and the current implicit fallback; explicitly requested | Omitted by the other qualified consumers and disabled/zero/no-shift RHS paths. Preserve stable W⁵ evaluation until a matching canonical profile/product contract is qualified; W Hessians do not replace this profile. |
| `m1`/higher moment output preparation | Motion/rotation/friction and the separate no-slip moment closure when selected | Static first moments/products are canonical; moving/rotating and higher-moment consumers still require qualification and reaction balance. |
| Scene fixed adjacency, frame/contact caches and full-wall output layouts | Every still-retained evaluation route, including motion/periodic/other representations | Retire old evaluation storage per qualified scope. Keep Scene/Body representations, poses and kinematics as maintained abstractions. |
| Canonical polygon geometry/classification, native extension and workspace/VJP buffers | Required replacement preparation, keyed by geometry/count/kernel/device/precision | Reuse when keys match; rebuild on geometry/count changes. These are required lazy initializations, not legacy coefficient plans. Warm before capture. |
| Shared frontend native extension build | A cold build also assembles kernels for other scheme families | Track build time separately from operator/step timing. Narrowing compilation scope requires a separate qualified build change; it does not justify removing other schemes or numerical references. |

Eager canonical queries validate with `check_status()`, avoiding the unused
successful pair-count readback. Error checks and overflow diagnostics remain;
recorded/captured components still own status plus overflow-count snapshots
for their accepted-step checkpoint. This is bookkeeping only.

## Fixed convex surfaces and precision

One strict convex directed SurfaceRep loop with 4–64 vertices can use the same
canonical W/Laplacian/first-moment/cover contracts **in an FP64 process**. Mixed
box/surface groups qualify together in the existing FP64 frame/output precision.
Vertex storage may be FP32 or FP64; execution follows the existing process
setting, and original rounded geometry is preserved. Static loop validation
checks one directed cycle, solid-left orientation/background and strict convexity;
it does not repair winding, flatten holes or change the represented polygon.
Each workspace has exactly edge_count*N pair capacity, with the same combined
budget, source/version, copy/restart and per-body decision ownership guards.

Conditioned triangles retain their existing specialized method/fallback.
Unconditioned triangles, concave/collinear/multiple/open loops, more than 64
vertices, live shapes and other retained policies remain outside this slice.
Scene still owns the representations, local/world frames and contact geometry;
explicit W⁵/contact requests keep their existing implementation. No new integral
algorithm is introduced by this lowering.

`SceneBoundary.execution_dtype` reports edge arithmetic separately from
`compute_dtype(state)` frame/output storage. Canonical selection requires both
to match. In particular, **FP32 SurfaceRep retains Scene**: it has FP64 topology/
frames/output storage but FP32 edge arithmetic. Compact FP32 PolygonEvaluator
currently quantizes geometry/topology together. Selecting FP64 from output
storage would silently promote execution; selecting the existing compact FP32
policy would replace topology. Wider box queries in an FP32 process retain the
same split policy. Neither change is part of this migration.

The next required library contract is explicit separation of topology geometry/
queries from execution precision, preserving the existing mixed policy, then
query/support/pose, units, coverage, replay and complete five-scheme controls.
Until that contract exists and is qualified, those routes remain on Scene.

FP64 surface controls cover C2/C4, inside/outside, mixed bodies, 4/8/64 vertices,
edge/vertex ties, masks, units, local products, pressure/viscous reactions,
source/version guards and component replay/recovery. Matched complete/restart
controls span all five entries with default/disabled shifting; FP32 entries in
that matrix explicitly verify the retained route. Actual FP64 hydrostatic/normal
surface trajectory products retain existing first-order and finite-difference
budgets. No full-step graph, long inverse or throughput result is implied.
Receipts: `reports/fluxbridge-convex-surfaces/`.

The current Warp consumer uses the adjacent warpSPHBoundaries checkout. Install
the two workspaces together, for example with
`python -m pip install -e ../curvatureBoundaries -e '.[boundaries]'` from warpSPH.
The active interface and qualification status are in the boundary repository's PLAN.md.

## Native delta-SPH box path

The qualified fast FP32 path is two-dimensional, nonperiodic and all-box polygon
geometry using the native frontend and native boundary backends. Other geometry,
periodic and legacy table routes keep their own precision and derivative guards.
The scheme evaluates the provider at the actual stage query/support/body frame.
Continuity, pressure, viscosity, no-penetration and body-load consumers preserve
the existing signs, closure formulas, stage histories and timing.

When mirror viscosity and body loads are both evaluated in an unfrozen delta-SPH
RHS, load booking consumes that evaluation's per-body viscous accelerations.
They remain attached to the fluid acceleration's graph and live controls;
no force contributions persist across RHS calls. Frozen diffusion retains fresh
load evaluation at each stage. The moment closure keeps its separate balance.

Construct eligible geometry directly at its intended dtype. Boundary constructors
`BoxRep(..., dtype=...)`, `SurfaceRep(..., conditioned=False, dtype=...)` and
`Body(..., dtype=...)` expose explicit dtype selection; their legacy defaults
remain FP64. FP32 vertex storage requires `conditioned=False`; this is distinct
from edge execution precision. Frontend factories
`analyticTankBody` and `analyticObstacleBody` accept `dtype=`;
`analyticBoxDtype` selects FP32 only for the eligible native all-box scene.
Mixed or wider live inputs promote rather than detach. Static rotation caches
include dtype; changed live bounds must update their surfaces without severing
the graph. Caching a conversion is not a substitute for typed construction.

## Arithmetic and precision

Ordinary stable FP32 is the default for this path. Its typed fixed topology,
edge evaluation, contractions, rigid frames, contact and normal body loads
preserve FP32 inputs. Fixed topology and winding selections are discrete;
continuous coordinates, supports, pose, bounds, vertices and fields remain live.
Raw-FP32 full-channel disk/box tables retain their existing limits.

The normal 2D FP32 fluid density, velocity and pressure reductions use ordinary
balanced additions over disjoint blocks of eight. Paired high/low bookkeeping is
not the default for fluid interactions. Existing explicit nonfinite/overflow
replay branches retain their precision policy. Wider live inputs can require wider
work; any paired or FP64 exception needs an operation-specific numerical reason.
Matching FP64 bitwise is not a precision requirement.

Core native search stores coordinates, support maxima, domain/padding and cell
geometry in input precision. Integer grid keys are separate from real-coordinate
storage. Conservative padding, strict distance/support cutoffs, cell-count limits,
collision handling and underflow coarsening remain active. Public diagnostic
statistics and host configuration ingress have separate precision contracts:
Torch scalar bindings can carry host doubles, while typed launch payloads avoid
per-pair FP64 parameter narrowing in FP32 density/velocity rows.

## Differentiation and lifecycle

Each changed operator must provide primal, reverse/VJP and forward/JVP behavior
through the actual fixed-topology, edge, fused-contraction and contact path.
Never detach live query positions, supports, body pose or geometry controls.
The mirror-viscosity helper accepts tensor-valued support in FP32 and FP64;
its coefficient and Laplacian scaling both retain the support derivative.
Pressure/viscous loads exclude contact velocity impulse. Complete checkpoints
retain body state and numerical histories as well as particle fields.

Qualification is first-order within supported topology/contact branches. Selected
changed-query/body graph replay does not imply arbitrary changing-topology capture,
general higher-order derivatives or long-horizon inverse validity. Producer-stream
ordering and cross-stream event ownership must remain explicit.

Validate independent directional differences and transpose products, followed by
short real trajectories, changed-input replay, rebuild and complete restart.
Use hydrostatic tanks and prescribed moving obstacles as precision metrics;
chaotic free-surface particlewise separation is a sensitivity diagnostic. Screen
FP32 against identical-input all-FP64 and timestep controls without relaxing guards
or tolerances. Keep launch, import and installation checks independent.

## Fused pressure and body loads

`warpSPH.modules.analyticBoundary.pressureLoads.pressureLoads` implements the
ordinary delta-SPH hydrostatic pressure reaction and viscous reaction moments.
Select `backend='native'` for CUDA or `backend='torch'` for the readable parity
equations. Native validation/AD errors propagate; they do not trigger fallback.
No additional Warp implementation is maintained for this contraction.

The ten tensor inputs, in order, are `G, A, P, surface, rho, V, x, m, centers,
threshold`. `G`, `A` and the fresh per-body viscous acceleration `V` have shape
`[B,N,D]`; particle scalar fields have shape `[N]`, positions `[N,D]`, centers
`[B,D]`, and the squared pressure-clamp threshold has one element. Native inputs
share CUDA device and FP32/FP64 dtype, except the discrete int32 surface mask.
Vector components are contiguous; outer/scalar strides are supported. The owner
validates the threshold through `wallTerms.wallPressureThreshold`; tensor-valued
support and wall mass remain differentiable through it.

The output is owned `[2,B,3]` in 2D (force x/y, torque z), or `[2,B,6]` in 3D
(force x/y/z, torque x/y/z), with pressure then viscous terms. Reactions are
`F=-m*a`, acting at the query position; moments are `(x-center) cross F`.
Native reverse and forward products support all nine continuous inputs, including
centers and threshold, to first order. Clamp ties follow Torch's inclusive self
convention; surface membership and pressure-sign selection are discrete.
Higher-order products are explicitly unsupported. FP32 uses ordinary FP32
arithmetic and reductions, including its derivative passes.

The default native schedule uses 128 threads and tiles of 512 particles: one
primal launch when one tile suffices, otherwise a particle/body kernel and a
partial-sum kernel. JVP evaluates primal and tangent; VJP evaluates primal then
particle gradients and deterministic body/threshold reductions. Reverse scratch
stores per-row center/threshold contributions only when requested. Every call
uses current inputs and fresh outputs; there is no retained contribution cache.

Eligible CUDA delta-SPH load booking selects this backend at each actual RHS.
The pressure-consistent law, viscous-pressure correction, CPU and mixed storage
retain their existing owner paths. Moment viscosity retains its fresh closure;
shared mirror contributions must come from the same RHS. The contraction's 3D
support does not extend the current 2D analytic geometry qualification.

## Fused selected-wall contact

`warpSPH.modules.analyticBoundary.contactImpulse.contactImpulse` combines the
selected body's rigid velocity at `x-d*n` with the existing mDBC normal impulse.
Use `backend='native'` for CUDA or `backend='torch'` for readable parity. The law
is `delta_v = -f*vn*n` on the active branch, with
`f=3-4*clamp(.5+d/spacing,.25,1)` and `vn=(v-u_wall) dot n`. It acts only for
near, covered rows with `d < spacing/4` and `vn < 0`. Pinned bodies supply zero
wall velocity. Geometry evaluation, coverage checks and load booking remain
separate; contact velocity impulse is excluded from pressure/viscous body loads.

The twelve tensor inputs are `x, v, d, n, centers, velocity, omega, spacing,
near, covered, index, pinned`. Particle vectors have shape `[N,D]`, body vectors
`[B,D]`, distance/masks/selected int64 body IDs `[N]`, and pinned flags `[B]`.
Angular velocity is `[B]` in 2D or `[B,3]` in 3D; spacing has one element and
must already be positive and finite. Nonnegative IDs must identify a body;
negative IDs mean missing contact. Float inputs share CUDA FP32/FP64 dtype and
device, masks are bool. Vector components must be contiguous; outer/scalar
strides, including distance/normal channel views, are supported.

The owned output has shape `[N,D]`. Native VJP and JVP support all eight
continuous inputs, including query position, normal/distance, body center,
linear/angular velocity and spacing. Geometry and support derivatives reach
this contraction through their live distance/normal channels. Membership and
body selection are discrete. Clamp ties follow Torch's inclusive self derivative;
strict close/approach switches are inactive at equality. Higher-order products
are unsupported. FP32 uses ordinary FP32 operations and deterministic reductions.
Every call reads current inputs; there is no contribution cache or AD fallback.

The default uses 128 threads: one primal launch; primal plus tangent for JVP;
primal, row gradients and shared-control reduction for VJP, with a final reduction
when more than 1024 rows are present. The owner selects native contact for CUDA,
native geometry and nonperiodic planar bodies with compatible float storage.
Periodic, CPU and mixed storage retain the existing Torch owner path. Standalone
3D contraction support does not qualify 3D analytic geometry or scheme coupling.
No Warp implementation of this contraction is maintained.

## Fused wall continuity

`warpSPH.modules.analyticBoundary.continuity.continuity` contracts the existing
wall-gradient and rigid-velocity channels into the mirror wall density rate.
Its five tensor inputs are `G, wallVelocity, rho, velocity, pinned`: body fields
have shape `[B,N,D]`, density `[N]`, fluid velocity `[N,D]` and bool pinned flags
`[B]`. Native CUDA supports FP32/FP64, `D=2/3`, contiguous vector components and
strided outer/scalar dimensions. Inputs share dtype/device except pinned flags.
The owned output has shape `[N]`. Select `backend='torch'` for readable parity.
Native validation, launch and AD errors propagate without fallback.

Bodies are summed sequentially in body order. FP32 uses
`sum_b (rho+rho)*((velocity-wallVelocity_b) dot G_b)`, with zero wall velocity
for pinned bodies. FP64 preserves the existing guarded-normal expression:
`sum_b 2*rho*((velocity-wallVelocity_b) dot (G_b/max(norm(G_b),1e-300)))*norm(G_b)`.
The FP64 zero/underflow norm branch retains its existing derivative convention.
FP32 does not compute a norm or use FP64/paired arithmetic.

All four continuous tensors support first-order VJP/JVP. Query, support, geometry,
pose and rate derivatives reach this contraction through live `G` and frame
velocity channels. Pinned membership is discrete. Each particle thread loops over
bodies; primal takes one launch, JVP primal plus tangent, and VJP primal plus
row reverse. No shared-control reduction, atomics or contribution cache is needed.
The default block size is 128; higher-order products remain unsupported.

The owner selects native only for compatible native CUDA storage. CPU, mixed
precision and other vector strides retain the original owner path. It consumes
the same geometry/frame evaluation at the same stage; no geometry channels,
coverage checks or wall policies change. Standalone spatial contraction support
does not qualify 3D analytic geometry or additional scheme coupling.

## Fused mirror-viscosity stage

`warpSPH.modules.analyticBoundary.mirrorStage.mirrorStage` combines raw wall
Laplacian scaling, the local mirror closure, sequential body accumulation,
fluid masking and surface-normal coverage status. `backend='torch'` retains the
readable equations; `backend='native'` selects CUDA FP32/FP64 with first-order
VJP/JVP. Native errors propagate. No Warp version of this stage is maintained.

Inputs are fluid velocity `[N,D]`, wall velocity `[B,N,D]`, raw Laplacian `[B,N]`,
density `[N]`, one-element coefficient and Laplacian scale, particle kinds
`int32[N]` and body policy `int32[B]`. Policy bits select free slip (`1`) and
pinned zero velocity (`2`); fluid kinds are zero. Normals and coverage are
sequences of B live `[N,D]` and `bool[N]` tensors, avoiding device packing or
zero normal buffers. Floats share dtype/device; `D=2/3`. Vector components must
be contiguous; outer/scalar strides and producer-owned normal views are accepted.
Inputs retain their existing physical validity requirements, including positive
finite density and supported wall policy.

For each body, let `r=v-u_wall` (zero `u_wall` when pinned), `s=r dot n`, and
`q=s*n` for free slip or `r` otherwise. Approach-only free slip replaces `s`
with `min(s,0)`. The acceleration is `(coefficient*lapScale*rawLap/rho)*q`,
using the established multiplication order: `lap=lapScale*rawLap`, then
`factor=coefficient*lap/rho`. Owned outputs are total `[N,D]`, parts `[B,N,D]`
and a scalar bool failure. Total and parts are zero on nonfluid rows. Coverage
is required for free-slip rows with nonzero raw Laplacian in FP32, or nonzero
scaled Laplacian in FP64, including nonfluid rows. The protected mixed-storage
owner checks its raw channel before narrowing. Coverage does not change the
acceleration formula; the owner rejects invalid results.

All continuous inputs support first-order products, including normal, coefficient
and scale. Geometry, query, support and pose derivatives flow through their live
channels. Policy, coverage and kinds are discrete and version checked on the
reverse tape. Approach-clamp ties follow Torch's inclusive self derivative.
Higher-order products are unsupported. Arithmetic and reductions use ordinary
input precision, without floating atomics or paired/wider accumulation.

The default block size is 128. A particle kernel evaluates the local stage and
block coverage flags; a second launch reduces coverage. Body descriptors are
pointer/stride launch arguments, grouped in chunks of 64 to fit the portable
4 KiB kernel-parameter budget. More bodies use additional chunks and a total
reduction. For up to 64 bodies, JVP includes primal plus one tangent launch;
VJP includes primal, row reverse and shared-control reduction, with a further
scalar reduction beyond 1024 rows when those gradients are requested.

The owner selects the stage for compatible native CUDA channels. Other storage,
CPU and unsupported policies retain the original owner path and restrictions.
Standalone 3D algebra does not qualify 3D analytic geometry. Eager free-slip
evaluation reads one coverage scalar. Under `collectStepDecisions()`, fixed-input
component capture defers that status and raises the same error before acceptance;
raw free-slip capture without a collector is rejected explicitly. Complete
analytic free-slip integrator-step replay remains explicitly unsupported pending
qualification of subsequent replays and live body state. Removing the coverage
host read alone does not qualify that larger graph.

## Other consumers

Existing IISPH/DFSPH analytic integrations retain their static-body/fixed-support
and pressure-policy limits until individually extended. See [IISPH](incompressible/IISPH.md)
and [DFSPH](incompressible/DFSPH.md). ACSPH integration must retain its restored
source-count/history particle-wall control. Compressible schemes need their own
support/density, EOS, momentum and energy/flux wall conditions; closed-gas, planar
reflection and piston-work controls precede curved bow-shock comparisons.

The [active port plan](../NATIVE_FRONTEND_PORT_PLAN.md) owns the next consumer.
Research receipts and historical comparisons live [outside maintained docs](development-artifacts.md).

## Legacy oracle probes

The retired boundary-repository solvers `DeltaSPH2D` and `DFSPH2D` are available
at curvatureBoundaries tag `oracle-solvers-2026-10-11`. Run their comparison probes
from a disposable checkout with that source on `PYTHONPATH`; they are not a
maintained runtime dependency. `scripts/compare_deltaSloshing.py` requires an
explicit `--oracle /path/to/slosh_B_nx200_series.npz` frozen series. Keep oracle
inputs and generated comparison output in external evidence or ignored reports.
