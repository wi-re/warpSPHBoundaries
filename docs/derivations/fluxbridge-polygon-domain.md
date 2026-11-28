# Directed-edge polygon domains

The canonical constructor is `Geometry.polygon(edges, solid="inside")`, where
`edges` is an owned-snapshot input of shape `(E,2,2)` in ordinary FP32 or FP64.
Outer loops are counterclockwise and holes clockwise. `solid="outside"` takes
the complement of this bounded domain. The caller supplies simple,
nonintersecting, correctly nested loops. Preparation checks finite nonzero
edges and exact selected-type endpoint closure on device; it neither repairs
winding nor casts coordinates. Arbitrary self-intersection/nesting validation
is not implemented. Same-layout `update_device()` invalidates dependent search;
rebuild search and update queries explicitly before reuse.

This is an internal geometry specialization of `Geometry`, `DeviceSearch`,
`Evaluator` and their existing batches. It does not use `PolygonEvaluator`,
SceneBoundary, the historical polygon planner, triangulation, quadrature or a
host indicator table. The user explicitly authorized this polygon work before
the remaining triangle-term packages, to enable delta+ comparisons. It does
not close those packages or authorize a native/AD continuation.

## Compact edge flux and winding

For a requested integrand `f(y)=y^alpha d_x^beta W(y)`, the collected triangle
Green plan already supplies a finite radial edge primitive. Its global angular
circulation is removed at compilation for polygons. The compact edge field
vanishes outside the support and satisfies, distributionally,

`div F_c = f - M delta_0`, with `M = integral_R2 f`.

Consequently the bounded-domain integral is

`I_D = sum_(support edges) integral_edge F_c . n ds + winding_D(x) M`.

The existing Core compact particle hash supplies candidate query-edge rows.
The closest-segment predicate rejects support-disjoint rows. Deterministic
query reduction adds the full-support contribution once. Winding uses exact
selected-type ray crossing; queries exactly on an edge/vertex use the limiting
angular occupancy. Concave boundaries and clockwise holes use the same sum.
The complement returns `M-I_D`, with the existing request's physical `h` power.

Full-space constants are exact compiler algebra. For query-coordinate kernel
derivatives, integration by parts gives the positive falling-factorial identity

`integral y^alpha d_x^beta W = (alpha)_beta integral y^(alpha-beta) W`.

Odd angular moments vanish. Even angular moments and piecewise radial
polynomials are integrated as Fractions and rounded once on typed upload or
as compiled constants. No physical input enters host arithmetic. Ordinary
kernel/cone/support requests share the existing primitive producer. Supported
P0 W^5 traces use the finite positive-profile producer. The near-origin scalar
chart evaluates the regular primitive and subtracts its full-edge circulation;
the distant chart uses its existing remaining-mass expression. Forcing the
distant chart near the origin is inaccurate and is not the implementation.

For the C6 P0 fifth-power gradient, the query derivative of the area integral
is the negative outward-normal flux of `W^5` through its directed edges.
In support coordinates the line trace uses
`(78/(7*pi))^5 (1-r)^40 (1+8r+25r²+32r³)^5`. The output carries `h^-9`.
Foot-anchored primitives cover the central interval. Exterior endpoints use
positive support-anchored tails, and complete half chords use the same
positive line moments with the normal deficit factored out until the final
contraction. The endpoint and normal deficits are formed from the physical
edge and query before the vanishing power, including the local rounding
residuals of the squared radius and the normal projection. The complement
reverses the flux. The query retains only the requested components and their
summation residuals.

The C6 P0 fifth-power scalar uses the compact Green flux with winding mass.
Writing `Q(r) = ∫_r^1 ρ W(ρ)^5 dρ` at unit support, its edge contribution is
`−c ∫ Q(r)/r² ds` for signed edge height `c`. Near the origin the regular
Green trace subtracts the same angular circulation. The positive rational
line producer factors the physical normal deficit from completed chords
and uses the endpoint deficit in support-anchored tails. Applying the
physical `h^-8` scale before the vanishing power preserves representable
tails on changed supports. The complement uses its own winding base
and reverses the signed edge corrections.

The C6 fifth-power Hessian integrates the symmetric part of
`n_i ∂_{x_j}(W^5)` on the oriented boundary, with units `L^-10`.
The normal component uses one positive line integral of the radial slope
`-(W^5)'/r`. The tangential component uses the difference of the kernel
values at the clipped endpoints. The physical support scale is combined
with each vanishing factor before the endpoint result is rounded.
Both mixed-axis selectors use the same symmetric component.

A fixed cubic or C6 raw batch may interleave ordinary and unweighted
fifth-power requests. The periodic raw path accepts the same mixture for C2,
C4, C6 and cubic. The ordinary columns cover P0 value, gradient and symmetric Hessian,
P1 kernel values and gradients, P0 cone gradients and P0 support area. The actions
reuse one sparse adjacency and write directly into their requested columns.
FP32 uses the conditioned polygon boundary Hessian for ordinary cubic
and C6. Cubic clips the powered and ordinary line traces at the spline
knot `r/h = 1/2`. C6 also uses the conditioned FP32 ordinary gradients.
Its diagonal P1 gradient adds the ordinary scalar by integration by parts.
The scalar edge correction stays in a local accumulator when the caller
omits its output column. The same calls run in bounded resident windows.

The scalar first moments use the compact remaining mass `Q`. For either
profile `f = W` or `f = W^5`, the query-centred first moment
`∫ (x_j - q_j) f(|x - q|) dx` is the outward flux of the vector
`-Q(|x - q|) e_j`, with `Q(r) = ∫_r^1 ρ f(ρ) dρ` at unit support.
The full-support first moments vanish, so the complement reverses the signs
of both components. The ordinary value scales as `h`. The powered value
scales as `h^-7`, applied before the vanishing support factor in the positive
line trace to retain representable grazing terms. On the inner cubic interval,
`Q` includes the remaining outer-annulus mass.

Pure nonperiodic raw bundles also accept the powered mixed moment `x y W^5`
for all four kernels, with `x,y` measured from the query. Its unit-support
flux averages `-n_x y Q` and `-n_y x Q`. The normal part uses the line
integral of `Q`. The tangential part uses endpoint differences of
`∫_r^1 ρ Q(ρ) dρ`. The physical scale is `h^-6`. The full-support integral
vanishes and the complement reverses the flux.

The gradient request differentiates the kernel with the polynomial weight
held fixed. For `f = W^5`, a P1 gradient has the identity

`∫Ω (x_a - q_a) ∂_{q_j}f dx = δ_{aj} ∫Ω f dx − ∮∂Ω n_j (x_a - q_a) f ds`.

The normal part of the boundary trace multiplies the clipped line mass by
the normal offset. Its tangential part uses the difference of `Q` at the
clipped endpoints, since `dQ/ds = -s f`. The full-support diagonal is the
unweighted mass and the mixed-axis full-support term vanishes. Both terms
have units `L^-8`.

For cubic FP32 at an exterior clipped corner, the diagonal can lose accuracy
when the mass and boundary trace nearly cancel. An equivalent compact tensor
flux for the first-weight gradient is

`F_ij(y) = -y y_i y_j (f(r)/r² + 2 Q(r)/r⁴)`.

Its divergence away from the query is `-y_i y_j f'(r)/r` and the angular
flux at the origin contributes the full-support diagonal where the query lies
in solid. The exterior chart applies to one-sided clips with negative
oriented heights and zero winding. It uses the actual half-support spline
knot and keeps each endpoint continuation within 0.85 of its convergence
radius. The reciprocal orders for Q share the same positive radial moments.
Writing `U=Q/r²`, the identity `dU/ds=-s(f/r²+2Q/r⁴)` gives the cross
moment from endpoint values and the tangential second moment from the line
integral of U and its endpoint product. The action overwrites the affected
requested columns without a pair buffer.

Another integration by parts gives the fixed linear-weight Hessian with
units `L^-9`.

`∫Ω (x_a - q_a) ∂_{q_j q_k}f dx = ∮∂Ω (n_j (x_a - q_a) ∂_{x_k}f − δ_{aj} n_k f) ds`.

Both mixed-axis selectors choose the same component. The linear-weight
full-support Hessian vanishes. The complement reverses the oriented flux.

The Wendland FP32 exterior chart instead uses the compact flux
`y(δ_jk y_a A − y_a y_j y_k B)`, where `P(r) = ∫_r^1 f(t) dt`,
`A = f/r² + P/r³`, and `B = −f'/r³ + 3f/r⁴ + 3P/r⁵`. Along a line,
`d(P/r)/ds = −sA` and `dA/ds = −sB`. The endpoint identities give all
tangential moments from the positive line integrals of A and B. The
support-side continuation uses an exact half-radius chart when the full
chart would approach the radial foot, and applies the physical scale before
the vanishing powers. This preserves representable grazing terms. The
Cartesian pure cubic contraction uses fused multiply-add in the smaller
projection ratio.

## Support-sector area

`batch.sector_area_device(axes, half_angles, out)` writes only the requested
area, units L^2. Axes are planar three-component vectors and half-angles lie
in `[0,pi]`; zero/full sectors permit a zero axis. Inputs and caller-owned
outputs retain the batch dtype/device. A sector of width at most pi clips each
edge against its two ray half-planes in local scalars, then against the circle.
For unit support, tangent coordinates `[a,b]` and signed edge height `c`, its
compact area flux is

`[c (b-a) - atan2(c (b-a), c^2+a b)] / 2`.

Radial ray boundaries have zero flux. The origin contribution is half the
angular measure of solid inside the sector. Away from the boundary it is
`winding * half_angle`. On a boundary, incident rays partition the angle into
intervals with constant winding; their lengths are integrated exactly. This is
analytic clipping and crossing classification, not angular quadrature. Wider
sectors use the complement of the opposite narrow sector; full sectors reduce
to the disk intersection. No clipped vertices, angular interval array or
per-query winding data are stored.

Sector sine/cosine arguments are provably in `[-pi,pi]`. Selected-type symmetry
reduction to `[-pi/2,pi/2]` and finite Taylor Horner expressions avoid CUDA's
general FP32 trig implementation, which otherwise contains FP64 large-angle
range reduction. This is an elementary-function implementation, not a fitted
integral profile or numerical integration. FP32 uses degree 11 sine/12 cosine;
FP64 degree 21/22. The analytic truncation bounds are respectively
`5.7e-8 / 6.4e-9` and `1.3e-18 / 8.2e-20`, before ordinary rounding. Direct
selected-input tests separately check total error on the bounded domain.

## Closest contact and lifetime

`batch.contact_device(distance, normal, feature)` writes caller-owned arrays:
distance is positive in fluid, normal points into fluid, and feature is the
directed input edge index. The lowest index wins equal-distance ties. Closest
segments traverse the full boundary, independently of support adjacency, so
distant queries have meaningful contact results. Each evaluator represents one
domain; feature IDs are not a newly invented rigid-body numbering scheme.

For a closest point in a segment's interior, the directed edge gives the unit
normal and signed distance directly. Write `t=(b-a)/max(abs(b-a))` and let
`z` be the displacement from the nearer endpoint to the query. For an inside
solid the normal is `(t.y,-t.x)/|t|` and the signed distance is
`(t.y*z.x-t.x*z.y)/|t|`. An outside solid reverses both signs. This also applies
to clockwise hole boundaries. At a closest vertex the exact endpoint supplies
the displacement, with winding choosing its fluid-facing sign. At zero
distance the selected directed edge supplies the normal.

This formulation matters for wall reflection and contact impulses at oblique
faces. Reconstructing the projected point in world coordinates can round it
along the edge, even for an exactly representable point on that edge.
Normalizing that residual produced a tangent in both FP32 and FP64 on the
inclined rectangle in `test_sloping_face_contact_normal`.

### Area meshes with authored exterior sides

For a nonperiodic 2D area mesh, pass `Geometry(triangles, 2, boundary_sides=ids)`.
The mesher supplies a contiguous device int32 vector. An entry `3*t+j` refers
to triangle `t` in the original input. Local sides 0, 1 and 2 are AB, BC and
CA. For example, two triangles `[A,B,C]` and `[A,D,C]` covering a rectangle
use `[0,1,4,3]` for its four physical sides. Both AC entries are interior.
The returned feature is the row in `ids`. A consumer that needs the owner can
decode its original triangle and side from that entry. Equal distances select
the first row, including at a vertex shared by two exterior sides.

Supply every exterior side of the union once, including hole boundaries, on a
conforming finite mesh of nonoverlapping triangles. Triangle winding may vary.
The device checks bounds on the supplied IDs and uses the prepared triangle
orientation to put the solid on the left of each selected edge. The mesher
owns conformity, exterior classification and completeness. Coordinate-only
triangle inputs contain no vertex incidence or body labels from which to
verify these properties. Contact requires the explicit side list. A geometry
snapshot owns one int32 per listed side and reuses the existing facet positions.
The action traverses O(exterior sides) per query, including distant queries,
and allocates zero intermediate bytes per interaction.

Distances and normals use the query's geometry frame. To update vertex
coordinates with the same topology, use the ordinary geometry update, rebuild
the search and update the batch. Changing side labels or triangle connectivity
requires a new geometry snapshot. The separate [rigid contact action](../fluxbridge-frames.md#rigid-contact-in-world-coordinates)
writes world hit, normal, material velocity and optional body ID for a framed
body. Periodic-image contact remains
unsupported. The 16-triangle hollow tank regression checks both walls and a
reentrant corner. The two-triangle regression checks the signed distance on
the internal diagonal, feature identity after a reflection and stale search
status.

The measured floor slab has four exterior sides and two triangles. The finite
hollow tank has eight exterior sides and eight triangles. Each case below uses
1,048,576 evenly spaced fluid queries and writes distance, normal, feature
and overlap. The preparation column includes the particle hash and area-mesh
adjacency update. The contact column measures the complete warmed frontend
action. All values are medians of five runs.

| Device | Precision | Physical sides | Preparation ms | Contact ms | Million queries/s | Million exterior sides/s |
|---|---|---:|---:|---:|---:|---:|
| CPU | FP32 | 4 | 146.611 | 28.149 | 37.3 | 149.0 |
| CPU | FP32 | 8 | 142.680 | 54.999 | 19.1 | 152.5 |
| CPU | FP64 | 4 | 145.890 | 39.446 | 26.6 | 106.3 |
| CPU | FP64 | 8 | 154.935 | 72.565 | 14.5 | 115.6 |
| CUDA | FP32 | 4 | 0.777 | 0.254 | 4131.1 | 16524.5 |
| CUDA | FP32 | 8 | 0.783 | 0.281 | 3736.8 | 29894.4 |
| CUDA | FP64 | 4 | 0.841 | 0.822 | 1275.6 | 5102.5 |
| CUDA | FP64 | 8 | 0.854 | 1.425 | 735.7 | 5885.9 |

Queries closest to a vertex can need a second boundary traversal to determine
the sign. Every lattice query in this benchmark has a closest point on a face.
For the eight-side tank on the RTX PRO 6000 Blackwell, increasing to 5,308,416
particles gives 11,710 M queries/s FP32 and 862 M queries/s FP64. Including
hash and adjacency updates gives 1,526 M and 544 M queries/s respectively.
See the [scaling sweep, full pipeline timings and exact sources](../../../warpSPHDevelopment/curvatureBoundaries/results/triangle-contact-boundary-20261123/README.md).

Raw polygon preparation omits reverse adjacency: no accepted polygon interior
control field/material transpose consumes it. The compiler also removes unused
global angular profile groups and the triangle-only interior shortcut. Existing
bounded primitive workspace and requested pair/query results are reused. Sector
and contact actions allocate no analytic intermediates. Winding is recomputed
locally; general classification/contact costs are O(E) per query. Closure
checking is O(E^2) during geometry preparation. These costs are explicit, not
hidden in a precomputed classification table.

`batch.contact_device(distance, normal, feature, solid_support=flags)` optionally
writes a caller-owned bool array in the same traversal. Since signed distance is
positive in fluid, a support disk has positive-measure solid overlap exactly when
`distance < h`: tangency from fluid has zero area, boundary points have nonzero
angular occupancy, and solid-interior queries remain true even without a nearby
edge. This uses the same polygon winding/sign classification for bounded solids,
holes and complements. The flag clears on invalid status while distance/normal
are poisoned; no classification cache or numerical area threshold is introduced.
The return tuple remains the three contact arrays; the optional flag is written
in place. Outputs may not alias each other or retained inputs.

## Current qualification and exclusions

`tests/fluxbridge/test_polygon_domain.py` checks independent frozen 70-digit
moments/jets through degree nine for four ordinary kernels; concave/hole/domain
complement and edge/vertex limits; C2/C4 P0 W^5 scalar/gradient controls,
cubic and C6 P0 scalar/gradient/Hessian bundles, including the C6 controls on an
off-centre connected square with axis-aligned and rotated edges;
independent polar sector-area references; closest-contact completeness and tie
rules; stale updates, changed inputs, poisoned buffers and allocation-blocked
resident calls. Existing triangle regressions remain separate.

Nonperiodic cubic and C6 support unweighted W^5 scalar, gradient and
Hessian bundles, with the ordinary compatibility above and no analytic
pair storage. Typed square and rotated square controls cover both
precisions on CPU and CUDA, including the physical ordinary-plus-tensile
shift sum. warpSPH's polygon shifting consumes the same gradient shape
and currently selects C2. Cubic and C6 mixed requests also admit ordinary
P1 values. Pure nonperiodic C2, C4, C6 and cubic requests admit P1 W^5 first
moments and their kernel gradients in both precisions. The compact positive
diagonal-mass chart repairs the C2 and C4 relative corner cases. The cubic
FP32 exterior tensor chart passes the actual rotated corner and changed
support in the independent relative check.
The gradient's optional scalar pass writes the diagonal mass directly into
the requested result columns. Fixed bundles on all four kernels in both
precisions can combine the weighted values and gradients
with unweighted W^5 jets and ordinary shifting columns. The C4 FP32 mixture
uses the conditioned unweighted Hessian trace at the rotated corner. All
four kernels admit the P1 weighted Hessian in pure and mixed fixed-domain
requests in both precisions. The cubic exterior
Hessian divides the integral at the actual spline knot. Its FP32 inner
endpoint deficit is computed directly against the physical half support.
This preserves the clipped corner's x-weighted xx derivative when the
support changes. Pure P1 weighted scalars work for compact domains with up
to two periodic axes and single-axis spanning domains on all four kernels
in both precisions. The weights are measured from the query in each
boundary image, and the whole-support moment vanishes. Cubic FP32 spanning
clips use an inner support-anchored remaining-mass primitive at the actual
half-support knot. All four periodic kernels admit first-weight gradients
and symmetric Hessians alongside the ordinary shifting, support and unweighted
powered columns. The pure Cartesian XY powered scalar also works on compact
and spanning periodic domains in both precisions. Its whole-support moment
vanishes. The periodic reference checks nonzero clipped corners and a moved
cut. At 4,194,304 queries and 35,648 physical edge pairs the complete CUDA
action reached 13.456–13.969 million interactions/s in FP32 and
5.374–7.305 million interactions/s in FP64 across the four profiles. All
eight compiled actions use zero local bytes per thread and retain no pair
workspace. At 262,144 queries and 9,152 pairs, the CPU complete rates were
0.199–0.205 FP32 and 0.190–0.194 FP64 million interactions/s, with prepared
integration at 1.565–2.058 and 1.295–1.645 million interactions/s. Hash
and search account for most of the complete CPU time. Higher ordinary
degrees and XY combinations in mixed requests remain guarded.
[Cubic mixed-bundle controls and cost](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-cubic-mixed-powered-20261124/README.md)
· [C6 scalar controls and cost](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-c6-powered-scalar-20261124/README.md)
· [C6 gradient controls and cost](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-c6-powered-gradient-20261124/README.md)
· [C6 Hessian controls and cost](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-c6-powered-hessian-20261124/README.md)
· [C6 mixed-bundle controls and cost](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-c6-mixed-powered-20261124/README.md)
· [Ordinary P1 values in mixed bundles](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-mixed-ordinary-p1-20261124/README.md)
· [Weighted scalar first moments](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-weighted-first-20261124/README.md)
· [C2, C4 and cubic weighted gradient controls](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-weighted-gradient-lower-20261124/README.md)
· [C6 weighted gradient controls](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-weighted-gradient-c6-20261124/README.md)
· [Corrected per-kernel weighted qualification](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-weighted-qualification-20261125/README.md)
· [Cubic FP32 weighted gradient controls](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-cubic-weighted-gradient-fp32-20261125/README.md)
· [Fixed C6 ordinary and weighted mixture](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-c6-mixed-weights-20261125/README.md)
· [Fixed C2, C4 and cubic weighted mixture](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-weighted-mixed-lower-20261125/README.md)
· [Powered XY scalar controls and costs](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-powered-xy-20261125/README.md)
· [FP64 weighted Hessian controls and costs](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-weighted-hessian-fp64-20261125/README.md)
· [FP32 weighted Hessian controls and costs](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-weighted-hessian-fp32-resume-20261125/README.md)
· [Cubic FP32 and fixed mixed Hessian controls](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-fixed-fp32-hessian-20261125/README.md)
· [Periodic weighted scalar controls](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-weighted-first-resume-20261125/README.md)
· [Periodic XY cross moment controls and cost](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-xy-parity-20261125/README.md)

Multiple independently moving domains in a single integral
evaluator also remain open. The published solver comparisons concern
fixed nonperiodic walls.

The archived polygon wall driver compares the delta+ wall quantities with a
separately executed reference and measures producer, search, integration,
sector and contact costs. The complete fixed C2 trajectory uses its own
downstream gate. Archived driver (`legacy/retired-drivers/scripts/bench/fluxbridge_polygon_wall.py` at tag `pre-cleanup-20261128`) · [Trajectory validation](../fluxbridge-delta-simulation.md)

## Interior polynomial fields

A fixed polygon accepts one physical polynomial over its entire material domain.
Pass a same-precision Warp array of shape `(2,)` as `origin` to
`PolynomialField`. Its coefficient layout is `(1, monomial_count, ...)` in
`monomials(2, degree)` order. P1 stores one, x minus origin x and y minus
origin y.
All loops share those coefficients, including holes. An outside domain extends
the same polynomial into the complement within each query's kernel support.

Use `FieldEvaluator.prepare_device(...).launch()` with C2, C4, C6 or cubic.
The action evaluates winding once per query and shares clipped edge primitives
between the requested moments. It contracts the field using query-centred
monomials and writes the outputs directly. There are no per-pair field moments
or global integration work rows. Same-layout coefficient updates reuse the
batch. Scalar, vector and tensor products use the canonical polynomial product
operations on one domain with identical physical origins.

P0 through P3 support ordinary kernel values, gradients and symmetric Hessians for
C2, C4, C6 and cubic. For a bundle, pass `differential=True` and
`hessian=True`. The result exposes interpolation, gradient, Hessian and
Laplacian with the ordinary field layouts. A planar vector field also exposes
divergence and curl. P2 and P3 have independent Cartesian area controls for
these kernels. The FP32 C6 gradient contraction uses lower-order value
moments and positive tangential line moments from shared clipped endpoints.
At `q=(2.125,1)`, `h=.375`, the same physical trace supplies the forward
and transpose on the constant and linear wall fields. The conditioned jet
contraction also covers the higher-degree forward cases. Derivatives above
cubic degree remain open. [C6 wall correction and resource measurements](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-field-c6-low-positive-trace-20261124/README.md)

For coefficient loads, prepare with `transpose=True` and pass loads,
nonnegative particle volumes and a caller-owned coefficient output to
`transpose_device(loads, volumes, out)`. It re-evaluates the physical basis in
the current domain and keeps only bounded block totals. The transpose is a
volume-weighted physical assembly into the original coefficient order.
The P0 through P2 gradient, Hessian and differential bundles support that same
transpose for C2, C4, C6 and cubic. Each coefficient receives the contracted
particle load times its volume and the integrated physical basis. For an
ordinary derivative of order `d` and a coefficient of polynomial degree `a`,
the basis integral has units `L^(a-d)`. Multiplying the coefficient load by
its original coefficient gives the same work as pairing the forward output
with the particle load and volume. [Derivative load controls and cost](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-field-derivative-loads-kernels-20261124/README.md)

The quadratic forward and transpose share the query-centred basis and the
original authored origin. Under Warp's default CUDA PTX configuration the
quadratic derivative transpose uses optimization level two, reducing the
compiler-local footprint to zero on the measured bundles for all four kernels.
An explicit optimization request keeps its selected compiler settings. All four
kernels support P3 derivative coefficient loads on fixed polygons. The CUDA
combined bundle evaluates the value/gradient and Hessian loads in two phases
using the same bounded coefficient block output. The prepared phase plans
belong to the field evaluator and are shared between resident and windowed
actions. Derivatives above cubic degree remain outside the published scope.
[Quadratic field and load controls](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-field-derivative-loads-p2-20261124/README.md)
· [Tuned CUDA replay](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-field-derivative-loads-p2-tuned-20261124/README.md)
· [C2 cubic-field load controls](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-field-p3-c2-20261125/README.md)
· [C4 cubic-field load controls](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-field-p3-c4-20261125/README.md)
· [C6 cubic-field load controls](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-field-p3-c6-20261125/README.md)
· [Cubic-spline cubic-field load controls](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-field-p3-cubic-20261125/README.md)

`FieldEvaluator.prepare_streamed_device(..., query_capacity=..., pair_capacity=...)`
uses the same fixed-domain contraction in reusable windows of the borrowed
particle grid. It supports values, ordinary derivative bundles and the
same coefficient loads. The query outputs retain their complete shapes.
Only the live window adjacency and its bounded coefficient totals are
retained. Changed typed queries and field controls are consumed by the next
action. CUDA graph replay consumes the same resident bindings.

Nonperiodic framed searches use the same resident or windowed field plan.
`search.local_queries_device` computes query positions in the current
geometry frame. The origin, coefficients, output components and derivative
axes all use that frame. The caller can rotate vectors and tensors through
the canonical frame actions. Updating a pose invalidates old results and
reuses the authored local edges and controls. Periodic C2, C4, C6, and cubic
spline accept the same constant physical field actions and coefficient loads
on compact bodies and authored spanning tiles. The constant coefficients
carry across images and the reduction uses the stored image shifts and
authored winding. Both precisions and bounded windows are available. At
4,194,304 queries and 35,648 physical edge pairs the complete spanning CUDA
action reached 6.745–8.031 million interactions/s FP32 and 1.816–2.393
million interactions/s FP64. All forward and coefficient-load stages use
zero compiler-local bytes per thread. At 262,144 queries and 9,152 pairs,
complete CPU rates ranged from 0.059 to 0.070 million interactions/s FP32
and 0.062 to 0.066 FP64. CPU timings include rebuilding sparse search and
the separate physical forward and coefficient reductions.
[Constant periodic field controls and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-p0-field-20261125/README.md)

Occupied compact bodies accept a physical affine field on one or two
periodic axes with all four kernels. The field origin and coefficients use the
source body's local frame. Each image carries those same local controls.
One support can reach several images. Each edge's moments enter the
source coefficient basis before reduction, so the field and its coefficient
loads use the same physical weights. The authored periodic image tests
cover value, gradient, symmetric Hessian, Laplacian, divergence and curl,
changed controls and support, and the physical adjoint work identity.
Spanning or exterior nonconstant fields require an authored continuation.

The C6 FP32 evaluator translates positive ordinary mass and first moments
into each image's source basis. It translates the boundary traces in that
same basis before applying integration by parts for kernel derivatives.
Standalone interpolation uses the positive moments directly. Independent
area and coefficient-work tests also cover the standalone x derivative and
mixed Hessian.

The cubic FP32 affine Hessian splits its outer line interval at zero when
needed. For signed endpoints $a,b$ with radii $r_a,r_b$, set
$R=(r_a+r_b)/2$ and $z=(b-a)/(2R)$. The radial log difference is
$2\operatorname{atanh}z$. Collecting its first two odd terms with the
polynomial part of the integral leaves a bounded remainder in $z^2$.
The edge diagnostics and clipped two-axis field fixture check the
individual edge contributions and the resulting nonzero Laplacian.

The compact P1 FP64 CUDA jet and coefficient load use separate
value/gradient and Hessian stages with one bounded coefficient partial
array. At 4,194,304 queries and 29,312 physical edge pairs, complete FP32/FP64
actions reached 6.178/1.614 million interactions/s for C2, 5.923/1.575
for C4, 5.286/1.391 for C6, and 5.053/1.167 for cubic spline. The selected stages
use zero compiler-local bytes per thread. Cubic spline uses the automatic PTX O2
compiler setting for its FP64 action. The fused C2 FP64 comparison reached
2.156 million interactions/s with 168 bytes per forward thread and 280
bytes per coefficient-load thread. At 262,144 CPU queries and 7,424 pairs,
complete FP32/FP64 rates were 0.057/0.053 million interactions/s for C2,
0.054/0.052 for C4, 0.054/0.047 for C6, and 0.048/0.051 for cubic spline,
including the sparse search and both actions.
[Compact affine field controls and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-compact-p1-field-20261125/README.md)
· [C6 affine controls and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-compact-c6-affine-20261126/README.md)

C2 compact occupied domains also support quadratic fields. The same
physical source origin applies to all six coefficients and to the forward
and coefficient-load weights in each image. The jet uses two bounded
derivative stages on CUDA. At 4,194,304 queries and 29,312 pairs the complete
FP32/FP64 rate is 4.293/0.989 million interactions/s. The FP64 throughput
reflects the weighted finite contractions in the forward (4.136 million
interactions/s) and coefficient phases (1.727 million interactions/s) as
well as search. The selected automatic PTX compilation uses zero
compiler-local bytes in all stages. The default FP64 compiler comparison
used 184 and 256 local bytes per forward thread, and a five-stage forward
comparison reached 0.919 million interactions/s with one 8-byte stage.
At 262,144 CPU queries and 7,424 pairs, the complete FP32/FP64 rates were
0.033/0.031 million interactions/s.
[Compact quadratic field controls and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-compact-p2-field-20261125/README.md)

Compact occupied periodic C2 fields also support cubic coefficients. The
FP32 jet translates positive kernel and slope traces to the source basis
before applying polynomial integration by parts. The same weights assemble
the coefficient loads. The independent one- and two-axis checks include
changes to support and controls, resident windows, and standalone value,
x derivative and mixed Hessian actions.

At 4,194,304 queries and 29,312 pairs, the complete CUDA FP32/FP64 rates
were 3.226/0.505 million interactions/s. FP32 uses two stages with zero
compiler-local bytes. FP64 uses four stages to remove forward spills and
reduce maximum compiler-local allocation in the coefficient loads from
376 to 104 bytes per thread. Its two-stage comparison reached 0.651
million interactions/s with those spills. Splitting each derivative
reduced the maximum to 72 bytes and reached 0.397 million interactions/s.
The measured FP64 forward and coefficient rates of 1.932 and 0.769 million
interactions/s include repeated finite contractions. All variants retain
zero pair/work bytes. The selected path reuses the same bounded coefficient
partials across stages. At 262,144 CPU queries and 7,424 pairs, the complete
FP32/FP64 rates were 0.025/0.015 million interactions/s.
[Compact cubic C2 field controls and scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-compact-c2-cubic-field-20261126/README.md)

In the original value benchmark with 4,194,304 particles, only 24,576 query-edge
pairs lie in the boundary search band. In FP32/FP64 the CUDA affine field took
0.164/0.966 ms on prepared adjacency, compared with 0.182/0.941 ms for its
three raw moments. With the particle hash and boundary search rebuilt each
time, the field takes 2.533/3.769 ms. At 65,536 particles the corresponding
Warp CPU field takes 3.976/4.685 ms prepared and 13.246/14.256 ms complete.
The independent area tests reach a worst scaled error of 4.45e-7 FP32 and
4.60e-15 FP64 across the two devices.
[Benchmark and source receipts](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-interior-fields-20261123/README.md)

### Individual first derivatives

Use `FieldEvaluator(field, derivative=(0,), ...)` for x or `derivative=(1,)`
for y. For the physical field `F(s)=F(q)+a·(s−q)`, each component gives
`F(q) ∫Ω ∂qⱼW + Σₖ aₖ ∫Ω (s−q)ₖ ∂qⱼW`. Its units are field units per length.
On full support this equals `aⱼ`. At a flat wall, integration by parts gives
an independent check using area mass and line integrals:

    ∫Ω F ∂qⱼW = aⱼ ∫Ω W − ∮∂Ω nⱼ F W dℓ.

The frozen independent triangle-area controls cover both derivatives for all
four kernels. Separate C2 checks cover P0 and P1 fields on full, half and empty
support, and the complementary solid. A filled-square sweep checks every
wall and corner query against the formula above using independent positive
area and line quadrature in the validation driver.

At query `(0.999755859375, 0.501220703125)`, support `2.6/2048`, the older
FP32 translation multiplied by a large wall gradient before combining field
coefficients. It returned `−0.06494140625` for an independent reference of
`−0.06491545329`, scaled error `2.44e−5`. Factoring out the common zeroth
moment gives `−0.06491541862` in the CPU regression. Maximum wall/corner
errors across measured CPU/CUDA sizes and axes are below `4.2e−7` in FP32
and `3.8e−15` in FP64.

| Device and workload | Precision | x / y action ms | x / y complete ms | x / y live edge M pairs/s |
|---|---|---:|---:|---:|
| CPU, 65,536 queries, 3,072 pairs | FP32 | 4.090 / 4.091 | 12.996 / 13.230 | 0.751 / 0.751 |
| CPU, 65,536 queries, 3,072 pairs | FP64 | 4.745 / 4.783 | 13.776 / 13.842 | 0.647 / 0.642 |
| CUDA, 4,194,304 queries, 24,576 pairs | FP32 | 0.168 / 0.168 | 2.526 / 2.531 | 146.26 / 146.01 |
| CUDA, 4,194,304 queries, 24,576 pairs | FP64 | 1.008 / 1.009 | 3.759 / 3.767 | 24.37 / 24.35 |

The action writes every query and classifies it against all four sides.
Only queries whose supports intersect a wall contribute live edge pairs.
This explains the low CPU rate per edge pair and the difference from its
13.7–16.0 million output queries/s. At the largest CUDA size the common
geometry and field batch uses 221.52 MB FP32 or 325.07 MB FP64, including
query/search/output buffers. The measured derivative reused the edge and work
buffers of the raw moments. The warmed derivative used seven launches in the
CPU execution audit and passed allocation-blocked CPU/CUDA tests. Its query
contraction reported zero CUDA
thread-local bytes in both precisions. Complete times include rebuilding the
Core particle hash and edge adjacency.
[Full scale sweep, source, range checks and receipts](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-interior-gradients-20261123/README.md)

### Affine Hessian traces

For an affine field with slope `a`, integration by parts gives

`H_ij = ∫_∂Ω n_i F ∂_j W − a_i ∫_∂Ω n_j W`.

On an edge, write the normalized offset as `r = s t + c n` with oriented
tangent `t` and outward normal `n`. The zeroth and tangential first
gradient moments share the edge endpoints and the integral of `W`.

- `∫ grad W ds = t [W] + n c ∫ W'/|r| ds`.
- `∫ s grad W ds = t ([s W] − ∫ W ds) + n c [W]`.

The C6 FP32 contraction keeps `W'/|r|` factored and shares it between
the tensor components. The cubic FP32 trace splits at its radial knot.
Its outer chart collects the first odd powers of the elementary logarithm
before evaluating near-tangent endpoint differences. The traces feed the same
query-centred field contraction with zero retained edge moments.
[Independent oracles and source receipts](../../../warpSPHDevelopment/curvatureBoundaries/results/contact-polygon-primal-20261123/README.md)

## Constant point material

A nonperiodic polygon accepts one same-precision resistance tensor
`D` of shape `(1,1,2,2)` and one skeleton velocity `u_s` of shape
`(1,1,2)`. Construct `ResistanceMaterial(..., velocity_degree=0)`, then
prepare the usual `MaterialEvaluator` with one of the four ordinary kernels.
The device guards require finite `D`, positive-semidefinite symmetric
resistance and finite skeleton controls. The same controls cover the signed
domain, including its holes or complement. Same-layout control updates
invalidate earlier results.

For a particle at `q` with velocity `u` and mass `m`, write
`lambda = ∫ W dA` and `mu = ∫ (x−q) W dA`. The point action computes
`F = −m lambda D(u−u_s)`, dissipated power `−F·(u−u_s)` and the domain
reaction `−Σ F`. The compact action writes `A = lambda D` and
`b = lambda D u_s`. The body action consumes an owning body index in a typed
`(1,)` int32 array. The torque call consumes the current particle velocities
and masses and refreshes the point action with those inputs.
The distributed torque about its supplied centre `c` is
`m [mu + (q−c) lambda] × D(u−u_s)` summed over particles. The body action
shares the three local moments between point traction, power and distributed
torque. Its bounded reduction retains no per-pair buffers. It assigns zero
to every unowned body.

For a rigid frame, queries, point velocities, resistance, skeleton controls
and compact A/b use local coordinates. The body-load action accepts a world
centre, projects its lever into the local frame and returns world force and
torque about that centre. An updated frame invalidates previous results.
A moving frame retains one constant skeleton velocity per domain. A
position-dependent skeleton velocity requires a higher-order material.

The prepared material stream supports the same point work, reactions and
body loads. It uses bounded reusable query windows and a scalar compensated
sum of their torques. Compact A/b are separate resident actions. Supplied
affine polygon reactions require a caller-authored position-reproducing
basis. The current fixed-wall solver square supplies its boundary edges
without these reaction degrees of freedom. Affine and higher-order polygon
materials remain open.

All four kernels support the same periodic constant point material,
compact A/b, and body force in FP32 and FP64. Distributed torque uses the
authored source tile's lever arm. A compact occupied polygon translates each
contributing image's force moment by that image's shift. A spanning polygon folds the
query into the source tile and corrects the torque by the adjacent clipped
mass times its signed period. Its correction includes the paired cut rows in
the closed virtual tile and uses the existing bounded body partials. Spanning
interior and exterior domains support torque, including supports crossing
the cut without physical edge candidates. A compact exterior domain requires
an authored source tile to define its torque.

The exact same authored C2 source tile and typed particle/material inputs
give polygon and triangle force, power and torque within scaled
`1.919e-7` FP32 and `3.67e-16` FP64 on CPU, including after moving its cut.
The spanning CUDA comparison measured 6.281/2.258 million interactions/s for
complete FP32/FP64 actions at 4,194,304 queries and 24,640 physical edge
pairs. The torque action alone measured 18.013/3.550 million interactions/s.
The base torque stage used zero compiler-local bytes, and the cut correction
used 24/48 bytes per thread. Neither stage retains pair workspace. At
262,144 CPU queries and 6,208 pairs the complete FP32/FP64 action measured
0.075/0.073 million interactions/s, with 0.236/0.248 for the prepared torque.
The CPU complete path includes rebuilding the sparse search and evaluating
point work and the bounded body reduction.
[C2 source-pinned measurements](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-point-torque-20261125/).

The C4 polygon and exact triangle encoding of the same authored tile give
force, power and body loads within scaled `1.616e-7` FP32 and `6.614e-15`
FP64 on CPU across the original and moved cuts. At 4,194,304 CUDA queries,
the complete FP32/FP64 rates were 6.213/2.083 million interactions/s for the
spanning tile with 24,640 pairs and 3.526/1.449 for the compact body with
12,416 pairs. The compact stages use zero compiler-local bytes. The
spanning cut correction uses 24/48 bytes per thread, and its other stages
use zero. Both layouts retain zero pair/work bytes. At 262,144 CPU queries
the spanning action reached 0.072/0.071 million interactions/s with 6,208
pairs. The compact action reached 0.050/0.047 with 3,200 pairs. These
complete rates include rebuilding search, evaluating point work and
reducing the body loads.
[C4 source-pinned measurements](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-c4-material-20261126/README.md).

The C6 and cubic spline polygon and triangle encodings of the identical
authored source tile agree on CPU across the original and moved cuts.
The maximum scaled force, power and body-load differences are
`2.944e-7` FP32 and `4.517e-14` FP64 for C6 and
`2.382e-7` FP32 and `4.075e-16` FP64 for cubic spline.

The complete rates below are million live query-edge interactions/s. The
CPU endpoint uses 262,144 queries with 6,208 spanning or 3,200 compact
pairs. CUDA uses 4,194,304 queries with 24,640 spanning or 12,416 compact pairs.

| Kernel | Layout | CPU FP32/FP64 | CUDA FP32/FP64 |
| --- | --- | ---: | ---: |
| C6 | Spanning | 0.070/0.071 | 6.048/2.188 |
| C6 | Compact | 0.051/0.048 | 3.263/1.313 |
| Cubic spline | Spanning | 0.070/0.070 | 4.611/1.461 |
| Cubic spline | Compact | 0.052/0.048 | 3.159/1.034 |

The CPU complete action includes rebuilding sparse search, point work
and body reduction. Compact and spanning base CUDA stages use zero
compiler-local bytes per thread. The spanning cut correction uses 24/48
FP32/FP64 bytes per thread for both kernels. Both layouts retain zero
pair/work bytes.
[C6 and cubic source-pinned measurements](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-c6-cubic-material-20261126/README.md).

## Periodic C2 viscosity

For a compact obstacle or a one-axis spanning wall with authored cuts, the raw
C2 evaluator reduces six regularized Morris moments (Cartesian degree 0–2) or
twelve projected viscosity moments (degree 2–4) directly into the query output.
Each edge uses its own image displacement. The interior winding or complement
supplies the full-support contribution. The standalone actions also accept
caller-owned edge outputs via `integrate_into`. Solver mixtures that include the
unweighted W⁵ gradient use query outputs. Both forms retain zero numerical pair
or workspace bytes by default. For standalone viscosity on CUDA, if the edge
candidate capacity is at most one eighth of the query count, a light kernel
fills rows without edges. The first existing CSR pair owns the analytic
contraction for each remaining row. Both launches write directly to the output. The regression exercises changes to queries,
support and cuts on occupied and complement domains.
Complete rates include hash refresh, search and query outputs. The largest
spanning-wall panels use 65,536 CPU queries (4,736 live edge pairs) and
4,194,304 CUDA queries (35,648 live pairs). CPU and CUDA rates below are
millions of live query–edge interactions per second.

| C2 action | CPU FP32 | CPU FP64 | CUDA FP32 | CUDA FP64 |
|---|---:|---:|---:|---:|
| Six Morris moments | 0.229 | 0.211 | 12.46 | 6.03 |
| Morris with 14 solver columns | 0.123 | 0.114 | 7.72 | 2.27 |
| Twelve projected moments | 0.179 | 0.170 | 10.96 | 5.31 |
| Projected with 14 solver columns | 0.107 | 0.102 | 7.11 | 2.39 |

At the largest CUDA size, the old standalone per-edge Morris action reached
12.53/6.25 M/s (FP32/FP64), and projected viscosity reached 11.08/5.45 M/s.
Their retained numerical arrays took 2.25/4.50 MiB and 4.50/9.01 MiB,
respectively. The mixed periodic shifting and viscosity requests were previously
unavailable. The CPU results include serial analytic edge contractions and
query-wide output writes. CPU multicore tuning remains in the native phase.
[Periodic viscosity regression](../../tests/fluxbridge/test_periodic_polygon_viscosity.py) · [Accuracy, storage and throughput](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-bounded-periodic-c2-viscosity-20261126/sparse-release/README.md)

## Periodic polygon tiles

Use a framed periodic search for directed polygons. A compact polygon keeps
each rotated vertex strictly within half a period of its frame origin on every
enabled axis. For a spanning polygon, pass
`Geometry.polygon(edges, periodic_seams=pairs)` with an int32 table of paired
edge rows. Close and orient the source tile before pairing. Each pair matches
one segment on the opposite cut with reversed direction. The cut axis must
align to the search's single periodic axis of the same length. Preparation
checks closure, pair ownership, matching endpoints and source tile bounds.

Search excludes paired cut edges from physical integral candidates. A folded
query uses the closed source tile's winding. At an exact cut, angular winding
from both incident copies supplies the limiting occupancy. Sectors sum the
clipped area of the source tile and an adjacent tile when the support reaches
the cut. The same integral and sector rules apply to an outside domain by
taking the complement after the image sum. Contact searches the physical
edges of adjacent images even beyond the kernel's integral adjacency.

Periodic C2, C4, C6 and cubic raw evaluations accept unweighted W^5 scalars,
gradients and symmetric Hessians. Each component can share the output with
the documented ordinary shifting columns. Only the scalar has a powered
full-support term, which uses the same closed-chart occupancy as ordinary
periodic evaluation for a spanning tile. A compact body uses its
nearest-centre coordinates and the ordinary local winding. Every physical
edge flux uses the existing image shifts. The known cut axis selects scalar
components so the comparison and fold stay in registers. Moving the authored
cut across an unchanged wall preserves the powered jets and their mixtures.

The periodic first-weight requests use the physical offset
(y=x-q) in each selected image and differentiate the radial kernel.
Writing (f=W^5) and taking (i,j,a) as Cartesian axes, two
integrations by parts give a symmetric edge trace,
[
int_Omega y_a,partial_{q_iq_j}f,dA =
rac12int_{partialOmega}
left[n_i(y_apartial_{x_j}f-delta_{aj}f)
+n_j(y_apartial_{x_i}f-delta_{ai}f)
ight],ds.
]
For an edge with local coordinates (y=c n+s t), define
(F=int f,ds) and (G=int(-f'/r),ds).
The normal, mixed and tangential entries of the line tensor are
(-c^2G-F), (c[f]) and ([sf]-2F).
The whole-support first-weight Hessian vanishes. The compact exterior
trace groups its common endpoint terms before rotating the Cartesian
diagonals and uses the physical half-radius deficit where needed.

For gradients let (Q(r)=int_r^1 u f(u),du) in unit-support
coordinates. The compact edge flux of the (a,i) component is
(-c,y_a y_i(f/r^2+2Q/r^4)). The full diagonal is the powered
scalar mass times the authored occupancy. The edge sums use that same
winding to recover a small exterior phase directly. The cubic
calculation splits its radial primitives at (r=1/2). The
Wendland exterior terms split on a restricted half-radius polynomial
and group endpoint factors in the requested Cartesian components.
The corrections use query-local state and the result columns.

The public periodic first-weight derivative and mixed bundles cover C2, C4,
C6 and cubic in both precisions. The constant C2 field uses the same periodic
charts. Nonconstant field and material actions require the corresponding
authored image contract.
[Periodic gradient and shifting controls](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-powered-20261124/README.md)
· [Periodic scalar and Hessian controls](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-jet-20261124/README.md)
· [C2/C4 periodic mixed and cut-axis controls](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-powered-c2c4-20261124/README.md)
· [Scalar-axis mixed scaling](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-scalar-axis-20261124/README.md)
· [First-weight periodic derivative controls](../../../warpSPHDevelopment/curvatureBoundaries/results/polygon-periodic-weighted-derivatives-20261125/README.md)
· [Frame and hit conventions](../fluxbridge-frames.md#spanning-triangle-tiles-across-one-periodic-axis)
