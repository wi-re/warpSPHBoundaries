# Finite-edge moments without the footpoint expansion

This is the derivation behind an **ordinary FP32/FP64 Warp prototype**. It
repairs the original oriented fixture but fails the rotated thin triangle; it
is rejected as a complete repair, not adopted by the canonical evaluator. See the
[accuracy, throughput and qualification report](../../../warpSPHDevelopment/curvatureBoundaries/results/repository-cleanup-20261118/docs/fluxbridge-triangle-conditioning.md).
It retains the original W2 kernel, polynomial fields, material laws and units.
No quadrature, fitted profile or widened arithmetic enters the device prototype.

## The actual loss of information

The existing edge coordinate is `x=o+s*t`: `o` is the perpendicular footpoint
from the query and `t` the edge tangent. Expanding `x^alpha` into powers of `s`
is exact, but its terms can be much larger than the physical polynomial.

For the existing triangle `(0,0), (1,0), (.2,.03)` and centroid query, the short
edge has transverse endpoints about `.02` and `-.01`. The footpoint expansion
reconstructs them by subtracting a tangential term from an offset about `.049`.
At degree nine, its weighted contraction has cancellation factor 13,419,648.
Rounding coefficients or primitive values before that subtraction destroys
information; improving only the final sum cannot recover it.

This is an intermediate representation problem. Independently computed analytic
moments rounded to FP32 let the unchanged physical FP32 consumers pass. It does
not establish a need for FP64 geometry, paired arithmetic or different materials.

## Centre the polynomial on the finite edge

Let `p,q` be query-relative endpoints divided by support `h`. Write

```
x(t) = m + v*t,  -1 <= t <= 1
m = (p+q)/2,  v = (q-p)/2
Q(t) = |x(t)|² = A*t²+B*t+C
A = v.v,  B = 2*m.v,  C = m.m
mu_j(n) = integral[-1,1] P_j(t)*Q(t)^(n/2) dt
```

`P_j` is a Legendre polynomial on this actual interval. Its normalization and
orthogonality are the standard ones in [DLMF §18.3](https://dlmf.nist.gov/18.3).
Multiplying a polynomial by one Cartesian coordinate updates its coefficients
using `t*P_j=((j+1)*P_(j+1)+j*P_(j-1))/(2*j+1)`. Only `d+1` coefficients are
needed for a monomial of maximum degree `d`; all radial consumers reuse them.
The prototype updates in descending order with one saved old higher coefficient.

The even W2 powers `1,Q,Q²` have finite Legendre expansions through degree four.
Only the odd powers `r³,r⁵` need a non-polynomial moment sequence. Each sequence
is computed once per eligible edge and shared across every requested monomial.
There is no per-monomial logarithm or separately fitted integral profile.

## A finite band recurrence, with the stable normalization

For `i>=1`, use `B_i=(P_(i+1)-P_(i-1))/(2*i+1)`, whose derivative is `P_i`
and which vanishes at both endpoints. Integrating the derivative of
`B_i*Q^(n/2+1)` gives the exact identity

```
integral [ Q*P_i + (n/2+1)*Q'*(P_(i+1)-P_(i-1))/(2*i+1) ] Q^(n/2) dt = 0.
```

Thus each row contains only five moments:

| Moment | Coefficient |
|---|---|
| `mu_(i-2)` | `A*(i-1)*(i-n-2)/((2*i-1)*(2*i+1))` |
| `mu_(i-1)` | `B*(2*i-n-2)/(2*(2*i+1))` |
| `mu_i` | `C+A*(2*i*(i+1)-n-3)/((2*i-1)*(2*i+3))` |
| `mu_(i+1)` | `B*(2*i+n+4)/(2*(2*i+1))` |
| `mu_(i+2)` | `A*(i+2)*(i+n+3)/((2*i+1)*(2*i+3))` |

The first term is absent for `i=1`. Compute `mu_0` from the elementary radial
primitive and select the solution whose high-order moments decay. The prototype
uses rows 1–20, closes at `mu_21=mu_22=0`, and performs finite band elimination
and backward substitution. It retains only the requested `mu_0..mu_d` afterward.
The closure error is bounded below; zero is not assumed to be an exact tail.

Prescribing both low-order seeds and marching outward excites a growing unwanted
solution. On the problematic edge the degree-20 FP32 system with both seeds has
row-normalized matrix condition number about `1.3e10` for `r⁵`; the decaying closure with only the mean
fixed has row-normalized matrix condition number `4.47`. This follows the established backward/minimal
solution principle in [DLMF §3.6](https://dlmf.nist.gov/3.6), rather than treating
an analytic recurrence as automatically stable.

The endpoint preparation is also shared. Compute both radii, a stable radius
difference and **one logarithm of an endpoint ratio**, then obtain the `r³,r⁵`
means by the finite elementary primitive recurrence. Endpoint power differences
are factored using `a^k-b^k=(a-b)*sum(a^(k-1-j)*b^j)`. This avoids subtracting
nearly equal endpoint primitives just to construct the normalization.

## Bound the closure and retain existing radial conditioning

The dispatch predicate is

```
|p|² < 1/4 and |q|² < 1/4 and 5*(p.q) > |p|²+|q|².
```

The last inequality implies `C/A>7/3`, so both complex roots of `Q` lie outside
the disk of radius `sqrt(7/3)>3/2`. This is an internal formula domain, not a
mesh aspect-ratio restriction. Ineligible edges continue through the existing
analytic evaluator. The first two inequalities retain its existing `r<1/2`
power chart; shifted and cap-conditioned profiles are not replaced.

For a zero-free disk radius `R>1`, set `rho=R+sqrt(R²-1)` and
`M=(C+|B|*R+A*R²)^(n/2)`. Cauchy's coefficient bound on the corresponding
Bernstein ellipse, followed by Legendre orthogonality, gives

```
|mu_j| <= 4*M*rho^(-j)/(1-rho^(-1)).
```

If `L_K` is the retained band matrix and `T_K` its two omitted columns, then
the truncation error is exactly `L_K^-1*T_K*(mu_(K+1),mu_(K+2))`, up to sign.
Apply absolute values to this expression and the preceding tail bound.
`tail_bound.py` evaluates this independently of the quadrature oracle. Across
the established 32-particle thin workload, the evaluated relative tail bound
for the ninth transverse monomial is at most `4.85e-12` with `K=20`.
This bounds truncation, **not floating-point rounding**; independent physical
checks remain necessary. A uniform total-error qualification over the entire
dispatch domain has not been completed.

For W2's Euler flux `F_d(r)=sum(c_n*r^n/(d+n+2))`, the separated-power
conditioning factor is bounded by `23.665` on `r<=1/2`, `d<=9`. The numerator
`sum(|c_n|*r^n/(d+n+2))` increases with radius and `F_d` decreases, so its maximum
is at `1/2`; the degree bounds are evaluated with exact static fractions.
It reaches roughly 14,000 near `r=1` at degree nine. Retaining the existing
shifted/cap chart is therefore necessary, not an optional performance heuristic.

## Put the edge contribution back into the shared action

For monomial degree `d`, Euler's identity uses coefficients `c_n/(n+d+2)`.
Contract the interval polynomial with the shared radial moments, multiply by
the oriented edge determinant, and sum into the existing raw moment buffer.
The unit-interval integral is half the `[-1,1]` integral. Coordinates remain
normalized by `h`; the existing material consumer still applies physical units.

The prototype's ordinary kernel omits eligible edges. One separate kernel adds
their interval contributions into that same bounded buffer before the existing
translation and field/material contraction. No edge is evaluated twice and no
new persistent workspace or numerical table is retained. This isolates solver
register lifetimes from the common kernel. Polynomial coefficients are consumed
one monomial at a time; the measured implementation has zero local-memory traffic.

The device experiment currently covers direct W2 point/affine P3 triangle
materials. Expanded/general field consumers, other profiles and later geometries
are not implemented by this experiment. Native and AD remain deferred.

## Why this alone does not repair a rotated thin element

The historical rotated fixture is a well-shaped triangle. Rotating the actual
33:1 triangle exposes a separate failure in the Cartesian moment-to-material
conversion, even with independently accurate raw moments rounded to FP32.
The [report](../../../warpSPHDevelopment/curvatureBoundaries/results/repository-cleanup-20261118/docs/fluxbridge-triangle-conditioning.md) records the catastrophic
errors. The interval kernel is therefore rejected as a complete repair.

Exact Fraction coefficients on the selected FP32 inputs give a rotated point
power contraction cancellation factor of **5.739e10** in Cartesian powers,
versus **20.489** in reference-centred barycentric powers. The reference
polynomial integral agrees with the independent physical oracle within 1e-11.

A better shared quantity is a moment in the element's existing reference basis.
Let `lambda_1,lambda_2` be its barycentric coordinates, `q` the query, and set

```
xi(x)  = lambda_1(x)-lambda_1(q)
eta(x) = lambda_2(x)-lambda_2(q)
x-q = (v1-v0)*xi + (v2-v0)*eta.
```

These increments are linear homogeneous functions of physical `x-q`.
Consequently `xi^a*eta^b` has the same Euler degree `d=a+b` as a Cartesian
monomial: the existing radial weight `F_d` and oriented physical edge flux still
apply. On an actual edge, endpoint barycentric values are exactly vertex
coordinates (zero or one); evaluating the polynomial there avoids constructing
large inverse-geometry Cartesian coefficients. The radial geometry remains the
physical `Q(t)`. The finite-interval radial sequences can be reused unchanged
where their formula domain applies. Other edges/arcs still require an analytic
implementation; this identity does not qualify them automatically.

Translate moments only by bounded reference-coordinate offsets, for example
from query barycentrics to the reference centre `(1/3,1/3)`. Resistance,
skeleton and test polynomials already use this basis. For affine particle
velocity, map its linear part using the two physical element edge vectors;
map the resulting gradient load back with those same vectors. Nodal reactions
stay in the original test basis. No high-degree Cartesian expansion is needed
for these material actions. The number of degree-nine 2D monomials remains 55.
This does not justify retaining a second full moment pack per interaction.

## Separate finite forward chart for the single ninth moment

The later [scalar experiment](../../../warpSPHDevelopment/curvatureBoundaries/results/repository-cleanup-20261118/docs/fluxbridge-single-moment.md) keeps the
short-edge minimal-solution chart above, but tests a different evaluation on
long edges with `A>0, C<=A`. This condition places the perpendicular projection
inside the finite segment (`|B|<=2*A`). The roots of `Q` have modulus at most
one; the outside-disk argument for the short-edge backward chart does not apply.
The predicate is an experimental formula domain, not a qualification of all
inputs in that domain.

Use the exact elementary means already computed from the shared endpoint
radii and logarithm. Write `r0=sqrt(Q(-1))`, `r1=sqrt(Q(1))`, and
`D_k=r1^k-r0^k`, evaluated as a factored difference. Integrating derivatives
of `Q^(n/2+1)` and `t*Q^(n/2+1)` gives three analytic Legendre seeds:

```text
mu_0(n) = elementary integral of Q^(n/2)
mu_1(n) = (2*D_(n+2)/(n+2) - B*mu_0(n))/(2*A)
mu_2(n) = 3/(2*(n+3)*A) * (
    r1^(n+2)+r0^(n+2)
    - ((n+3)*A/3+C)*mu_0(n) - (n+4)*B*mu_1(n)/2)
```

`mu_2` here multiplies the Legendre polynomial `(3*t²-1)/2`; it is not
the monomial `t²` moment. Divide the five-term identity's coefficients by
`A`, then solve each row for `mu_(i+2)`, for `i=1..7`. For `n=3,5` its leading
coefficient is nonzero and consists of fixed rational factors. This computes
exactly the requested degrees through nine, with **no tail closure or
convergence iteration on this branch**. Four successive moment values suffice;
consume each value directly into the requested scalar contraction. The two
odd radial powers share their endpoint preparation; even powers remain finite
polynomial contractions. The existing 20-row short-edge branch is unchanged.

This avoids the footpoint polynomial expansion on the other two edges of the
established thin/rotated fixtures. Finite algebra does not itself prove stable
floating-point evaluation throughout the new predicate. The scalar report
records independent area/edge checks and selected-type CUDA resource/cost
measurements before any production adoption. It does not extend this chart to
clipped supports, other radial profiles or material actions.

The same predicate implies `sl<=0<=su` for tangent coordinates. A measured
alternate seed preparation writes
`I1=(su*r1-sl*r0+c²*log((r0-sl)*(r1+su)/c²))/2`, then obtains `I3,I5` by the
finite elementary primitive recurrence using the corresponding additive
endpoint powers. Set the logarithmic contribution to zero when `c²=0`.
This removes a subtraction in primitive preparation but does not consistently
improve the interior-query rounding errors. It is not retained in the live
benchmark; exact source and measurements are preserved with the scalar report.

The independent `reference_basis_diagnostic.py` uses area quadrature **only as
an oracle** to supply these moments, rounds them to the selected type, and
performs ordinary selected-type polynomial contractions. Original and rotated
thin point/affine outputs pass: maximum FP32 error `7.28e-8`, FP64 `4.02e-15`.
This demonstrates that the representation can preserve the physical answer;
it is not a device implementation, production integration or performance claim.
The subsequent [Bernstein candidate](fluxbridge-bernstein-material.md) implements
analytic device integration and contractions, but is rejected for production
replacement because of cost and remaining CPU W6 failures. Geometry/conditioning
guards, clipped support, other profiles and consumers cannot be inferred from the
host-only diagnostic itself.

## Adopted material extension

The [current material implementation](../fluxbridge-direct-material.md) extends
these finite-edge sequences to all requested moments through degree nine and to
all four existing kernel profiles. W2/W4/W6 require two/two/three nonzero odd
radial families respectively: r³/r⁵, r⁵/r⁷ and r⁷/r⁹/r¹¹. Lower scalar
recurrence seeds are shared; zero profile coefficients need no full moment
family. Cubic selects this
formula only inside its half-support inner piece. Endpoint geometry is shared
before the finite radial and polynomial contractions. The fixed twenty-row
short-edge elimination remains a bounded analytic closure, not a numerical
integration rule; fixture accuracy does not supply a uniform error bound for
its entire predicate domain.

Material moments use query-relative barycentric increments, then the existing
contractions translate in place into centred reference coordinates. The affine
velocity and gradient load use the original physical edge vectors. No rotated
or rescaled physical kernel is substituted. FP64 uses per-thread shared lanes
for live radial values; CPU uses the same selected-type formulas. The production
producer separates classification/general integration from finite integration
for degree greater than three, avoiding the finite branch's register footprint
on the general clipped path. Every active interaction integrates once.

The earlier suggestion that all reference translations are bounded needs a
qualification: exterior query barycentrics need not be bounded by the element.
The current thin-exterior diagnostic can select the finite branch and still
fail after this translation. Thin clipped diagnostics remain unqualified. The cubic correction below
repairs the reported full-support knot-crossing cases. Interior fixture passes do not establish a general
thin-mesh repair or a whole-domain raw-moment relative-error bound. No precision
promotion, paired arithmetic or tolerance change is used to hide these failures.

## Cubic knot crossings without Cartesian material moments

The subsequent cubic repair is internal to the same material producer. Its
geometric branch requires the triangle vertices to lie inside the full support;
it handles crossing the half-support knot, including the existing thin exterior
query. Outer-support clipping retains the general producer and its recorded
conditioning failures. There is no aspect-ratio selector or precision exception.

The old path first produced Cartesian moments. For the unrotated thin fixture,
the FP32 y⁹ moment was 1.394e-11 instead of 9.515e-20. The inverse material map
then magnified that error. Accurate Cartesian moments rounded to FP32 still
failed after rotating the element: the downstream scaled error was 180.3.
Accurate reference-coordinate moments reduced it to 5.20e-8. These are separate
oracle-injection diagnostics, not runtime integration or support modes.

For moment degree N, retain homogeneous Bernstein moments
`M_alpha = integral B_alpha^N(lambda) W dA`, with `|alpha|=N` (55 at N=9).
The Euler antiderivative along the ray from q uses

```
G_N,k(r) = sum_n c_n r^n Beta(n+k+2, N-k+1),  0 <= k <= N.
```

The Beta factors and radial coefficients are exact rational compilation data.
No geometry/material products or integral profiles are sampled or fitted.
Each edge/radius prepares elementary radial seeds once; the existing finite
Legendre recurrences share them across every G and edge polynomial. Edge
barycentrics stay on their original element edge. Sparse binomial transport
then accumulates the requested Bernstein moments, rather than expanding the
material in inverse physical element dimensions.

Circular closure partitions each support circle at its actual edge crossings
and quadrant boundaries. A midpoint half-plane test selects only arcs inside
the triangle. Each selected arc spans at most pi/2. This avoids the earlier
reference prototype's large outside arcs and their cancelling material powers.
Its shifted half-angle chart has `z = sin(width/4)^2 <= sin(pi/8)^2 < .147`.
The shared elementary seed is

```
H_j(z) = integral_0^1 u^(2j)/sqrt(1-z*u^2) du
       = sum_m choose(2m,m)/4^m * z^m/(2j+2m+1).
```

Twelve FP32 or twenty-four FP64 precompiled Horner terms evaluate this seed
once per j/arc, shared by all output moments. The omitted positive tail is at
most `z^count / ((2j+2count+1)*(1-z))`. This is a bounded elementary-function
evaluation, not area/boundary quadrature, profile preparation or adaptive
special-function iteration. The bound covers the seed truncation; measured
floating-point contraction accuracy remains an independent requirement.

Degree reduction reuses the same 55-value cache:

```
M_beta^(k-1) = sum_i (beta_i+1)/k * M_(beta+e_i)^k.
```

At each degree, the row with beta0=0 yields all raw lambda1/lambda2 moments
after division by its exact binomial factor. The existing material contraction
centres those coordinates with the fixed shift -1/3, rather than translating
from exterior query barycentrics. Physical affine displacement still uses q
and the original edge vectors. A/b consumes the raw reference moments directly.
No dense conversion table, prepared material products or changed units result.

Circular radial closure factors are collected exactly at compilation:

```
C_(block,k) = sum_n c_n R^(n+2) Beta(n+k+2,N-k+1).
```

For a factored cubic radial piece this also follows from integrating
`t^(k+1) (1-t)^(N-k+3)`, giving `Beta(k+2,N-k+4)`. The stored constants are
rounded once into the selected type. There are twenty at degree nine; they
are static literals shared by every interaction, not prepared per-pair data.
Summing four separately rounded coefficients at runtime had produced
0.001141719520 instead of 0.001141715446 for one FP32 factor. The resulting
standalone CUDA exterior error was 1.064e-5. Exact symbolic collection removes
that cancellation without precision conversion or extra runtime buffers.

Packed Pascal lookup and explicit FMA variants did not fix that pre-existing
standalone exterior failure. A four-shear centred conversion passed CUDA but
failed CPU exterior power at 1.516e-5. None is adopted. Their exact sources and
failed receipts are archived. The final exact-factor formulation passes the
reported full-support cases on both devices with the same implementation and
unchanged budgets.

The Bernstein accumulator and its summation residual reuse 110 columns of the
existing degree-nine cubic general tile. They die before the contraction.
One 55-value per-thread shared cache is reused for edge work, angular work and
degree reduction; shared radial lanes have the same bounded lifetime as before.
The reference producer uses a separate 64-thread kernel, so its resource demand
does not enter the general or inner-piece producer's register allocation. No
per-capacity allocation or additional full-batch moment pack is introduced.
The [material report](../fluxbridge-direct-material.md) records current accuracy,
complete-action cost and measured resources; analytic identities alone do not
qualify an execution path.
