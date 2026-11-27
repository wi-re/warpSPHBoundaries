# Triangle moments for material actions

The canonical control-only (`precompute=False`) material path uses two coordinate
charts for cubic and Wendland W2/W4/W6 profiles. Both use the existing finite-edge
radial collector and actual circle arcs inside the triangle. Generic `Evaluator`
requests retain their physical-coordinate contract. Both material modes share these producers. The optional centred D*us cache is
described in [factored contractions](fluxbridge-factored-material.md); full
polynomial product fields are explicit exports only. The derivation
does not imply F5/F6 acceptance: global remainder bounds, complete cost and
whole-path qualification remain separate from the fixed physical regressions.

## Query-relative homogeneous moments

Write y=(x-q)/h and let lambda be the triangle's barycentric coordinates.
The offsets zeta_i=lambda_i(x)-lambda_i(q) are linear homogeneous functions of y.
For P_d=zeta_1^a zeta_2^b, d=a+b, Euler's identity gives

```
div_y(y P_d |y|^n) = (d+n+2) P_d |y|^n.
```

Thus a radial polynomial piece W=sum_n c_n |y|^n/pi has the vector primitive

```
y P_d sum_n c_n |y|^n / ((d+n+2) pi).
```

There is no degree-N Bernstein ray transport on this chart. The finite-edge
collector shares elementary endpoints across all requested polynomial terms;
circular closure integrates the same homogeneous polynomial. The two cubic
pieces have radii 1 and 1/2; each Wendland profile has radius 1. Coefficients are
exact rational compilation constants. Nonzero odd radial powers share endpoint
seeds and recurrences; even powers are finite polynomial integrals. Explicit
ordinary selected-type FMA collects radial contributions.

The existing centered field/material contraction translates by
lambda(q)-(1/3,1/3,1/3). This chart is selected when every query barycentric
coordinate lies in [-2/3,4/3]. Consequently every translation component is bounded
by one, so its powers cannot grow with polynomial degree; every zeta component
on the triangle is bounded by 5/3. This includes all interior
queries and nearby exterior queries, including the regular exterior regression.
It is a coordinate-domain bound, not an aspect-ratio cutoff or a guarantee for
all meshes/material values. The same predicate applies to the full-support
finite-edge path: endpoint eligibility alone does not bound an exterior query's
material translation. Queries outside the chart use Bernstein transport even
when every vertex lies within support. The unchanged physical budgets still apply.

Kernel normalization cancels dx=h^2 dy. Moments are dimensionless;
affine displacements retain physical length units in the existing contractions.

## Exterior Bernstein moments

Outside that coordinate domain, retain the original material basis through
integration. For resistance degree r and skeleton/test degree p, N=r+2p:

```
M_alpha = integral W_h(x-q) B_alpha^N(lambda(x)) dx, |alpha|=N.
```

There are (N+1)(N+2)/2 requested scalars, 55 at N=9. Degree elevation represents
lower-degree products without retaining a second moment pack. Along a query ray,
lambda(q+t(x-q))=(1-t)lambda(q)+t lambda(x), giving N+1 radial profiles

```
G_N,k(r) = sum_n c_n r^n Beta(n+k+2,N-k+1), k=0,...,N.
```

Beta factors are exact rational compilation constants. On an edge, the opposite
barycentric coordinate is zero. The live edge integrals share radial endpoints;
sparse binomial transport has 715 contributions at N=9. Bounded loops use packed
exact integer binomial rows, without an uploaded translation schedule.

The physical contraction uses the exact static Lagrange-to-Bernstein transform
of the skeleton controls and the Bernstein product identity

```
B_a^r B_b^p = multinomial(r,a) multinomial(p,b)
              / multinomial(r+p,a+b) B_(a+b)^(r+p).
```

It streams D times slip into the moments. Nodal reactions transpose that same
field transform; force, power, affine gradient loads and affine RHS share it.
No expanded Cartesian material products or shifted monomial moment pack are
formed on this chart. Compact A/b keeps its existing lower-degree contraction
with the shared finite-edge producer; b excludes the affine-gradient correction.
All of these physical transposes are primal outputs, not AD.

## Expanded products without Cartesian cancellation

Only explicit `material.prepare_fields_device()` (requiring `precompute=True`)
prepares the full exported homogeneous barycentric product fields from
original controls. A degree-m coefficient indexed by `(a,b)` multiplies
`lambda0^(m-a-b) lambda1^a lambda2^b`. The implicit lambda0 exponent means that
the existing two-index polynomial convolution remains valid for products.
Bernstein resistance bases have their exact multinomial factors. A P_p Lagrange
factor is homogenized as

```
(p*lambda_i-k*(lambda0+lambda1+lambda2))/(k+1).
```

All basis algebra is exact at compilation. Device control transforms, products,
validation and updates use only the selected scalar type. No physical geometry
inverse or rounded Cartesian-to-reference conversion enters these coefficients.

The existing final pack degree-elevates each degree-m product to N and normalizes
it into Bernstein coefficients:

```
C_alpha = sum[beta<=alpha, |beta|=m]
          c_beta * multinomial(N-m,alpha-beta) / multinomial(N,alpha).
```

The degree-elevation schedule contains exact integers. Packing writes the existing
final buffer directly, preserving the point/affine component layout and coefficient
count. There is no second element pack. Internal intermediate fields declare
`coordinates="barycentric"`; the final pack declares `coordinates="bernstein"`.
Ordinary raw `PolynomialField` coefficients still use physical monomials about
`geometry.origins`. Mixing these frames in products is rejected. Physical kernel
derivatives of the internal material layouts are explicitly unsupported; ordinary
physical-coordinate field derivatives retain their existing execution.

The final pack contracts directly with the same M_alpha above. It uses the
homogeneous producer for all query locations, including interiors. The separate
weight buffer is removed: the existing moment buffer's first 55 columns are also
the degree-nine field weights; the last column is the producer's coordinate tag.
The translation stage retains only the physical query-origin offsets needed by
affine assembly. Generic field contraction, physical coefficient transpose and
fixed-order physical reductions are reused. For a homogeneous intermediate field,
the coefficient transpose includes the same multinomial normalization as forward
coefficient preparation, preserving its work identity.

Affine position factors are `sum_i lambda_i*(v_i-origin)`, in physical length
units. Their device preparation is refreshed after geometry updates. Thus the
usual ZD/ZZD/ZDu/NZD products and gradient loads retain their physical meanings.
This algebra changes neither material model nor support normalization.

The full export above describes an explicitly requested field representation.
It is no longer the representation retained by physical material compilation.
Current controls/prepared actions share the query/exterior chart selection and
optional centred D*us cache, as detailed in
[factored contractions](fluxbridge-factored-material.md). Those current actions
pass the original FP32 conditioning matrix and retained regular W6 witness on
CPU/CUDA. Historical full-pack action timings and qualification pin their older
sources; they are not current cost evidence. The default remains control-only.

## Collected W6 edge seeds

Separately rounding and combining W6 radial-power integrals still loses physical
accuracy after repairing the coordinate expansion. The first four edge moments
use a whole-profile endpoint primitive; higher edge moments now also use
collected primitives on the existing long-interval chart. Other intervals retain
the existing radial recurrence. The current mean-logarithm and higher-moment
conditioning is documented in [the extension](fluxbridge-material-profile.md). These four moments were repaired in order, starting with the
zeroth moment, against the failing physical outputs. There is no device-specific
variant, runtime coefficient table or extra work array.

Let s be signed distance along the edge, c its perpendicular distance from the
query, r=sqrt(s^2+c^2), L half the edge length and s_m its midpoint projection.
For profile G_k(r)=sum_n a_(k,n) r^n, define

```
J_j = integral s^j G_k(r) ds, j=0,1,2,3.
a_(k,n) = c_n/(k+n+2)                 [query chart]
a_(k,n) = c_n Beta(n+k+2,N-k+1)      [Bernstein chart]
```

The elementary even-j primitive follows from

```
I_n = s r^n/(n+1) + n c^2 I_(n-2)/(n+1),
I_0 = s, I_1 = (s r + c^2 asinh(s/c))/2,
integral s^2 r^n ds = I_(n+2) - c^2 I_n.
```

Odd j uses s ds=r dr:

```
integral s r^n ds   = r^(n+2)/(n+2),
integral s^3 r^n ds = r^(n+4)/(n+4) - c^2 r^(n+2)/(n+2).
```

Collect the *complete* profile coefficients in these primitives using exact
rational compilation algebra, then rewrite each polynomial in u=1-r before
rounding literals to the selected type. This avoids subtracting separately
rounded large radial integrals near the support boundary. Runtime evaluation
uses finite Horner algebra and the already shared logarithm; no sampled or fitted
profile is prepared. The Bernstein beta factors must be included in the same
collection, rather than using the query-chart factors on both charts.

Horner divided differences evaluate P(u_1)-P(u_0) as -dr times a polynomial;
dr=4 m.dot(h)/(r_0+r_1) is the existing rationalized radius difference. For
same-side endpoints, evaluate

```
s_1 P(u_1) - s_0 P(u_0)
    = (s_1-s_0) P(u_1) - s_0 dr P[u_0,u_1].
```

Crossing endpoints use the signed endpoint sum. Finally convert to the edge's
centered coordinate t=(s-s_m)/L by the finite binomial identity

```
integral t^m G_k(r) dt
  = L^(-m-1) sum_(j=0)^m choose(m,j) (-s_m)^(m-j) J_j,
  m=0,1,2,3.
```

After Legendre-to-monomial conversion, the first four entries of the lowest
odd radial vector are dead: the whole-profile formulas replace their consumers.
Reuse those entries for the four scalar integrals once per radial degree, before
contracting the material monomials. Higher radial entries stay intact. Center the
four raw integrals in descending order, preserving each source until consumed.
One degree dispatch exposes shared coefficient/endpoint expressions across the four
primitives to the compiler. This adds no vector, table or work array; values die at
the next radial degree.
The existing 55-moment consumer and 110-scalar accumulation tile are reused. The finite closed forms
are exact analytically; physical FP32/FP64 conditioning is checked independently.

## Circular closure and workspace

Circle partitions contain actual edge crossings and quadrant boundaries. Every
accepted arc lies inside the triangle and has width at most pi/2. The half-angle
substitution uses z<=sin(pi/8)^2<0.147 and elementary seeds

```
H_j(z) = sum_m choose(2m,m)/4^m z^m/(2j+2m+1).
```

The discarded analytic tail after count terms is bounded by
z^count/((2j+2count+1)(1-z)). There are 12 terms in FP32 and 24 in FP64.
This bounds truncation, not subsequent floating-point contraction conditioning.
It is an analytic elementary-function series, not quadrature or fitted data.

W6 query and exterior charts execute in separate kernels, selected by the existing
coordinate tag. The query kernel does not reserve the exterior shared cache. Both
complete before the same physical contraction; no additional moment pack is stored.
The exterior chart reuses one 55-value per-thread CUDA shared cache for edge,
angular and degree-reduction work, with 64 threads/block. Lower angular degrees
are consumed in place through

```
A_beta^(k-1) = sum_i (beta_i+1)/k A_(beta+e_i)^k.
```

Only a compensated moment accumulator occupies the global bounded worker tile:
110 scalars/worker for P3 physical actions and 56 for P3 compact A/b. The consumer
retains 55 moments plus its coordinate tag for physical actions. Generic primitive
columns have no live material consumer and are omitted. No full-capacity moment
array or precomputed element product pack is introduced. CPU uses bounded local
state. Measured compiler spills still exist; shared/local declarations do not
prove register residency. The generic static analytic plan remains retained by
the existing evaluator; this change does not claim to remove all preparation.

## Qualification limits

The short distant-edge radial recurrence still uses 20 rows. Existing fixtures
pass for the four profiles, but a uniform remainder bound over the complete
branch predicate remains unresolved. Increasing the row count is not a
qualification argument. Explicit full polynomial-export integration and generic
field consumers do not gain qualification from this control-only material repair. Ordinary FP32/FP64, original guards, units and
physical budgets remain binding. No promotion, paired arithmetic, sampled
integration or numerical fallback is introduced.

Detailed accuracy, complete-action scaling, stage/resource/storage measurements,
rejected alternatives and exact measured-source snapshots are in the external
[cubic cost comparison](../../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-cubic-cost-20261118/README.md).

The clipped/exterior correctness extension, rejected experiments and exact source
are in the external [correctness receipt](../../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-clipped-correctness-20261118/README.md).

The current shared-dispatch/separate-chart cost and static resources are in the
[F5 cost receipt](../../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-f5-w6-cost-20261118/README.md).
