# Edge coordinates and anchored odd primitives

This repairs the shared triangle moment producer used by physical polynomial
fields, without changing its analytic profiles, coefficient tables or units.
The motivating fixture is the existing eight-triangle box, with support 2.6
particle spacings. Corner/grazing queries from 32² through 1024² particles expose
FP32 errors in mixed Hessians. This is neither a new mesh-quality threshold nor
an artificial cancellation workload.

## Query-independent edge coordinates

For physical endpoints A,B and query q, use

```
t = (B-A)/|B-A|,
p = (A-q)/h,  r = (B-q)/h,
s0 = t.p,    s1 = t.r,
z = (t_y,-t_x).b,  b = the nearer of p,r,
o = z*(t_y,-t_x).
```

The direction does not depend on q. Computing it from separately rounded p,r
makes it unnecessarily query dependent. Likewise, `p-(t.p)t` subtracts almost
parallel vectors when an endpoint is far from the query. The normal expression
avoids that subtraction. The nearer endpoint reduces cancellation in z; both
endpoints lie on the same exact supporting line. Selected-type FMA forms the
scalar products. This is ordinary FP32/FP64 geometry; it adds no stored edge
state, promotion or alternate domain classifier.

## Remove an arbitrary constant before rounding

For odd tangential power j, the existing collected primitive is a polynomial
`Q(r,c²)`, where r²=s²+c². Its definite integral is

```
Q(r1,c²) - Q(r0,c²).
```

When both radii use the outer chart r>=1/2, the compiler already stores Q in
powers of u=1-r. The u⁰ row is Q(1,c²), the same integration constant at both
endpoints. Evaluate instead

```
[Q(r1,c²)-Q(1,c²)] - [Q(r0,c²)-Q(1,c²)].
```

Omit that row during Horner evaluation, then multiply by u. This uses the same
exact coefficient table and removes the constant before either endpoint is
rounded. No series, quadrature, new profile, extra table or global scratch is
introduced. Intervals crossing the chart boundary retain the original common
primitive, so there is no discontinuous integration-constant change.

For example, integrating s*(1-r)³ gives
`Q=r²/2-r³+3r⁴/4-r⁵/5`. Its value at r=1 is 1/20. Near the support edge, the
physical difference can be much smaller than one ulp of separately rounded
values near 1/20. The anchored polynomial starts at u⁴, preserving the small
quantity directly. Even primitives retain their existing formulas.

## Long CPU physical-load reductions

The element-owned CPU joint and standalone transposes can sum thousands of
interactions into one coefficient. Use the existing Neumaier reduction algebra
with an element-lifetime local correction vector. At vector P9 this is 110
selected-type scalars (440/880 payload bytes FP32/FP64), allocated as local kernel
state, not a retained array. It adds no buffer, preparation, launch or per-pair
storage and does not change the CUDA strategy. This addresses demonstrated work
errors; it is not a CPU performance optimization or a paired-precision mode.

Independent angular quadrature, exact radial beta integrals and extended
arithmetic occur only in `scripts/bench/fluxbridge_coo.py`, outside production
imports/execution. Its oracle rule is checked against the frozen independent
integral fixture. `tests/fluxbridge/test_wall_conditioning.py` preserves actual
corner/grazing coordinates, physical support scaling, long CPU load sums and
allocation-free repeated actions. Current qualification/performance and exact
sources belong in the external F5 acceptance receipt linked from HANDOFF.
