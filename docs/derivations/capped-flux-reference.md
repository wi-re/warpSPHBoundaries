# Maple constructor for ungated capped-cylinder moments

The [Maple module](../../maple/capped_flux_reference.mpl) implements the
[radial-flux reduction](capped-ungated-radial-flux.md) in query-centred
unit-support coordinates. It accepts exact geometry, including signed
cap coordinates, and Cartesian spatial indices through total degree
four. It neither performs numerical integration nor substitutes
quadrature for the remaining periods.

```maple
read "maple/capped_flux_reference.mpl":
U := CappedFluxReference:-Coordinate():
P := CappedFluxReference:-Kernel("Wendland2","A"):
scalarPart,rows := op(CappedFluxReference:-Reduce(
    3/8, 5/8, [-9/8,3/8], [0,0,2], P
)):
```

The arguments to `Reduce` are the transverse offset, cylinder radius,
cap interval, spatial index and radial profile. The result is
`[elementaryValue, residualRows]`. Each row is
`[boundary,[lo,hi],coefficient,argument]` with a strictly positive
width in $U=x^2+y^2$. The boundary label is `side`, `lower` or
`upper`. If the argument is one, integrate the bare coefficient over
the row's interval. Otherwise integrate
`coefficient*ln(argument)`. Add the results to the elementary value.
Both row factors are algebraic in $U$ over the supplied exact constants.
Complex logarithmic arguments on inverse-tangent rows use the continuous
branch on the physical open cell and its one-sided endpoint limits.
The result can contain many single-log rows, and the constructor leaves
these periods unevaluated.

`Reduce` returns no residuals for a symmetry zero, a support ball with
empty intersection, a completely contained support ball, or a coaxial
query. The completely contained ball uses its analytic angular moments,
and the coaxial path uses `CylinderReference:-CoaxialMoment`.
`ReduceFlux` exposes the whole-boundary representation on an offset
cylinder, including geometries where `Reduce` returns an elementary
value. It keeps the exterior radial continuation on both caps and the
side. A cap through the query centre emits no rows. On an axial segment
the side construction uses both signed endpoints and partitions at all
cap and knot events. On the caps the angular mean is integrated by
parts globally. Logarithms from any prefix already passed at a knot
remain separate rows, with the exact constant argument shown explicitly.

`Kernel` supports all seven simulation kernels with exact 3D
normalization. The radial profiles are `W`, `K1`, `Wrr`, `L`,
`A` for $W_r/r^3$, `D` for $W_{rr}/r^2$, and `HAngular` for the
angular Hessian difference. The kernel-independent profiles are
`volume`, `cone` and `cone-gradient`. Include component coordinate
factors in the spatial index for angular tensors and cone gradient.
`Hessian(d,R,caps,kernel,beta,[a,b])` supplies those factors and
assembles the diagonal term, with axes numbered one through three and
spatial test degree at most two.

For a custom polynomial profile, use
`Polynomial([knot1,...,1],[piece1,...,pieceN],r,family)`. Each piece
is a polynomial in the unassigned Maple name `r`. The caller supplies
any normalization in its coefficients. Derivative families use the
ordinary derivatives on the given radial intervals. A discontinuity in
a custom polynomial does not add a distributional surface term.

The [independent checker](../../maple/check_capped_flux_reference.mpl)
integrates seven fully contained translated-cylinder polynomial
moments exactly, using their reduced beta moments and separate direct
Cartesian volume integration. It also checks the seven kernels' profile
derivatives, 231 signed side/cap witnesses assembled from independently
partitioned axial slices and cap prefixes, mixed weighted Hessians,
full-ball normalization, exterior continuation, and the inverse-cube
on-side origin limit. The checks need no quadrature or Warp.
[Maple run](../../results/capped-flux-reference/maple.log)

```sh
bash maple/verify_scripts.sh check_capped_flux_reference
```
[Offline Euler export](capped-flux-euler-export.md)
