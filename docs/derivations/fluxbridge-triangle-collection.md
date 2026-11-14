# Collected triangle primals

The triangle specialization remains inside `Evaluator`. It uses the same
`Request`, polynomial fields and material contracts. No alternate backend or
integration selector is introduced.

## Exact elimination and endpoint evaluation

The generic Green reduction expresses every volume moment as a linear
combination of boundary moments. `triangle_plan.py` eliminates the volume DAG
using rational arithmetic, collecting the complete profile for each boundary
monomial, normal component and truncation radius. The exterior regular radial
flux is retained. Only a **whole triangle** proved disjoint from the support
can be discarded; individual distant edges cannot be discarded.

Along an edge write `y=o+s*t`, `c²=o.o`, `r²=s²+c²`. Expand the requested
Cartesian monomial into tangential powers. Even tangential powers have the
elementary antiderivative `s Q(r,c²)+C(c²) asinh(s/c)`; odd powers have a
polynomial in `r,c²`. All contributions of the radial profile are collected
exactly into these polynomials before casting to FP32/FP64. Each positive
truncation radius is rescaled to one, including the cubic kernel's half knot.
Endpoint polynomials use exact shifts to `1-r` and `1-c²` and ordinary scalar
FMA Horner evaluation.

For `r>=1/2`, `|s/r|<=.95`, set `t=s/r`, `v=t²`. Rewrite the even primitive as

```
t H(1-r,v) + C(c²) R_K(t)
R_K(t) = sum_(j=K)^infinity t^(2j+1)/(2j+1).
```

`H` is collected exactly. Following the recent native polygon preparation
(`native/_polygon_code.py`, `log_remainders`), prepare the edge clipping,
endpoint radii and logarithms once per edge and distinct truncation radius.
The elementary-log helper computes only the common order `R_16`, using the
existing 192/384-coefficient FP32/FP64 polynomial. Each required lower order is
then the finite exact relation

```
R_K(t) = R_16(t) + sum_(j=K)^15 t^(2j+1)/(2j+1).
```

The compiler verifies every primitive has `K<=16`. Thus the long helper is
called at most twice per edge/radius, independently of the moment count,
tangential powers and output components. Only active radial groups needing a
logarithm prepare it; angular-only and polynomial-only groups do not. The
omitted common tail is bounded by
`|t|^(2(16+N)+1)/((2(16+N)+1)(1-t²))`. Outside the cap domain, one prepared
`asinh` value is shared instead. This retains the existing elementary-log
approximation and removes its repeated per-primitive evaluation. It does not
implement W^5 or introduce a new special-function series. There are no
integration nodes, sampled profiles, correction lanes or paired arithmetic.

For zero-derivative kernel requests on a triangle wholly inside the innermost
radial piece, use Euler's homogeneous identity directly:

```
div(y y^alpha r^n)/(n+|alpha|+2)=y^alpha r^n.
```

The triangle then owes only the regular boundary polynomial with coefficients
`c_n/(n+|alpha|+2)`. It owes no exterior tail, since that polynomial is valid
throughout the entire element. This analytic domain test avoids large
subtractions that corrupted small P3 material actions even in FP64. The generic
complete exterior flux remains necessary whenever this containment test fails.
This does not cure the conditioning of arbitrary thin/rotated FP32 material
projections; those remain explicit failed application gates.

The resulting per-interaction moments are stored once. The binomial translation
to physical field origins is evaluated once per required monomial, then shared
by all scalar/vector/tensor outputs and the physical coefficient transpose.
The physical point/affine resistance actions consume those same contractions.
Forward and reverse adjacency preserve distinct element traces.

## W^5 — rejected implementation, replacement missing

The attempted nested incomplete-beta evaluator was removed. It required millions
of serial iterations per interaction and seconds of CUDA execution. The expanded
endpoint route was also withdrawn after catastrophic errors, including a C6 FP32
scaled Hessian error of 1.69e4 against a 1e-5 budget. An exact profile expansion
and an analytic antiderivative identity are not evidence of a usable evaluator.

The required zero-moment tensile identity remains
`int W^4 grad_x W = (1/5) int grad_x(W^5)`, with units L^-9 in 2D.
Exact polynomial powers are retained as the mathematical profile definition.
A replacement needs a stable finite formulation, dependency sharing and work
bounded by actual polynomial degree. It must preserve the physical profile and
units. No nested special-function iteration, fitted integral profile, wider
runtime arithmetic, paired mode or numerical fallback is allowed.

The rejected source and measurements are preserved outside the checkout in the
A0/A1 evidence archive's `term-coverage-20261114/`. They must not be copied back
as a runtime option. The independent factored-profile area oracle remains in
validation tooling for the replacement. There is currently no W^5 runtime path.
