# W2 fifth-power scalar and first tensile component

This page derives the original P0 W2 scalar and first tensile component. The
canonical evaluator now uses its shared positive primitives in the
[four-kernel P0 extension](fluxbridge-power5-terms.md), including mixed
bundles. That extension has explicit numerical/resource failures; this earlier
narrow result does not qualify the whole family. Ordinary FP32/FP64, geometry/
search guards and unchanged 1e-5/1e-10 budgets remain binding.

## Positive profile representation

At support one, write `W^5=(7/pi)^5 f(r)`,
`f(r)=(1-r)^20 (1+4r)^5` on `0<=r<=1`. In the degree-25 Bernstein basis,
only coefficients 0 through 5 are nonzero:

```
f_i = choose(5,i)*5^i/choose(25,i),  0<=i<=5.
```

For the regular Green field `y F(r)`, define
`F(r)=r^-2 integral_0^r t f(t) dt`. The identity `r F'+2F=f` gives

```
F_i = (f_i+i F_(i-1))/(i+2),  F_-1=0.
```

All coefficients are nonnegative. The line contraction integrates `g=r F`,
whose degree-26 coefficients are `g_0=0`, `g_i=i F_(i-1)/26`. For the
x-gradient, use `g=r f` instead; the physical query derivative is
`-integral_boundary f n_x ds`. Divide that output by five for tensile `T_x`.
No expanded radial-power profile is evaluated at runtime.

## Shared line moments

For tangent coordinate `s>=0`, perpendicular distance `c>0`, and
`R=sqrt(c*c+s*s)<=1`, restrict `g` to `[c,R]` by two in-place de Casteljau
transforms. Write `u=(r-c)/(R-c)`, `kappa=2c/(R+c)`, `z=1-kappa`.
The physical line primitive is

```
L(s,c) = s/(R+c) * sum_i g_i|[c,R] nu_i,
nu_i = integral_0^1 B_i^26(u)/sqrt(u*(kappa+z*u)) du.
```

Use `R-c=s*s/(R+c)` to avoid subtracting nearly equal radii. Reflection handles
negative s. At c=0, g_0=0 and the analytic limit is `sum_(i>=1) g_i/i`.

Integrating a Bernstein test polynomial against the Pearson weight gives

```
A_i nu_i + B_i nu_(i+1) - C_i nu_(i+2) = 0,
A_i = kappa*(26-i)*(i+1/2),
B_i = (i+1)*(i+1+kappa*(i+1/2-26)),
C_i = (i+1)*(i+2).
```

Choose the first index m with `B_m>=0`. Seed only nu_m and nu_(m+1).
March down where B is negative and up where B is nonnegative: both recurrences
then use additions of nonnegative quantities. Each new moment is consumed
immediately into the scalar contraction; no moment vector is saved.

The two seeds are elementary analytic hypergeometric evaluations:

```
nu_i = choose(26,i)*Beta(i+1/2,27-i)
       * 2F1(1/2,27-i;27.5;z).
```

This is not quadrature or numerical profile preparation. For kappa>=0.08,
the positive series has term ratio below z. Stop only when the geometric
remainder bound meets the selected-type seed budget (2^-28 or 2^-58).
The current safety caps are 256/640 terms; failure returns NaN rather than accepting an
uncertified truncation. There are exactly two seeds per endpoint, shared by all
27 finite polynomial contractions; no nested special-function evaluations.

For kappa<0.08 only seed indices 0,1,2 occur. Integer-difference continuation
at 1-z=kappa has a finite part of at most two terms and a single logarithmic
series of 36/64 terms (the generalized implementation covers degrees through 66). Its coefficient recurrence uses only scalar state and
harmonic differences. The regression certificate bounds the entire omitted
seed tail below 5.8e-13 / 8.7e-34 respectively. These are truncation bounds;
actual selected-type rounding and final contractions are checked independently.

## Triangle assembly and limits

For the scalar, integrate `height*F` along each edge. Outside the support,
`F(r)=M/r^2`, where `M=integral_0^1 r f(r) dr` is an exact rational compiler
constant. Only exterior subintervals use its elementary angle integral; interior
subintervals use the positive line primitive. For the gradient, only the
support-clipped original edge contributes because f and its required trace
vanish on the support circle. Existing deterministic query reduction is reused.

## Exterior cancellation and the tail Green field

The original regular-field sum on the exterior witness has normalized edge
terms about `-0.02727, +0.22399, -0.19672`. Their absolute sum is 0.44798;
the area integral is only 2.95817e-7. This introduces a cancellation factor of
1.51 million even before endpoint rounding. Changing the final summation cannot
recover digits already lost in those edge values.

Let `Q(r)=integral_r^1 t f(t) dt`. Outside the triangle, the field
`-y Q(r)/r^2` has the same divergence f; its pole is outside the integration
region. It differs from the regular field by the zero-winding mass field
`M y/r^2`. Inside/on the triangle the regular field is retained. The tail chart
is selected only for exterior triangles with minimum normalized edge distance
at least 1/2, where the regular mass subtraction loses relative accuracy.
This is an arithmetic chart choice, not a changed physical profile or tolerance.
No universal error bound for arbitrary shrinking triangles is claimed.

In degree 27, write `h_i=(r f)_i` (degree 26). Exact integration gives

```
Q_j = sum_(i=j)^26 h_i/27,     j=0,...,27.
```

Only Q_0 through Q_6 are nonzero, and all are nonnegative. Thus
`Q(r)=(1-r)^21 P_6(r)`, with positive degree-six Bernstein coefficients
`P_i=Q_i choose(27,i)/choose(6,i)`. This is finite exact compiler algebra,
not numerical profile preparation.

The endpoint primitive is anchored at the support, not the closest point:

```
J(s,c) = integral_|s|^sqrt(1-c*c) Q(sqrt(c*c+t*t))/(c*c+t*t) dt.
```

This distinction matters: subtracting two primitives anchored at the closest
point would reintroduce large common prefixes for distant endpoints.
For `R=sqrt(c*c+s*s)`, rationalize the support deficit as
`d=((1-c)*(1+c)-s*s)/(1+R)`, using selected-type FMA for the numerator.
Computing `1-R` directly amplifies radius rounding through the power d^22.

For `alpha=d/(1-c)<=0.9`, put `r=1-d v`. Then

```
J = d^22/sqrt(1-c*c) * integral_0^1
    v^21 P_6(1-d*v) H(v) dv,
H(v) = (1-d*v)^-1 (1-alpha*v)^-1/2 (1-beta*v)^-1/2,
beta = d/(1+c).
```

Restrict P_6 once and retain only seven scalar beta moments. Expand H in one
positive analytic seed series. Its inverse-square-root product has coefficients
b_k; with `A=d/(1-c*c)`, `G=(A*c)^2`, and `e_k=b_k-A*b_(k-1)`, use

```
e_(k+1) = k/(k+1) * (A*e_k + G*b_(k-1)),
b_(k+1) = A*b_k + e_(k+1),
a_(k+1) = d*a_k + b_(k+1).
```

Start `b_0=a_0=1`, `e_0=b_-1=0`. Every update is nonnegative.
Each of the seven beta moments advances by `(22+k+i)/(29+k)` and is consumed
immediately. There is no nested special-function evaluation. The positive
coefficient ratio is bounded by `alpha*(k+2)/(k+1)`, so a geometric bound
certifies the remaining seed tail against 2^-28/2^-58. Safety caps are
256/576 terms; an uncertified result returns NaN. These caps are failure guards,
not a fixed amount of work per endpoint. Cost qualification remains separate.

When alpha>0.9, subtract the short closest-point prefix from the complete
closest-point-to-support integral. The distance gate above implies c>4/9 on
this chart. Restrict Q in 28 named scalars and use rational moments

```
lambda_i = integral_0^1 B_i^27(u)/((c+(R-c)*u)*sqrt(u*(kappa+z*u))) du,
c*(27-i)*lambda_i + R*(i+1)*lambda_(i+1) = 27*nu_i.
```

The existing degree-26 nu seeds/recurrence are reused. One positive rational
seed, shared by all 28 finite contractions, adds the factor
`(1-(R-c)/R*v)^-1` to the existing square-root seed. Its coefficient ratio is
bounded by `((R-c)/R)*(k+1.5)/(k+1)`; safety caps are 96/192 terms with the
same selected-type tail budgets. Here `(R-c)/R<5/9`, so no small-c continuation
or long near-singular series is introduced. Recur about the existing central
index and consume lambda immediately. No moment vector is retained.

The repaired witness's normalized tail-edge terms are approximately
`+1.28224e-8, -9.40775e-9, +2.92403e-7`: their absolute sum is 3.14633e-7,
and the cancellation factor is **1.064**, instead of 1.51 million.

## Storage, validation and remaining scope

The producer writes its local scalar directly into the existing interaction
result buffer. Analytic workspace columns/bytes and device profile-table bytes
remain zero. The empty workspace descriptor carries worker-count metadata only;
existing interaction results and final query outputs still feed deterministic
reduction. The largest finite restriction uses 28 named local scalars; the
support-anchored chart uses seven coefficient/moment scalars. Static sm_120 compilation reports 93/158 registers for the FP32/FP64 resident
scalar and zero stack/spill bytes. Occupancy, executed traffic and complete
throughput remain unmeasured; source-local scalars alone do not prove them.

Independent refined polar quadrature checks clipped/interior/thin/exterior,
rotated exterior, wall and corner area integrals on actual selected-type inputs.
The exterior scalar checks require both the unchanged scaled budget and relative
error <=1e-5/1e-10. Direct line checks use an independent 70/90-digit factored
remaining-mass oracle, covering both analytic charts. These numerical libraries
are validation-only. CPU/CUDA resident guards cover evaluator construction, preparation,
changed inputs, zero rows, poisoned outputs, stable pointers and zero warmed
native allocations. No implicit host numerical execution is permitted.

Run `python scripts/bench/fluxbridge_power5_scalar.py --device cpu --output ...`
and `--device cuda:0` for source-pinned numerical/storage/edge diagnostics.
Detailed receipts belong outside the checkout under the [validation policy](../validation.md).
The [term extension](fluxbridge-power5-terms.md) now provides the current P0
scalar/Hessian/gradient matrix and mixed bundles. Higher polynomial weights
and family-wide cost qualification remain open. Full scheme coverage
and A1 acceptance are still open.
