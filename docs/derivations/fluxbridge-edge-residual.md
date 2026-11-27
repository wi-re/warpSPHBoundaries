# Finite radial residual and the distant-edge closure

This is the current shared radial producer in
`_triangle_interval_collection.py`, including the clipped material path. It
changes neither integration measure, polynomial basis nor physical units.
The earlier [interval derivation](fluxbridge-edge-interval.md) describes the
five-band identity and the historical restricted prototype; its sampled tail
calculation did not bound the later clipped path's broader `C>A` branch.

## Why another formula is needed

Write `x(t)=m+v*t`, `-1<=t<=1`, `A=v.v=L²`, `B=2*m.v`, `C=m.m`,
`Q=A*t²+B*t+C`, and `mu_j(n)=integral P_j(t)*Q^(n/2) dt`.
The elementary radial means are shared across all requested moments. The
existing forward recurrence remains on `C<=A`.

The former `C>A` branch always closed a 20-row band system with
`mu_21=mu_22=0`. This is inaccurate when a root approaches an endpoint of the
interval. Independently converged quadrature on ordinary near-vertex edges
found an isolated FP32 moment error of 1.06e-5. Extending the forward recurrence
into that entire domain is also inaccurate; it excites growing solutions.
Neither more iterations nor a precision change is the repair.

The exact root ellipse has semimajor axis
`S=(r0+r1)/(2L)` and parameter `rho=S+sqrt(S²-1)`.
Use a finite residual when `r0+r1<=2.5L` (`rho<=2`); retain the 20-row closure
only farther away. These are analytic formula domains, not additional mesh or
query rejection criteria. Reflection handles either sign of `B`.

## Subtract an exactly integrable polynomial

Orient the coordinate so `s=M+Lt`, `M=abs(m.v/L)`, and write
`r=sqrt(s²+c²)`. For odd radial powers `n=1,3,...,11`, use

```
r^n = s^n + g_n(s)
D_n(s) = g_n(s)/c²
D_1 = 1/(r+s)
D_(n+2) = r² D_n + s^n.
```

This is a finite algebraic recurrence in the radial power, not an integral
series. It shares the already computed radii, logarithm and radial primitives.
It never obtains a small residual by subtracting rounded `r^n` and `s^n`.
With brackets denoting upper minus lower endpoints and
`I_k=integral r^k ds`, the three elementary seeds are

```
J0 = integral g_n ds    = c²/(n+1) * ([s D_n] + n I_(n-2))
J1 = integral s g_n ds  = c²/(n+2) * [D_(n+2)]
J2 = integral s² g_n ds = c²/(n+3) * ([s D_(n+2)] - I_n).
```

Here `I_-1` is the same shared logarithm. The residual Legendre seeds are
`J0/L`, `(J1-M J0)/L²`, and
`1.5*(J2-2M J1+M²J0)/L³-.5*J0/L`.
Selected-type FMA evaluates these finite differences.

The exact polynomial moments are

```
nu_j = sum[k=j,j+2,...,n]
       binom(n,k) M^(n-k) L^k * 2*k! / ((k-j)!!*(k+j+1)!!).
```

They are generated from exact rational compiler algebra. For the five-band
operator `H_i` of the earlier derivation,
`H_i(mu_g)=-c²*nu_i`. March this inhomogeneous recurrence through only the
requested degree, then add `nu_j` and restore the sign of reflected odd
moments. There is no extra global buffer, table, launch or longer tail solve.
The existing degree-sized radial vector is reused.

## Uniform truncation certificate for the remaining branch

Run the independent validation driver:

```
OPENBLAS_NUM_THREADS=1 python scripts/bench/fluxbridge_recurrence_bound.py \
  --output /tmp/fluxbridge-recurrence-bound.json
```

The driver covers the whole normalized physical parameter domain
`a=A/C in [0,1]`, `b=abs(B)/C in [0,2]`, `b²<=4a`, restricted to
`rho>=127/64`. This deliberately includes a margin around the exact runtime
branch `rho>2`. Dyadic boxes cover the domain. Discard predicates use exact
rational arithmetic; all accepted boxes use outward arithmetic bounds.
A point inverse is a proposal only: an interval residual proves its validity
for the whole box.

For a root-free ellipse with parameter `rho`, set
`R=(rho+1/rho)/2` and normalize by `rmax^n`, where
`rmax=max(r0,r1)`. Then `abs(Q)/rmax²<=R²` on the ellipse.
Angular differentiation up to `k=floor(n/2)` gives no negative power of `Q`.
The angular derivatives satisfy
`abs(Q^(l))/rmax²<=max(R,2^(l-1)*(2R²-1))`.
Partial Bell polynomials therefore give a finite positive bound `M_k` for the
k-th angular derivative of `Q^(n/2)/rmax^n`. Integration by parts gives the
Chebyshev coefficient bound `2*M_k*rho^(-j)/j^k`. Legendre orthogonality and
`integral abs(P_j)<=2/sqrt(2j+1)` yield

```
abs(mu_j)/rmax^n <=
4*M_k*rho^(-j) / (j^k*(1-rho^(-1))*sqrt(2j+1)).
```

A second bound helps where the perpendicular distance is small. Subtract the
finite polynomial
`p_n(s)=sum[k=0..(n-1)/2] binom(n/2,k)c^(2k)s^(n-2k)`.
The exact Laurent identity, with `u=r+s`, is

```
r^n-p_n(s) = c^n sum[odd j=1..n] alpha_j*(c/u)^j,
alpha_j>=0, sum alpha_j=1.
```

The driver verifies these coefficients exactly, rather than assuming the
signs. On any ellipse contained in `Re(s)>=0`, `abs(r+s)>=c`, so the remainder
is bounded by `c^n`. The polynomial's degree is at most eleven; it contributes
nothing to moments 21 and 22. Taking the smaller valid tail bound gives the
two omitted moments.

Let `M` be rows/columns 1..20 and `T` its two omitted columns. For a point
inverse proposal `R0`, bound `E>=abs(I-R0*M)` over the entire box and require
`q=norm(E,infinity)<1`. A positive, residual-validated majorant bounds
`abs(M^-1*T)`. Multiplying it by the two tail bounds bounds the error of every
retained moment through degree nine. The driver validates its numerical
majorant solve by an outward residual and a correction divided by `1-q`.

The full cover verifies normalized truncation below `2^-26` for all six odd
powers. This is an **exact-arithmetic closure error bound**, not a bound on
all FP32 rounding or on subsequent profile/material cancellation. The near
branch has no truncation. Device tests separately check its actual selected-
precision arithmetic, reversed/rotated edges and physical outputs at unchanged
budgets. The eventual FP64 qualification is separate; this FP32 certificate
alone does not qualify a 1e-10 downstream budget.
