# Carlson and Legendre library qualification

The library functions in `fluxbridge/math/elliptic.py` use the following
normalized real domains.

| Function | Value | Domain |
| --- | --- | --- |
| `carlson_rf_rd(x, y)` | $R_F(x,y,1)$, $R_D(x,y,1)$ | $0\le x\le y\le1$; infinite at $y=0$ |
| `legendre_fe(sine, x, y)` | $F(\phi,m)$, $E(\phi,m)$ | $x=\cos^2\phi$, $y=1-m\sin^2\phi$, $0\le\phi\le\pi/2$, $0\le m\le1$; $F$ infinite at $y=0$ |
| `carlson_rj_cylinder(q, r)` | $R_J(0,rq,r,1)$ | $0\le q,r\le1$; infinite at $q=0$ or $r=0$ |
| `carlson_rj_cap(x, y, p)` | $R_J(x,y,1,p)$ | $0\le x\le p\le y\le1$; infinite at $p=0$ |
| `carlson_rc_roots(a, b)` | $R_C(a^2,b^2)$ | $0\le a\le b$; infinite at $b=0$ |

`legendre_fe` multiplies the Carlson values by the supplied `sine`, so the
reference uses the same supplied value.

## Rounding bounds

Let $u$ be the unit roundoff, $2^{-24}$ in FP32 and $2^{-53}$ in FP64.
Warp compiles without fast math, so CUDA and CPU division and square root
are correctly rounded, and a contracted multiply-add rounds once. CUDA
`atan2` is within 3 ulp in FP32 and 2 ulp in FP64. The bounds below are
first order in $u$ and assume no intermediate underflow.

**Arguments.** $R_F$, $R_D$, $R_J$ and $R_C$ are homogeneous of degrees
$-1/2$, $-3/2$, $-3/2$ and $-1/2$, and nonincreasing in every argument.
Multiplying each argument by a factor in $[1-\delta,1+\delta]$ therefore
changes the value by a relative amount of at most $h\delta$, where $-h$
is the degree. For $R_C$ with root arguments, $h=1$.

**One duplication.** On nonnegative arguments the roots, the shift
$\lambda=s_x(s_y+s_z)+s_ys_z$ and the new arguments $(x+\lambda)/4$ contain
only sums and products of nonnegative terms. Counting one rounding per
operation, every new argument is the exactly duplicated value times
$1+\theta$ with $|\theta|\le6u$. The duplication identity is exact, so
step $k$ changes the remaining value by at most $6hu$ relative.

**Corrections.** The $R_D$ and $R_J$ corrections are nonnegative. A
perturbation at step $k$ is therefore bounded relative to the whole value.
Summing $N$ nonnegative terms adds at most $Nu$.

- $R_D$: each term $w/(s_z(z+\lambda))$ has relative error at most $9u$.
  $R_D$ has degree $-3/2$, so $N$ steps contribute at most $9Nu$.
- $R_J$: each term contains $R_C(\alpha^2,\beta^2)$ with computed roots
  $\alpha=p(s_x+s_y+s_z)+s_xs_ys_z$ (at most $6u$) and $\beta=\sqrt p(p+\lambda)$
  (at most $8u$). The cap's scaled first roots are at most $8u$. With $h=1$
  and the $R_C$ evaluation below, a correction term is within $26u$.

**Tail.** At termination the normalized spread is at most $2^{-5}$ in FP32
and $2^{-10}$ in FP64. The degree-five tails then truncate below $u$, as
shown in [disc moments](disc-moments.md) and
[Carlson third kind](carlson-third.md). Evaluating the mean, the small
deviations, the tail polynomial and $\mu^{-1/2}$ or $\mu^{-3/2}$ adds at
most $7u$ for $R_F$ and $8u$ for $R_D$ and $R_J$.

**$R_C$ from roots.** For $a<b$ the code forms $r=a/b$ ($u$),
$(b-a)/b$ ($2u$), $d=\sqrt{((b-a)/b)(1+r)}$ ($3u$) and
$\operatorname{atan2}(d,r)/(db)$. For $\theta=\operatorname{atan2}(d,r)$,
relative input errors $\delta_d,\delta_r$ change $\theta$ by at most
$(\delta_d+\delta_r)\,t/((1+t^2)\arctan t)\le\delta_d+\delta_r$ relative,
with $t=d/r$. Adding at most $6u$ for `atan2` and two divisions gives $15u$.

**Legendre.** $F=\text{sine}\cdot R_F$ adds $u$. For $y\ge1/2$, $E$ is
$\text{sine}\,(R_F-(1-y)R_D/3)$ with $1-y$ exact. There
$m\sin^2\theta\le1/2$, so $F\le2E$ and the subtraction amplifies the
operand errors by at most $(2F-E)/E\le3$. For $y<1/2$ every term in the
positive form is nonnegative. The weight $y-x$, the complement and
$\sqrt{x/y}$ add at most $8u$. The bound for $y\ge1/2$ covers both forms.

With $N$ duplication steps:

| Function | Relative bound |
| --- | --- |
| $R_F$ | $(3N+7)u$ |
| $R_D$ | $(10N+17)u$ |
| $F$ | $(3N+8)u$ |
| $E$ | $(30N+59)u$ |
| $R_J$ cylinder and cap | $(10N+40)u$ |
| $R_C$ roots | $15u$ |

The test uses the fixed caps, $N=14$ in FP32 and $22$ in FP64 for $R_F$ and
$R_D$, and $N=36$ and $48$ for $R_J$. If a cap is reached before the spread
test, the tail bound no longer holds and the test reports the error. The
error estimates are first order under the assumptions above. The
subnormal tests below also exercise inputs outside those assumptions.

### Small cylinder argument

For $0<q,r\le1$ put $K=R_F(0,q,1)/\sqrt r$ and $J=R_J(0,rq,r,1)/3$.
Subtract the two defining integrals to obtain

$$
K-J=\frac12\int_0^\infty\frac{t}{\sqrt{(t+rq)(t+r)}}
                       \frac{dt}{(1+t)\sqrt t}.
$$

The first fraction lies between $t/(t+r)$ and one. Replacing it by
one gives $\pi/2$. The difference is nonnegative and at most

$$
\frac12\int_0^\infty\frac{r}{t+r}\frac{dt}{(1+t)\sqrt t}
=\frac{\pi\sqrt r}{2(1+\sqrt r)}.
$$

Since $K\ge\pi/(2\sqrt r)$, using $K-\pi/2$ for $J$ incurs relative
truncation error at most $r/(1-r)$ for $r<1$. The branch uses
$r\le2^{-26}$ in FP32 and $r\le2^{-55}$ in FP64, so this is below
unit roundoff in both precisions. This estimate concerns the scalar
special function. It gives no coefficientwise bound for the disc arc
moments.

## References and test

[`tests/test_carlson_library.py`](../../tests/test_carlson_library.py)
compares CPU and CUDA values on exact binary inputs with
[Maple Legendre identities](../../maple/carlson_reference.mpl) and
[third-kind identities](../../maple/carlson_third_reference.mpl). The inputs
cover linear and logarithmic charts down to the smallest subnormal, values
adjacent to one half and one, the small-cylinder threshold, nearly equal
$R_C$ roots, cap slices at $X/P=0,1/8,1/2,7/8,1$ and random interior
points. The cylinder reference uses the complementary-modulus functions,
which take $k'=\sqrt q$ directly. For a characteristic $n=1-1/r<-1$ it uses
the complete case of [DLMF 19.7.8](https://dlmf.nist.gov/19.7.E8), checked in `maple/50_carlson_third.mpl`, to keep the characteristic
bounded. Maple's precision resolves the smallest positive coordinate and
each complement $1-v$. Singular inputs and references beyond the largest
finite value must return infinity.
[`maple/50_carlson_third.mpl`](../../maple/50_carlson_third.mpl) checks the
third-kind identities.

```bash
for precision in float32 float64; do
    warpSPHCore_PRECISION=$precision MAPLE_BIN=~/maple2026/bin/maple \
        python -m pytest -q -s tests/test_carlson_library.py
done
```
