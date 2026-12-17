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
Warp compiles without fast math. The arithmetic model uses round to nearest
for division and square root and a single rounding for contracted
multiply-add. The CUDA `atan2` maximum error is 3 ulp in FP32 and 2 ulp in
FP64. The analysis below is first order in $u$ and uses relative operation
errors for normal intermediates. The sampled acceptance ceilings are given
separately below. [CUDA math accuracy](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html)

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
  (at most $8u$). The cap's first correction scales the roots algebraically
  and uses the bounded prefactor $\sqrt p/\sqrt y$. Its computed roots are
  within $8u$. With $h=1$, the normal $R_C$ rounding allowance below and
  the multiplications by the prefactors, a correction term is within $26u$.

**Tail truncation.** For spread $s=(\max-\min)/\max$, deviations
$d_i=(\mu-x_i)/\mu$ about the weighted mean have magnitude at most
$\delta=s/(1-s)$. Substituting $t=\mu(1/v-1)$ in the defining integral
leaves the normalized measure $h v^{h-1}\,dv$ times the product
$\prod_i(1-d_i v)^{-\alpha_i}$, with $h=1/2$ for $R_F$, $h=3/2$ for
$R_D$ and $R_J$, and $\sum_i\alpha_i=h+1$. The Maple check derives the
degree-five integrated coefficients from this product. In absolute value
each integrated degree $j$ is at most $(h)_j\delta^j/j!$. At $j=6$ the
coefficient is at most $3003/1024$. The ratio of successive terms in this
majorant is at most $15\delta/14$ for $j\ge6$. The normalized integral is at least
$(1+\delta)^{-h}$, so the relative remainder is less than $4\delta^6$ for
$\delta\le1/31$. This is below $u$ at both spread thresholds. The cap
estimates for reaching those thresholds in exact arithmetic are in
[disc moments](disc-moments.md#standalone-warp-elliptic-endpoints) and
[Carlson third kind](carlson-third.md).

**Tail arithmetic.** The weighted mean has relative error at most $4u$.
This gives at most $7u$ of absolute perturbation in each normalized
deviation, including those recovered by the sum constraint. On
$|d_i|\le1/31$, the sum of the absolute derivatives of the degree-five
polynomial is below $0.014$ for $R_F$ and $0.1$ for $R_D$ and $R_J$.
These estimates use the absolute coefficients of the polynomials in
Carlson (1995), equations (14), (32) and (41), including the expressions
for $e_i$. Deviation errors therefore contribute less than $u$ to the
polynomial. Rounding the small correction monomials contributes less
than $u$, and adding four or six of them to one contributes at most
$5u$ or $7u$. The mean factors and remaining divisions contribute at
most $4u$ for $R_F$ and $9u$ for $R_D$ and $R_J$. This gives conservative
first-order allowances of $12u$ and $19u$ for evaluating the tails,
including truncation. The arithmetic accounting applies when the spread
test is met. At the finite iteration cap the sampled checks still compare
the returned value with Maple.

**$R_C$ from roots.** For $a<b$ the code forms $r=a/b$ ($u$),
$(b-a)/b$ ($2u$), $d=\sqrt{((b-a)/b)(1+r)}$ ($4u$) and
$\operatorname{atan2}(d,r)/(db)$. For $t=d/r$, put
$A=t/((1+t^2)\arctan t)\in[0,1]$. The logarithmic derivatives of
$\operatorname{atan2}(d,r)/d$ with respect to $d$ and $r$ are $A-1$ and
$-A$. Their combined first-order effect is at most $4u$. A subnormal
$b-a$ is exact, and if $r$ is subnormal it perturbs the angle by an amount
of the order of the smallest normal number. The CUDA `atan2` allowance
is $6u$. The divisions add $u$ each for normal results. When the final
quotient is subnormal, $R_C\ge1/b$ bounds its rounding at $4u$ for finite
binary inputs. These estimates give the $15u$ ceiling even at the lower
end of the output range.

**Legendre.** $F=\text{sine}\cdot R_F$ adds $u$. For $y\ge1/2$, $E$ is
$\text{sine}\,(R_F-(1-y)R_D/3)$ with $1-y$ exact. There
$m\sin^2\theta\le1/2$, so $F\le2E$ and the subtraction amplifies the
operand errors by at most $(2F-E)/E\le3$. For $y<1/2$ every term in the
positive form is nonnegative. The weight $y-x$, the complement and
$\sqrt{x/y}$ add at most $8u$. The bound for $y\ge1/2$ covers both forms.

The sampled regression checks use the following acceptance ceilings.
For the terms depending on $N$, the tests substitute the fixed duplication
limits.

| Function | Sampled relative error ceiling |
| --- | --- |
| $R_F$ | $(3N+7)u$ |
| $R_D$ | $(10N+17)u$ |
| $F$ | $(3N+8)u$ |
| $E$ | $(30N+59)u$ |
| $R_J$ cylinder and cap | $(10N+40)u$ |
| $R_C$ roots | $15u$ |

The limits are $N=14$ in FP32 and $22$ in FP64 for $R_F$ and $R_D$, and
$N=36$ and $48$ for $R_J$. Some of the regression ceilings are tighter than
the conservative arithmetic accounting. The tests include subnormal
intermediates outside its relative-rounding assumptions.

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
adjacent to one half and one, the Legendre form switch, the small-cylinder
threshold and the Carlson spread transition in exact arithmetic. They also
cover cap slices at $X/P=0,1/8,1/2,7/8,1$, random interior points, and $R_C$
roots from nearly equal subnormals to the largest finite input. The
cylinder reference uses the complementary-modulus functions,
which take $k'=\sqrt q$ directly. For a characteristic $n=1-1/r<-1$ it uses
the complete case of [DLMF 19.7.8](https://dlmf.nist.gov/19.7.E8), checked in `maple/50_carlson_third.mpl`, to keep the characteristic
bounded. Maple's precision resolves the smallest positive coordinate and
each complement $1-v$. The tests require positive infinity at mathematical
singularities and at or above the round-to-nearest overflow midpoint. Below
that midpoint the tests require a finite result within the stated relative
ceiling. Probe rows for both $R_J$ on the cap chart and $R_C$ cover finite
and overflowing outputs, and large $R_C$ roots exercise subnormal results
under the same $15u$ ceiling.
[`maple/50_carlson_third.mpl`](../../maple/50_carlson_third.mpl) checks the
degree-five tails, third-kind identities and closed-form reference controls.

```bash
for precision in float32 float64; do
    warpSPHCore_PRECISION=$precision MAPLE_BIN=~/maple2026/bin/maple \
        python -m pytest -q -s tests/test_carlson_library.py
done
```
