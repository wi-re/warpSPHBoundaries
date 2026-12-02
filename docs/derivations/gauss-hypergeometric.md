# Real Gauss hypergeometric evaluator

Warp callers use `hyp2f1(a, b, c, z)` at Core's scalar precision.
The function returns the principal real value when a bounded chart
resolves it. NaN signals an unresolved or non-real input. Recognized
positive divergent limits at $z=1$ return infinity. This is a standalone
special function for analytic endpoints.

| Chart | Domain and evaluation |
| --- | --- |
| Terminating | Either numerator is a nonpositive integer with degree at most 9 in FP32 or 13 in FP64. This polynomial may extend across $z=1$. At a denominator pole the degree must precede the first vanishing denominator. |
| Local | Real $a,b,c$ and $|z|<1$, with $c>-N$ and no denominator pole. A degree-$N$ polynomial is used only when the tail and cancellation checks succeed. |
| Transformed | Real $z<1$. Pfaff maps negative arguments to $z/(z-1)$, Euler can reduce numerator magnitudes, and the $c=2a$ or $c=2b$ quadratic transform uses $(z/(2-z))^2$. The transformed value is checked before rescaling. |
| Unit numerator | $F(1,b;c;z)$ for $0<b<c$ where the finite Gauss fraction bracket closes. Symmetry also covers $F(a,1;c;z)$. The $z=1$ limit is known in this family. |
| Rational continuation | For negative arguments with $a<c$, $b<c$, and $\max(a,b)>0$, use Luke's rational recurrence where its conditioning and agreement checks succeed. For $0<z<1$, Pfaff maps to the same chart when the transformed parameters satisfy those conditions. |
| Near-one continuation | For $7/8\le z<1$ and $c>0$, expand the two Frobenius branches in $1-z$. Within $1/8$ of an integral gap $c-a-b$, advance the coinciding coefficients together. At $z=1$, use Gauss's gamma ratio when $c-a-b>0$, or return the positive divergent limit when $a,b>0$ and $c-a-b\le0$. The continuation uses bounded gamma arguments. |
| Exact reductions | $z=0$, a zero numerator, matching numerator and denominator, the real logarithm, inverse sine and inverse hyperbolic tangent families, and the complete elliptic $K,E$ families. |

[Transformations](https://dlmf.nist.gov/15.8) ·
[Special cases](https://dlmf.nist.gov/15.4) ·
[Gauss fraction](https://dlmf.nist.gov/15.7)

## Bounded evaluation

For the local polynomial $t_n=(a)_n(b)_n z^n/((c)_n n!)$. Beyond
$n=N$ in the local chart, each absolute affine ratio is bounded
by its value at $N$ or its limit 1 at infinity. Pairing the two
numerators with the two denominators in both orders gives a
geometric ratio bound $q$. If $q<1$, the remaining magnitude
is at most $|t_N|q/(1-q)$ in exact arithmetic. Require this bound
to be within unit roundoff times the result magnitude. Compensated
summation and an absolute term mass at most twice the result
magnitude screen for roundoff and cancellation. The degree depends
on precision. The chart declines inputs that need a higher degree.

For the unit numerator, put $g_0=0$,
$g_{2j+1}=(b+j)/(c+2j)$, and $g_{2j}=j/(c+2j-1)$ for $j\ge1$.
The analytic fraction has partial numerators
$z(1-g_{j-1})g_j$. For $0\le z<1$ the tail beyond $g_j$ is
bounded by $1$ and $1/[1-z(1-g_j)]$. This follows by first
propagating the bound $1/g_{j-1}$ on the preceding tail. For
$z<0$ the tail lies between 0 and 1. Propagate both endpoints
backward through 8 FP32 or 12 FP64 pairs and accept when the
computed bracket fits within two unit roundoffs. The bracket
controls truncation in exact arithmetic. Device errors are checked
separately against Maple.

For a step returning $f=1/(1-s)$, a relative error in the incoming
tail is amplified by $|s/(1-s)|=|f-1|$. The evaluator propagates a
roundoff screening estimate through both bracket endpoints. This
declines a numerically sensitive fraction even when its two rounded
endpoints coincide.

### Rational continuation

The Euler integral is positive on the rational chart because at least
one numerator lies strictly between zero and $c$. Luke's four-term
recurrence supplies the approximants at $-u/v$ with $u+v=1$ and
$v>0$. Scale both order-$n$ polynomials by $v^n$. If $P_n/Q_n$
is the order-$n$ quotient and $w_1,w_2,w_3$ are the three weighted
denominators in the recurrence, advance the quotient directly as

$$
\frac{P_n}{Q_n}
=r_{n-1}+\frac{w_2(r_{n-2}-r_{n-1})+w_3(r_{n-3}-r_{n-1})}{Q_n},
\qquad r_j=P_j/Q_j,\quad Q_n=w_1+w_2+w_3.
$$

This form reduces arithmetic error once neighboring approximants
nearly agree. Screen cancellation in the initial quotients, the
denominator, and the quotient update. Four consecutive positive
quotients must agree by the order cap of 13 in FP32 or 26 in
FP64. The limiting characteristic roots of the scaled recurrence are
$(1+\sqrt v)^2/4$, $u/4$, and $(1-\sqrt v)^2/4$. Their first two give
the ratio $q=(1-\sqrt v)/(1+\sqrt v)$. Scale the agreement tolerance
by $1-q$ as the transformed argument moves away from zero. This is
a convergence screen. Accuracy is evaluated against the independent
reference. For positive $z$ the Pfaff argument is $-z/(1-z)$, so the
negative chart receives $u=z$ and $v=1-z$ directly.
[Luke, Algorithms for the Computation of Mathematical Functions, Chapter 13, equations 6–7](https://search.worldcat.org/title/3002958)

### Near-one continuation

Set $w=1-z$, $d=c-a-b$ and $G(x)=1/\Gamma(x)$. For noninteger $d$,

$$
F(a,b;c;z)=
\frac{G(c-a)G(c-b)}{G(c)G(d)}F(a,b;1-d;w)+
w^d\frac{G(a)G(b)}{G(c)G(-d)}F(c-a,c-b;1+d;w).
$$

At $z=1$ with $d>0$, the first coefficient is the Gauss limit, including
zeros when $c-a$ or $c-b$ is a nonpositive integer. The reciprocal form
keeps those zeros well defined. Code uses $|a|,|b|,c,|c-a|,|c-b|,|d|\le16$
to bound the recurrence depth and keep the reciprocal gamma products
within the exponent range away from their zeros.

On $0<w\le1/8$, both local polynomials must pass the existing tail and
term-mass checks. The gamma coefficients have poles at integral $d$.
The combined chart requires distance at least $1/8$ from an integer
to bound small denominator factors in both branches. It also bounds the sum
of the magnitudes of the two branches by twice the result magnitude.
These roundoff screens are checked against Maple.
The power is applied as two factors $w^{d/2}$ to retain a representable
weighted branch when $w^d$ alone is outside the normal range.

For each reciprocal gamma argument, use the gamma recurrence to reduce
to $G(1+t)$ with $t=x-\operatorname{round}(x)$ in $[-1/2,1/2]$. Evaluate
$G(1+t)$ as $1+tP(t)$. The 10 FP32 and 17 FP64 Horner coefficients are
reproducible with `mpmath.chebyfit(f, [-9/16, 9/16], n)` at 85 decimal
digits, with $f(t)=(G(1+t)-1)/t$ and $f(0)$ equal to Euler's constant.
TwoSum carries the subtraction residuals for $c-a$, $c-b$ and $d$ into
the reduced argument and the recurrence factors. Near a gamma pole
the final potentially vanishing factor uses the residual directly.
The first-order power correction uses $\delta d\log w$. The Euler transform
uses the same rounding correction for its exponent.

[Connection formula](https://dlmf.nist.gov/15.8.E4) ·
[Gauss limit](https://dlmf.nist.gov/15.4.E20) ·
[Gamma recurrence](https://dlmf.nist.gov/5.5.E1)

#### Integral and nearly integral gaps

Write $d=m+e$ with $m$ the nearest integer and $|e|\le1/8$. Both charts
can be used at $|e|=1/8$. Apply Euler's
transformation and the power $w^d$ when $m<0$ to work with a nonnegative
order. Put $x=a+m$, $y=b+m$ in the resulting chart. Keep the first $m$
regular terms. Starting with the term at order $m$ in the regular series
and order zero in the second series, pair their coefficients through the
reflection identity for gamma.

After extracting the common factor
$(-1)^m w^m G(a)G(b)G(1+m)/G(c)$ and the multiplier
$\pi e/\sin(\pi e)$, start the paired sum with $D_0=(A_0-B_0)/e$, where

$$
A_0=\frac{G(x+e)}{G(x)}\frac{G(y+e)}{G(y)}G(1-e),
\qquad
B_0=w^e\frac{G(1+m+e)}{G(1+m)}.
$$

The multiplier uses the reciprocal of the even Taylor polynomial for
$\sin(t)/t$ at $t=\pi e$, including the value at zero. With $|t|\le\pi/8$,
the first omitted term is below $2\times10^{-9}$ for degree 6 in FP32
and $2\times10^{-18}$ for degree 12 in FP64.

Evaluate the increments from one with divided differences of the
reciprocal gamma polynomial and its recurrence factors. Choose the
reduction integer for both gamma arguments by rounding their midpoint,
so their two reduced coordinates lie in $[-9/16,9/16]$. Require
$x,y,x+e,y+e\ge1/8$ to keep the ratios on the positive side of the gamma
pole. The normalized power increment is $\log(w)(\exp(e\log w)-1)/(e\log w)$.
Its relative-exponential factor is evaluated as $(s-1)/\log s$ for
$s=\exp(e\log w)$, with limit one at $s=1$.

At term $k$ let $r_A$ and $r_B$ be the recurrence ratios of the regular
and second series:

$$
r_A=w\frac{(x+k)(y+k)}{(1+m+k)(1-e+k)},\qquad
r_B=w\frac{(x+e+k)(y+e+k)}{(1+m+e+k)(1+k)}.
$$

Advance $B_{k+1}=r_B B_k$ and
$D_{k+1}=r_A D_k + ((r_A-r_B)/e) B_k$. Compute the difference of
the two ratios algebraically by subtracting their affine factors
pairwise. All increments have an analytic limit at $e=0$, giving the
logarithmic continuation with the same recurrence. After the fixed
FP32 or FP64 degree $N$, let $q$ bound both absolute step ratios
and $r$ bound the magnitude of their divided difference. Each bound
uses the affine ratios at $N$ and their limits. For $q<1$ the paired
remainder is bounded by

$$
\frac{q|D_N|}{1-q}+\frac{r|B_N|}{(1-q)^2}.
$$

Require the weighted remainder to lie within unit roundoff times the
computed result magnitude. The term-mass screen includes cancellation
in the seed, the finite prefix, and the paired sum.

[Logarithmic limit](https://dlmf.nist.gov/15.8.E10) ·
[Michel and Stoitsov on paired continuation](https://arxiv.org/abs/0708.0116)

The half-angle Gauss seeds in the [cylinder evaluator](cylinder-appell-evaluator.md)
are a fixed negative-parameter family with a wider certified interval
from their paired coefficient polynomials. Near-one inputs outside the
bounded charts, nonterminating real boundary values on the cut, and
complex arguments remain open.

## Reproducing the checks

The checker uses direct Maple values at the same representable inputs.
The displayed slices hold $a,c$ fixed while varying $b,z$, with a logarithmic
view in $1-z$ up to the nearest representable argument below one.
Additional inputs cover exact limits, transformations, poles, and
randomized parameters. Pass `--stress-near-one` on CPU and CUDA to add
4,096 randomized checks concentrated near $z=1$ and at the endpoint, plus
256 for exact gaps and signed offsets including one representable step
in $c$. Write those runs to a separate output directory and pass the CPU
stress reference file to CUDA.
Coverage and error are reported separately.
The CUDA scaling workload mixes unit-numerator, general, quadratic,
and terminating inputs. Its throughput counts all calls and the
report also gives the fraction returning values on a randomized prefix.

```bash
for precision in float32 float64; do
    warpSPHCore_PRECISION="$precision" python scripts/check_hyp2f1.py \
        --device cpu --maple ~/maple2026/bin/maple \
        --output "results/gauss-integer-gap-coverage/current/cpu-$precision"
    warpSPHCore_PRECISION="$precision" python scripts/check_hyp2f1.py \
        --device cuda:0 --reference "results/gauss-integer-gap-coverage/current/cpu-$precision/maple-values.csv"
done
python scripts/special_function_report.py --input results/gauss-hypergeometric \
    --output results/gauss-hypergeometric/index.html
```

## Comparing coverage revisions

The matched CUDA benchmark evaluates both revisions on one seeded
stream of representable inputs. The same ordered prefix of inputs
returning finite values in both revisions feeds both scaling sweeps.
The current revision also has a sweep over the prefix returning
finite values only in that revision. Both groups use the same batch
sizes and repetitions. Input classification and buffer preparation
occur outside the timed launches. The accuracy grid still uses Maple.
The pool receipt records all four possible finite-return outcomes,
including inputs that only the baseline evaluated.

The benchmark loads the baseline evaluator and its mathematical
dependencies from Git. It compiles both using the same installed
Core scalar type and standalone kernel interface. Run it after
generating the CPU Maple values above.

```bash
for precision in float32 float64; do
    warpSPHCore_PRECISION="$precision" python scripts/benchmark_hyp2f1_coverage.py \
        --baseline edb3764 --reference "results/gauss-integer-gap-coverage/current/cpu-$precision/maple-values.csv" \
        --pool-limit 48000000 --sizes $(awk 'BEGIN { for (i=0; i<=17; i++) printf "%d ", 2^i }') \
        --output results/gauss-integer-gap-coverage
done
python scripts/special_function_report.py \
    --compare Baseline results/gauss-integer-gap-coverage/baseline \
    --compare Current results/gauss-integer-gap-coverage/current \
    --output results/gauss-hypergeometric/index.html
```
