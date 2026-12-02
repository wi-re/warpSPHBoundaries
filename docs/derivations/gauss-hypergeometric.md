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

The half-angle Gauss seeds in the [cylinder evaluator](cylinder-appell-evaluator.md)
are a fixed negative-parameter family with a wider certified interval
from their paired coefficient polynomials. General near-one continuation,
nonterminating real boundary values on the cut, and complex arguments
remain open.

## Reproducing the checks

The checker uses direct Maple values at the same representable inputs.
Its four displayed slices hold $a,c$ fixed while varying $b,z$.
Additional inputs cover exact limits, transformations, poles, and
randomized parameters. Coverage and error are reported separately.
The CUDA scaling workload mixes unit-numerator, general, quadratic,
and terminating inputs. Its throughput counts all calls and the
report also gives the fraction returning values on a randomized prefix.

```bash
for precision in float32 float64; do
    warpSPHCore_PRECISION="$precision" python scripts/check_hyp2f1.py \
        --device cpu --maple ~/maple2026/bin/maple
    warpSPHCore_PRECISION="$precision" python scripts/check_hyp2f1.py \
        --device cuda:0 --reference "results/gauss-hypergeometric/cpu-$precision/maple-values.csv"
done
python scripts/special_function_report.py --input results/gauss-hypergeometric \
    --output results/gauss-hypergeometric/index.html
```
