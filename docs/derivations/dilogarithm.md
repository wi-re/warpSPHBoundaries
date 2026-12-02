# Imaginary dilogarithm on the unit disk

The [planar-face terms](boundary-coupling-integrals.md#dilogarithm-inputs-for-planar-faces),
the cap logarithms and the [cylinder tangency weight](infinite-cylinder-endpoints.md#4-exact-simplifications-on-the-side-and-at-tangency)
use the imaginary part of the principal dilogarithm. For $z=x+iy$
in the closed unit disk this part is odd in $y$ and vanishes on the real
axis, including at $z=1$.

## Bounded logarithmic coordinate

For $x\le1/2$ put $w=-\log(1-z)=u+iv$. The derivative of
$\operatorname{Li}_2(1-e^{-w})$ is $w/(e^w-1)$. Integrating its
Bernoulli expansion gives

$$
\operatorname{Li}_2(1-e^{-w})=
w-\frac{w^2}{4}+w^3 P(w^2),\qquad
P(s)=\sum_{n=1}^\infty\frac{B_{2n}}{(2n+1)!}s^{n-1}.
$$

The reduced domain gives $|w|\le\pi/3$. To see this, write
$1-z=r e^{i\theta}$. The intersection of $\operatorname{Re}(1-z)\ge1/2$
and $|z|\le1$ gives
$1/(2\cos\theta)\le r\le 2\cos\theta$ and $|\theta|\le\pi/3$.
Therefore $|w|^2\le\theta^2+\log^2(2\cos\theta)$.
This upper bound increases for $0\le\theta\le\pi/3$ since
$\log(2\cos\theta)\tan\theta\le\sin\theta\le\theta$.
[Logarithmic expansion and reflection, Maximon §§3 and 5](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=150847)

Horner evaluation keeps $P(w^2)=p+i vq$ in real scalars. Multiply the
imaginary factor by $v$ only after the finite contraction:

$$
\operatorname{Im}\operatorname{Li}_2(1-e^{-w})
=v\left[1-\frac u2+(3u^2-v^2)p+u(u^2-3v^2)q\right].
$$

With $N$ retained coefficients,
$|\operatorname{Im}w^{2n+1}|\le(2n+1)|w|^{2n}|v|$ bounds the
truncation by
$2\zeta(2N+2)|v|\,6^{-2N-2}/(1-1/36)$.
The Warp evaluator uses $N=5$ in FP32 and $N=10$ in FP64. These bounds
are below $9.5\times10^{-10}|v|$ and $1.6\times10^{-17}|v|$,
respectively. Floating-point log, angle and contraction errors are
measured separately. [Bernoulli coefficient bound](https://dlmf.nist.gov/25.6.E2)

## Reflection and small imaginary parts

For $x>1/2$, reflect with $z'=1-\bar z$. The reflected point stays in
the disk and has real part below $1/2$. Using the principal logarithms
in Euler's identity gives

$$
\operatorname{Im}\operatorname{Li}_2(z)
=\operatorname{Im}\operatorname{Li}_2(z')+
  \log|z|\,\operatorname{atan2}(y,1-x)
- \log|1-z|\,\operatorname{atan2}(y,x).
$$

Near the unit rim, first form $\delta=|z|^2-1$ as
$y^2-(1-x)(1+x)$ before rounding $1+\delta$.
If $p$ is the rounded $1+\delta$, evaluate
$\log(p)+[\delta-(p-1)]/p$. This retains the first-order change when
$p$ rounds to one or loses low bits. The same computation gives the
logarithmic coordinate on the other half of the disk.
[Principal reflection](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=150847)

For very small $|y|$, form the real-axis derivative before the
multiplication by $y$. For $x<1$ the coefficient is
$-\log(1-x)/x$, with limit $1$ at $x=0$. On the reduced half-disk it
comes from the same imaginary factor at $v=0$, divided by $1-x$.
On the right half-disk $x>1/2$ the elementary quotient is well defined.
This avoids rounding a subnormal intermediate angle to zero. Expanding
the angle in the line integral definition bounds the relative
small-$y$ approximation by $[|y|/\min(1,1-x)]^2/3$ before the
Bernoulli truncation. At the thresholds $2^{-100}$ in FP32 and
$2^{-1000}$ in FP64 the ratio is small even at the nearest
representable $x<1$. If a rim coordinate rounds to $x=1$ while keeping
tiny nonzero $y$, the leading limit is $y(1-\log|y|)$ with error
$O(y^2)$ from the same reflection identity.

## Reproduction

The [Warp evaluator](../../src/warpSPHBoundaries/fluxbridge/math/dilogarithm.py)
returns a single scalar. For endpoint differences in wall terms, measure
the assembled quantity at its geometry milestone.

Run the [Maple identity checks](../../maple/49_dilogarithm.mpl) and
the [standalone sweep](../../scripts/check_dilogarithm.py) in the Warp
environment. The latter uses Maple's principal polylogarithm independently
at the exact binary input coordinates. The accuracy grid includes the
unit rim, both conjugates, the reflection switch, the approach to one and
subnormal imaginary parts. The random timing workload is uniform over
the disk with matching seeds per precision. The timing harness captures
wall time, CUDA event time and compiler resource counts.
The [interactive evaluation](../../results/special-functions/index.html#imli2)
reads pointwise comparisons, input grids, work estimates and timing trials
from the standalone runs.

```bash
bash maple/verify_scripts.sh 49_dilogarithm
for precision in float32 float64; do
    warpSPHCore_PRECISION="$precision" python scripts/check_dilogarithm.py \
        --device cpu --maple ~/maple2026/bin/maple
    warpSPHCore_PRECISION="$precision" python scripts/check_dilogarithm.py \
        --device cuda:0 --reference "results/dilogarithm/cpu-$precision/maple-values.csv"
done
python scripts/special_function_report.py
```
