# Direct Appell form of the infinite-cylinder Wendland2 gradient

The [positive volume reduction](cylinder-wendland2-gradient.md#positive-projection-and-exact-endpoint-split)
gives the normalized Wendland2 gradient along the direction toward the
cylinder axis. Work in unit support with axis distance $d>0$ and
cylinder radius $R>0$. Set

$$
a=(d-R)^2,\quad \Delta=4dR,\quad b=a+\Delta,\quad \delta=1-a,\quad
x=\delta/\Delta,\qquad g(v)={}_2F_1(2,\tfrac32;\tfrac92;v).
$$

There is no integrated gradient when $a\ge1$. For $a<1$, the positive
integral is

$$
G_X=\frac{20C_3}{d}\frac{2}{35}\int_a^{\min(1,b)}
  \sqrt{(u-a)(b-u)}\,(1-u)^{7/2}g(1-u)\,du,\qquad C_3=\frac{21}{2\pi}.
$$

For $b\ge1$, make the substitution $t=(u-a)/\delta$ and divide the
dimensionless integral by $\mathrm B(3/2,9/2)=7\pi/256$. This gives

$$
\begin{aligned}
G_X &= \frac{21}{64}\frac{\sqrt\Delta}{d}\,\delta^5 F(x,\delta),\\
F(x,\delta)
 &=\frac{1}{\mathrm B(3/2,9/2)}
 \int_0^1 t^{1/2}(1-t)^{7/2}(1-xt)^{1/2}g(\delta(1-t))\,dt\\
 &= F_3(-\tfrac12,2;\tfrac32,\tfrac32;6;x,\delta).
\end{aligned}
$$

For the last identity, expand the binomial factor in $xt$ and the
Gauss factor in $\delta(1-t)$. The mixed coefficient of orders $m,n$
contains the beta ratio
$(3/2)_m(9/2)_n/(6)_{m+n}$. Its factor $(9/2)_n$ cancels the Gauss
denominator. The two-variable identity follows first in the open
unit square and extends by continuity to both real edges. It places
the full gradient in one shifted Appell value and preserves the
explicit $(1-a)^5$ grazing factor.

## Whole-ring continuation and positive scale

For $b<1$, take the real part of the boundary value of $F(x,\delta)$
for $x>1$. The square root is real and positive for $t<1/x$ and purely
imaginary for $t>1/x$. All other factors on the real interval are real,
so either conjugate boundary value gives the same physical result.
The restriction to $0\le t\le1/x$ follows from taking the real part
of the continued integral.

Equivalently, put $q=1/x$ and rescale the real interval to $0\le s\le1$.
The positive dimensionless factor in this chart is

$$
\begin{aligned}
M(q,\delta)&=\frac{1}{\mathrm B(3/2,3/2)}
 \int_0^1 [s(1-s)]^{1/2}(1-qs)^{7/2}g(\delta(1-qs))\,ds,\\
G_X &=\frac32\frac{\Delta^2}{d}\,\delta^{7/2}M(q,\delta),
\qquad x^{3/2}\Re F(x,\delta)=\frac{32}{7}M(q,\delta).
\end{aligned}
$$

Gauss summation gives $1\le g(v)\le35/8$ for $0\le v\le1$.
The weight is at least $(1-s)^{7/2}$, so
$7/32\le M\le35/8$ and $1\le x^{3/2}\Re F\le20$.
For fixed $R<1$ as $d\to0$, $q\to0$ and $M\to g(1-R^2)$.
The factor $\Delta^2/d=16dR^2$ gives the expected linear approach to
the zero coaxial gradient.

## Clipped limits and coalesced endpoints

The clipped factor is bounded on the full closed square. Its lower
bound is attained at $(x,\delta)=(1,0)$ and its upper bound at $(0,1)$
because the binomial decreases with $x$ and the Gauss factor increases
with $\delta$. In particular,

$$
\frac{\mathrm B(3/2,5)}{\mathrm B(3/2,9/2)}\le F(x,\delta)\le\frac{16}{7}.
$$

The endpoint profiles follow by taking the indicated argument to its
limiting value before evaluating the remaining factor.

| Endpoint | $F(x,\delta)$ |
| --- | --- |
| $x=0$ | $\vphantom{1}{}_2F_1(2,3/2;6;\delta)$ |
| $\delta=0$ | $\vphantom{1}{}_2F_1(-1/2,3/2;6;x)$ |
| $x=1$ | $[\mathrm B(3/2,5)/\mathrm B(3/2,9/2)]\ {}_3F_2(2,3/2,5;9/2,13/2;\delta)$ |

At the far tangency $x=1$, the square root increases the exponent
of $1-t$ by $1/2$, giving the last beta identity. At fixed distance
$|d-R|<1$ as $R\to\infty$, $x\to0$ and $\sqrt\Delta/d\to2$.
The result is the exact planar gradient
$2\pi \int_{|d-R|}^1 rW(r)\,dr$ and gives the peak $3/2$ on the plane.
The normalized function stays bounded as the separate Appell and
elliptic endpoint contributions in the previous split grow like $R^6$.

## Maple checks

[The Maple script](../../maple/cylinder_gradient_appell.mpl) checks
the beta coefficients and normalization, evaluates the named Appell
function directly, and compares the physical gradient against the
independent polar-volume controls. The checks cover clipped, grazing,
and whole-ring interactions, four large-radius controls, the near-axis
limit, and an exact far tangency. Separate endpoint checks cover
$u=0$ on both topologies, the on-side coalesced point, and the planar
limit at three nonzero gaps. At $d=R=1/2$, the tangent formula matches
the exact Catalan value from the independent surface and volume
calculation.

At fixed gap $3/4$, the clipped Appell factor varies from $1.285089$
at $R=2$ to $1.288171$ at $R=512$. The whole-ring examples have
$x=2.153846$ and $149.8330$ and scaled real factors $2.641080$ and
$6.414558$. The largest absolute difference from the polar-volume controls in
this sweep was $5.91\times10^{-41}$. The direct 60-digit Maple
calls took up to 2 ms on the clipped controls and 28 ms on the
whole-ring controls in one local run. These are oracle timings. The
integral representations establish the mathematical reduction and
the real continuation. A bounded-cost device evaluator remains open.

```bash
set -o pipefail
mkdir -p results/cylinder-gradient-appell
bash maple/verify_scripts.sh cylinder_gradient_appell \
  | tee results/cylinder-gradient-appell/maple.log
```

## Conditioning across the clipped chart

The half-space peak $3/2$ bounds the gradient component for any solid at
unit support. Indeed $K_1=20C_3(1-r)^3$ is nonnegative, so integrating
$X K_1$ over the positive $X$ half-ball maximizes that component. Its
integral is $20\pi C_3\int_0^1 r^3(1-r)^3dr=3/2$.

The two arguments of the shifted function also have bounded sensitivity.
The positive Euler integral gives
$|F_x|\le (35/16)\mathrm B(5/2,4)/\mathrm B(3/2,9/2)<0.706$
by applying $g\le35/8$ and $1-xt\ge1-t$ after differentiating.
The other derivative is nonnegative and maximal at $(x,\delta)=(0,1)$.
Gauss summation gives $0\le F_\delta\le32/7$ there. Together with
$F\ge65536/(24255\pi)$ this bounds the relative change of $F$ by
$6.136\max(|\Delta x|,|\Delta\delta|)$ between any two points of the
unit square. At exact arguments a relative error in the supplied $F$
carries unchanged into $G$ and its absolute effect divided by $3/2$ can
only be smaller. This gives a radius-independent accuracy target for the
missing special-function evaluator.

## Finite-precision assembly on clipped arcs

The dense reference sums the defining Appell function in the angular
argument $x$. Write $F=\sum_{n\ge0}w_n x^n H_n(\delta)$, where
$w_n=(-1/2)_n(3/2)_n/[(6)_n n!]$ and
$H_n={}_2F_1(2,3/2;6+n;\delta)$. Euler's integral, or its positive
series coefficients, gives $1\le H_n\le H_0(1)=16/7$.
For $n\ge1$, the weights have one sign and
$|w_{n+1}/w_n|<n/(n+6)$. The absolute tail starting at $n$ is therefore
at most $(16/7)|w_n|x^n(n+5)/5$. The offline checker uses 40 digits
and a $10^{-19}$ absolute tail budget for $F$. At $x=\delta=1$ the
direct sum needs 35 terms for relative error below $2^{-24}$ and
2,024 for $2^{-53}$, as checked against the Catalan value. This cost
rules out porting this summation to Warp. [Reference implementation](../../scripts/cylinder_gradient_reference.py)

On the 123,392 clipped chart cells, Warp computes $x$, $\delta$ and
the physical scale in Core precision. The experiment evaluates the
shifted $F_3$ offline at those *rounded* arguments, rounds its result
once to the same precision, and multiplies on the device. The maximum
absolute FP32 error was $0.0000283\%$ of the unit-support planar peak
of $1.5$, on both CPU and CUDA. FP64 reached $5.93\times10^{-14}\%$
against the binary64-stored reference. At $R/h=16$ and signed gap
$+0.75h$, FP32 CUDA gave $0.01324232947$ against $0.01324232779$.
The clipped chart covers $R/h\le8$; extra probes extend to 2,048.
The experiment isolates geometric rounding and final scaling. Complete
clipped throughput and the accuracy of a device implementation of
this shifted $F_3$ remain open. [Per-query fields](../../results/cylinder-gradient/cylinder-gradient.html) · [Radius sweep](../../results/cylinder-gradient/clipped-gradient.png) · [Independent elementary enclosure](cylinder-gradient-bounds.md)
