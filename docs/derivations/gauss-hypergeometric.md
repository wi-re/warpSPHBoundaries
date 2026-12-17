# Real Gauss hypergeometric evaluator

Warp callers use `hyp2f1(a, b, c, z)` at Core's scalar precision. It is a
standalone special function. Only this general library may use up to
128 FP32 or 256 FP64 iterations per chart. The [straight-edge wall
trace](triangle-polygon-moments.md) evaluates its own two short continued
fractions and has no dependency on this evaluator.

The series charts screen cancellation by comparing absolute term mass
with $M=64$ times the magnitude of the result. A failed chart can yield
to another chart. Unresolved inputs, poles and non-real values return
NaN. Recognized positive divergent limits at $z=1$ return infinity.

**Coverage target.** $|a|,|b|,|c|\le2$ on the principal real branch, and
terminating polynomials $F(-m,b;c;z)$ with $m\le16$ and $|b|,|c|\le2$ on
the whole real axis, each with relative condition number $\kappa\le64$
and $|F|$ at least $2^{p}$ times the smallest normal number ($p=24$ or
$53$), up to the largest finite output.
Here $\kappa=\sum_{x\in\{a,b,c,z\}}|x\,\partial_xF|/|F|$; exact
terminating integers and $z=1$ are excluded from the sum. Report
unresolved inputs by region, including those outside the target.

**Accuracy target.** Check every finite result against
$|\tilde F-F|\le Mu(|F|+|F|\kappa)$, including outside the target.
The mass screen limits amplification through summation. It cannot bound
individual term errors or guarantee the convergence of a rational
recurrence. Finite samples cannot establish continuous coverage.

| Chart | Domain and evaluation |
| --- | --- |
| Terminating | Either numerator is $-m$ with $m$ at most the series cap. The polynomial is summed in one of four exact forms, in order of increasing argument magnitude: in $z$; Pfaff, $(1-z)^mF(-m,c-b;c;z/(z-1))$; [DLMF 15.8.7](https://dlmf.nist.gov/15.8.E7) in $1-z$; [DLMF 15.8.6](https://dlmf.nist.gov/15.8.E6) in $1/z$. It extends across $z=1$. At a denominator pole the degree must precede the first vanishing denominator. |
| Local | Real $a,b,c$ and $|z|<1$, with no denominator pole. The series stops on its tail bound, at most the cap of 128 terms in FP32 or 256 in FP64. |
| Transformed | Real $z<1$. Pfaff maps negative arguments to $z/(z-1)$. Euler can reduce numerator magnitudes or give nonnegative series coefficients. The $c=2a$ or $c=2b$ quadratic transform uses $(z/(2-z))^2$. For $z<-1$, Pfaff followed by the near-one continuation in $1/(1-z)$. The transformed value is checked before rescaling. |
| Unit numerator | $F(1,b;c;z)$ for $0<b<c$ where the finite Gauss fraction bracket closes. Symmetry also covers $F(a,1;c;z)$. The $z=1$ limit is known in this family. |
| Near-one continuation | For $0<1-z<1$, expand the two Frobenius branches in $1-z$. Within $1/8$ of an integral gap $c-a-b$, advance the coinciding coefficients together. At $z=1$, use Gauss's gamma ratio when $c-a-b>0$, or return the recognized positive divergent limit when $a,b>0$, $c-a-b\le0$, and $\Gamma(c)>0$. The continuation uses bounded gamma arguments. |
| Exact reductions | $z=0$, a zero numerator, matching numerator and denominator, the real logarithm, inverse sine and inverse hyperbolic tangent families, and the complete elliptic $K,E$ families. |

**Chart order.** A series in an argument $t$ converges like $|t|^n$.
The direct series goes first for $|z|\le 1/2$. For negative arguments, try
the Pfaff series in $z/(z-1)$ first if the short direct series has not
resolved the value. For $z<-1$, the two near-one continuations in
$1/(1-z)$ follow. The other Pfaff orientation can supply nonnegative
series coefficients when one numerator is negative and the other lies
between zero and $c$. For positive arguments, try a nonnegative direct
or Euler series early when $z^N\le u$, where $N$ is the series cap.
This estimates cost. The termwise remainder test determines convergence.
The remaining charts use the near-one continuation and any untried direct
or Euler forms with the same series limits.

[Transformations](https://dlmf.nist.gov/15.8) ·
[Special cases](https://dlmf.nist.gov/15.4) ·
[Gauss fraction](https://dlmf.nist.gov/15.7)

## Bounded evaluation

For the local series $t_n=(a)_n(b)_n z^n/((c)_n n!)$. After term $n$,
each absolute affine ratio is bounded by its value at $n+1$ or its
limit 1 at infinity, since each affine ratio is monotone before taking
its absolute value. Pairing the two numerators with the two denominators
in both orders gives a geometric ratio bound $q$. If $q<1$, the
remaining magnitude is at most $|t_n|q/(1-q)$ in exact arithmetic.
The series stops at the first term where this bound is within unit
roundoff times the absolute term mass, or returns NaN at the cap of
128 terms in FP32 and 256 in FP64. Compensated summation keeps the summation error at first order,
and the mass screen above bounds the cancellation. When both affine ratios
in a pairing lie in $[0,1]$ at every future index, use $|z|$ directly.
For example, for $c>0$, $-1\le a\le1$ and $-1\le b\le c$, both
$(a+k)/(k+1)$ and $(b+k)/(c+k)$ are in $[0,1]$ for $k\ge1$.

If $c$ is subnormal, sum the same series multiplied by $c/u$. Its first
two terms are $c/u$ and $abz/u$, evaluated without dividing by $c$.
All later ratios are unchanged. In the terminating charts a shifted
denominator with a nonzero subtraction residual is distinct from its
rounded integer. The denominator pole test uses this residual.

Transformed parameters such as $c-b$, $1-d$ or $1-b-m$ are rounded, and
an affine factor of a later term can cancel back to the original small
value ($c-(c-b)=b$, $1-b-m+(m-1)=-b$). The series therefore takes the
TwoSum residual of each parameter and adds it inside every affine factor.
Such a near-cancelling sum is exact by Sterbenz's lemma, so the factor
keeps the accuracy of the original parameter. The polynomial forms
round each shifted parameter once ($-b-(m-1)$ with $m-1$ exact) and apply
the power $|z|^m$ or $|1-z|^m$ as two half powers, so that a
representable result does not overflow in the power alone.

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

### Near-one continuation

Set $w=1-z$, $d=c-a-b$ and $G(x)=1/\Gamma(x)$. For noninteger $d$,

$$
F(a,b;c;z)=
\frac{G(c-a)G(c-b)}{G(c)G(d)}F(a,b;1-d;w)+
w^d\frac{G(a)G(b)}{G(c)G(-d)}F(c-a,c-b;1+d;w).
$$

At $z=1$ with $d>0$, the first coefficient is the Gauss limit, including
zeros when $c-a$ or $c-b$ is a nonpositive integer. The reciprocal form
keeps those zeros well defined. When a reciprocal-gamma product is outside
the normal range, rescale each nonzero factor by powers of two. Two steps
per factor suffice to bring its magnitude into $[2^{-30},2^{30}]$ in
FP32 or $[2^{-250},2^{250}]$ in FP64. The two products and their quotient
then stay normal. Restore the net power in the quotient by multiplying
successive powers with the same sign in their exponent.
For $a,b>0$ and $d\le0$ the sign of the divergence is the sign of
$\Gamma(c)$. The alternating signs on intervals between its poles
admit positive infinity for $c>0$ or even $\lfloor c\rfloor$.

The gamma recurrence uses a bounded argument window of 20 in FP32 and
32 in FP64 for $a,b,c,c-a,c-b,d$. Reflection gives
$|G(x)|\le\Gamma(1-x)/\pi$ for negative $x$, so the square of the
factorial at either bound fits the corresponding exponent range.
On the positive side, the inverse square of the preceding factorial is
normal. These estimates give headroom for the coefficient products and
bound recurrence depth. Near gamma zeros, the connection formula still
depends on the representability of its quotients and weighted terms.
A Pfaff caller passes
$c-b$ together with its TwoSum residual, so that $c-(c-b)$ recovers a
small $b$ to working accuracy.

On $0<w<1$, both local series must stop within the cap. Its mass is
the weighted sum $|C_1|m_1+|C_2|m_2$ of the two branch masses, screened
against $M|F|$. The gamma coefficients have poles at integral $d$, where
the two branches cancel like $1/|d-\operatorname{round}(d)|$. Within
$1/8$ of an integer the paired form below is used first. If it is
rejected at a nonintegral gap, the general formula can still succeed
when one branch is suppressed, as for a numerator much smaller than one.
The power is applied as two factors $w^{d/2}$ to retain a representable
weighted branch when $w^d$ alone is outside the normal range.

For each reciprocal gamma argument, use the gamma recurrence to reduce
to $G(1+t)$ with $t=x-\operatorname{round}(x)$ in $[-1/2,1/2]$. Evaluate
$G(1+t)$ as $1+tP(t)$. The coefficients are the Taylor coefficients
$a_n$ of $G(1+t)$ after $a_0=1$, in reverse order. The logarithmic
derivative of the Weierstrass product gives

$$
na_n=\gamma a_{n-1}+\sum_{j=2}^n(-1)^{j+1}\zeta(j)a_{n-j}.
$$

[Maple 75](../../maple/75_reciprocal_gamma.mpl) derives the constants
and checks the tails for $|t|\le9/16$, including the two arguments
used in a divided difference. Each product factor obeys
$|(1+v)e^{-v}|^2\le\exp(|v|^2)$ by $1+x\le e^x$. On $|t|=4$ this gives
$|G(1+t)|\le M_4=\exp(4\gamma+8\zeta(2))$. Sum absolute omitted
terms through degree 34 and use $|a_n|\le M_4/4^n$ thereafter by
Cauchy's estimate. Apply the same bound to the differentiated series
to control the divided difference by the mean value theorem.

| Degree | Value tail | Derivative tail |
| --- | ---: | ---: |
| 13 (FP32) | $6.70\,10^{-11}$ | $1.68\,10^{-9}$ |
| 21 (FP64) | $7.64\,10^{-20}$ | $3.01\,10^{-18}$ |

These are truncation estimates before coefficient rounding and arithmetic.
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

To avoid division at zeros of $G$, absorb $G(a)G(b)$ into both
$A_0$ and $B_0$ before subtracting. For $x=a+m$ compute $G(a)$ and
$(a)_m D(x)$, where $D(x)=(G(x+e)-G(x))/e$. Then
$(a)_m G(x+e)=G(a)+e(a)_mD(x)$. Apply the same identity to $b$.
For $x\ge1/2$ use the reciprocal gamma polynomial's divided difference,
reducing both arguments by rounding their midpoint so the reduced
coordinates lie in $[-9/16,9/16]$. Below $1/2$, shift upward and use

$$
G(x)=xG(x+1),\qquad D(x)=G(x+1)+(x+e)D(x+1).
$$

This recurrence remains regular at $e=0$ and at nonpositive integer $x$.
For $m>0$, the normalized power increment uses
$\log(w)\operatorname{exprel}(e\log w)$, where
$\operatorname{exprel}(x)=(\exp x-1)/x$. Evaluate this factor as
$(s-1)/\log s$ for $s=\exp x$, with limit one at $s=1$.

For $m=0$, combine the power and gamma factors before forming the seed.
Let $P(e)=(G(1+e)-1)/e$, $x=eP(e)$ and $\gamma=P(0)$. Then
$w^eG(1+e)=\exp(eL_B)$, where

$$
L_B=\log(w e^\gamma)+(P(e)-\gamma)+\frac{\log(1+x)-x}{e}.
$$

The divided difference in the seed is
$L_B\operatorname{exprel}(eL_B)$. Use the sum of the three absolute
terms in $L_B$, multiplied by the exponential factor, for the seed mass.
Evaluate $P(e)-\gamma$ as $e$ times the existing Horner polynomial
with its constant coefficient removed. The last term has limit zero
and the condition on $e$ gives $|x|<0.083$. An absolute error of
order $u|x|$ in the logarithm correction contributes order
$u|P(e)|$ after division. Near $w=e^{-\gamma}$, use
$\log1p((w-e^{-\gamma})/e^{-\gamma})$ with the rounding residual
of $e^{-\gamma}$. The subtraction of the rounded constant is exact
by Sterbenz's lemma. For smaller $w$, use
$\log(w e^\gamma)$ and scale a subnormal $w$ by $1/u$ before taking
the logarithm, subtracting the same logarithmic scale afterward.
Arithmetic errors in the seed are checked separately from the tail.

On the Taylor interval $|a|,|b|,|a+e|,|b+e|,|c|\le1/2$ and $m=0$,
use $G(t)=tU(t)$ with $U(t)=G(1+t)$. Here $e=c-a-b$, so
$(a+e)(b+e)-ab=ec$. Write $Q=U(a)U(b)$ and
$R=U(a+e)U(b+e)U(-e)$. After dividing both seeds by $G(c)$, they are

$$
D_0=\frac{R+(ab/c)\bigl((R-Q)/e-Q L_B\operatorname{exprel}(eL_B)\bigr)}{U(c)},
qquad B_0=\frac{(ab/c)Q\exp(eL_B)}{U(c)}.
$$

The first term in $D_0$ preserves the contribution proportional to $c$
before division. Compute $(R-Q)/e$ by three product differences using
the existing polynomial divided differences of $U$. The seed mass sums
their absolute magnitudes, including the weighted contribution of the
power increment. Compute $ab/c$ by dividing the smaller numerator
factor first. For subnormal $c$, scale $c$ and the other numerator by
$1/u$ before dividing. Divide both seeds by $\max(1,|ab/c|)$ and restore
this common scale after summation. The ordinary term and divided
difference still advance with the same linear pairing recurrence.

At term $k$ let $r_A$ and $r_B$ be the recurrence ratios of the regular
and second series:

$$
r_A=w\frac{(x+k)(y+k)}{(1+m+k)(1-e+k)},\qquad
r_B=w\frac{(x+e+k)(y+e+k)}{(1+m+e+k)(1+k)}.
$$

In exact arithmetic $x+e=c-b$ and $y+e=c-a$ (or $a$ and $b$ after
Euler's transformation for $m<0$). The pairing receives these from the
caller with their TwoSum residuals instead of forming $x+e$, which would
lose the relative accuracy of a small $c-b$ in the prefix coefficient
$G(x+e)G(y+e)$ and in $r_B$.

Advance $B_{k+1}=r_B B_k$ and
$D_{k+1}=r_A D_k + ((r_A-r_B)/e) B_k$. Compute the difference of
the two ratios algebraically by subtracting their affine factors
pairwise. All increments have an analytic limit at $e=0$, giving the
logarithmic continuation with the same recurrence. After each term $N$,
let $q$ bound both absolute step ratios and $r$ bound the magnitude of
their divided difference. Each bound uses the affine ratios at $N+1$ and
their limits. For $q<1$ the paired remainder is bounded by

$$
\frac{q|D_N|}{1-q}+\frac{r|B_N|}{(1-q)^2}.
$$

Stop when the weighted remainder lies within unit roundoff times the
computed result magnitude, or return NaN at the series cap. The
term-mass screen includes cancellation in the seed, the finite prefix,
and the paired sum.

[Logarithmic limit](https://dlmf.nist.gov/15.8.E10) ·
[Michel and Stoitsov on paired continuation](https://arxiv.org/abs/0708.0116)

## Qualification

[`tests/test_hypergeometric_library.py`](../../tests/test_hypergeometric_library.py)
evaluates `hyp2f1` on CPU and CUDA at exact binary inputs. Maple
([`maple/hypergeometric_reference.mpl`](../../maple/hypergeometric_reference.mpl))
evaluates `hypergeom` on the same rationals at 60 digits or higher
where needed, together with $|F|\kappa$ from central differences in
the relative parameter perturbation and the exact $z$ derivative.
It evaluates terminating polynomials and their derivatives from exact
finite sums. The inputs cover the declared
box on every region of the real axis, terminating polynomials up to
degree 16 across $z=1$ and at large $|z|$, near-integer gaps $c-a-b$ at
$z\to1$ including one-ulp offsets, one parameter much smaller than the
others (with $|a|,|c|$ up to 4, where $z<-1$ reaches the near-one route
through $c-(c-b)$), the closed forms, poles, random parameters up to 16
outside the box, and two former straight-edge parameter families retained
as standalone regression cases, $F(1/2,42-i;85/2;z)$ for $i\le21$,
$0\le z\le7/8$, and $F(a-83/2,a;85/2;\zeta)$ for $a\in\{41,42\}$,
$0\le\zeta\le225/289$.

The test asserts the accuracy rule for every finite result, a non-finite
result for every singular, non-real or out-of-range reference, and
a finite result on sampled inputs in the target and on the former wall
families. Every representable finite reference needs a finite condition estimate. It prints the largest error in units of $u(1+\kappa)$ and the
observed coverage outside the box by region.
`scripts/benchmark_special_functions.py` measures CUDA throughput per
region.
