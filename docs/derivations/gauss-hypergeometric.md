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
| Transformed | Real $z<1$. Pfaff maps negative arguments to $z/(z-1)$, Euler can reduce numerator magnitudes, and the $c=2a$ or $c=2b$ quadratic transform uses $(z/(2-z))^2$. For $z<-1$, Pfaff followed by the near-one continuation in $1/(1-z)$. The transformed value is checked before rescaling. |
| Unit numerator | $F(1,b;c;z)$ for $0<b<c$ where the finite Gauss fraction bracket closes. Symmetry also covers $F(a,1;c;z)$. The $z=1$ limit is known in this family. |
| Rational continuation | For negative arguments with $a<c$, $b<c$, and $\max(a,b)>0$, use Luke's rational recurrence with an a-posteriori remainder bound. For $0<z<1$, Pfaff maps to the same chart when the transformed parameters satisfy those conditions. |
| Near-one continuation | For $0<1-z<1$, expand the two Frobenius branches in $1-z$. Within $1/8$ of an integral gap $c-a-b$, advance the coinciding coefficients together. At $z=1$, use Gauss's gamma ratio when $c-a-b>0$, or return the positive divergent limit when $a,b>0$ and $c-a-b\le0$. The continuation uses bounded gamma arguments. |
| Exact reductions | $z=0$, a zero numerator, matching numerator and denominator, the real logarithm, inverse sine and inverse hyperbolic tangent families, and the complete elliptic $K,E$ families. |

**Chart order.** A series in an argument $t$ converges like $|t|^n$, so
the charts are tried in order of their argument. The local series goes
first for $|z|\le1/2$. For $-1\le z<-1/2$ the Pfaff series in
$z/(z-1)$ (at most $1/2$) and Luke's chart go first. For $z<-1$, Luke's
chart, then the Pfaff series, then the near-one continuation in
$1/(1-z)$: the Pfaff series avoids the branch cancellation of the
connection formula when it converges within the cap. For $1/2<z<1$,
terminating Euler forms, Luke's chart after Pfaff, and the near-one
continuation go first. The long local and Euler series are the last
resort. The first accepted chart supplies the result.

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
and the mass screen above bounds the cancellation.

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
denominator, and the quotient update. The limiting characteristic roots
of the scaled recurrence are $(1+\sqrt v)^2/4$, $u/4$, and
$(1-\sqrt v)^2/4$. Their first two give the ratio
$q=(1-\sqrt v)/(1+\sqrt v)$, and the approximant errors contract
asymptotically by $q^2$ per order. Let $\rho$ be the largest of $q^2$
and the last two observed contractions $|r_n-r_{n-1}|/|r_{n-1}-r_{n-2}|$.
If later errors contract by at most $\rho$, the error of $r_n$ is at most
$\rho|r_n-r_{n-1}|/(1-\rho)$. Accept the first positive $r_n$ from order
5 for which $\rho<1$ and this remainder is within unit roundoff of $r_n$,
or whose change is exactly zero, up to the series cap. Recent contractions need not persist,
and rounding can make consecutive approximants equal. These tests are
heuristics. Check the resulting values against Maple. For positive $z$
the Pfaff argument is $-z/(1-z)$, so the negative chart receives $u=z$
and $v=1-z$ directly.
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
keeps those zeros well defined. Code uses $|a|,|b|,|c|,|c-a|,|c-b|,|d|\le16$
to bound the recurrence depth and keep the reciprocal gamma products
within the exponent range away from their zeros. A Pfaff caller passes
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
The normalized power increment is $\log(w)(\exp(e\log w)-1)/(e\log w)$.
Its relative-exponential factor is evaluated as $(s-1)/\log s$ for
$s=\exp(e\log w)$, with limit one at $s=1$.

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
evaluates `hypergeom` on the same rationals at 40 digits, together with
$|F|\kappa$ from central differences in the relative parameter
perturbation and the exact $z$ derivative. The inputs cover the declared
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
