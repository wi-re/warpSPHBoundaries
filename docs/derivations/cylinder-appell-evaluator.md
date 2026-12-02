# Standalone cylinder Appell evaluator

The [physical Appell identities](infinite-cylinder-endpoints.md#2-all-three-weighted-values-in-terms-of-appell-f3)
give these three normalized endpoint values for a half-arc:
$\mathcal L$, $H\mathcal T_0$, and $\mathcal T_1/H$. The clipped inputs
are $a/s$ and $x=(s-a)/(b-a)$. The whole-ring inputs are $\lambda=a/b$
and $q=b/s$. Both charts use coordinates in $[0,1]^2$ with $s=H^2$.
They coincide at $x=q=1$, where $\lambda=a/s$. At the axis
$\lambda=1$ the three weights are elementary. The bare inverse-radius
weight diverges at $a=0$ on a positive-length arc. The [on-side physical
expression](infinite-cylinder-endpoints.md#4-exact-simplifications-on-the-side-and-at-tangency)
cancels its coefficient before forming a wall term.

## Finite polynomial contractions

Split the arc at $t=u/s=1/2$ as in the [smooth-factor split](infinite-cylinder-endpoints.md#5-a-bounded-real-approximation-of-the-three-cylinder-weights).
Approximate $A,B,C,P$ on $[0,1/2]$ with fixed degree-ten polynomials
in FP32 and degree-twenty polynomials in FP64. The same degrees on
$[0,1/2]$ approximate $D(z)=1/\sqrt{1-z}$ for the short lower arc.
The low-$x$ clipped upper contraction also uses $D$ on $[0,5/8]$,
with degrees 13 and 25. The [coefficient generator](../../scripts/generate_cylinder_appell_coefficients.py)
bounds the emitted real polynomials by converting a Taylor residual
to Bernstein coefficients on 32 subintervals and adding the Taylor
tail. The maximum absolute coefficient-approximation bound among
these smooth factors is $3.27\times10^{-9}$ in FP32 and
$5.62\times10^{-17}$ in FP64. Device arithmetic and seed errors
are checked separately.

On the lower arc write $t=a_0+(t_1-a_0)v^2$, where $a_0=a/s$,
$t_1\le1/2$ is the interval end, and $z$ is the squared sine of the
half-angle at that end. For $z\le1/2$, the Jacobian factor $D(zv^2)$
is bounded and its polynomial can be contracted analytically. The
moments $M_{jk}=\int_0^1 v^{2j}t^k\,dv$ obey
$M_{j0}=1/(2j+1)$ and

$$
(2j+2k+1)M_{jk}=t_1^k+2ka_0 M_{j,k-1}.
$$

For $z>1/2$, the far root $b/s$ is at most $2t_1-a_0\le1$.
Use the finite conic recurrence with the boundary evaluation
$t_1^k\sqrt{(t_1-a_0)(b/s-t_1)}$. The two square-root seeds come
from one existing weighted Carlson duplication. At $a=0$ take the
finite square-root seed by its elementary half-angle formula.

For $x>5/8$ and for the whole ring, use the
finite cubic recurrence of the derivation. Start at the physical
endpoint where the cubic vanishes. Use positive Carlson forms to
compute the finite $J_1$ seed and form $\alpha J_0$ directly.
At tangency the latter product is zero.

### Backward moments for the clipped upper interval

For clipped $x\le5/8$, put $y=1-a_0$, $v=(1-t)/y$ and
$w=\min(y,1/2)/y$. Thus $1/2\le w\le1$. Compute the complementary
width from $\max(1/2-a_0,0)/y$ to resolve the split at $a_0=1/2$.
Define

$$
Q(v)=v(1-v)(1-x+xv),\quad C_k=\mathrm B(k+1/2,1/2),\quad
S_k=w^{-(k+1/2)}\int_0^w\frac{v^k\,dv}{\sqrt{Q(v)}},\quad R_k=S_k/C_k.
$$

Let $r=\sqrt{1-w}$ and $\eta=(1-r)/(1+r)$. Substituting
$\sqrt{1-v}=r+(1-r)u$ gives the normalized incomplete beta seed

$$
b_{k0}=w^{-(k+1/2)}\mathrm B_w(k+1/2,1/2)
=\frac{2}{(1+r)(k+1/2)}
 {}_2F_1(1/2-k,1;k+3/2;-\eta).
$$

Only $k=N,N+1$ needs this Gauss evaluation, where $N$ is the number
of weight polynomial terms. At $k=1$ use
$(\operatorname{atan2}(\sqrt w,r)-\sqrt w\,r)/(w\sqrt w)$.
The Gauss coefficients in $\eta$ have successive ratio
$(2k+1-2j)/(2k+1+2j)$ for $j\ge1$. Degrees 12 and 23 put the
first omitted term in the alternating tail for FP32 and FP64.
Its magnitude at $\eta=1$ bounds the polynomial truncation error.
The [coefficient generator](../../scripts/generate_cylinder_appell_coefficients.py)
emits those polynomials and the bounds. The beta recurrence

$$
(k+j+1)b_{k,j+1}=(j+1/2)b_{kj}+r(1-w)^j
$$

integrates the existing $D(x(1-v))$ polynomial for $S_1,S_N,S_{N+1}$.

The derivative of $v^k\sqrt Q$ gives a backward cubic recurrence.
With $\rho=x/(1-x)$ and $\epsilon_k=1/[4(k+1)(k+2)]$, it reads

$$
R_k=w(1-\rho)R_{k+1}+w^2\rho(1+\epsilon_k)R_{k+2}
    +\frac{r\sqrt{1-x(1-w)}}{(k+1/2)(1-x)C_k}.
$$

The two moment coefficients are nonnegative when $\rho\le1$.
Their homogeneous large-order roots are $w$ and $-w\rho$.
When $w\rho>1$, propagate an alternating homogeneous response
from $(1,-1)$ at the two high orders and correct the residual at
$S_1$ along that response. In this region the absolute coefficients
sum to at least $w(\rho-1)+w^2\rho\ge1$ and the signs preserve
the alternation. Its first-moment response is therefore nonzero.
The weight and response contractions both use Horner evaluation
in $yw$ with shared recurrence coefficients. The direct angle contracts
$S_k-yw S_{k+1}$. Every sweep has a degree fixed by Core precision.

At $w=1$, the exact moments also satisfy
$S_k=C_k\,{}_2F_1(1/2,1/2;k+1;x)$ by the substitution $v\mapsto1-v$.
This and the two half-angle seeds are concrete real Gauss families
in the cylinder calculation. The ordinary complete Gauss seeds at
$(1/2,\pm1/2;1;m)$ already have their Carlson equivalents.
The [term inventory](boundary-coupling-integrals.md#hypergeometric-alternatives)
also identifies Gauss representations of elementary straight-edge
remainders. [Euler's Gauss integral](https://dlmf.nist.gov/15.6.E1)

The circle logarithm uses the existing unit-disk dilogarithm.
Near $z=1$ its reflection combines $\log|1-z|$ with the geometric
logarithm through
$|1-z|=2\sqrt{t_1}/(\sqrt{b/s}+\sqrt{a/s})$. This preserves the small
endpoint value when the individual logarithms are large. At exact
far tangency a single dilogarithm supplies the log value for the
whole arc.

## Independent validation

The [checker](../../scripts/check_cylinder_appell.py) compares the
exact binary arguments with direct Maple Appell values in the
interior clipped chart. The whole ring and near-tangent clipped
points use the Maple-checked identities evaluated with exact Taylor
coefficients and independent high-precision Legendre primitives.
A 96-coefficient offline series has smooth-factor tail bounded by
$2^{-95}$. The [Maple controls](../../maple/52_cylinder_appell_moments.mpl)
compare that analytic construction with direct Appell values for a
representative whole ring. The separate [physical endpoint checks](../../maple/35_infinite_cylinder_endpoints.mpl)
cover the branch change and the special limits.

Run all commands in the Warp environment.

```bash
bash maple/verify_scripts.sh 52_cylinder_appell_moments 35_infinite_cylinder_endpoints
python scripts/generate_cylinder_appell_coefficients.py --bounds
for precision in float32 float64; do
    for regime in clipped whole; do
        warpSPHCore_PRECISION="$precision" python scripts/check_cylinder_appell.py "$regime" \
            --device cpu --maple ~/maple2026/bin/maple
        warpSPHCore_PRECISION="$precision" python scripts/check_cylinder_appell.py "$regime" \
            --device cuda:0 --reference "results/appell-cylinder/$regime-cpu-$precision/maple-values.csv"
    done
done
python scripts/special_function_report.py
```

The CUDA benchmark samples independent ratios on each chart. It records
one-output timings and the shared three-output evaluation on the
same inputs. The timing columns measure standalone endpoint work.

The clipped checker's `--transitions` option probes the represented
neighbors of the radial split, the alternating response threshold and
the Carlson transition. These inputs use the Maple-checked analytic
oracle in the default mode.

Keep the baseline and updated sweeps in separate directories. The
report accepts repeated `--compare LABEL DIRECTORY` arguments and
uses the labels for accuracy, work, timing and CUDA resources.

The checker records estimated floating-point operations for each selected
weight and for computing all three together. The estimates follow the active
typed branches, include the complete Carlson duplication and dilogarithm
work where used, and count shared seeds and recurrence work once in the
three-output total. Each arithmetic operation, square root, logarithm, and
atan2 counts once. CUDA workload means use the first 65,536 randomized
benchmark inputs, or the entire largest batch if it is smaller. Compiler
optimizations and the lowering of elementary calls can change instruction
counts.
