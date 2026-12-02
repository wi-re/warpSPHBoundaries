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

For clipped $x\le5/8$, let $y=1-a_0$ and $w=(1-t)/y$.
The upper Jacobian uses the factor $D(x(1-w))$. The product of
this polynomial with the weight polynomials integrates through

$$
B_{kj}=\int_0^{w_1}w^{k+1/2}(1-w)^{j-1/2}\,dw,\qquad
(k+j+2)B_{k,j+1}=(j+1/2)B_{kj}+w_1^{k+3/2}(1-w_1)^{j+1/2}.
$$

The starting $B_{k0}$ values follow from the boundary derivative
of $w^{k+3/2}\sqrt{1-w}$ and
$B_{00}=\arcsin\sqrt{w_1}-\sqrt{w_1(1-w_1)}$. A shared moment
passes from one power to the next for the factor $t=1-yw$ in
$\mathcal T_1/H$. Fixed FP64 reciprocals avoid a division in each
inner beta and conic contraction. For $x>5/8$ and for the whole ring, use the
finite cubic recurrence of the derivation. Start at the physical
endpoint where the cubic vanishes. Use positive Carlson forms to
compute the finite $J_1$ seed and form $\alpha J_0$ directly.
At tangency the latter product is zero.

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

The checker records estimated floating-point operations for each selected
weight and for computing all three together. The estimates follow the active
typed branches, include the complete Carlson duplication and dilogarithm
work where used, and count shared seeds and recurrence work once in the
three-output total. Each arithmetic operation, square root, logarithm, and
atan2 counts once. CUDA workload means use the first 65,536 randomized
benchmark inputs, or the entire largest batch if it is smaller. Compiler
optimizations and the lowering of elementary calls can change instruction
counts.
