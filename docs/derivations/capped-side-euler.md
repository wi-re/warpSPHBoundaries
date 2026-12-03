# Finite-cylinder transverse gradient and weighted side trace

The full off-axis transverse gradient $hG_x$ and weighted lateral area $h\int_{\rm side}W\,dS$ have numerical references for all seven profiles. Both include the physical cap limits and sphere intersections. At $R=1/2$, $d=3/4$, $c_-=0$, $c_+=1/2$, the Wendland2 values are **0.3514209605670524** and **0.3884710023623950**, respectively. Runtime evaluation in ordinary Warp precision remains open. [All signed reference values](../../results/capped-cylinder-euler/side-values.csv) · [Measured Warp capabilities](../../results/capped-cylinder/capped-cylinder-capabilities.html)

Write $a=(R-d)^2$, $b=(R+d)^2$, $u=R^2+d^2-2Rd\cos\phi$ and $D=(u-a)(b-u)$. For the positive axial prefix of height $c$ and ball-knot $H$, split $[a,\min(b,H^2)]$ at $u=H^2-c^2$ whenever this point is interior. The axial endpoint on either piece is $z=\min(c,\sqrt{H^2-u})$. For $r^p$, use the signed primitive $F_0=z$, $F_1=(zr+uL)/2$, $F_p=(z r^p+p u F_{p-2})/(p+1)$ with $r^2=z^2+u$ and $L=\operatorname{asinh}(z/\sqrt u)$. The lateral area multiplies $F_p$ by $2R\,du/\sqrt D$. The query gradient multiplies it by the additional factor $(R^2+d^2-u)/(2Rd)$. Sum the actual layer polynomials and signed cap prefixes.

On a cap set $t=r$, on a sphere set $t=z$. In both cases the resulting integral has the form

$$
\int_{t_0}^{t_1}\frac{t}{\sqrt{|(t^2-b_0)(t^2-b_1)|}}
\left[A(t)+B(t)\log\left|\frac{t+c_*}{t-c_*}\right|\right]dt ,
$$

where $A,B$ are finite polynomials, and $c_*$ is the cap height or sphere radius. All quartic roots, including a coalescing zero, are known analytically. After mapping to $s\in[0,1]$, each power of $s$ shifts the first beta parameter of the classical Euler representation

$$
\int_0^1 s^{\alpha-1}(1-s)^{\beta-1}
\prod_j(1-x_js)^{\nu_j}\,ds
=\mathrm{B}(\alpha,\beta)\,
F_D^{(n)}(\alpha;-\nu_1,\ldots,-\nu_n;\alpha+\beta;x_1,\ldots,x_n).
$$

The logarithm is a first derivative with respect to the exponents of its two linear factors. An endpoint log differentiates the corresponding beta weight. This representation retains the separate cap and sphere endpoints of the finite cylinder.

**Evaluation cost and scope.** Maple exports the two polynomial coefficients at 90-digit working precision. The offline mpmath evaluator continues the Euler series on subintervals where the interior power factors satisfy $|x_j|\le0.45$, then contracts coefficients with beta moments. It uses $3\,\mathrm{Digits}+24$ terms per interval. This is a geometry-dependent, high-precision reference method and supplies no simulation throughput or Warp coverage. Both first-kind and logarithmic pieces are integrated analytically term by term. [Maple construction](../../maple/capped_side_euler.mpl) · [mpmath reference](../../scripts/capped_side_euler_reference.py)

Across 98 values, the largest change from 35 to 50 working digits was $7.23\times10^{-31}$. Two cap-inactive Wendland2 controls match the independent infinite-cylinder $F_3$ reference. At the mixed finite-cylinder geometry, varying the upper cap by $\pm 2^{-30}$ checks the two cap-height derivatives independently against Maple's circular rim integral and horizontal pressure trace. The largest absolute derivative discrepancy across the seven kernels was $1.52\times10^{-18}$. [Check output](../../results/capped-cylinder-euler/check.log)
