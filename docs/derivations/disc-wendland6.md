# Factored Wendland6 disc fluxes

At disc radius $15/16$ and centre distance $3/64$, the direct Laplacian is $-0.0003473262493$ in Maple. The radial-power sum gave $+0.1456129$ on CUDA FP32. Integrating the seven factors of the kernel tail in a centred radial coordinate gives $-0.00034732639$. [Interactive fields and probes](../../results/disc-moments/disc-fields.html) · [Warp evaluator](../../scripts/disc_moments/wendland6.py)

### Geometry and two fluxes

Use support units, with disc radius $\rho$, centre distance $d$, $a=|\rho-d|$, $b=\rho+d$ and $q=\min(1,b)$. For an intersected arc let $H=q-a$, $r=a+Hv$, $z=2v-1$ and $r^2=a^2+4\rho d\sin^2 u$. Core's 2D profile has $w'(r)/r=-22F(r)$, where $F(r)=(1-r)^7(1+7r+16r^2)$. Integrating the gradient by parts gives the following two polynomials to integrate over $0\le u\le u_q$:

$$
\begin{aligned}
hG_{\rm out}&=-88C_2\rho H\int v(r+a)
   \left(1-\frac{H}{b-a}v\right)\left(1+\frac{H}{b+a}v\right) F(r)\,du,\\
h^2L_0&=-44C_2\int [2\rho(\rho-d)+Hv(r+a)]F(r)\,du.
\end{aligned}
$$

The gradient integrand has one sign throughout the arc. Both integrands share the same $F$. In $z$ the tail factor is affine, $1-r=(1-q)+(H/2)(1-z)$. Multiplying it into the polynomial seven times keeps its small scale even when the entire arc grazes the rim. A missed disc boundary has zero flux. The concentric limit uses $G=0$ and $h^2L_0=2\pi C_2\rho w'(\rho)$.

### A single generating integral for the polynomial weights

Set $s=\sin u_q$, $A=2a/(q+a)$, $Y=(b-q)/(b-a)$ and $Z=(b+q)/(b+a)$. The change $T=A(1-v)/v$ transforms $du/r$ into $s/(q+a)$ times the positive measure

$$
d\mu=\frac{|dT|}{\sqrt{(T+AY)(T+AZ)(T+1)}}.
$$

Write $\langle f\rangle=\tfrac12\int_0^\infty f\,d\mu$. The moments $J_j=\langle vz^j\rangle$ are consecutive coefficients of

$$
\frac{A}{3(1+t)}R_J\!\left(AY,AZ,1,A\frac{1-t}{1+t}\right)
=\left\langle\frac{v}{1-tz}\right\rangle .
$$

For a polynomial $P(z)$ the required contraction is
$$
\int P\,du=\frac{2s}{q+a}\left[
aP(-1)R_F(AY,AZ,1)+
\left\langle v\left(HP+2a\frac{P-P(-1)}{1+z}\right)\right\rangle\right].
$$
The quotient is a polynomial. The gradient needs coefficients through degree 13 and the Laplacian through degree 11. The auxiliary third-kind integral supplies them together; the underlying classification of individual disc moments in terms of $F,E$ still holds. [Carlson definitions](https://dlmf.nist.gov/19.16.i)

The evaluator uses the shared scalar Carlson duplication step. It carries the 14 coefficients through the Carlson–FitzSimons third-kind update (Appendix A.3). Homogenizing the pole with $1+t$ expresses its roots in terms of $\sqrt{1+t}$ and $\sqrt{1-t}$ and avoids separately expanding and then cancelling $1/(1+t)$. The truncated coefficient arithmetic is exact through the requested polynomial degree in real arithmetic. The special-function evaluation itself uses 14 FP32 or 22 FP64 duplication steps, a common-mean terminal value and the linear terminal correction for $R_C(1,1+e)$. A uniform floating-point bound remains open. At $a=0$ the scaled initial update has a finite limit, the later pole fractions vanish, and the term $aR_F$ tends to zero. [Carlson and FitzSimons](https://doi.org/10.1016/S0377-0427(00)00282-X) · [Shared duplication step](../../src/warpSPHBoundaries/fluxbridge/math/elliptic.py)

### Checks and cost

Maple verifies the Jacobian, pole, angular weight and derivative identity. It independently reconstructs 14 centred moments on each of 12 arcs, including five at exact contact. The largest CUDA FP32 coefficient error divided by the zeroth moment was $3.71\times10^{-7}$. Across 127,360 normalized geometries and 102 supplemental queries per precision, both devices gave finite fluxes, inward or zero gradients, and zero magnitude-bound violations. The full-circle probe also has a strict nonzero analytic enclosure for both outputs. [Maple checks](../../maple/55_disc_arc_flux.mpl) · [Per-device checks](../../results/disc-wendland6/bounds-check.csv)

On 156 matched CUDA FP32 Maple probes, the maximum absolute error fell from 0.02891 to 0.000006003 for the gradient and from 0.14596 to 0.000009243 for the Laplacian. Dividing each maximum by the largest reference magnitude on those probes (1.89118 and 9.53373) gives 0.000317% and 0.0000970%. These percentages use one peak per term across the matched set. The interactive probe table also shows local error and error against the peak at the selected radius. For example, at $R/h=2$, $d=2.01171875$, the absolute Laplacian error is $4.13\times10^{-7}$ on a local Maple value of $0.0134389$ (0.00307%). At unit radius and $d=2^{-26}$, both fluxes fall below FP32’s smallest subnormal and round to zero.

At one million interactions the dedicated CUDA entry measured 1,406 M/s in FP32 and 22.5 M/s in FP64. Single-thread CPU measured 0.103 and 0.0647 M/s at 65,536 interactions. The CPU rate was already similar at 4,096 interactions. Each interaction propagates the polynomial coefficients through products, divisions and square roots inside the duplication loop. Timings cover the whole joint evaluator. The report includes batch timings, registers, local storage and offline spill counts.
