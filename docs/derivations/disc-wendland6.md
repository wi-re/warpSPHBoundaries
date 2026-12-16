# Factored disc fluxes for the Wendland and spline kernels

At disc radius $15/16$ and centre distance $3/64$, the direct Laplacian is $-0.0003473262493$ in Maple. The radial-power sum gave $+0.1456129$ on CUDA FP32. Integrating the seven factors of the kernel tail in a centred radial coordinate gives $-0.0003473264$. [Interactive fields and probes](../../results/disc-moments/disc-fields.html) · [Warp evaluator](../../src/warpSPHBoundaries/fluxbridge/discs/factored.py)

### Geometry and two fluxes

Use support units, with disc radius $\rho>0$, centre distance $d\ge 0$, $a=|\rho-d|$, $b=\rho+d$ and $q=\min(1,b)$. For an intersected arc let $H=q-a$, $r=a+Hv$, $z=2v-1$ and $r^2=a^2+4\rho d\sin^2 u$. Core's 2D profile has $w'(r)/r=-22F(r)$, where $F(r)=(1-r)^7(1+7r+16r^2)$. Integrating the gradient by parts gives the following two polynomials to integrate over $0\le u\le u_q$:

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

The evaluator uses the shared scalar Carlson duplication step. For Wendland6 it carries the 14 coefficients through the Carlson–FitzSimons third-kind update (Appendix A.3). Homogenizing the pole with $1+t$ expresses its roots in terms of $\sqrt{1+t}$ and $\sqrt{1-t}$ and avoids separately expanding and then cancelling $1/(1+t)$. The truncated coefficient arithmetic is exact through the requested polynomial degree in real arithmetic. The special-function evaluation itself uses 14 FP32 or 22 FP64 duplication steps, a common-mean terminal value and the linear terminal correction for $R_C(1,1+e)$. A uniform floating-point bound remains open. At $a=0$ the scaled initial update has a finite limit, the later pole fractions vanish, and the term $aR_F$ tends to zero. [Carlson and FitzSimons](https://doi.org/10.1016/S0377-0427(00)00282-X) · [Shared duplication step](../../src/warpSPHBoundaries/fluxbridge/math/elliptic.py)

### Wendland2, Wendland4 and spline knots

Write $w'(r)/r=-cF(r)$. In the two flux equations above, replace $88$ by $4c$ and $44$ by $2c$. Each Wendland then needs a single occupied arc.

| Kernel | $c$ | $F(r)$ | Highest gradient / Laplacian polynomial degrees |
| --- | ---: | --- | ---: |
| Wendland2 | $20$ | $(1-r)^3$ | 7 / 5 |
| Wendland4 | $56/3$ | $(1-r)^5(1+5r)$ | 10 / 8 |
| Wendland6 | $22$ | $(1-r)^7(1+7r+16r^2)$ | 13 / 11 |

For a spline, write each existing knot layer as $w_k(r)=c_k(k-r)_+^p$. The cubic, quartic, quintic and B7 use $p=3,4,5,6$, respectively. Its derivative is $-p c_k(k-r)^{p-1}$ inside the knot. Set $q=\min(b,k)$, retain $(k-q)+H(1-z)/2$ as the affine tail, and multiply it $p-1$ times. A layer with $a\ge k$ contributes zero. Including the angular or normal factor produces a polynomial $P(z)$ to integrate against $du/r$. The same $R_F$ and $J_j$ give

$$
\int_0^{u_q} P(z)\,\frac{du}{r}
=\frac{2s}{q+a}\left[
 P(-1)R_F(AY,AZ,1)
 +2\left\langle v\frac{P(z)-P(-1)}{1+z}\right\rangle
\right].
$$

The gradient polynomial has a factor $v$, so its endpoint value vanishes. For the Laplacian that value is proportional to $2\rho(\rho-d)$, so it also vanishes at contact. There the $R_F$ integral diverges alone, while the remaining polynomial contraction is finite. This removes the apparent $1/r$ singularity from the evaluation. The highest gradient degree is $p+3$ and the highest Laplacian degree is $p+1$. Several contributing layers can reach the same farthest point $b$ and reuse its moments. Across an interior knot the truncated layer and its derivative vanish at their own endpoint. The signed sum still allows cancellation between layers, especially near the kernel centre. Maple checks the derivative identity separately on every knot interval, its continuity at each knot, and its zero at the centre. [Kernel definitions](../../maple/kernel_profiles.mpl) · [Maple verification](../../maple/55_disc_arc_flux.mpl)

### Checks and cost

Each profile was evaluated on 127,360 normalized geometries on CPU and CUDA in ordinary FP32 and FP64. Supplemental probes include the representable neighbours of interior knots, both support tangencies, contact, and near-concentric unit discs. All four device/precision combinations satisfied the physical sign, magnitude, finite-value and zero-flux checks for each profile. A strictly negative Maple enclosure at $\rho=15/16$, $d=3/64$ checks both fluxes on a small full circle. On the inner-tangency neighbour $\rho=2$, $d=1+2^{-23}$, the B7 CUDA FP32 gradient rounds to zero during the evaluation. Maple gives $-2.19\times10^{-44}$, a subnormal FP32 value. The accompanying Laplacian is $-1.19511\times10^{-36}$ in both to six significant figures. [Wendland2 checks](../../results/disc-factored/Wendland2/bounds-check.csv) · [B7 checks](../../results/disc-factored/B7/bounds-check.csv)

On matched CUDA FP32 probes, Wendland2’s maximum gradient error fell from 0.0100% to 0.000125% of its sampled Maple peak, and its Laplacian error fell from 0.00518% to 0.0000473%. For Wendland4 the same comparisons were 0.135% to 0.000193% and 0.104% to 0.0000656%. The errors use a separate reference peak for each kernel and flux. At one million interactions, CUDA events measured 2,759 and 1,932 M/s for Wendland2 and Wendland4 in FP32, and 48.4 and 31.5 M/s in FP64. The earlier radial powers measured 1,683 and 1,622 M/s in FP32, and 81.5 and 59.2 M/s in FP64.

All four splines improved on matched probes. B7 had the largest remaining peak-normalized errors (gradient 0.000815%, Laplacian 0.000415%), down from 0.0855% and 0.0431%. Its largest CUDA FP32 absolute errors among the stored interior-knot neighbours were $3.84\times10^{-6}$ for the gradient and $2.77\times10^{-5}$ for the Laplacian. The respective Maple values were $-1.23087$ and $-4.50837$. These probes compare the sum of all contributing layers at exactly represented query positions. The report also checks the shared Carlson moments before contraction on twelve independent Maple arcs, five at exact contact.

The report compares both fluxes on the same Maple locations for the earlier and factored evaluators. GPU rates use $1{,}048{,}576$ interactions and separate CUDA event time from synchronized host wall time. The single-thread CPU rates at $65{,}536$ interactions were below 1 M/s for every profile (FP32 0.0805–0.260 M/s, FP64 0.0500–0.160 M/s). Every distinct endpoint propagates polynomial coefficients through the bounded duplication. The CPU rates change little with batch size, and the timings do not isolate individual instructions. The report lists the registers, local storage and offline spills for each compiled entry. [Matched errors](../../results/disc-moments/factored-peak-errors.png) · [Fields, per-device timings and resources](../../results/disc-moments/disc-fields.html)
