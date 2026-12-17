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

The evaluator uses the shared scalar Carlson duplication step. For Wendland6 it carries the 14 coefficients through the Carlson–FitzSimons third-kind update (Appendix A.3). Homogenizing the pole with $1+t$ expresses its roots in terms of $\sqrt{1+t}$ and $\sqrt{1-t}$ and avoids separately expanding and then cancelling $1/(1+t)$. The truncated coefficient arithmetic is exact through the requested polynomial degree in real arithmetic. After $m$ duplications the third-kind integral splits into the accumulated $R_C$ sum and $4^{-m}R_J(x_m,y_m,z_m,p_m(t))$. Each step shifts all four arguments by the same $\lambda_m$, which depends on $x_m,y_m,z_m$ only, and divides them by four. The moving pole therefore stays $p_m(t)=p_m-4^{-m}A\kappa(t)$, with $\kappa=2t/(1+t)$ for power moments and $4t/(1+t)^2$ for Chebyshev moments.

#### Finite coefficient operations in each duplication

Let $S$ be the homogenized Carlson accumulator, $D$ the determinant
defined below and $c=4^{-m}$. The reflection is
$R=S+\sqrt{S^2+cD}$. Writing $R=2S+\delta$ gives
$\delta(2S+\delta)=cD$. The constant coefficient is
$$
\delta_0 = \frac{cD_0}{\sqrt{S_0^2+cD_0}+S_0}.
$$
Here $S_0>0$ and $D_0=(1-Y)(1-Z)(A-1)\ge 0$ on the normalized
disc chart. For $i>0$ the coefficient recurrence is
$$
\delta_i=
\frac{cD_i-2S_i\delta_0-\sum_{j=1}^{i-1}\delta_j(2S_{i-j}+\delta_{i-j})}
     {2\sqrt{S_0^2+cD_0}}.
$$
One convolution gives each coefficient, and all orders share the
same scalar denominator.

If $U$ is the homogenizing root and $V$ the normalized moving-pole
root, each normalized factor of the fraction's denominator has
the form $p_i V+x_i U$, with $p_i+x_i=1$. The coefficients are the
duplicated pole and ordinary roots divided by their sum. For the
three ordinary roots let $\alpha,\beta,\gamma,\xi$ be the sums of
the products of weights with respectively zero, one, two and three
ordinary-root factors. The denominator is
$$
E=V(\alpha V^2+\gamma U^2)+U(\beta V^2+\xi U^2), \qquad E_0=1.
$$
Both squares are linear in the power chart and quadratic in the
Chebyshev chart, so each product with a root uses at most three
terms per coefficient. The determinant has degree at most three
and six in the respective charts. Its product with the normalized
fraction only uses coefficients through those bounds. The update
uses the fraction with denominator $E$,
whose weight vanishes at contact. These identities give the
same coefficients in exact arithmetic at every retained order and
preserve the terminal bounds below.

#### The terminal polynomials

Write $B=(1+t)^s$ and $B_-=(1-t)^s$, with $s=1$ for power
moments and $s=2$ for Chebyshev moments. In both charts let
$W(t)=A R_J/(3B)$ with pole $A B_-/B$. In the second chart this
is $\langle v/(1-2tz+t^2)\rangle$. The generating function of the
actual Chebyshev moments is $(W(0)+(1-t^2)W(t))/2$, so the
degree-42 contraction needs $W_{42}$ and $W_{40}$.

After $m$ duplications the exact correction is $L_m=W-W_m$, where
$W_m=a_m R_J(x_m,y_m,z_m,p_m(t))/(3B)$ and $a_m=4^{-m}A$.
In the homogenized Carlson–FitzSimons update put

$$
D=(B_--YB)(B_--ZB)(A B_--B),\qquad e=4^{-m}D/S_m^2 .
$$

Here $S_m$ is the homogenized accumulator including the initial
correction. Reflection and addition in the third-kind duplication give
$L_m=\sqrt B\,\arctan(\sqrt e)/(S_m\sqrt e)$. Consequently

$$
\theta_m=\sqrt{4^{-m}D/B}\,L_m,\qquad
e=\tan^2\theta_m,\qquad
\frac{\sqrt B}{S_m}=L_m\frac{\tan\theta_m}{\theta_m}.
$$

The formulas extend at zero determinant by their Taylor limits. The
evaluator approximates $\arctan(\sqrt e)/\sqrt e$ by
$\sum_{j=0}^5(-e)^j/(2j+1)$. [Carlson and FitzSimons](https://doi.org/10.1016/S0377-0427(00)00282-X)

For $W_m$ put $\mu=(x_m+y_m+z_m+2p_m)/5$ and
$\eta=\tfrac25(a_m/\mu)\kappa(t)$, so the moving mean is
$\mu(t)=\mu(1-\eta)$. With $U=1/(1-\eta)$ and $w=U-1$,
the ordinary deltas are $X=X(0)-(x_m/\mu)w$, and likewise
for $Y,Z$. The pole delta is $P=-(X+Y+Z)/2$.
Carlson's degree-five polynomial in these deltas gives
$R_J\simeq\mu^{-3/2}U^{3/2}T(w)$ with scalar coefficients $T_j$.
Put $c=\tfrac25 a_m/\mu$. With $Q=1+(1-2c)t$ for power moments
and $Q=1+(2-4c)t+t^2$ for Chebyshev moments, $U=B/Q$ and
$w=\gamma t/Q$, where $\gamma=2c$ or $4c$. The approximation
before multiplying by $a_m/3$ is

$$
\mu^{-3/2}\sqrt B\sum_{j=0}^5 T_j\gamma^j t^j Q^{-(j+3/2)} .
$$

Each $Q^{-\alpha}$ follows a two-term binomial recurrence or the
three-term Gegenbauer recurrence at $x=\gamma/2-1\in[-1,0]$
in the Chebyshev chart. $R_F$ uses the scalar degree-five tail.
[Carlson terminal polynomial](https://dlmf.nist.gov/19.36.E2)

#### A bound for every retained moment

Changing back from $T$ to $v$ gives the positive weighted measure

$$
d\nu=\frac{\sqrt v\,dv}
 {2\sqrt{(1-v+Yv)(1-v+Zv)(A+(1-A)v)}}.
$$

For $0\le A,Y\le1$ and $1\le Z\le2$, its mass $W(0)$ lies between
$1/(3\sqrt2)$ and $1$. The bounds follow from
$\sqrt v\,dv/(2\sqrt2)\le d\nu\le dv/(2\sqrt{1-v})$
and extend to contact at $A=0$.

By the defining integral for $R_J$, $W_m$ also has a positive
measure with the same generating kernel. Its variable is
$z'=2a_m/(T+p_m)-1\in[-1,1]$, since $B(T+p_m(t))$ factors as
$(T+p_m)(1-tz')$ or $(T+p_m)(1-2tz'+t^2)$. The first duplication
adds a common shift of at least $\sqrt A$ before division by four.
The smallest argument is then at least $\sqrt A/4$ and is
nondecreasing. For $A>0$ and $m\ge1$ this gives

$$
\frac{W_m(0)}{W(0)}
\le\frac{a_m}{3(\sqrt A/4)^{3/2}W(0)}
\le C_m,\qquad C_m=8\sqrt2\,4^{-m}.
$$

At $A=0$ take $W_m=0$. On $|t|=r<1$ both generating kernels have
magnitude at most $(1-r)^{-s}$. For the Chebyshev kernel the denominator
factors into two linear factors with unit-modulus slopes. Hence
$|L_m|/W(0)\le J=(1+C_m)/(1-r)^s$.

For the $R_C$ polynomial, bound $|D/B|\le G$ using

$$
G=\begin{cases}
(1+r)^2(1+3r)/(1-r),&s=1,\\
(1+r)^4(1+6r+r^2)/(1-r)^2,&s=2 .
\end{cases}
$$

Each determinant factor is affine in its parameter, so the largest
modulus is bounded by its values at the two parameter endpoints.
The factors for $Y,A\in[0,1]$ have bound $(1+r)^s$. The Chebyshev
factor for $Z$ at its two endpoints is $-4t$ or $-1-6t-t^2$.
Set $h^2=4^{-m}GJ^2$, $b_0=1-h^2/2$ and $E=h^2/b_0^2$.
For $b_0>0$ and $E<1$, $h$ bounds $|\theta_m|$ below the first
pole of the tangent. The Taylor coefficients of $\tan$ are
nonnegative, so $|\tan\theta_m/\theta_m|\le\tan h/h\le1/b_0$
and $|e|\le E$. The omitted series therefore gives

$$
\frac{\max_{|t|=r}|\Delta L_m(t)|}{W(0)}
\le\frac{J}{b_0}\frac{E^6}{13(1-E)} .
$$

For the terminal $R_J$ polynomial, let $d_0$ bound the five deltas
at $t=0$. From $a_m/\mu\le4^{1-m}$ we have
$|\eta|\le H_\eta=(2/5)4^{1-m}K$, where $K=2r/(1-r)$
in the power chart and $K=4r/(1-r)^2$ in the Chebyshev chart.
The ordinary deltas at $t$ are $(X(0)-\eta)/(1-\eta)$ and its
counterparts. The pole delta is $(P(0)+(3/2)\eta)/(1-\eta)$.
They are all bounded by $\beta=(d_0+3H_\eta/2)/(1-H_\eta)$
when $H_\eta<1$.

For real $t$ near zero, changing the integration variable to
$v'=\mu(t)/(T+\mu(t))$ in the normalized $R_J$ integral gives

$$
\mu(t)^{3/2}R_J(t)=
\frac32\int_0^1 {v'}^{1/2}
\prod_{j=1}^5 (1-X_j(t)v')^{-1/2}\,dv'.
$$

Its convergent series extends to the complex circle for $\beta<1$.
The coefficient mass at homogeneous degree $k$ is at most
$(5/2)_k\beta^k/k!$ before integrating and $(3/2)_k\beta^k/k!$
afterwards, where $(a)_k$ is the rising factorial.
The terminal polynomial retains degrees through five. The remaining
ratios are bounded by $(15/14)\beta$, so for $\beta<14/15$,

$$
\frac{\max_{|t|=r}|\Delta W_m(t)|}{W(0)}
\le C_m\left(\frac{1+d_0}{1-H_\eta}\right)^{3/2}
(1-r)^{-s}\frac{(3/2)_6}{6!}\frac{\beta^6}{1-15\beta/14}.
$$

The prefactor uses $a_m/(3\mu^{3/2})\le(1+d_0)^{3/2}W_m(0)$,
obtained by replacing the duplicated arguments by $(1+d_0)\mu$
in the positive integral at zero.

Cauchy's coefficient estimate multiplies either bound by $r^{-N}$
to cover degrees through $N$ in the power chart. The Chebyshev
multiplier is $r^{-N}(1+r^2)/2$ because the positive-degree
coefficients come from $(1-t^2)W(t)/2$. This multiplier also
bounds the error at degree zero for $N\ge1$.

#### Sufficient duplication counts

If the spread is at most a fraction $\sigma$ of the largest
duplicated argument, take $d_0=\sigma/(1-\sigma)$.
Using the existing spread limits $2^{-5}$ in FP32 and $2^{-10}$ in
FP64, these minimum counts put the combined truncation error below
$u W(0)$ for each coefficient through $N$, where $u$ is the
unit roundoff. The two circle radii are proof parameters.

| Chart | $N$ | Precision | Minimum $m$ | $R_C$ radius | $R_J$ radius | Combined bound in units of $uW(0)$ |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Power | 15 | FP32 | 6 | 0.32 | 0.86 | < 0.060 |
| Power | 15 | FP64 | 8 | 0.32 | 0.83 | < 0.564 |
| Chebyshev | 27 | FP32 | 9 | 0.31 | 0.89 | < 0.076 |
| Chebyshev | 27 | FP64 | 12 | 0.31 | 0.91 | < 0.00057 |
| Chebyshev | 42 | FP32 | 11 | 0.44 | 0.95 | < 0.011 |
| Chebyshev | 42 | FP64 | 13 | 0.44 | 0.94 | < 0.318 |

The power bound covers the 16-coefficient trace and first-mass
workspaces. The joint occupancy, cover and trace uses 13 coefficients.
The C2 tensile contraction uses degree 27 and the C4 tensile
contraction degree 42. Their shared workspace carries 43 coefficients.

The fixed caps suffice when the relative-spread test has yet to pass.
For positive $A$, let $r_j$ be the ratio of the smallest ordinary
argument to the largest after $j$ duplications. The first shift gives
$r_1\ge\sqrt A/4$, and subsequent shifts give
$r_{j+1}\ge\sqrt{r_j}/(1+\sqrt{r_j})\ge\sqrt{r_j}/2$.
Thus $r_j\ge A^{2^{-j}}/4$. For a representable positive $A$,
$r_j\ge1/8$ at $j=8$ in FP32 or $j=11$ in FP64, including the smallest
subnormal. The pole at $t=0$ stays between the ordinary extrema.
The spread divides by four each step and the minimum is nondecreasing.
This gives $d_0\le8\cdot4^{-(m-j)}$ at the existing caps of $m=14$
and $m=22$. Using those bounds and the listed radii keeps the
combined error below $6\cdot10^{-13}uW(0)$ in FP32 and
$4\cdot10^{-27}uW(0)$ in FP64. At $A=0$ the $R_J$ terminal
vanishes and the $R_C$ minimum suffices.

For the scalar $R_F$ terminal the same expansion now has three
half-power factors and weight $(1/2){v'}^{-1/2}$.
The first omitted majorant is $(1/2)_6 d_0^6/6!$, with $d_0$
now computed from the three deltas normalized by the $R_F$ mean.
Subsequent ratios are below $d_0$. The relative bound
$\sqrt{1+d_0}(1/2)_6 d_0^6/[6!(1-d_0)]$ is below one unit roundoff
under either spread threshold and at its cap. At contact the
product $aR_F$ has limit zero.

These bounds concern exact-arithmetic truncation on the normalized
arc. Coefficient rounding, the geometry and physical contractions
require separate checks. A small or cancelling moment may have
absolute error of order $u W(0)$ and much larger relative error.
The earlier scalar test of three FP32 or five FP64 duplications
fails to give this coefficientwise bound. On whole-circle contact
with $\rho=d\le1/2$, $A=Y=0$, $Z=2$ and $W(0)=\pi/4$.
Substitution $v=\cos\phi$ gives the reference moments
$\tfrac12\int_0^{\pi/2}T_k(2\cos\phi-1)\,d\phi$ through the
cosine-power recurrence. The degree-42 error from the $R_C$
polynomial alone is $-5.969\times10^{-8}$ after three duplications
and $-8.511\times10^{-15}$ after five.
[Shared duplication step](../../src/warpSPHBoundaries/fluxbridge/math/elliptic.py)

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
