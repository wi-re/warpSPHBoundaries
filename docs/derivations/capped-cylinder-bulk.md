# Off-axis capped-cylinder bulk moments

All coordinates here are in support units. The cylinder axis is through
$(d,0)$ and the caps are at $c_-<c_+$. Write $C[P](c)$ for the disk
integral of a radial profile and $C_X[P](c)$ for its $X$ moment. The
disk integral is even in $c$.

## Odd axial moments

For one compact polynomial kernel layer $P$ with radius $k$, let
$T_P(r)=\int_r^k sP(s)\,ds$ inside the layer and zero outside.
Holding $X,Y$ fixed gives the signed primitive
$\int zP(r)\,dz=-T_P(r)$, since $dr/dz=z/r$. Assembling profiles across
the layer decomposition gives

$$
\begin{aligned}
I_z[W]&=C[T_W](c_-)-C[T_W](c_+),\\
I_z[K_1]&=C[W](c_-)-C[W](c_+),\\
I_z[\Delta W]&=C[-rW'-W](c_-)-C[-rW'-W](c_+),\\
I_{Xz}[K_1]&=C_X[W](c_-)-C_X[W](c_+).
\end{aligned}
$$

The last identity follows from $zK_1=-\partial_z W$. The ordinary
3D Laplacian uses $\int r\Delta W(r)\,dr=rW'(r)+W(r)$. Its cap
radial tail is $r^2W(r)+T_W(r)$ by integration by parts. The mass
cap tail is a second radial tail of $W$. The signed difference is
exactly zero for opposite equal heights. All other odd $Y$ components
vanish by reflection. The physical scale is $h$ for $I_z[W]$,
$h^{-1}$ for $I_z[\Delta W]$, and one for $I_{Xz}[K_1]$.

For the $X$-weighted cap, use $X P=-\partial_X T_P$ and the vanishing
of the compact tail on the support circle. The outward rim normal has
$n_X=-\cos\phi$ on the reflected arc. A second integration by parts
uses $T_P'(r)=-rP(r)$ and yields

$$
C_X[P](c)=16R^2d\int_0^\psi \sin^2t\cos^2t\,P(r(t))\,dt,
\qquad r(t)^2=(d-R)^2+c^2+4Rd\sin^2t .
$$

The boundary term vanishes at a cut by support and at the far end of
a whole rim. The two quadratic factors use the cap's existing
centered Carlson periods. A complete support footprint has zero
$X$ moment. Maple checks this trace directly in transverse polar
coordinates, where the angular first moment provides
$\sqrt{(u-a)(b-u)}/(2d)$ under $du$. The resulting powers use exact beta
moments with Appell $F_1$ or its Gauss limit. Maple checks the scalar
cap differences in global radial pieces using independent Legendre
cap periods.

The three separately timed observables $I_z[W]$, $I_z[\Delta W]$ and
$I_{Xz}[K_1]$ each use one 5,145-point meridional chart and 11 Maple
controls per kernel across the seven kernel families. All CPU and
CUDA FP32/FP64 chart outputs were finite. The largest CUDA absolute
errors in the three rows were respectively $1.24\times10^{-5}$,
$8.34\times10^{-4}$ and $1.52\times10^{-7}$ in FP32, and
$1.39\times10^{-14}$, $1.18\times10^{-12}$ and $3.89\times10^{-16}$
in FP64. The largest mass and Laplacian errors use Wendland6 near the
centre of a cap footprint, where the alternating radial coefficients in
the transformed layer lose accuracy. These are normalized controls.
Physical solver outputs remain unqualified.

At 1,048,576 CUDA interactions, the seven-kernel rates in the same
order were 79.2–304, 104–388 and 90.8–320 M/s in FP32, and 2.81–9.87,
3.40–12.0 and 2.93–10.2 M/s in FP64. The 4,096-interaction FP64
measurements fell below 1 M/s for most requests. The finite Carlson
contractions have low occupancy with their generic widths at that
latency scale. The FP32 entries used 213–229 registers and 600 B
compiler local memory per thread. The FP64 entries used 255 registers,
1,496–1,816 B compiler local memory, and 112–116 B offline spill loads
with 128–188 B stores. Theoretical occupancy was 16.7%, with zero
global scratch. Executed traffic and achieved occupancy are unmeasured.
[Controls and scaling sweeps](../../results/capped-cylinder-bulk/)

Run `python scripts/check_capped_cylinder_bulk.py --reference` with Maple,
then run the same driver with `--device cpu` and `--device cuda:0` in
each Core precision.

## The incomplete logarithmic period in even-axial physical terms

Take Wendland2, $R=1/2$, $d=3/4$, $c_-=0$ and $c_+=c=1/2$.
Let $a=(d-R)^2=1/16$, $b=(d+R)^2=25/16$,
$M=(a+b)/2$, $N=(b-a)/2$ and $D(u)=(u-a)(b-u)$.
The rim runs on $[a,1]$ and changes endpoint from the cap to the
sphere at $V=1-c^2=3/4$.

The transverse gradient is the side flux with multiplier $\cos\phi$.
For $W/C_3=1-10r^2+20r^3-15r^4+4r^5$, the odd radial powers
have axial logarithmic coefficient $15u^2/2+5u^3/4$. Multiplying by
$(M-u)/N$ and reducing under the complete conic measure gives a
mean of $-46665/8192$. Every nonconstant part is the derivative of a
polynomial times $\sqrt D$. Integration by parts leaves algebraic
periods and this nonzero mean multiplying

$$
\mathcal L(c)=
\int_a^{1-c^2}\frac{\operatorname{asinh}(c/\sqrt u)}{\sqrt D}\,du+
\int_{1-c^2}^{1}\frac{\operatorname{acosh}(1/\sqrt u)}{\sqrt D}\,du .
$$

The boundary terms at $V$ cancel because the two integrands agree
there. Their height derivative leaves

$$
\mathcal L'(c)=\int_a^{1-c^2}\frac{du}{\sqrt{D(u)(u+c^2)}}.
$$

The result is a real **incomplete** elliptic first-kind integral
with modulus squared $m=(b-a)/(b+c^2)$:
$2[K(m)-F(\arcsin\sqrt{(b-V)/(b-a)}\mid m)]/\sqrt{b+c^2}$.
Maple verifies this against the negative-modulus near-rim chart and
gets $2.09415071093901825046$ at the witness. This derivative can use
the existing Carlson functions. To recover the logarithmic primitive
the whole-ring Appell log implementation would need a second
independent endpoint. Moving its knot to $\sqrt{1-c^2}$ reaches the
correct endpoint with the different derivative denominator
$\sqrt{D(u)(1-c^2-u)}$. The existing whole-ring evaluator cannot supply
the fixed-cap log this way.

The constant direct Laplacian has the same dependency. Its side
gradient flux multiplies $W_r/r$ by the linear projection proportional
to $u+R^2-d^2$. The log polynomial is
$(u+R^2-d^2)(30u+15u^2/2)$, with conic mean $28245/1024$ at this
geometry. For scalar occupancy the regular radial-divergence flux
integrates $r^2W$ first. Its side log polynomial is
$(u+R^2-d^2)(5u^2/4+5u^3/32)$, with mean $89175/65536$. The planar
caps involve ordinary cap periods. The support-sphere flux of the
scalar divergence field has constant radial coefficient. Its clipped
angular area reduces by parts to ordinary elliptic periods.

Opposing equal caps add the incomplete periods of an even-axial
term because the axial logarithm is odd in height. If both caps lie
outside support, the undivided sphere arc recovers the infinite-cylinder
period. The witness identifies the additional dependency in this
reduction. A stable general Warp evaluator remains open.
[Exact Maple witness](../../maple/capped_bulk_period.mpl)

### Normalized input and endpoint charts

For one knot of radius $H$, use $g=(d-R)/H$, $q=H/(H+d+R)$ and
$z=\operatorname{clamp}(c/H,-1,1)$. Set $A=|g|$ and $B=(1-q)/q$.
Then $R/H=(B-g)/2$ and $d/H=(B+g)/2$. A knot that reaches the side has
$A\le1$ and $0<q\le 1/(1+A)$. For a positive-radius cylinder, equality
in the $q$ bound occurs on the axis with $g<0$. The equality with $g\ge0$
is a zero-radius limit. The bare period is even in $g$ and odd in $z$.
Geometry prefactors in the physical terms still use the sign of $g$.

Put $a=A^2$, $b=B^2$, $c=|z|$, $U=\min(b,1)$ and
$V=\min(U,\max(a,1-c^2))$. For $A<B$ the positive cap prefix is

$$
\mathcal L_+(g,q,c)=\int_a^U
\frac{\ell_c(u)}{\sqrt{(u-a)(b-u)}}\,du,
\qquad
\ell_c(u)=\operatorname{asinh}\frac{\min(c,\sqrt{1-u})}{\sqrt u}.
$$

| Geometry | Evaluation of the bare period |
| --- | --- |
| $z=0$ or $A=1$ | Zero. |
| $A=B>0$ | The conic interval collapses at fixed total measure $\pi$. The positive prefix is $\pi\operatorname{asinh}(\min(c,\sqrt{1-a})/A)$. |
| $a+c^2\ge1$ | The cap lies outside the knot at every point of the arc. The [existing Appell log weight](cylinder-appell-evaluator.md) gives the saturated sphere prefix. |
| $b+c^2\le1$ | The fixed cap supplies every endpoint of the whole ring. |
| $a+c^2<1<b+c^2$ | The cap supplies the endpoint through $V$ and the sphere supplies the rest. |

The far-rim tangency $q=1/2$ separates whole and knot-clipped rings.
For $A=0$ and $B>0$ the logarithm at the near wall is integrable.
For $A=B\to0$ at a fixed positive cap height the bare period diverges.
For $q\to0$ the bare period tends to zero. Its nontrivial finite limit
uses the scaling below.

On the cap-controlled interval, the deficit relative to the saturated
sphere prefix has the common $\log u$ singularity canceled exactly.
With $\delta=1-c^2-u$, the pointwise deficit is

$$
\ell_{\sqrt{1-u}}(u)-\ell_c(u)=
\operatorname{asinh}\frac{\delta}{\sqrt{(1-u)(u+c^2)}+c}.
$$

Squaring the numerator of the hyperbolic subtraction gives the
identity $(1-u)(u+c^2)-c^2=u\delta$. The rationalized form is zero
at the cap/sphere junction and tends to $-\log c$ at $u=0$ for $c>0$.
It is a candidate for the cap correction near saturation. At small
$c$ the full sphere period and its correction can nearly cancel.
On the wall, the height derivative of the direct prefix behaves as

$$
\frac{2}{B}\log\frac{4B\tan(\theta_U/2)}{c}+o(1),
\qquad \theta_U=\arcsin\min(1,1/B),\qquad c\to0^+.
$$

Indeed the derivative in half-angle coordinates is
$2/B$ times the integral of $((c/B)^2+\sin^2\theta)^{-1/2}$.
Subtracting $((c/B)^2+\theta^2)^{-1/2}$ leaves a convergent integral
with limit $\log(2\tan(\theta_U/2)/\theta_U)$. The subtracted piece
integrates to $\operatorname{asinh}(B\theta_U/c)$. The prefix itself
is continuous at zero height even though its derivative diverges.

### Standalone Warp evaluator for the cap and mixed arc

`capped_cylinder_log(g, q, z)` returns one signed bare period at Core
precision. It handles the zero, coincident-root and saturated limits
as well as bounded fixed-cap and mixed charts. A NaN marks an
unresolved input. The three assembled Wendland2 operators use each cap prefix with its signed height. See the [physical contractions](#assembled-wendland2-operators) below.

For the general cap chart, set $t=\sqrt{u+c^2}$, with conic roots
$t_a=\sqrt{a+c^2}$ and $t_b=\sqrt{b+c^2}$. The upper cap endpoint is
$t_e=\sqrt{V+c^2}$. Split $[t_a,t_e]$ at its midpoint. On each half
let $m$ be its centre, $k=m+c$, and $s=(t-m)/k$. Then

$$
\ell_c(u)=\log\frac{k}{\sqrt u}+\log(1+s),
\qquad
\frac{du}{\sqrt{(u-a)(b-u)}}=
\frac{2(m+ks)}{\sqrt{(m+t_a)(m+t_b)}}
\frac{G(s)\,ds}{\sqrt{(s-L)(R-s)}} ,
$$

where $L=(t_a-m)/k$, $R=(t_b-m)/k$ and
$G(s)=(1+\alpha s)^{-1/2}(1+\beta s)^{-1/2}$ with
$\alpha=k/(m+t_a)$ and $\beta=k/(m+t_b)$. The first logarithm
uses the [existing conic dilogarithm primitive](infinite-cylinder-endpoints.md#5-a-bounded-real-approximation-of-the-three-cylinder-weights)
over the whole cap, plus constant corrections for the two values
of $k$.

Put $P=(1+\alpha s)(1+\beta s)$ and $F=G\log(1+s)$.
The power coefficients follow from $PG'=-P'G/2$ and
$(1+s)PF'=-(1+s)P'F/2+PG$. Only the last three pairs are needed.
Write $I_n$ for the conic moment of $s^n$ on one half. With $I_0$
given by its angle span, the remaining moments follow from

$$
n I_n=(n-\tfrac12)(L+R)I_{n-1}-(n-1)LR I_{n-2}
       -[s^{n-1}\sqrt{(s-L)(R-s)}].
$$

The root guard $\max(-L,R)\le3/4$ bounds the sum of the magnitudes
of the homogeneous recurrence coefficients by $3/4$. On either
half $|s|\le\sigma\le1/8$ and $0\le\alpha,\beta\le1$. Thus the
coefficients of $G$ have magnitude at most one and those of $F$
at most the harmonic numbers $H_n$. Truncating after degree $N$
gives a tail bounded by $H_{N+1}\sigma^{N+1}/(1-\sigma)^2$.
Conversion back to the original conic measure multiplies this by
at most $1+\sigma$. The evaluator uses degrees 8 and 17 at FP32
and FP64. Each half's pointwise error bound must fit within eight unit
roundoffs times $c$, which is a lower bound for $\ell_c$ on the cap.
The direct cap sum also screens cancellation between its dilogarithm,
constant and smooth contributions.

On short squared-radius spans, expand the cap value directly about
$m=(a+V)/2$, with $s=(u-m)/m$, to retain shallow cap signals.
The derivative in this coordinate is

$$
\frac{d\ell_c}{ds}
=-\frac{c}{2\sqrt{m+c^2}}
  (1+s)^{-1}(1+\lambda s)^{-1/2},
\qquad \lambda=\frac{m}{m+c^2}.
$$

Its integrated coefficients, after the constant factor, have magnitude
at most one. The direct chart uses $|s|\le9/64$ and the same conic
root bound. Its constant term is $\operatorname{asinh}(c/\sqrt m)$
and the centered terms use the same finite moment recurrence.

For $c^2\le1/2$ with an active spherical portion, the sphere runs
over $1-u\le c^2$. It uses the existing upper Appell contraction,
including the Carlson seeds at the shortened endpoint. When $c^2>1/2$
the cap replaces only part of the lower sphere arc. Add the cap
correction to the saturated Appell log using the existing polynomial
for $\log((1+\sqrt{1-u})/2)$ and cancel the common $\log u$ term.

The [standalone checker](../../scripts/check_capped_cylinder_log.py)
compares CPU and CUDA against independent Euler panels from Maple at
the exact binary inputs. Three slices cover clipped rings, tangency
and whole rings. Extra controls exercise reflection, on-side
geometry, both adjacent representations at far tangency, a fixed
cap, and shallow caps near side tangency. The CUDA workload is the
finite cohort from randomized mixed inputs.

```sh
for precision in float32 float64; do
    warpSPHCore_PRECISION="$precision" python scripts/check_capped_cylinder_log.py \
        --device cpu --maple ~/maple2026/bin/maple
    warpSPHCore_PRECISION="$precision" python scripts/check_capped_cylinder_log.py \
        --device cuda:0
done
python scripts/special_function_report.py --input results/capped-cylinder-log-warp \
    --output results/capped-cylinder-log-warp/index.html
```

[Coverage, accuracy and CUDA scaling](../../results/capped-cylinder-log-warp/index.html)

### Assembled Wendland2 operators

Use the query-centred unit coordinate $y$, $r=|y|$, $C=21/(2\pi)$ and $w=W/C$ in support units. Let $S$ be the part of the solid in the unit ball. For a compact radial profile $P$, let $F(P)$ be the outward flux of $yP(r)$ on its physical side and caps. The upper cap contributes $c_+\int P\,dA$ and the lower cap contributes $-c_-\int P\,dA$. All three vector fields below vanish on the support sphere. The normal points out of the solid.

| Requested scalar | Assembly in support units |
| --- | --- |
| Occupancy | $\lambda=C\,[F(Q-Q(1))+\operatorname{vol}(S)/14]$, where $Q=r^{-3}\int_0^r s^2 w(s)\,ds$ and $Q(1)=1/42$. The volume restores the constant removed from the divergence to make the flux vanish at $r=1$. |
| Transverse query gradient, positive towards the axis | $hG_x=-C\int_{\rm side}w n_x\,dA$. The two end-cap normals have zero $x$ component. |
| Integrated direct Laplacian | $h^2L_0=C F(w'/r)$. Its radial cap tail is $-w(r)$ since $w(1)=0$. |

Each operator computes its own scalar from the geometry. Equal and opposite caps share one side prefix by reflection. The on-axis and full-footprint limits reuse the coaxial operators. Other offsets use the landed logarithmic period and finite algebraic endpoint terms. An unresolved period propagates to the assembled scalar when the side contributes. Finite outputs can also lose accuracy in the cancellation between those two terms, especially as cylinder radius increases at fixed wall distance.

The large-radius controls quantify this loss even with exact endpoint arithmetic. Set $d=R+1/4$ and take the caps at $\pm1$. Multiplying the exact coefficient of the bare log period by the spacing of that period gives the change in $\lambda$ for one ULP. It is **21.03** at $R=8$ in FP32 and **9.20** at $R=128$ in FP64, both larger than the entire physical occupancy range $[0,1]$. On the latter control CUDA FP64 returns $-33.107$ for a Maple occupancy of $0.172159$. General offsets therefore remain unqualified. A reformulation needs to preserve the weighted side integral through this cancellation. [Maple sensitivity check](../../results/capped-wendland2/divergence.log)

[Warp contractions](../../scripts/cylinder_moments/capped_wendland2.py) · [Side reduction](capped-cylinder-side-period.md) · [Maple identities](../../maple/capped_bulk_period.mpl) · [Measurement driver](../../scripts/check_capped_wendland2.py) · [Fields and signed controls](../../results/capped-cylinder/capped-cylinder-capabilities.html)

### A short far-rim expansion

For $q\le1/5$, $B\ge4$ and $U=1$. Use $\beta=q/(1-q)=1/B$ and
the scaled positive period $\widehat{\mathcal L}=B\mathcal L_+$.
The conic denominator contributes $(1-\beta^2u)^{-1/2}$. With
$C_n=\binom{2n}{n}/4^n$ and
$M_n=\int_a^1 u^n\ell_c(u)\,du/\sqrt{u-a}$,

$$
\widehat{\mathcal L}=\sum_{n\ge0} C_n\beta^{2n}M_n,
\qquad
0\le\frac{\widehat{\mathcal L}-\sum_{n=0}^{N-1}C_n\beta^{2n}M_n}
{\widehat{\mathcal L}}
\le\frac{C_N\tau^N}{1-\tau},
\qquad \tau=\beta^2\le1/16.
$$

The bound follows pointwise from the decrease of $C_n$, then from
integrating against the nonnegative weight. It applies when the
period is nonzero. It takes six terms to bound relative truncation
at $1.44\times10^{-8}$ and thirteen to bound it at
$3.68\times10^{-17}$. At $q=0$, the scaled limit is exactly $M_0$.
These are truncation bounds. A Warp implementation still needs a
roundoff check for the elementary contractions.

The individual $M_n$ are elementary. Let $t=\sqrt{u-a}$, set
$S=\sqrt{1-a}$, $c\leftarrow\min(c,S)$ and $T=\sqrt{S^2-c^2}$.
Integration by parts uses the odd antiderivative
$P_n(t)=t\sum_{j=0}^n\binom nj a^{n-j}t^{2j}/(2j+1)$.
The internal boundary term cancels at $T$. Write
$X P_n(\sqrt X)/\sqrt X=(X+a)Q_n(X)-aQ_n(0)$.
The pole piece can then be absorbed into $M_0$, giving

$$
\begin{aligned}
M_0&=2\left[c\operatorname{asinh}\frac{T}{\sqrt{a+c^2}}
    +\operatorname{atan2}(c,T)-A\operatorname{atan2}(c,AT)\right],\\
M_n&=Q_n(0)M_0+2\sum_{j=1}^n [X^j]Q_n(X)\,(cK_j+E_j),\\
K_j&=\int_0^T \frac{t^{2j}}{\sqrt{a+c^2+t^2}}\,dt,
\qquad
E_j=\int_T^S \frac{t^{2j}}{\sqrt{S^2-t^2}}\,dt .
\end{aligned}
$$

For $c=0$ all moments are zero. The angle difference in $M_0$ can
be evaluated as $(1-A)\operatorname{atan2}(c,T)
-A\operatorname{atan2}((1-A)cT,AT^2+c^2)$. The cases $A=0$ and
$T=0$ are resolved by the same expression for $c>0$.

The $K_j,E_j$ recurrences follow by differentiating
$t^{2j-1}\sqrt{a+c^2+t^2}$ and $t^{2j-1}\sqrt{S^2-t^2}$.
Multiplying the moments by $\beta^{2j}$ before recurrence bounds the
homogeneous propagation factors by $\tau$. The normalized coefficients
of $Q_n$ are positive through the required degree 12. Maple checks
the pole extraction and both moment recurrences, then compares the
elementary contraction with the independently exported quartic Euler
panels. The mixed reference in the original witness has $q=4/9$ and
needs another chart.

```sh
mkdir -p results/capped-log-period
bash maple/verify_scripts.sh capped_log_period > results/capped-log-period/maple.log
python scripts/check_capped_log_period.py
```

[Maple identities and controls](../../maple/capped_log_period.mpl) ·
[Bare period values](../../results/capped-log-period/values.csv) ·
[Far-rim truncation checks](../../results/capped-log-period/far-rim.csv)

## Even powers before kernel assembly

Nonnegative even radial powers give only algebraic axial endpoints,
including at higher even axial degree. For $p=2n$ and $z^{2j}$ the
axial primitive is the finite sum
$\sum_{k=0}^n {n\choose k}u^{n-k}z^{2j+2k+1}/(2j+2k+1)$.
A fixed cap therefore produces a polynomial in $u$. A sphere endpoint
produces a polynomial times $\sqrt{1-u}$. For angular means,
integration by parts differentiates $\Theta$ into a linear polynomial
divided by $u\sqrt D$. The fixed-cap integrals then use conic
polynomials. The spherical integrals use incomplete first-, second-
and third-kind elliptic periods and algebraic boundary terms. A first
transverse weight has no angular mean and uses the factor $\sqrt D$
directly. These reductions apply to polynomial parts before summing a
kernel. The nonzero witnesses above require the odd radial powers of
the complete physical profiles.
