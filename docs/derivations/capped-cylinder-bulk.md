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

Run `python experimental/check_capped_cylinder_bulk.py --reference` with Maple,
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
$\sqrt{D(u)(1-c^2-u)}$. The whole-ring formula cannot supply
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
| $a+c^2\ge1$ | The cap lies outside the knot at every point of the arc. The [Appell log weight](infinite-cylinder-endpoints.md) gives the saturated sphere prefix. |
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

### Assembled Wendland2 operators

Use the query-centred unit coordinate $y$, $r=|y|$, $C=21/(2\pi)$ and $w=W/C$ in support units. Let $S$ be the part of the solid in the unit ball. For a compact radial profile $P$, let $F(P)$ be the outward flux of $yP(r)$ on its physical side and caps. The upper cap contributes $c_+\int P\,dA$ and the lower cap contributes $-c_-\int P\,dA$. All three vector fields below vanish on the support sphere. The normal points out of the solid.

| Requested scalar | Assembly in support units |
| --- | --- |
| Occupancy | $\lambda=C\,[F(Q-Q(1))+\operatorname{vol}(S)/14]$, where $Q=r^{-3}\int_0^r s^2 w(s)\,ds$ and $Q(1)=1/42$. The volume restores the constant removed from the divergence to make the flux vanish at $r=1$. |
| Transverse query gradient, positive towards the axis | $hG_x=-C\int_{\rm side}w n_x\,dA$. The two end-cap normals have zero $x$ component. |
| Integrated direct Laplacian | $h^2L_0=C F(w'/r)$. Its radial cap tail is $-w(r)$ since $w(1)=0$. |

The earlier bare-period reduction amplified a one-ULP perturbation of the logarithmic period into an absolute occupancy change of 21.03 at $R=8$ in FP32 and 9.20 at $R=128$ in FP64, at fixed $d-R=1/4$ and cap heights $\pm1$. Both absolute changes exceed the full occupancy range. This motivated the change to moments on the actual intersecting arc. [Maple sensitivity check](../../results/capped-wendland2/divergence.log)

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
