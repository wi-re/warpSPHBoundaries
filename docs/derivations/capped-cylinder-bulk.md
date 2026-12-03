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
order were 79.2–303, 104–392 and 86.2–298 M/s in FP32, and 2.81–9.88,
3.40–12.0 and 2.91–10.1 M/s in FP64. The 4,096-interaction FP64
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
reduction. It does not rule out other analytic identities for that
period. A stable general Warp evaluator remains open.
[Exact Maple witness](../../maple/capped_bulk_period.mpl)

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
