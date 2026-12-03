# Off-axis Wendland2 gradient for an infinite cylinder

Take support radius one, an infinite circular cylinder of radius `R`, and
an axis at distance `d` in the positive transverse `X` direction from the
query. The 3D Wendland2 normalization is $C_3=21/(2\pi)$ and
$W=C_3(1-r)^4(1+4r)$ on the support. The integrated gradient points in
positive $X$ and scales as $h^{-1}$ when converting from unit support.
Its components perpendicular to $X$ vanish by reflection. The
coaxial and empty-side gradients are zero.

## Positive projection and exact endpoint split

Set $a=(d-R)^2$, $b=(d+R)^2$, $\Delta=b-a=4dR$, $N=2dR$,
$u=a+\Delta\sin^2(\phi/2)$ and $D=(u-a)(b-u)$. The occupied
half-arc runs from $u=a$ to $U=\min(1,b)$. The surface formula
$G_X=-\int W n_X\,dS$ becomes $2R\int\cos\phi\int W\,dz\,d\phi$,
with the inner integral over the full occupied axial interval.
Integrate by parts in $\phi$. At the near and far side, $\sin\phi=0$.
At a support-clipped endpoint the projected kernel is zero. Since
$W_r=-20C_3r(1-r)^3$, the result is

$$
G_X=40 R N C_3\int\sin^2\phi\,J(u)\,d\phi
   =\frac{20C_3}{d}\int_a^U\sqrt{D}\,J(u)\,du,\qquad
J(u)=\int_0^{\sqrt{1-u}}(1-\sqrt{u+z^2})^3\,dz.
$$

This form makes the sign and the axis limit explicit. The same volume
formula follows directly from $XK_1$ in transverse polar coordinates.
On the partially occupied circle of radius $\sqrt{u}$, integrating
$\cos\gamma$ over the occupied angles gives $\sqrt{D}/(d\sqrt u)$.
Full circles give zero. The factor $\sqrt u$ in $X$, the Jacobian
$d^2q=du\,d\gamma/2$, and the two axial halves give the displayed result.

Write $v=1-u$ and $L(u)=\operatorname{atanh}\sqrt{v}$. The axial integral
has these equivalent forms:

$$
J(u)=\frac{(2+13u)\sqrt{1-u}-3u(u+4)L(u)}{8}
    =\frac{2}{35}v^{7/2}{}_2F_1\!\left(2,\tfrac32;\tfrac92;v\right).
$$

The second identity follows by expanding $L(u)/\sqrt v$ at $v=0$.
The first three coefficients in the difference vanish and the residual
coefficient of $v^k$ after factoring $v^{7/2}$ is
$6(k+1)/[(2k+3)(2k+5)(2k+7)]$. All coefficients are positive.
For clipped grazing with $a\to1$ and fixed positive limiting
$\Delta$, Euler integration gives
$G_X\sim (21/64)\sqrt\Delta(1-a)^5/d$.

The first formula can be assembled from the existing endpoint families.
Set $t=(u-a)/\Delta$ and define

$$
P(t)=\tfrac12t(1-t)(2+13u),\qquad
Q(t)=-\tfrac32t(1-t)u(u+4).
$$

Reduce $Q(t)$ to $q_0+\sum_{k=0}^3 s_k[(k+1/2)t^k-(k+1)t^{k+1}]$
by eliminating the leading term first. The nonconstant basis element
is the numerator of $d(t^k\sqrt{t(1-t)})/dt$. With
$S(t)=\sum s_kt^k$ and $Y^2=D(1-u)$, the exact split is

$$
\frac{G_X}{40RNC_3}
 =
 \int_a^U\!
 \left[(1-u)P(t)+\frac{\Delta\,t(1-t)S(t)}{2u}\right]\frac{du}{Y}
 +q_0\,\mathcal L_1,
\qquad
\mathcal L_1=\int_a^U \frac{L(u)}{\sqrt D}\,du .
$$

The surface boundary term vanishes also at $a=0$ because
$\sqrt t\log t\to0$. The simple pole cancels there since
$u=\Delta t$. At far tangency $b=1$, the algebraic numerator has a
factor $1-t$ and its integral is elementary. Away from tangency the
[ordinary complete elliptic periods](infinite-cylinder-endpoints.md#1-the-three-ordinary-values-are-complete)
and the [one Appell logarithmic value](infinite-cylinder-endpoints.md#2-all-three-weighted-values-in-terms-of-appell-f3)
suffice for this split.

## Conditioning and independent controls

Maple checks the axial identity, the factored coefficients, and the
split against the volume formula. For the volume values, the independent
polar-angle integral above leaves the positive axial coefficients
integrated by exact Euler beta moments. The offline tail bound uses
$c_k\le2/35$, $v\le1-a$ and $\sqrt D\le\Delta/2$. The exact on-side
far tangent is also checked against the closed Catalan value.

The numerical screen supplies the exact Maple algebraic endpoint, the
conic mean and geometric scale rounded to Core precision. It obtains
$\mathcal L_1$ from the existing Warp Appell evaluator and assembles the
two terms on Warp CPU. A second column in the generated CSV replaces
the Appell term with the exact rounded Maple contribution. These
screens isolate the split and Appell evaluation from any error in a
future Warp algebraic contraction. The normalization for absolute
errors is the planar peak $2\pi\int_0^1 rW(r)\,dr=1.5$ at unit support.

| Geometry $(d,R)$ or family | $G_X$ | Sum of absolute split terms | FP32 Appell absolute error / peak | FP64 Appell absolute error / peak |
| --- | ---: | ---: | ---: | ---: |
| Clipped $(1.25,0.5)$ | $8.387\times10^{-3}$ | $174$ | $6.77\times10^{-6}$ | $2.59\times10^{-14}$ |
| Whole $(1/16,13/16)$ | $3.169\times10^{-2}$ | $26.7$ | $9.92\times10^{-7}$ | $2.66\times10^{-15}$ |
| Grazing $(1.5-1/256,0.5)$ | $1.097\times10^{-11}$ | $4.45$ | $1.24\times10^{-7}$ | $5.05\times10^{-16}$ |
| Near axis $(1/1024,0.75)$ | $1.037\times10^{-3}$ | $0.354$ | $3.57\times10^{-8}$ | $3.73\times10^{-17}$ |
| $d=R+0.75, R=2$ | $1.153\times10^{-2}$ | $3.89\times10^4$ | $1.14\times10^{-3}$ | $1.85\times10^{-12}$ |
| $d=R+0.75, R=16$ | $1.324\times10^{-2}$ | $3.73\times10^9$ | $8.83\times10^{-3}$ | $3.86\times10^{-8}$ |
| $d=R+0.75, R=128$ | $1.351\times10^{-2}$ | $8.79\times10^{14}$ | $4.70\times10^7$ | $1.40\times10^{-1}$ |
| $d=R+0.75, R=512$ | $1.354\times10^{-2}$ | $3.56\times10^{18}$ | $9.58\times10^{10}$ | $1.79\times10^2$ |

At grazing, the two split contributions already round to exact
opposites in FP32. The signal-relative error is large while the
absolute residual is small on the physical peak scale. For fixed
$d-R\in(0,1)$ as $R$ grows, $q_0$ grows as $R^4$, the clipped log
weight decreases as $R^{-1}$, and the external scale grows as $R^3$.
The resulting $R^6$ cancellation loses a physically resolved gradient:
the measured error exceeds $0.1\%$ of peak at $R=2$ in FP32 and
$R=128$ in FP64. Both exact split contributions already round to
opposites at $R=16$ in FP32 and $R=128$ in FP64. A stable bounded-cost
contraction would need to resolve the axial and angular factors
before assembling the gradient. The factored expression above gives
the target but has no qualified Warp evaluator here.

On an RTX PRO 6000 Blackwell the same split gave FP32 errors of
0.0827% of the planar peak at $R/h=2$ and 3,465% at $R/h=16$, both at
a gap of $0.75h$. At radius 16 the result was $-51.968$ against
$0.0132423$ in Maple. FP64 reached 15.08% at radius 128. These runs
still give Warp the algebraic endpoint from Maple. [CUDA FP32 log](../../results/cylinder-wendland2-gradient/cuda-float32.log) · [CUDA FP64 log](../../results/cylinder-wendland2-gradient/cuda-float64.log)

Run in the Warp environment. Use `--device cuda:0` for the GPU split.

```bash
set -o pipefail
mkdir -p results/cylinder-wendland2-gradient
bash maple/verify_scripts.sh cylinder_wendland2_gradient \
  | tee results/cylinder-wendland2-gradient/maple.log
for precision in float32 float64; do
  warpSPHCore_PRECISION="$precision" python scripts/check_cylinder_wendland2_split.py \
    results/cylinder-wendland2-gradient/maple.log \
    > "results/cylinder-wendland2-gradient/$precision.log"
done
```
