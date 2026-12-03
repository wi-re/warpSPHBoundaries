# Clipped Wendland2 cylinder gradient enclosure

Work at unit support. Let the cylinder radius be $R$, its axis offset
$d>0$, and the unsigned gap $s=|d-R|<1$. The clipped domain includes far
tangency, $d+R\ge 1$. The component of the kernel gradient toward the
cylinder axis is $G$. The corresponding flat half-space at the same
signed gap has gradient magnitude

$$
G_{\rm plane}=2\pi\int_s^1 r W(r)\,dr
=\frac32(1-s)^5(1+5s+8s^2).
$$

In the [positive volume projection](cylinder-wendland2-gradient.md#positive-projection-and-exact-endpoint-split),
set $a=s^2$, $b=(d+R)^2$, $x=(1-a)/(4dR)$ and
$t=(u-a)/(1-a)$. The probability measure in the following expectation
is proportional to $\sqrt{u-a}\,J(u)\,du$ on $a\le u\le1$, where
$J(u)=\int_0^{\sqrt{1-u}}(1-\sqrt{u+z^2})^3dz$. Then

$$
G=G_{\rm plane}\sqrt{R/d}\;\mathbb E\sqrt{1-xt}.
$$

The normalization follows by polar integration in
$(\sqrt{u-a},z)$, or by integrating the flat-wall gradient over its
cross section. The cylinder factor uses $b-u=4dR(1-xt)$.

For $\mu_n=\mathbb E[t^n]$, substitute $v=\sqrt{u-a}$. The angular
portion in $(v,z)$ is
$A_n=\int_0^{\pi/2}\cos^{2n+2}\theta\,d\theta
     =\pi\binom{2n+2}{n+1}/(2\cdot4^{n+1})$,
and the radial portion is
$\int_s^1 r(r^2-s^2)^{n+1}(1-r)^3\,dr$.
Writing $D=1-s$ and substituting $r=s+Dq$ gives
$\mu_n=(A_n/A_0)B_n/[(1+s)^n B_0]$, with the positive finite sum

$$
B_n=\sum_{j=0}^{n+1}\binom{n+1}{j}(2s)^{n+1-j}D^j
\left[s\,\mathrm{B}(n+j+2,4)+D\,\mathrm{B}(n+j+3,4)\right].
$$

Let $c=\sqrt{1-x}$ and
$U=1-x\mu_1/2-x^2\mu_2/8$. The bounds are

$$
U-\mu_3\frac{x^3(3+c)}{8(1+c)^3}
\;\le\;\frac{G}{G_{\rm plane}\sqrt{R/d}}
\;\le\;U.
$$

Indeed, the exact remainder
$1-y/2-y^2/8-\sqrt{1-y}
= y^3(3+\sqrt{1-y})/[8(1+\sqrt{1-y})^3]$
is nonnegative for $y=xt$. Its factor after removing $y^3$
increases on $[0,1]$ and is bounded by its value at $y=x$.
The enclosures multiply by $h^{-1}$ in physical units. The relative
width decreases as $R^{-6}$ at fixed signed gap, since $x=O(R^{-2})$.
All three moments remain finite at side, far and near tangency.

The [Maple checker](../../maple/cylinder_gradient_bounds.mpl) verifies
the moment and remainder identities and compares against the existing
elliptic and Appell endpoint calculation on 22 exact-input probes.
The relative bracket width reaches 1.37% at the internal and external
far-tangent examples. At signed gap $+0.75$ it is $1.78\times10^{-8}$
for $R=2$ and $1.61\times10^{-22}$ for $R=512$. The bracket provides
a validation control for the clipped geometry. [Signed bounds](../../results/cylinder-gradient-bounds/maple.log)
