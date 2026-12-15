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

### Whole-ring Carlson contraction

For $b\le1$, put $c=1-a$, $B=b-a$, $m=B/c$, and change to
$t=\sin^2\theta$. After polynomial division by $a+Bt$, the algebraic
correction has a polynomial times $t(1-t)$ plus a pole times that same
factor. The polynomial uses the centered cosine moments shared with the
lateral surface. The only rational moment needed is
$P=\int t(1-t)/(1+nt)\,d\mu$, where $n=B/a$ and
$d\mu=d\theta/\sqrt{1-m\sin^2\theta}$. For $a\ge B$ use
\[
P=\frac{(1+n)R_J(0,1-m,1,1+n)-R_D(0,1-m,1)}{3n}.
\]
This follows by subtracting the two Carlson integral kernels with
$t=1/(1+z)$ in the Carlson integration variable $z$. Carry $n$ through
duplication separately from the two coalescing poles. At duplication
step $j$ the poles differ by $4^{-j}n$. Define
$\alpha(p)=p(\sqrt x+\sqrt y+\sqrt z)+\sqrt{xyz}$ and
$v^2=(p-x)(p-y)(p-z)/\alpha(p)^2$ for the shifted roots and pole.
The circular term is $\arctan(v)/(v\alpha(p))$. Its difference from
the coincident pole uses $(\arctan(v)/v-1)/v^2$ computed as
$-R_J(1,1,1,1+v^2)/3$ using the existing Carlson duplication.
The identity follows by substituting $s=1/\sqrt{1+z}$ in this
repeated-root Carlson integral. Here $v^2\le n\le1$. The terminal
Carlson polynomial carries the same divided difference. For $a<B$, the large
negative characteristic uses the reciprocal identity from the
[support volume](cylinder-moments.md#unweighted-support-volume).

At $b=1$ the polynomial moments reduce to $1/(2j+1)$ in the variable
$\sin\theta$. The pole term uses the same arctangent remainder when
$a\ge B$. The logarithmic weight uses the dilogarithm limit and
reduces to four times Catalan's constant at $a=0$. For other whole rings
the [Appell identity](infinite-cylinder-endpoints.md) applies. The gradient vanishes on the axis
and for a zero-radius cylinder. When $(R+d)^2$ rounds to zero, the
$O(dR^2)$ gradient is also below representability. In the direct pole
chart the final contraction keeps $d$ outside the elliptic terms. The
smallest positive distance can therefore still carry a representable
gradient at a normal radius.
