# Volume moments on the axis of a capped cylinder

The query lies on the cylinder axis. Use support units and signed cap
coordinates $c_-<c_+$. Let the Cartesian index be $(i,j,k)$. Reflection
gives zero if either transverse index is odd. For even indices, the
azimuthal integral is $A_{ij}=\int_0^{2\pi}\cos^i\phi\sin^j\phi\,d\phi$.
The remaining radial and axial moment per unit azimuth uses transverse
degree $2l=i+j$ and axial degree $k$.

## Radial endpoints and axial traces

On one truncated-power layer with knot $b$, evaluate the radial profile
$P$ between $|z|$ and $\sqrt{R^2+z^2}$, clipping both endpoints at $b$.
Expand only the low-degree spatial factor $(r^2-z^2)^l$, using

$$
F_n(q)=\int_q^b r^{2n+1}P(r)\,dr,\qquad
\frac{M_{ijk}[P]}{A_{ij}}
=\sum_{n=0}^{l}(-1)^{l-n}\binom ln
\int_{c_-}^{c_+} z^{k+2(l-n)}
  \bigl[F_n(|z|)-F_n(\sqrt{R^2+z^2})\bigr]\,dz.
$$

The radial tail $F_n$ is zero for arguments at or beyond the layer knot.
Reflect each negative axial interval into the positive half-axis with
the sign of its axial power. Unit-support kernel normalization is
Core's $C_3$. Volume instead uses $P=1$ and cone requests use
$P=3(1-r)/\pi$ or $P=3/(\pi r)$. The latter includes the coordinate
of the gradient component in its spatial index.

For $W$, $K_1=-W_r/r$, and $W_{rr}$, the radial Jacobian makes the tail
integrand polynomial in $u=b-r$. The direct Laplacian uses the sum of
the $W_{rr}$ and $-2K_1$ tails. The projected tensor uses $W_r/r^3$ and
the angular radial-second tensor uses $W_{rr}/r^2$, with the two spatial
factors included in the index. Synthetic division by $b-u$ leaves
at most the two integrated residuals $\log(b/r)$ and $1/r-1/b$.
For a logarithm, integration by parts along the axial line gives

$$
\int z^m\log(b/r)\,dz =
\frac{z^{m+1}\log(b/r)}{m+1}
+\frac1{m+1}\int\frac{z^{m+2}}{r^2}\,dz .
$$

The other residual uses the shared axial monomial primitives. At the
on-axis endpoint, the spatial powers render both residuals integrable.
The line at offset zero has $r=|z|$ and reduces to signed powers.

For the polynomial tail use
$T_n=\int z^m(b-r)^n dz$ and $U_n=\int z^m(b-r)^n/r\,dz$
on each clipped positive axial interval, with transverse offset $d$
equal to $0$ or $R$. Integration by parts gives

$$
(m+n+1)T_n=[z^{m+1}(b-r)^n]
+n(bT_{n-1}-d^2U_{n-1}),\qquad U_n=bU_{n-1}-T_{n-1}.
$$

For $m=0$ this is the existing straight-line moment recurrence. For
$m>0$ the weighted recurrence keeps the axial power intact. Expanding
$z^4$ in powers of $r$ produced a 5.32%-of-peak error in FP32 on one
thin-radius degree-four Laplacian control. The weighted recurrence
reduced the worst error across all evaluated CPU FP32 requests to
0.0788% of the corresponding kernel and term peak.

The constant diagonal Hessian uses boundary flux. The $zz$ component
is the upper minus lower signed cap flux, with cap integrand
$2\pi z[W(\sqrt{R^2+z^2})-W(|z|)]$ clipped at unit support. The $xx$
and $yy$ components share the straight-line Laplacian flux on the
side, multiplied by $\pi R C_3$. Their sum with $zz$ gives the constant
direct Laplacian. Off-diagonal Hessian components for a constant test
vanish by transverse reflection.

## Checked scope

The Warp prototype handles ungated coaxial moments through four spatial
powers, including the factors selecting the gradient and tensor
components. It returns normalized unit-support values. Use the
[shared scaling contract](../discretization-interface.md#term-requests-plan-step-11)
to restore physical powers of $h$. The separate [sector evaluator](capped-coaxial-sector.md) handles odd
transverse powers under fixed azimuth cuts. The coaxial prototype has
no solver capability registration.

For a constant or polynomial spatial test $x^\beta$ with degree at most
two, the weighted Hessian is

$$
H_{ab,\beta}
=I_{\beta+e_a+e_b}[W_{rr}/r^2-W_r/r^3]
 -\delta_{ab}I_\beta[K_1].
$$

The angular subtraction shares one tail contraction for each knot.
Cartesian reflection still applies to the assembled index. It can leave
a nonzero off-diagonal component for a mixed spatial test, such as the
$xz$ component tested against $xz$. On a complete support ball,
integration by parts twice gives $H_{ab,\beta}=I[W\,\partial_{ab}x^\beta]$,
so the mixed example equals one and the $xx$ component tested against
$x^2$ equals two. The weighted checks use signed caps and cover both
diagonal and mixed tests.

The [Maple checker](../../maple/capped_coaxial_moments.mpl) uses high-precision
spherical shells with exact binary-fraction inputs. It first compares
18 signed monomials against the exact angular-band
[coaxial reference](../../maple/cylinder_reference.mpl). The test driver
then checks the original 26 components on 13 geometries for each of the seven
profiles and four device/precision combinations. The controls include
full and half support, reflected caps, a thin cap, thin radius and
near-tangency. All 9,464 results were finite. The largest sampled errors
were 0.0788% and 0.0468% of the corresponding peak on CPU and CUDA FP32.
FP64 peaks were $3.57\times10^{-10}\%$ and $3.10\times10^{-10}\%$.
FP32 still has signed discrepancies in low-signal tails.
[Comparison and timing receipts](../../results/capped-coaxial-moments/README.md) ·
[Warp prototype](../../experimental/cylinder_moments/coaxial.py) ·
[Driver](../../experimental/check_capped_coaxial_moments.py)

[Weighted test and timing receipts](../../results/capped-coaxial-moments/weighted/README.md)
