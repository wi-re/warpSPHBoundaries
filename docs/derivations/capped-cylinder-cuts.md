# Finite-cylinder support, cones and pressure planes

All lengths below are divided by the support radius. The solid has radius $R$, transverse offset $d$ and signed axial limits $c_-,c_+$. The [interactive inventory](../../results/capped-cylinder/capped-cylinder-capabilities.html) gives signed samples, FP32 and FP64 errors and scalar-throughput measurements on CPU and CUDA.

| Request | Off-axis reduction | Numerical status |
| --- | --- | --- |
| Support volume $V$ | Horizontal circular lens integrated between the caps | Warp, full normalized grid |
| Axial cone volume, $z\ge\mu r$ | Cone below $z=\mu$, ordinary spherical slab above | Warp, full grid at $\mu=1/2$ plus signed-aperture controls |
| Oblique cone volume, $n\cdot\xi\ge\mu r$ | Compact radial flux on the physical side and caps, plus the solid angle at the query | [Arbitrary-precision reference](capped-oblique-cone.md) on eight geometries, including a mixed cap and side. General Warp evaluation is open. |
| Moving pressure plane parallel to axis | Rectangle in a plane, four existing straight-edge primitives | Warp, five signed controls per kernel |
| Moving pressure plane tilted to axis | Clipped ellipse arcs and up to two chords, one quartic radical | Three signed reference components on three geometries for all seven kernels. General Warp evaluation is open. |
| Affine pressure, affine approach and directional sector together | Ray intersection and exact rational meridian cells | Maple inner integral. General outer azimuth evaluator open |

## The support lens

At height $z\ge0$ write $p=1-z^2$, $L=1-(R+d)^2$, $U=1-(R-d)^2$, $B=R^2-d^2$ and $D=(z^2-L)(U-z^2)$. Partial overlap occurs between $\sqrt{\max(0,L)}$ and $\sqrt U$. Outside that interval each slice is empty or a complete disc. In the partial band let $A(z)$ be the lens area and $\Theta=\operatorname{atan2}(\sqrt D,p-B)$ the support-circle half angle. Since $dA/dp=\Theta$, integration by parts gives

$$
\int A(z)\,dz=z A(z)+\frac{2}{3}\left[z^3\Theta-
\int\frac{z^4}{\sqrt D}\left(1+\frac B{1-z^2}\right)dz\right].
$$

Only three polynomial moments and one simple pole enter. The Warp evaluator uses $z^2=\max(0,L)+(U-\max(0,L))\sin^2\phi$. The Maple reference measures from the opposite end and uses Legendre $F,E,\Pi$. At $L=0$ the two lower roots merge, and $t=\sqrt{U-z^2}$ leaves an elementary rational primitive. The chord equals zero at a touching rim. Using the factored distance from that rim preserves this value at the floating-point endpoint. Signed caps split the volume at zero by reflection.

For $0<\mu<1$ and $0\le z\le\mu$ the cone prefix is the integral of $z(1-s/k)_+$ on the cylinder's transverse disc, with transverse radius $s$ and $k=z\sqrt{1-\mu^2}/\mu$. Its compact radial tail is $z(k-s)^2/2-z(k-s)^3/(3k)$. For $z>\mu$ the support sphere lies inside the cone in that slice. A negative cosine uses the complement of the reflected cone. Both volumes scale by $h^3$. [Warp volume and cone](../../scripts/cylinder_moments/capped_volume.py) · [Maple field and limiting cases](../../maple/capped_cylinder_cuts.mpl)

## Moving pressure plane

For a plane at signed normal offset $a$, the desired vector is $\int y_j K_1\,dS$. Divide by the magnitude of the physical pressure gradient for the moving-interface measure. When the plane is parallel to the cylinder axis its section is the rectangle $[t_-,t_+]\times[c_-,c_+]$, where $t_\pm=c_t\pm\sqrt{R^2-(a-c_n)^2}$. The normal component is $a\int K_1\,dS$. Each tangential component is a difference of line integrals of $W$ on opposite edges, since $t K_1=-\partial_t W$. The reference uses independent triangular faces and the Maple straight-line primitive. [Warp plane trace](../../scripts/cylinder_moments/capped_plane.py)

A plane with unit normal $(n_t,0,n_z)$, $n_t>0$, $n_z\ne0$, has in-plane coordinates $(X,Y)$ along $(n_z,0,-n_t)$ and $(0,1,0)$, measured from its foot. The slice of the cylindrical side is an ellipse with semiaxes $R/|n_z|,R$, clipped to a vertical strip by the caps. On its counterclockwise boundary let $r^2=a^2+X^2+Y^2$. The exact normal and tangent components are

$$
\oint a\,\frac{W(|a|)-W(r)}{X^2+Y^2}(X\,dY-Y\,dX),\qquad
-\oint W(r)\,dY,\qquad \oint W(r)\,dX .
$$

The first quotient takes its continuous limit at the foot. Saturation outside support is essential to the normal component. Rational half-angle parametrization of the ellipse gives $r=\sqrt{Q_4(t)}/(1+t^2)$, so each knot piece is a rational differential on one elliptic curve; the chords have a quadratic radical. Maple splits at the actual cap and knot intersections, checks the angular and normal signs against clipped-ellipse moments, and verifies a square-free quartic at an offset. [Contour constructor](../../maple/capped_oblique_plane.mpl) · [Independent checks](../../maple/check_capped_oblique_plane.mpl)

## Simultaneous material cuts

For each azimuth and hemisphere use $v=\tan(\theta/2)\in[0,1]$. The shell, caps and cylindrical side constrain the radial coordinate to intervals. Affine pressure adds $p_0+r\,g\cdot e>0$; approach adds $b\cdot e-r\,e^TSe>0$. A cone tests $n\cdot e\ge\mu$. All bounds are rational in $v$ at fixed azimuth. The Maple routine splits at the real zeros of slopes and intersections of candidate endpoints, integrates in radius analytically and returns a rational integrand on every remaining meridian cell. This includes simultaneous oblique pressure and nondiagonal strain. The full solid still requires an integral over azimuth. [Meridian constructor](../../maple/capped_gated_meridian.mpl) · [Independent checks](../../maple/check_capped_gated_meridian.mpl)

## Measurements

The support and axial cone use 1,353 grid locations and 12 further geometries, including radius $128h$, negative cosine and a double root. The parallel pressure plane uses five exact-input rectangles per kernel. The worst FP32 errors across both devices, expressed as a percentage of the largest absolute Maple value of the same request and kernel in its controls, were $0.0000121\%$ for volume, $0.0000122\%$ for the cone and $0.00218\%$ for the plane. Plane coverage is sampled more sparsely. The CPU volume and cone fall below one million interactions/s, with warmed rates of 0.83/0.47 and 0.62/0.29 M/s in FP32/FP64; both integrate elliptic endpoints on a single CPU thread. The device comparisons use three warmed repeats per size and up to 1,048,576 randomized queries. [Reproduction driver](../../scripts/check_capped_cylinder_cuts.py)

For all seven profiles, the tilted-plane contour also has an offline arbitrary-precision evaluator. It separates each segment into its rational part and its rational coefficient of $\sqrt{r^2(t)}$, factors their denominators and the quartic, then evaluates the resulting Euler integrals. The same analytic beta-moment engine used for the [weighted lateral trace](capped-side-euler.md) supplies the reference. On a plane with normal $(3/5,0,4/5)$ and signed offset $1/8$, cutting a cylinder of radius $1/2$ at $z=-1/4,3/8$ with transverse centre $(1/4,-1/8)$, the Wendland2 normal and two in-plane components are $(1.7555228019,0.7153228985,-0.7131926841)$. Across 63 signed values, 32 and 48 working digits differed by at most $3.6\times10^{-28}$. Reflected sections and complete circular footprints check signs and normalization. [Maple export](../../maple/capped_tilted_pressure_reference.mpl) · [Numerical reference](../../scripts/capped_tilted_pressure_reference.py) · [All components](../../results/capped-cylinder-tilted/plane-values.csv)

When the query is on the axis, axial pressure and relative velocity, strain $\operatorname{diag}(s_t,s_t,s_z)$ and an axial cone all preserve rotational symmetry. In that case `CappedMeridian:-Axisymmetric` integrates both rational meridians and multiplies by the exact azimuthal moment to return the **full solid moment**. The independent checks include a displaced ball selected by isotropic strain and a pressure-clipped ellipsoid selected by unequal transverse and axial strain. The general three-dimensional meridian constructor also accepts unequal transverse strains and shear; those cases retain the azimuthal integral.
