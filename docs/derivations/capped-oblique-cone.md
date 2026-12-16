# Unweighted oblique cone in a capped cylinder

Use support-normalized coordinates $q=(x,y,z)$, $r=|q|$, a cylinder

$$
(x-d)^2+y^2\le R^2,\qquad l\le z\le h,
$$

and a cone $n\cdot q\ge \mu r$ about the unit axis $n$. The aperture is
$\arccos\mu$. The answer is the volume inside these constraints and $r\le1$.
Multiply the normalized result by the cube of the physical support radius.

## Boundary flux

The field $F=q(1-r^{-3})/3$ has divergence one away from the origin.
It vanishes on the support sphere and is tangent to the cone. Excising a ball
of radius $\varepsilon$ contributes flux through its inward normal. In the
limit this is $\Omega/3$, where $\Omega$ is the area of the cone of
admissible tangent directions on the unit sphere. The volume equals this origin
term plus flux through the physical cylinder side and the two signed caps.

## Cylinder side

At fixed $\phi$, write $x=d+R\cos\phi$, $y=R\sin\phi$,
$u=x^2+y^2$ and $w=n_xx+n_yy$. The side flux on each admissible axial
interval is

$$
\frac{R(R+d\cos\phi)}{3}
\left[z-\frac{z}{u\sqrt{u+z^2}}\right]_{z_-}^{z_+}\,d\phi.
$$

The endpoints come from the caps, the support sphere, or the cone. Put
$A=n_z^2-\mu^2$. The squared cone equation is
$Az^2+2wn_z z+w^2-\mu^2u=0$, with discriminant
$4\mu^2(w^2+Au)$. A nonzero-aperture root for $\mu\ne0$ belongs
to the unsquared equation when $(w+n_z z)/\mu>0$. That ratio gives
the radius in the primitive. When $A=0$ the equation is linear, and for
the halfspace $\mu=0$ use $w+n_z z\ge0$ directly. The signed factor
$R(R+d\cos\phi)$ must be retained even on the near side.

Use two charts with $(\cos\phi,\sin\phi)=\pm(1-t^2,2t)/(1+t^2)$ and
$-1\le t\le1$. The cylinder and sphere endpoint radicals have polynomial
numerators of degree at most two after canceling common factors. The cone
radical has numerator degree at most four. Thus each signed endpoint is a
rational differential or a differential in the field of one square root of
degree at most four. Different endpoints can involve different radicals.
The open chart cells are cut at exact incidence and discriminant roots. A
rational interior witness fixes order and the signs discarded by squaring.

## Caps

On the cap at $z=c\ne0$, set $k=|c|$. The planar field

$$
(x,y)\left(\frac12-\frac{1}{kr(r+k)}\right)
$$

has divergence $1-r^{-3}$. One way to see this is to integrate
$\rho(1-(\rho^2+k^2)^{-3/2})$ from zero to the planar radius $\rho$,
then divide by $\rho^2$. By planar Green's theorem the cap contribution
uses the one-form $(1/2-1/(kr(r+k)))(x\,dy-y\,dx)$, multiplied by
$\pm c/3$ for upper/lower caps respectively. The cap at zero has zero
flux. Cylinder and support circle arcs use their counterclockwise orientation
on the accepted segments. If a circle coincides with the cone edge, its
inward normal must point into the cone for the arc to contribute.

For a cone arc choose an orthonormal frame with $e_1\times e_2=n$ and
parametrize the unit cone directions as

$$
e(\theta)=\mu n+\sqrt{1-\mu^2}(e_1\cos\theta+e_2\sin\theta).
$$

The cap intersection is $q=(c/e_z)e$ with $c/e_z>0$. These arcs give
rational differentials in the half-angle chart. As $\theta$ increases,
the sign of the planar cross product of the tangent with the inward cone
gradient $n-\mu e$ is the sign of $e_z$, hence the sign of $c$.
This gives the orientation for both narrow and wide cones.

## Apex contribution

If the origin is inside the cylinder and between the caps, the tangent
solid angle is $2\pi(1-\mu)$. If it lies on the rim, intersect the tangent
directions with the hemisphere $e_x\ge0$. A coincident lower or upper cap
adds $e_z\ge0$ or $e_z\le0$, respectively. The contribution is zero when
the origin is outside. For $-1<\mu<1$, the spherical area form can be
integrated along these arcs using the primitive
$(n\times e)\cdot de/(1+n\cdot e)$, which is smooth on the admitted cone.
It gives $(1-\mu)d\theta$ on the cone circle and
$(n\cdot h)/(1+n\cdot e)d\theta$ on a great circle of inward normal $h$.
For $\mu=1$ the admitted volume is zero. For $\mu=-1$ the solid angle is
$4\pi/2^k$ where $k$ is the number of incident orthogonal hemispheres.

## Reproduction and limits

[`CappedObliqueCone:-Contour`](../../maple/capped_oblique_cone.mpl) constructs
the origin constant and separate rational or algebraic rows for the origin,
side and caps. `Volume` returns the exact inert integrals. The directly
evaluated Maple controls cover the contained cone, the tilted elliptical cap,
axial halfspace and slab, rim and cap incidence, and the allowed cone sheet
of a clipped side interval.

```sh
mkdir -p results/capped-oblique-cone
bash maple/verify_scripts.sh check_capped_oblique_cone
bash maple/verify_scripts.sh capped_oblique_cone_euler > results/capped-oblique-cone/euler.log
python experimental/capped_flux_euler_reference.py results/capped-oblique-cone/euler.log
python experimental/check_capped_oblique_cone_euler.py results/capped-oblique-cone/euler.csv
```

The Euler export also exercises a tilted case with active cylindrical side and
caps at $R=3/8,d=1/8,[l,h]=[-1/8,5/8],n=(2/3,2/3,1/3),\mu=1/2$, its
reflection in $z=0$, and its complementary cone. The whole cylinder is
inside the support, so the two cone volumes sum to $27\pi/256$. The tilted
halfspace cuts the centrally symmetric cylinder and the sphere slab in half.
The ellipse fixture integrates the cross-sectional area proportional to $z^2$
to its upper cap. These give independent analytic volume checks of the
exported contours. The shared Euler evaluator produces $0.149846108496132907$
for the mixed fixture, with a maximum 32/48-digit difference of
$2.981\times10^{-33}$ across the controls. Its reflected result agrees at
all 35 digits written to the CSV.

The construction and Euler evaluation are offline reference tools. The Euler
driver covers the listed fixtures. Classification of the general incomplete
charts into a cancellation-safe bounded-cost Warp evaluator is open.
