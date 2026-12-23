# What changes at a circular CRK wall

The [planar construction](crk-reflected-geometry.md) uses a distance
inequality, equal volume and odd reflection of relative normal velocity.
All three follow from the same planar isometry. A radial image at a
disc loses that property. This is a geometric feasibility check on the
existing `bowShock` setup. No two-dimensional gas evolution, new wall
law or change to Core is involved.

## A real pair can be farther away than the image

Put the centre at the origin and let $R$ be the radius. Let an exterior
query have radius $A\ge R$ and a gas donor have radius $R+d$, $0\le d<R$.
Reflect the donor to radius $R-d$ on the same ray. Write $c$ for the
cosine of the angle between query and donor. For squared real and
image distances $D_+$ and $D_-$,

$$
 D_\pm=A^2+(R\pm d)^2-2A(R\pm d)c,\qquad
 D_+-D_-=4d(R-Ac).
$$

The sign depends on the angle. For example, the registered cylinder
has $R=0.1$, centre $(0.3,0)$, spacing $\Delta x=2.6/400$ and initial
support $H=4\Delta x=0.026$. Both lattice axes use that same spacing.
The interior indices start at zero, with the first centre half a cell
from $(0,-0.6)$. At the following gas locations the image contributes
although the direct distance exceeds the common support.

| Query | Donor | Real distance / H | Image distance / H |
|---|---|---:|---:|
| (31, 87) | (28, 90) | 1.060660 | 0.968345 |
| (58, 101) | (57, 105) | 1.030776 | 0.937357 |

[Maple 108](../../maple/108_crk_disc_coverage.mpl) checks exterior
membership and the two strict distance comparisons by squaring
positive expressions. The [registered setup probe](../../scripts/check_crk_disc_coverage.py)
builds fresh Core lists for the existing sampled system. In both
precisions the two donors are absent at scale 1 and present at the
configured scale $\sqrt2$. The probe checks the real gas candidates
only. Maple evaluates the hypothetical image on the exact exported
binary coordinates and supports.

## How much of the existing list margin is available?

Eliminate $c$ in two different ways. For either sign of the distance
difference the following equalities hold.

$$
 D_+-D_- = \frac{2d}{R-d}\left[D_- -d^2-(A^2-R^2)\right]
          = \frac{2d}{R+d}\left[D_+ -d^2-(A^2-R^2)\right].
$$

For an active image $D_-<H^2$ one has $d<H$. Assume $H<R$ and put
$t=d/H$, $\eta=H/R$ and $B_s(t)=2\eta t(1-t^2)/(1-s\eta t)$.
The first identity bounds the direct search radius by
$H\sqrt{1+\max B_{+1}}$. Conversely, when $D_+\ge H^2$ the second
gives $D_-/H^2\ge 1-\max B_{-1}$. In both expressions the extremum
is at the unique root in $(0,1)$ of $1-3t^2+2s\eta t^3=0$.
The polynomial decreases strictly and changes sign there. The limiting
geometry has $A=R$ and one distance on the support rim. Such an angle
exists since the radial separation is $d<H$ and the sum of the radii
is greater than $H$.

At $\eta=0.26$ the real search radius need only reach $1.112076H$.
An image missed by an unpadded search has distance at least
$0.908554H$. The B7 outer polynomial bounds each such term by
$W/W(0)<2.922\,10^{-6}$ and $H|\nabla W|/W(0)<1.917\,10^{-4}$.
These are individual kernel bounds. Neither the number of omissions
nor the amplification in a differentiated moment inverse follows from
them. [Maple 109](../../maple/109_crk_disc_reach.mpl) verifies the
identities and encloses each extremum with rational bounds.

The fresh list thus has room. For reuse let $M$ be the largest gas
displacement since the build and $S$ the largest absolute support
change. Let $H_{\min}$ be the minimum across old and new supports.
For every contributing pair take $H$ to be its current gather or
scatter radius and $\alpha(H/R)=\sqrt{1+\max B_{+1}}$. A sufficient
condition for a list built at scale $\lambda$ is

$$
 2M+S+\max_H\{(\alpha(H/R)-1)H\}\le (\lambda-1)H_{\min}.
$$

Indeed the old gas separation is at most the current separation plus
$2M$, and the old pair support is at least $H-S$. Wall translation is
already covered by the instantaneous geometric inequality. At the
initial common radius the additional term consumes at most 27.06% of
the default buffer. That fraction varies when supports change.

Core's `radiusSearch/verlet/wp_validity.py` measures motion and support
change. Its ordinary gas validity flag alone allows the entire buffer
for those two terms. The solver's `utils/pairList.py` may defer a
decision to the end of a graph step. Early rebuild at stage zero in
`modules/compSPH/pairWork.py` applies to multiple weighted stages and
does not reserve an image margin throughout midpoint. An Owen trial
using a grid needs its own coverage argument at the trial radius.
This identifies a requirement on using existing search facilities.
The measured lists were fresh. No missing entry in a reused production
list has been demonstrated.

For a search that uses a separate reach while retaining the physical
kernel support $H$, the same identity supplies a local bound without
solving the extremum. For $0\le t\le1$ and $0<\eta<1$,
$(1-t^2)/(1-\eta t)\le 1+t$ and $t(1+t)\le2$. Alternatively
$t(1-t^2)\le2/(3\sqrt{3})$ and $1-\eta t\ge1-\eta$. Thus the
real-pair reach is bounded by

$$
H\sqrt{1+\min\left(4\eta,\frac{4\eta}{3\sqrt{3}(1-\eta)}\right)}.
$$

The radial separation of a query and a donor image equals the sum of the
two gas-to-wall gaps. Both gaps must therefore be smaller than $H$ for
an image to contribute. In a search using the maximum of the two search
radii, it is sufficient to expand each gas particle's search radius only
when its gap is smaller than its own physical support. The particle with
the larger physical support then supplies the bound. Apply the usual
Core Verlet padding and validity to the expanded search radii. The image
terms and gas terms evaluate at the physical radii.

## A reflected position and a reflected gas velocity differ

For a translating centre $C$ with velocity $U$, write
$x=C+(R+d)e$ and $y=C+(R-d)e$. Let $P=ee^T$ and $T=I-P$. In the
annulus $0\le d<R$ the derivative and the magnitude of its determinant
are

$$
 D_xy=-P+\sigma T,\qquad \sigma=\frac{R-d}{R+d},\qquad
 |\det D_xy|=\sigma .
$$

Thus the image trajectory has velocity $U+(-P+\sigma T)(v-U)$.
A free-slip field extension that reverses only normal velocity has
value $U+(-P+T)(v-U)$. Their difference is
$-2d\,T(v-U)/(R+d)$. At the face they coincide. Away from it even
uniform tangential flow distinguishes the two. The [1D piston](crk-piston.md)
has no tangential component.

There is a matching volume issue. An exterior annulus of area
$(R+d)\,d\theta\,dd$ maps to $(R-d)\,d\theta\,dd$. Equal donor weights
therefore increase the image number per area by $1/\sigma$. Integrating
a constant over the physical inner annulus requires the Jacobian in
the measure. For $d$ approaching the initial support, $\sigma$ approaches
$37/63$. The geometric distortion is largest at the edge where B7
vanishes. This ratio alone gives no estimate of a density error.

The obstruction is general for an angle-preserving radial map
$r\mapsto f(r)$ with $f(R)=R$. Reversing normal speed everywhere
requires $f'=-1$, which forces $f=2R-r$. Preserving area with reversed
orientation instead requires $f f'=-r$, hence $f^2=2R^2-r^2$.
Preserving tangential speed of moving points would require $f/r=1$.
All three conditions agree only at the surface. This rules out a
single curved mirror with all the planar properties.

## An exact startup reference for the force and power

The registered Mach-three cylinder starts with $U=3$, $R=0.1$,
$p_0=1$, $\rho_0=\gamma=1.4$ and $c_0=1$. Consider the existing
`wallRiemannState` applied pointwise to that uniform gas trace.
Let $z=\cos\theta$ with $\theta=0$ at the nose. The normal approach
is $Uz$. With $k=(\gamma+1)U/4=1.8$ the [two piston states](crk-piston.md#independent-wave-states)
give

$$
 p^*(z)=
 \begin{cases}
 p_0+\rho_0 U z(kz+\sqrt{c_0^2+k^2 z^2}),& z\ge0,\\
 p_0(1+0.6z)^7,&z<0 .
 \end{cases}
$$

The instantaneous nose pressure is 17.2083293 and the rear pressure
is 0.0016384. The former is the initial normal shock against the
moving face. The registered pitot diagnostic concerns a developed
flow with a detached shock.

The longitudinal gas force per unit length is $R\int p^*(z)z\,d\theta$.
The rear half reduces to cosine powers through degree eight. On the
front let $a=\sqrt{c_0^2+k^2}$ and $m=k^2/a^2=81/106$. The one
non-polynomial integral needed for that half is

$$
 I=\int_0^{\pi/2}\cos^2\theta\sqrt{1-m\sin^2\theta}\,d\theta
 =\frac{(1+m)E(m)-(1-m)K(m)}{3m},
$$

where $m$ is the elliptic parameter. To check the reduction, put
$h=\sqrt{1-m\sin^2\theta}$. The difference between
$3m\cos^2\theta\,h$ and $(1+m)h-(1-m)/h$ is
$m\,d(\sin\theta\cos\theta\,h)/d\theta$, whose integral vanishes.
Maple uses modulus $\sqrt m$. The front contribution is then
$2R[p_0+2\rho_0 U k/3+\rho_0 U a I]$.

| Load on gas per unit cylinder length | Value |
|---|---:|
| Advancing half, longitudinal force | +2.41960610324 |
| Receding half, longitudinal force | −0.00860366024 |
| Total longitudinal force | +2.41100244299 |
| Power | +7.23300732898 |

Transverse force cancels by symmetry. Every local normal pressure
has zero torque about the centre. The body reaction is the negative
of the gas force. [Maple 110](../../maple/110_crk_disc_startup.mpl)
checks the wave laws, integral reduction, signs and work. The solver
test compares the local pressure at $z=1,1/2,0,-1/2,-1$.
The full force is a conditional reference for an exactly uniform
trace. A discrete CRK fit can deviate from it even initially. No
claim is made about an evolving nonuniform pressure integral.

## Consequences for a live design

Treating images as field values at a given stage would let the
free-slip velocity and geometric area measure be specified separately.
A discrete gas continuation also needs an explicit choice for Owen
counts, apparent volume, and the two legacy density sums. Copying all
the 1D weights silently chooses a different measure from physical
solid area. A useful first comparison would evaluate these differences
on the existing gas without advancing a new model.

A curved pressure force has a second requirement. On a circular arc
with radial normal $e$, force on the gas per unit arc length is
$p^*e$. Its power is $p^*e\cdot U$. The opposite force has zero
torque about the centre. If row shares $z_i$ distribute that traction,
$\sum_i z_i=1$ suffices for force and translation work. Matching the
line of action locally also requires
$\sum_i z_i (x_i-C)\cdot t=0$ for tangent $t$. For nonnegative shares
this is possible precisely when the tangential offsets span zero.
The global condition can be weaker through cancellation over the arc.
This concerns only the wall torque. It gives no angular momentum
guarantee for the interior CRK operator.

The current Fluxbridge disc terms already provide analytic arc and
volume moments. The CRK moment request and projected pressure assembly
are still interval-specific. The nonlinear pressure solve along an
arc requires an explicit reconstruction and an analytically integrable
traction prescription before a live comparison. The 1D results do
not settle those choices.

## Reproduction

With the paired solver, Core and Warp on the Python path, run from
the boundary checkout. The [recorded checks](../../results/crk-disc-20261222/README.md)
include the binary inputs and list membership for each precision.

```bash
out=results/crk-disc-20261222
mkdir -p "$out"
bash maple/verify_scripts.sh 108_crk_disc_coverage 109_crk_disc_reach 110_crk_disc_startup
for p in float32 float64; do
    WARPSPHCORE_BACKEND=warp WARPSPHCORE_OPERATORS=warp warpSPHCore_PRECISION="$p" \
        python scripts/check_crk_disc_coverage.py "$p" "$out/$p.json"
    CRK_DISC="$PWD/$out/$p.json" bash maple/verify_scripts.sh 108_crk_disc_coverage
done
```
