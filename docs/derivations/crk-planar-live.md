# Reflected CRKSPH in two space dimensions

The two controls are the registered `sedovWalls` box and `bowShock` gas.
Both use the original gas rows and the original gas pressure, density,
support and energy laws. Only the representation of the walls changes.
This is a local experimental wall closure. See the paired solver's
`docs/crk-analytic-wall-model.md` for the CRKSPH and Spheral comparison.
The [geometric calculation](crk-disc-reach.md) supplies the radial map,
search bound and continuum startup load.

## Missing support

Write $q_j$ for a donor, $q'_j$ for its image and $r=x_i-q'_j$.
For a flat wall, $q'_j=q_j-2d_j n$ where $n$ points into the gas
and $d_j$ is the signed gas-side distance. A rectangular corner has
two single reflections and one double reflection. Each directed edge
owns the corner at its end. These three maps cover the three missing
quadrants once. All have area factor $J=1$.

For a disc of centre $C$ let $q_j=C+(R+d_j)n_j$. The image lies at
$C+(R-d_j)n_j$. In normal and tangential coordinates the derivatives
are $-1$ and $(R-d_j)/(R+d_j)$, so the absolute area factor is

$$J_j=\frac{R-d_j}{R+d_j}.$$

Use the signed donor chart $-R<d_j<R$. At the surface $J=1$.
At the outer end the image measure vanishes. At the centre there
is no radial normal and the Jacobian is singular. A support reaching
another obstacle through this chart would
require further images. This experiment covers well-separated walls
and one rectangular container. It does not qualify narrow gaps,
general polygons, spinning bodies, or overlapping solids.

Let $U$ be the translation velocity of the wall. Apply the orthogonal
reflection $S_n=I-2nn^T$ to **velocity relative to the wall**,

$$v'_j=U+S_{n_j}(v_j-U).$$

At a corner compose the two reflections. The relative tangential
component is unchanged at a single wall. Differentiating the moving
image position would rescale that component on a disc.

The donor is a field sample. The measure of its image is $J_j V_j$.
For a gather with trial $H_i$, add $\sum J_j W_i(r)$ to the number
sum, $\sum J_j m_j W_i(r)$ to the mass sum and $\sum J_j|\nabla W_i(r)|$
to the Owen gradient-norm sum. Combine the **unrooted** Owen statistics
before the two-dimensional square root. The reciprocal completed number
sum defines $V_i$. Feed the completed mass sum to the usual support clamp.

For scatter use $H_j$ and the real donor's completed $V_j$. With
$B=(1,r,r\otimes r)$, the missing moments and spatial derivatives are

$$\sum_j J_j V_j W_j B,\qquad
  \sum_j J_j V_j [\nabla W_j\otimes B+W_j\nabla B].$$

Differentiate at fixed donor, image, volume, support and body pose,
including a row's own image. Core fits the completed moments. If
$K_{ij}=A_i(1+b_i\cdot r)W_j$, the two legacy density sums receive
$J_j V_j m_j K_{ij}$ and $J_j V_j^2 K_{ij}$ respectively. Divide once
after all geometries. Using a second factor of $J_j$ in the denominator
would change the density of the image. Add
$J_j V_j (v'_j-v_i)\otimes\nabla K_{ij}$ to the velocity gradient.
Images create no new particles, masses, gas forces or gas pair work.

## Convex polygon obstacles

The gas occupies the **outside** of a counter-clockwise obstacle. At a
rectangular container corner three quadrants need filling. At a convex
obstacle tip only the interior wedge needs filling. Extending both
supporting lines indefinitely would reflect gas back into gas and count
part of the solid twice. The obstacle therefore uses one reflection per
face and no double reflection. The solver still integrates pressure
along each actual finite edge, with one reaction and moment per edge.
Neither the pressure law nor the real gas stencil changes at a tip.

For a point $y$ inside the convex solid let $n_e$ be the outward unit
normal of the finite segment $e$, $a_e$ a point on it, and define

$$
d_e(y)=(a_e-y)\cdot n_e,\quad
m(y)=\min_e d_e(y),\quad r_e(y)=\operatorname{dist}(y,e).
$$

The ball of radius $m$ centred at $y$ fits inside every half-plane.
Where it touches a nearest plane it is still in every other half-plane,
so this contact lies on the finite segment. Thus $\min r_e=m$.
Choosing just that nearest face would switch the full discrete weight
when an image moves across a bisector. Instead use the local diameter
as a blending length and normalize the linear shares

$$
c_e=(2m-r_e)_+,\qquad w_e=c_e/\sum_f c_f .
$$

This length is a geometric modelling choice. It gives continuous shares
in the open solid, compact face reach and a denominator at least $m$.
Outside the solid all shares vanish. On an open face only that face
has weight one. At a vertex divide equally among the incident faces.
An exact vertex has no unique slip normal. The limiting velocity
extension there can depend on the approach direction.

Write $S_e$ for reflection in the supporting line. For $m>0$ each
$S_e y$ is on the gas side of that plane and hence outside the solid.
The absolute determinant is one. Changing variables in each reflected
integral gives

$$
\sum_e\int_{\mathrm{gas}}w_e(S_e q)\,f(S_e q)\,dq
=\int_{\mathrm{solid}}\left(\sum_e w_e(y)\right) f(y)\,dy
=\int_{\mathrm{solid}} f(y)\,dy .
$$

This coverage identity assumes the inverse donors are available, as
for an isolated obstacle. It does not guarantee a discrete lattice
identity or a unique continuation of a nonuniform field. The returned
area multiplier includes $w_e$ once. At fixed donor and pose the
weight is independent of the query, including in CRK derivatives.
For a donor that has crossed a face, evaluate the same share at the
interior member of the pair $(q,S_e q)$, retaining $S_e q$ as the
actual image. This continues a flat reflection through contact.

### Search bounds for an obstacle

Let $P$ be the largest penetration across all bodies and $H$ the
physical support being evaluated. For an interior image within $H$
of a query, $m\le H+P$ by the signed distance bound. For a crossed
donor use $m\le P$. Reflection preserves distance to the finite
segment. A contributing segment is therefore within $2(H+P)$ of
both donor and image, and within $3H+2P$ of the query. The donor and
image are at most $4(H+P)$ apart. This gives the real-pair bound
$5H+4P$. A query can need an edge on the far side of a corner even
when its own support misses the segment.

The implementation tightens the real-pair search for each endpoint
$x$ using $g(x)=\max_e (x-a_e)\cdot n_e$. It is 1-Lipschitz and
equals the negative depth inside. For an exterior donor the reflecting
gap is at most $g$ and $g\le r_e$ by convexity. For a query seeing
an interior image, $m\le H-g$. In either role a crossed donor can move
at most $4P$ under reflection. Consequently $g\le2(H+P)$ suffices
to select the band and the required reach there is bounded by

$$H+2\max\{g,2(H-g),2P\}.$$

Take the larger endpoint reach through the ordinary Core search.
Clip every image against the original gather or scatter support.
[Maple 128](../../maple/128_crk_polygon_images.mpl) checks a cross-face
pair, the blend, signed contact and an oblique wedge. In particular a
crossed donor can supply an image across a face other than its nearest
one. Its distance to that face can exceed $P$. Testing the query's
distance to that face against $H+P$ would lose a nonzero contribution.

For a map with distance bound $b$ the existing scatter test rejects
donor $j$ if $b\ge H_j+P$. If several maps share the same Core row $J_i$,
the single test $b\ge\max_{j\in J_i} H_j+P$ therefore rejects the entire
map. The maximum is local to the current row and uses the physical
supports at this stage. Retain the individual test for every surviving
map. This leaves the order and values of all contributions unchanged.

### When both solids share a narrow gap

The admitted obstacle is one strict convex loop inside the box.
Reject disconnected, reversed, self-intersecting or concave obstacle
loops. Narrow passages requiring images across different bodies and
sliding intersections such as the forward step remain outside this
calculation. Direct gas pairs can still span a sharp tip.

The inverse-donor requirement is stronger than disjointness. For
example, place a rectangle on $[1.1,1.4]\times[-0.49,-0.39]$ above
the floor at $-0.5$. At the Sod lattice point $(1.245,-0.495)$ with
$H=0.04$, consider two points on the same vertical line. At $-0.475$
only the bottom rectangle face has positive share. Its inverse donor
is below the floor at $-0.505$. At $-0.515$ the floor reflection
requires a donor at $-0.485$, inside the rectangle. Both omissions
occupy open sets within the support. Maple 128 checks the inequalities
exactly. Enlarging the candidate search cannot supply those donors.

A sufficient isolation check for this box and obstacle is a separation
greater than $2(H+P)$ at the stage under consideration. Each inverse
polygon donor is within $2m\le 2(H+P)$ of the reflecting segment.
For the box the reflected donor is at most $H+P$ from the exterior.
This certificate need not be sharp. The solver checks the loop and
its placement but does not enforce the certificate. Applying it to a
loose search envelope could reject a resolved gas passage.

## Signed contact and search coverage

A negative gap records motion through the physical surface. It does not
destroy a reflection. In flat normal coordinates the map is $b\mapsto-b$
on both sides. Dropping the donor loses a finite $W$ contribution at
contact. Dropping a crossed query loses the entire image sum. Continue
the same moments, slip, force and work across zero, including a coincident
self image. Once a centre crosses, real and reflected samples no longer
represent a disjoint partition of gas and solid. A deeply embedded particle
can lose the entire surface traction when its support misses the wall.

Let $P$ be the maximum penetration over real rows and individual bodies
at the current pose. For a box take the norm of the negative parts of
the four signed gaps. For a disc take $\max(0,R-|x-C|)$. Accumulate one
device scalar after placing the groups, before testing stored candidates.
The first midpoint of the registered bow shock has $P=0.00178462269$
at $H=0.026$. [Maple 125](../../maple/125_crk_signed_reach.mpl) exhibits
a donor at $1.03078H$ whose image contributes at $0.89567H$.

The real and image normal separations are $|a-b|$ and $|a+b|$.
For like signs the real separation is no greater. For opposite signs
the increase is twice the smaller absolute gap, at most $2P$. Apply this
inequality to both orthogonal components at a corner. The componentwise
maximum of two penetration vectors has squared norm at most $2P^2$.
Thus $H+2\sqrt{2}P$ suffices for single and double reflections. The bound
is sharp when the endpoints cross different faces. An image can protrude
into the positive quadrant by at most $P$. A lower bound on image distance
is the norm of the query's positive gap parts minus $P$.

For a disc a crossed donor moves by at most $2P$ under reflection. For
an exterior donor and a crossed query, project the query to the circle.
The projected image separation is below $S=H+P$. For $S<R$ apply the
[exterior bound](crk-disc-reach.md) $F(S,R)$, then move the query back.
The resulting bound $F(S,R)+P$ also covers $H+2P$. Every chart donor
moves by less than $2R$, so $H+2R$ bounds the real separation throughout,
including $S\ge R$. Use the smaller available upper bound.

The restriction $S<R$ belongs to the tighter exterior estimate alone.
The annulus $R<r_j<2R$ maps to the entire punctured disc, independently
of $H$. A support covering its centre does not require evaluating a
donor there. At the outer rim $r_j=2R$ the image has zero measure.
The analytic traction integrates the actual circular arcs inside each
kernel layer, including complete arcs. In the expanding Mach-three wake
a gas row reaches $H=0.110976$ with $R=0.1$. For an independent check
at this scale, [Maple 125](../../maple/125_crk_signed_reach.mpl) places
the query and donor at the initial lattice sites (61,93) and (46,121).
Their separation is $2.06471R$ and the image distance is $0.99660R$.
The donor must be found at both $H=R$ and $H=1.1R$.

Each endpoint of a contributing pair lies within signed gap $H+P$ of a
participating face or circle, by the normal sum or radial reverse triangle
inequality. Apply the bounds to each endpoint's own $H$. Core's larger
endpoint search covers both gather and scatter with unequal supports.
For the element list, project an exterior-of-box query back to the box
(cost at most $P$). Its distance from an active face is then at most
$H+P$, as its tangential coordinate lies on the segment. This also covers
the owning edge of a double reflection. Thus $4\max H_{\rm in}+2P$
covers the one admitted Owen update and subsequent shrink-only clamp.

Only the search radii expand. Check the gas reach on list reuse, at the
largest trial support and at the accepted pose. Include the required Owen
grid radius in the existing step decision, grow and repeat an uncovered
step before acceptance. The gas and image kernels still clip at the
original physical supports. The box and disc each use the existing
particle-to-element CSR. There is no image list.

### Testing contact independently of containment

Approach a face with the same real row from both sides. Compare support,
density, acceleration and resolved load as the separation tends to zero
and at contact itself. Use the warm box around the moving disc as well
as the initially cold Sedov face, whose zero pressure cannot test the
load. For the disc, bracket the first ballistic crossing before the next
gas row arrives. Check the moving-wall impulse and energy identity below
on actual overlapping stages. These checks concern finite one-sided
limits and work. They do not establish the accuracy of the incident
pressure.

In the [matched Sedov runs](../../results/crk-signed-20261225/README.md)
both walls experience the same nominal blast and timestep. At the first
reflected crossing the sampled wall has already delivered considerably
more normal impulse. The difference develops before contact. Compare the
whole load history, since an impermeability correction acting only after
a centre crosses cannot supply the missing earlier deceleration. The
sampled trajectory itself fails later and is not a continuum reference.
The 1D [face-share issue](crk-support-crossings.md) remains separate.

### Reading a trajectory at a polygon vertex

For a stationary convex obstacle let $n_e$ be the unit normal from
the solid into the gas and $a_e$ a point on edge $e$. Inside the solid
the signed gap is $g(x)=\max_e n_e\cdot(x-a_e)$. Where one face wins,
$\dot g=n_e\cdot v$. At a tie the one-sided rates can differ even
for continuous $v$. In particular a particle can pass through the tip
and return to gas without reversing velocity. Outside the obstacle
measure distance to the finite segments, including their endpoints.
The nearest normal here is a diagnostic only. The solver sums all
supported edge tractions.

The [stage report](../../scripts/report_crk_sidewall_impulse.py) projects
the gas and wall forces onto $-n_e$, so positive values point into
the local face. For a measured matched-area stage, let
$r_i=V_i\rho_i/m_i$. Replacing only the traction multiplier at frozen
pressure, velocity and geometry gives $F_g+F_w/r_i$. This measures
the instantaneous effect of the area. A second integrated trajectory
is needed to compare actual passage, pressures and velocities.

## Separating the transverse impulse at a diaphragm

In a planar Sod wave with slip sidewalls, the transverse velocity ahead
of obstacle interaction should remain zero. At the diaphragm the gas
particle masses differ across the jump. Even with reflected support,
the force between real particles need not balance the analytic traction
row by row. Freeze the production fit, density, support, volumes and
adjacency. Write $C_{ij}$ for the vector coefficient multiplying
$p_i+p_j$ in the gas pressure acceleration. For the outward component
along the wall normal, denote the pressure-only gas operator by $A_i$.
At rest the mirror Riemann pressure is $p_i$, viscosity is zero and
the total normal acceleration is

$$
a_i =
\underbrace{p_i A_i(\mathbf{1})+a_i^{\mathrm{wall}}}_{\text{local pressure balance}}
+\underbrace{\sum_j C_{ij}\cdot n\,(p_j-p_i)}_{\text{neighbour pressure variation}}.
$$

The second term is $A_i(p)-p_i A_i(\mathbf{1})$. The
[initial-stage replay](../../scripts/report_sod_cylinder_transverse.py)
measures both with the existing gas operator. The first term retains
all effects of the jump on the fitted state. This decomposition does
not predict the result of running a uniform gas.

The product-weight CRK force contains the apparent area $V_i$,
while the original analytic traction used the density area
$D_i=m_i/\rho_i$. Define the local gas force per apparent area
$B_i=m_i p_i A_i(\mathbf{1})/V_i$ and the signed wall force per
density area $T_i=m_i a_i^{\rm wall}/D_i$. The local-pressure force
has the symmetric decomposition

$$
V_i B_i + D_i T_i =
\tfrac12(V_i-D_i)(B_i-T_i) + \tfrac12(V_i+D_i)(B_i+T_i).
$$

The first term vanishes when the areas agree. The second vanishes
when the two signed responses per area cancel. This split averages
the two product expansions about either area. It partitions the
measured force and makes no claim that changing an area in a live
calculation would remove the first term independently. In particular,
the uniform rows can have nearly identical areas and a finite second
term. The [frozen pressure measurements](../../results/crk-sidewalls-20261226/volume/comparison.md)
separate both contributions from the pressure jump.

For the explicit midpoint integrator, let $a_k^b,a_k^m$ be the base
and midpoint accelerations from source $k$ (gas or wall), projected
on the same outward normal. Starting at rest, track each source's
velocity contribution $v_k$ and displacement $s_k$ by

$$
s_k^{n+1}=s_k^n+\Delta t\,v_k^n+\tfrac12\Delta t^2 a_k^b,\qquad
v_k^{n+1}=v_k^n+\Delta t\,a_k^m.
$$

These identities follow by substituting the predictor velocity into
the accepted position update. They explain how a centre can cross
while the net force already acts inward. The
[stage trace](../../scripts/probe_crk_sidewalls.py) retains the actual
two accelerations. The [report](../../scripts/report_crk_sidewall_impulse.py)
compares their accumulated effects with the observed motion and
separates attempted midpoints from accepted updates. These are
contributions along one trajectory. Removing a force would change
the trajectory and therefore all subsequent accelerations.

## Traction, reaction and work

For each active query and element $E$, Fluxbridge computes the analytic
B7 gradient integral $G_{iE}=\int_E\nabla_i W_i\,dA$ over the solid,
or the directed-edge contribution to that integral. It points into
the solid. Equivalently it is the integral of the kernel times the
gas-outward unit normal along that part of the interface. When
$|G|>0$ use the incident gas state and approach
$(v_i-U_E)\cdot G/|G|$ in the existing ideal-gas mirror Riemann solve.
The force and power on the gas in the matched-area trial are

$$F_{iE}=-2 V_i p^*_{iE}G_{iE},\qquad
  P_{iE}=U_E\cdot F_{iE}.$$

The CRK gas pair in Frontiere et al. (2017), equation 38, carries
$V_i V_j$. Spheral's
[CRK gas force](https://github.com/LLNL/spheral/blob/116c71f2ea559d569456ba694194e5a6de3c75f7/src/CRKSPH/CRKSPH.cc#L294-L380)
uses the two volume fields in that product. Replacing a donor sum by
an area integral absorbs the donor measure. The trial retains the same
query area $V_i$ used by the gas. This is an experimental wall closure.
The analytic gradient does not reproduce the antisymmetric discrete
CRK pair gradient. The Riemann solve still uses the actual incident
density, pressure and approach speed. In the density-area control,
and for the other consumers of this surface traction, the multiplier
is $m_i/\rho_i$. The 1D interval construction is separate.

On the bottom wall of the registered wedge case, let $S$ be the
completed sum of the dimensionless B7 profile, including the real
particle and any planar and corner images. Let $T$ be its finite
line integral in support units. Then $V_i=H_i^2/(C S)$ and
$|G|=C T/H_i$, giving $|F|=2p_i^* H_i T/S$.
[Maple 129](../../maple/129_crk_apparent_traction.mpl) checks the
clipped primitive and mirror coordinates. The solver test evaluates
these expressions on the actual stage inputs before summing the
normal reaction and moment.

The factor two follows from the half-kernel mass on the gas side of
an infinite straight wall at uniform density and support. Integrating
the kernel in the tangential direction and then over the positive
normal half-axis gives $1/2$ by radial symmetry. This is a continuum
normalization. It does **not** enforce unit discrete face weights,
even on an off-centred flat lattice. Report each edge separately.
The local pressure is constant for this query and element. No nonlinear
pressure quadrature, global reconstruction or 1D face projection is used.
In 2D, $G$ has units of inverse length, $V_i$ is area and $p$ is
force per length for a unit-depth model.

The wall receives $-F$ with moment $(x_i-C_E)\times(-F)$.
The disc moment vanishes for radial traction. Stage heating is
$(P-v_i\cdot F)/m_i$. For the accepted step let $J_i$ and $Q_i$ be
the time-integrated wall force and power with the actual RK weights.
The compatible thermal increment is
$[Q_i-\tfrac12(v_i^n+v_i^{n+1})\cdot J_i]/m_i$.
Hence the total gas energy change from the wall is $\sum_i Q_i$,
including zero for a fixed container. This identity holds for biased
traction too. Compare the force with the independent
[uniform-trace result](crk-disc-reach.md#an-exact-startup-reference-for-the-force-and-power)
separately from the work balance.

## First midpoint overlap in the registered bow shock

The first frozen-gas contact occurs at row `(61, 93)` at
$(399-\sqrt{159039})/12000 \simeq 1.69215991055\times10^{-5}$.
The registered first midpoint evaluates at $6.13623157264\times10^{-4}$ and
places nine initially exterior gas rows inside the translating disc.

The case uses $L=2.6$, box height $1.2$, $n_x=400$, and $\Delta x=0.0065$
on both axes. The zero-based cell centres are
$x_i=(i+1/2)\Delta x$ and $y_j=(j+1/2)\Delta x-0.6$.
The initial disc has centre $(0.3,0)$ and $R=0.1$. The gas starts at
rest, with $p_0=1$ and $\rho_0=\gamma=1.4$, so $c_0=1$ and the
prescribed Mach-three disc velocity is $U=3$.

For an exterior row ahead of the disc, write $a=x_i-0.3$.
If $|y_j|<R$, first contact with a stationary row occurs at
$t_{ij}=(a-\sqrt{R^2-y_j^2})/U$. The exact input enumerates the
registered lattice using rational squared-distance tests. No point
enters before $1.692\times10^{-5}$, and only $(61,93)$ enters before
$1.7\times10^{-5}$. At that row the position is
$(1599/4000,31/4000)$, giving the radical above. Its initial radial
clearance is $5.0612192\times10^{-5}$.

The initial acoustic step uses $H=4\Delta x=0.026$ and
$\xi=(1.595)(1.1425)(2.325170)=4.237128226375$ from Core's B7
packing ratio and planar kernel scale. With $\mathrm{CFL}=0.2$,
$\Delta t=0.2H/(c_0\xi)=41600000/33897025811
\simeq 0.00122724631453$. Explicit midpoint constructs the second
RHS state from the initial derivatives. Its gas positions still equal
the initial lattice because $\dot{x}(0)=v(0)=0$, even though the first
RHS accelerates the gas and the predicted midpoint velocities can be
nonzero. The prescribed body has $\dot{C}_x=U$, so its midpoint
displacement is $s=U\Delta t/2\simeq0.00184086947179$.
An enclosed row's radial depth is $R-\sqrt{(a-s)^2+y_j^2}$.

[Maple 111](../../maple/111_crk_bow_startup.mpl) gives all nine indices
and depths. Strict exterior geometry at this midpoint requires
$\Delta t<2t_{61,93}\simeq3.38431982110\times10^{-5}$ or
$\mathrm{CFL}<0.00551531$ for this acoustic timestep. This is only
a first-predictor condition. Refining time cannot ensure containment
if the incident acceleration cannot arrest the approach within the gap.

For example, freezing the first row's normal over that gap gives
$u_n\approx 2.991$ and the constant deceleration required to stop
is $u_n^2/(2d)\approx8.84\times10^4$. Compare this scale with the
measured initial maximum gas acceleration of about $1.84\times10^3$.

There is also a necessary bound without freezing the normal. In the
translating frame write $r_b(t)=r_0+(v_0-U)t$ for ballistic motion.
At $T=2t_{61,93}$, the ballistic depth $D=R-|r_b(T)|$ is positive.
Any continuously accelerated trajectory that stays outside must obey

$$
D \le |r(T)-r_b(T)| =
\left|\int_0^T(T-s)a(s)\,ds\right|
\le \tfrac12 T^2\sup_{0\le s\le T}|a(s)|.
$$

Thus even a rotating acceleration must peak at or above
$2D/T^2=88377.36$ in case units. The largest gas acceleration across
the valid FP64 stages at reduced CFL was about $1850$. These
[measurements](../../results/crk-bow-20261222/README.md) stop before
$T$, so they cannot exclude a later spike. The bound explains why
refining the time integration alone provides no containment guarantee.
For a sequence of smaller initial gaps $d$ at fixed positive normal
approach $u_n$, $T=2d/u_n+O(d^2)$ and $D=d+O(d^2)$. A uniformly
bounded force per mass cannot cover that family of initial conditions.

## Why a continuous face weight can give a discrete residual

Consider a uniform, positive-pressure, aligned half-lattice at constant
$H=4\Delta x$ with all missing fit terms supplied by images. Away from
corners each row sees the same complete set of displacements in the
fit. At depth $3.5\Delta x$ the nearest missing neighbour is at
$4\Delta x$. Its kernel and gradient vanish. Every nonzero gas pair
has its opposite, so the real-gas pressure acceleration there cancels.
Yet the analytic line integral of $W$ is strictly positive at this
depth. The trial traction therefore accelerates this row even under
uniform pressure. This exact counterexample concerns the nominal
fixed-support lattice. It does not assume this row caused a particular
failure of the evolving adaptive blast. It also explains why a check
of zero net box force alone cannot qualify a wall.

[Maple 112](../../maple/112_crk_flat_residual.mpl) computes the full
four-row force split on the nominal bottom wall of `bowShock`. For
dimensionless displacement $z=(u,v)/4$, write the kernel as
$C_2 w(|z|)/H^2$, $T=\sum w$ on the full lattice and $w_y=\partial w/\partial z_y$.
The reflected number sum gives $V=H^2/(C_2T)$, so $M_0=1$.
Parity gives $M_1=0$, $b=0$, $A=1$ and $\nabla A=0$.
In differentiating $b=-M_2^{-1}M_1$, the derivative of $M_2^{-1}$
then drops out, but the derivative of $M_1$ survives. In the normal
direction,

$$
D=H^2\partial_y b_y=-\frac{T+\sum z_y w_y}{\sum z_y^2 w},
\qquad K_y=w_y+D z_y w.
$$

At uniform initial specific energy the completed legacy density is
$m/V$ and $p/\rho=p_0/\rho_0$. For zero-based row $i$, parity converts
the real-gas sum to the negative of the missing stencil. The resulting
accelerations, positive into the gas, are

$$
a_{g,y}=\frac{2p_0}{\rho_0 H T}\sum_{v\ge i+1} K_y,\qquad
a_{w,y}=\frac{2p_0 C_2}{\rho_0 H}\int_{\mathbb R}
w\big(\sqrt{\delta^2+s^2}\big)\,ds,\quad \delta=\frac{2i+1}{8}.
$$

For a layer of cutoff $k>\delta$, expand $(k-\sqrt{\delta^2+s^2})^6$
and put $b_*=\sqrt{k^2-\delta^2}$. The exact half-line primitives satisfy

$$
I_0=b_*,\quad I_1=\frac{b_*k+\delta^2\operatorname{arsinh}(b_*/\delta)}2,
\quad I_m=\frac{b_* k^m +m\delta^2 I_{m-2}}{m+1}.
$$

Differentiating $s(s^2+\delta^2)^{m/2}$ proves the recurrence. On
the first row the gas and wall terms are approximately $-88.722$
and $+85.360$ in acceleration units. The outward residual is about
3.8% of the real-gas term even though summing the four residuals
gives nearly zero. This concerns a positive-pressure equilibrium.
The cold Sedov ambient has zero pressure before impact.

### What exact balance would require on that lattice

Divide each row's required wall force by the force $p_0\Delta x$
on one column. With $m=\rho_0\Delta x^2$ and $H=4\Delta x$ this gives

$$
f_i=-\frac{m a_{g,y}(i)}{p_0\Delta x}
   =-\frac{1}{2T}\sum_{u}\sum_{v\ge i+1} K_y(u,v),
$$

where the tangential offset $u$ ranges over the full stencil and $v$ is
the normal offset. An offset $v>0$ occurs in exactly $v$ rows. The
differentiated linear reproduction identity is
$\sum_{u,v}(v/4)K_y=-T$. By parity the positive offsets contribute
half of that sum. Therefore

$$
\sum_i f_i=-\frac{1}{2T}\sum_{u,\,v>0}vK_y(u,v)=1.
$$

The four fractions are approximately $0.807367$, $0.187293$,
$0.005341$ and exactly zero. The continuous weights sum to within
$7.28\times 10^{-6}$ of one but distribute the force differently.
Scaling all of them by one constant cannot balance every row. The
fourth would require that constant to vanish while the first needs
a positive load. This identifies a constraint on the aligned lattice
only. It does not prescribe weights for evolving, irregular gas.

## Independent check of the initial reactions

The uniform incident trace and the reaction calculated from the actual
initial fields answer different questions. To isolate the latter,
[the exporter](../../scripts/export_crk_planar_loads.py) records the
registered first RHS in exact binary ratios. It takes positions,
supports, masses, densities, pressures and CRK apparent areas in a band of width $2H_i$,
independent of the solver's wall candidate list. The gas is initially
at rest. The disc translates with $U=(3,0)$ and the box is stationary.

[Maple 113](../../maple/113_crk_planar_loads.mpl) selects the exact
overlaps in that band, integrates the B7 gradient on the physical edges
and circle, and computes the mirror pressure from the incident Mach
number. For approach $a>0$ and $\gamma=7/5$, the shock relation is
$M-1/M=6a/(5c)$. The positive root is $M=z+\sqrt{1+z^2}$ with
$z=3a/(5c)$, giving $p^*-p=\rho c aM$. For $a\le 0$ the isentropic
fan gives $p^*=p\max(0,1+a/(5c))^7$. The approach is zero on the box
and $3(x_i-C)_x/|x_i-C|$ on the disc.

Each of the five element forces and moments is compared separately.
For $N$ contributing rows and machine epsilon $\epsilon$, the force
check allows $4N\epsilon$ relative to each nonzero component. A zero
component uses the largest component magnitude $F$ of its own element.
The absolute moment budget is $8N\epsilon F L$, where $L$ is the
half-edge length or the disc radius. This allows for summation and
cancellation. The two vertical sides also require relative error below
$\sqrt{\epsilon}$ on their resolved moments. These checks isolate
traction and reduction. For the translating disc, the sum of gas
mechanical powers must also match $-U\cdot R_{\rm disc}$, using the
independently integrated reaction and the same relative force budget.
The exported density, support, pressure and area remain inputs to
Maple 113. Maple 129 checks the area construction separately on the
registered wedge.

## Reproduction

Run `bash maple/verify_scripts.sh 109_crk_disc_reach 110_crk_disc_startup 111_crk_bow_startup 112_crk_flat_residual 125_crk_signed_reach`.
The paired solver tests are in `tests/test_crkPlanarWall.py`. The
[geometry benchmark](../../scripts/bench_crk_images.py) checks positions,
normals, area ratios and witness coverage before timing repeated active
query–element interactions. Its rates exclude the gas neighbour loop,
placement and search.

With the paired solver and Core sources on the import path, run the
initial reaction check in separate processes for the two precisions.

```bash
d="$PWD/results/crk-planar-loads"
mkdir -p "$d"
for p in float32 float64; do
    CUDA_VISIBLE_DEVICES="" warpSPHCore_PRECISION="$p" python scripts/export_crk_planar_loads.py "$p" "$d/incident-$p.json"
    CRK_LOADS="$d/incident-$p.json" bash maple/verify_scripts.sh 113_crk_planar_loads
done
```
