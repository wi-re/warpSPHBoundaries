# Energy in the wake of the translating CRKSPH disc

[Work comparison](../../results/crk-wake-20261226/wake-budget.png) ·
[Measured budgets](../../results/crk-wake-20261226/README.md) ·
[Reflection and surface traction](crk-planar-live.md)

The registered reflected `bowShock` has a prescribed translation
$U=(3,0)$ and no rotation. Follow the four gas particles closest to the
rear point of the disc at the final export. Two entered the disc at the
rear, two remained exterior in the accepted records. Compare them over
the same steps, starting **after** the first accepted state at which
both are back outside for the rest of the run. This selection follows
material histories and also selects for residence near the disc. It
cannot separate contact history from distance to the wall.

## Work on a single accepted step

The explicit midpoint weights are $(0,1)$. Let $a_{ij}^p,a_{ij}^q$
be the existing directed pressure and artificial-viscosity accelerations
at the midpoint stage. Let $a_i$ be the total stage acceleration,
including the wall, $a_i^w$ its wall part, and $v_i^*$ the stage
velocity. CRK uses two velocities for different purposes,

$$
\widehat v_i = v_i^* + \tfrac12\Delta t\,a_i,\qquad
\bar v_i = v_i^n + \tfrac12\Delta t\,a_i.
$$

The first estimates the sign of each pair's thermal work for the
partition. The second gives the exact kinetic increment
$\Delta |v_i|^2/2=\Delta t\,\bar v_i\cdot a_i$ in real arithmetic.
Define $D_{ij}^k(v)=(v_j-v_i)\cdot a_{ij}^k$ for $k=p,q$.
For positive single-material ideal gas let $K_i=p_i/\rho_i^\gamma$
at the stage. Away from ties and omitting the solver's tiny denominator
regularizer the native fraction is

$$
 f_{ij}=\frac12+\frac12\operatorname{sgn}_+
 [D_{ij}^p(\widehat v)+D_{ij}^q(\widehat v)]
 \frac{K_j-K_i}{K_i+K_j},
$$

where zero work selects the positive sign. Both channels receive
the **same** fraction. When the estimated and applied signs agree,
the difference from an equal split is proportional to
$(K_j-K_i)|D_{ij}^p(\bar v)+D_{ij}^q(\bar v)|/(K_i+K_j)$.
Thus partition can remove energy from the hotter, higher-$K$ member
relative to equal sharing even when the pair heats overall. The
comparison uses the same recorded forces and histories.

The accepted increment in specific internal energy is

$$
 \Delta u_i=\Delta t\left[
 \sum_j f_{ij}D^p_{ij}(\bar v)+\sum_j f_{ij}D^q_{ij}(\bar v)
 + P_i^w-\bar v_i\cdot a_i^w\right].
$$

In the wake only the disc is within support, so $P_i^w=U\cdot a_i^w$.
The wall contribution to internal energy is
$(U-\bar v_i)\cdot a_i^w$ per unit time. The large mechanical work
$P_i^w$ also changes kinetic energy. Counting it all as heating would
give the wrong answer. The difference between accepted wall heating
and the raw stage heating rate is $(v_i^*-\bar v_i)\cdot a_i^w$.
Images enter the volume, moments, density and velocity gradients.
Only real gas pairs contribute to the two sums. Direct wall work
therefore does not measure the entire effect of the boundary.

## Thermodynamic and geometric checks

For the ideal gas, $\Delta s/c_v=\log(u_b/u_a)-
(\gamma-1)\log(\rho_b/\rho_a)$. Reversible compression from the
same initial state would give $u_{b,s}=u_a(\rho_b/\rho_a)^{\gamma-1}$.
Use the accepted energy and carried density. The trajectory stores no
pressure array. The probe records live stage pressure separately. Compare
$\log(\rho_b/\rho_a)$ with $-\sum_n\Delta t_n\nabla\cdot v^*_n$.
Continuity equates these in a resolved material trajectory up to
integration error. The simulation recomputes density by summation
and uses a corrected velocity gradient for reconstruction. It does
not integrate that divergence to obtain density. The difference is a
consistency diagnostic. Likewise $-p\nabla\cdot v/\rho$ is a local
continuum comparison and is never added to the discrete budget.

For a midpoint position $x$ relative to the disc and pair separation
$d=x_j^*-x_i^*$, the segment reaches its nearest point in its interior
when $0<-x\cdot d<|d|^2$. There the clearance is
$|x_1d_2-x_2d_1|/|d|-R$. Otherwise use the nearer endpoint. Require
both endpoints to be exterior to distinguish a segment passing through
solid from a particle penetration. Reconstruct $x$ with the previous
accepted relative position and velocity and half the actual step.
Check against the recorded separations for other tracked donors. Report
uncertain work separately within eight FP32 epsilons times the box
coordinate bound to cover coordinate updates and subtraction. This is
an offline sensitivity band. No pair is removed from the simulation.

To classify approaching gas use the sign of
$(x_j^*-x_i^*)\cdot(\bar v_j-\bar v_i)$. A negative value
means that the straight-line separation is decreasing at those
velocities. The same work can be grouped by donor transverse speed
$|\bar v_{j,y}|$ relative to the initial sound speed. This last
comparison describes the streams entering the wake from its sides.
It gives no local Mach number or shock classification.

## Measurement path

[The probe](../../scripts/probe_crk_wake.py) observes CPython return
events in the eager solver. It retains references for one step and uses
the accepted diagnostic to call warpSPH's expanded `computeCRKAccel`
and `computeCompSPHBalanceTerm` on shallow diagnostic copies.
The normal step uses `accumulateCRKWork`. Both use the same Warp
pair physics and entropy fraction. The split is checked against
`reducePairWork` on the original pair work and against the rate
returned by `energyIncrement`. No integration or geometry operator
is replaced. Diagnostics read the four existing CSR rows and the
aggregate terms for the deepest nose crossing.

[The report](../../scripts/report_crk_wake.py) checks the gas trajectory
against a separate run with diagnostics disabled except for the original
contact probe. It sums signed work with the actual step sizes, checks
the source rows against the two production reductions and reports the
existing whole-run balance from `report_crk_live.py`. The latter uses
differences of FP32 simulation clocks for the adaptive step. Repetition
checks the effect of observing the simulation. Neither trajectory is an
independent physical reference.

The postprocessor compares the split and total rates with the per-step
peak rate using an allowance of 64 FP32 epsilons. For each channel of a
tracked row it uses $(n+8)\epsilon_{32}\sum_j |f_{ij}D^k_{ij}|$
for $n$ contributing pairs. The sum controls sequential rounding and
the extra allowance covers multiplication and the two dot product
orderings. These are checks on numerical accounting, not tolerances for
physical error. Inspect absolute residuals for cancelling outputs.

## Which part of the velocity gradient reports compression?

[Replay saved steps](../../scripts/replay_crk_wake_gradient.py) with
the same registered case, actual timestep, fixed gas ordering and
recorded pose. Each replay starts from a separate stored state. The
case uses fixed viscosity coefficients and the current gradient. The
trajectory reader rebuilds the ideal-gas fields and the runner supplies
the element roster. The pair list is rebuilt, so compare the replayed
velocity, energy, density and divergence with the actual step before
interpreting the decomposition. There is no accumulated replay drift.

Let $L^g$ be the gas velocity gradient when the existing
`completeVelocityGradient` starts, and $L$ the value on return.
Measure the increment $L^I=L-L^g$ at the weighted stage. Both terms
use the **same image-completed volumes and CRK fit**. Thus $L^g$ is a
piece of the actual calculation. It is not what a solver with the
boundary removed would produce. For the wake, $x$ is the direction
of travel and $y$ is transverse. Split the integral of compression into

$$
 C=-\sum_n\Delta t_n \left(L^g_{xx}+L^g_{yy}
                            +L^I_{xx}+L^I_{yy}\right)_n.
$$

To check time centring, the carried densities refer to two midpoint
stages. Between successive midpoint times the interval has length
$(\Delta t_n+\Delta t_{n+1})/2$. Compare $C$ with the trapezoidal
integral of the measured divergence over those intervals, including
the stage that supplied the initial carried density.

Even for a smooth translating disc there are two distinct velocities
in the discrete construction. Write $z=x_j-c=rn$, $T=I-nn^T$,
$w=v_j-U$. The image location is $c+(2R-r)n$. Since
$\dot r=n\cdot w$ and $\dot n=Tw/r$, the derivative of that location
relative to the disc is

$$
 -nn^T w+\frac{2R-r}{r}Tw.
$$

The velocity used for free-slip reflection is $-nn^Tw+Tw$. These
agree at contact. At other radii the difference in tangential velocity
is $2(r-R)Tw/r$. The area weight also varies with
$\dot J=-2R(n\cdot w)/r^2$. A derivative of the summation density
would additionally differentiate the apparent volumes, kernels,
supports, normalization and CRK coefficients. The velocity gradient
does not do that. The mismatch is measurable without deciding whether
either discrete quantity approximates the continuum field well. A
large trace contribution does not by itself quantify any change in
the limited viscosity or justify replacing the reflected velocity.

## How much of the compression signal reaches viscosity?

[Exact checks](../../maple/126_crk_image_motion.mpl) ·
[Midpoint replay](../../scripts/replay_crk_wake_gradient.py) ·
[Force and limiter measurements](../../scripts/crk_wake_forces.py) ·
[Results](../../results/crk-wake-20261226/forces.md)

### A curved image transports a changing measure

Write $s=2R-r$, $J=s/r$ and resolve the physical relative velocity as
$(u_r,u_\theta)$ in the donor's polar basis. The reflected position is
at $(s,\theta)$. At fixed angular coordinate $\partial_s=-\partial_r$.
Free slip assigns the image $(-u_r,u_\theta)$. Motion of the mapped
position gives $(-u_r,J u_\theta)$. Applying the polar divergence formula
to the extended fields gives

$$
\begin{aligned}
D_{\rm slip}-D_{\rm gas}
 &= -\left(\frac1s+\frac1r\right)u_r
   +\left(\frac1s-\frac1r\right)\partial_\theta u_\theta,\\
D_{\rm motion}-D_{\rm gas}
 &= -\left(\frac1s+\frac1r\right)u_r
  = \frac{d}{dt}\log J .
\end{aligned}
$$

For smooth gas away from the image origin, $J$ is the absolute area
Jacobian. If a donor represents mass $m$ and volume $V$, the image
represents $Jm$ in $JV$. The changing mass cancels the additional
volume rate in the mapped density. Thus even a kinematically consistent
image velocity does not make the image divergence alone a physical
density derivative. At an impermeable surface $u_r=0$ and $s=r$,
so both expressions agree there. These are local continuum identities,
not a prediction of the discrete CRK gradient at a shock.

For the registered single material with fixed equal masses, let $b_j$
denote the corrected scatter kernel, $V_j$ the apparent volume, and
$J_j=1$ for real particles. The summation density is

$$
\rho_i = \frac{\sum_j m_j W_j}{\sum_j V_j W_j},
\qquad W_j=J_j V_j b_j.
$$

Differentiating this ratio gives

$$
\dot\rho_i =
\frac{\sum_j(m_j-\rho_i V_j)\dot W_j -
      \rho_i\sum_j W_j\dot V_j}{\sum_j V_j W_j}.
$$

The first sum includes motion of images, the derivative of their area
factor, support changes and the changing CRK fit. In particular, if
$m_j/V_j$ is spatially constant, the first sum vanishes for any
$\dot W_j$. Changing image velocity in a diagnostic reconstruction
does not differentiate the denominator or evolve the gas volumes.

### Measuring the velocity effect with the existing scatter

Use $P_j=I-2n_j n_j^T$ and $c_j=(J_j-1)(I-n_j n_j^T)(v_j-U)$.
Only $0<r_j<2R$ enters the disc scatter. At a frozen stage set
$g_{ij}=J_j V_j\nabla_i b_j$. In mathematical velocity-component-first
notation let the existing zero-wall-velocity disc response be

$$
 S_i(z)=\sum_j(P_j z_j-z_i)\otimes g_{ij}.
$$

The desired change of the gradient acts on the image donors alone.
Since $P_j c_j=c_j$, it is $S_i(c)+c_i\otimes G_i$ where
$G_i=\sum_j g_{ij}$. Obtain the latter without another implementation
of neighbour traversal or kernel evaluation. For each Cartesian unit
field $e_a$, use the two identities

$$
 G_i=-\tfrac12\sum_a e_a^T S_i(e_a)
     =\tfrac12\sum_a e_a^T S_i(P e_a).
$$

They follow from $\operatorname{tr}(P_j-I)=-2$, $P_j^2=I$, and
$\operatorname{tr}(I-P_i)=2$. The script accounts for the transposed
storage of the gradient. It measures the discrepancy of these two
identities across the gas. The baseline scatter must reproduce the
full midpoint gradient exactly while the placed geometry is still live.
The final accepted pose cannot be used to rebuild a midpoint image.

### What the frozen force calculation tests

Keep the midpoint state, correction factors, volumes, kernel supports,
viscosity coefficients and actual neighbours fixed. Evaluate the
existing gas force operator three times, using the measured gradient,
the gradient with just the disc motion increment above, and the real
gas contribution before the explicit image scatter. The last still
uses the completed fit and is a sensitivity diagnostic. No alternate
acceleration enters an integration stage.

For a gas pair with separation $x=x_i-x_j$, the limiter observes
$x^T L_i x$ and $x^T L_j x$, where $L$ denotes the velocity Jacobian.
The trace alone cannot specify those two numbers. The live limiter
factor $\phi$ includes the close-pair taper. It scales the correction
$\tfrac12(L_i+L_j)x$ to the velocity difference. The registered case
bounds its corrected normal jump between zero and the sampled jump.
Viscosity uses this bounded jump. For example, a separating pair
cannot acquire a finite compression from the gradient alone in exact
arithmetic. Count nonzero directed viscosity accelerations and measure
their magnitudes, since activation counts can include roundoff.

For a trial gradient $L'$ use the actual fractions and half velocities
in the work expression above. The recorded sensitivity is

$$
 \delta u_i^q=\sum_n\Delta t_n \sum_j f_{ij}
 (\bar v_j-\bar v_i)\cdot
 [a^q_{ij}(L')-a^q_{ij}(L)] .
$$

The impulse comparison sums $m_i\Delta t_n|\delta a^q_{ij}|$ over
directed pairs and steps, divided by the corresponding sum with
$|a^q_{ij}(L)|$. The limiter change is the mean of $|\delta\phi|$
weighted by this same baseline impulse. The pressure pair vectors are
checked for exact equality. Changes to acceleration in an evolved
calculation could subsequently change velocities, work partition,
pressure, thermodynamic state and the particle trajectories. The sum
above measures none of those feedback effects.

## What a wedge would isolate

For an individual translating face with fixed normal $n$, differentiating
the mirror position in the wall frame gives exactly $(I-2nn^T)(v-U)$,
and its area multiplier is constant. The disc motion correction therefore
vanishes on a plane. A wedge also has a vertex. A convex solid occupies
the inner angle and its exterior gas occupies the larger angle. The
existing rectangular container fills a different missing region with two
orthogonal single reflections and their commuting double reflection.

For example take a solid between rays at $0$ and $60$ degrees and the
interior point $(\sqrt3,1)$. The two mirror donors are $(\sqrt3,-1)$
and $(0,2)$. The linear gas velocity $(2y-\sqrt3 x,\sqrt3 y)$ has
zero divergence and satisfies free slip on both faces. Its two
reflected velocities at that point differ by $(-6,-2\sqrt3)$.
Thus selecting the nearest face can switch between unequal values,
and simply adding both donors counts the same solid area twice.
This example scales to an arbitrarily small neighbourhood of the tip.

For a candidate isosceles wedge with rear corners $(0,\pm a)$ and nose
$(2a,0)$, the nearest dividing line between base and side is
$(1+\sqrt5)x+2|y|=2a$. Its distance from the base midpoint is
$a\sqrt{(1-1/\sqrt5)/2}$. For the disc's width and length $2a=0.2$
that distance is only $0.05257$. A support comparable to the measured
rear wake radii would include several face regions even at mid-base.
A clean flat-face comparison needs enough separation between the
measured supports and all such regions. The straight Sedov box faces
provide a check on the need for curvature under a different loading.
They do not reproduce a translating wake.

### Matched times on the straight faces

The [flat replay](../../scripts/replay_crk_flat_gradient.py) starts
from each saved reflected `sedovWalls` state. It restores the stationary
box and advances only to the next archive frame. Each interval must
reproduce the recorded contact counts, minimum gaps and five gas fields
before its measurements can be used. The archive stores the timestep.
Verify the entire contact clock by FP32 addition before using that
fixed step in the replay. The sampled trajectory lacks the changing
wall masses required to restart it this way. Compare only its recorded
gas fields and times.

Use the gas initially at each face midpoint, at lattice depths 0, 1,
4 and 8. Keep the same UIDs after motion. Let $C_k$ be minus the trace
of the velocity gradient at midpoint $k$ times the fixed step size.
The carried densities at accepted states $a$ and $b$ come from the
corresponding midpoint evaluations. Compare their log ratio with

$$
  \tfrac12 C_a + \sum_{k=a+1}^{b-1} C_k + \tfrac12 C_b .
$$

This aligns the two clocks even across the first shock. Compare each
face separately before averaging. The gas can cross at one face while
another face still has positive clearance. End the pre-contact window
before the first crossing anywhere in the box.
[Compression histories](../../results/crk-wake-20261226/flat/compression.png) ·
[Gas pressure and clearance](../../results/crk-wake-20261226/flat/first-impact.png)

### Does the gas spread along the face?

The [archive comparison](../../scripts/report_crk_flat_gradient.py)
tracks the two initial gas neighbours on opposite sides of each
probe, one initial spacing away along the wall. For fixed tangent
$e$ and normal $n$, let $d=x_+-x_-$ and $w=e^T d$. As long as their
order is preserved,

$$
 \frac{d}{dt}\log w = \frac{e^T(v_+-v_-)}{w}.
$$

On an affine velocity field this is
$e^T L e + (n^T d/w)e^T L n$. A tangent chord eliminates the second
term. For smooth flow this motivates comparing log width change with
integrated tangential strain. Track the angle to the tangent and check
ordering at every export. The chord spans two initial spacings. Shock
structure, shear and rotation can separate these quantities even for a
correct pointwise derivative. The positions are accepted endpoints,
half a step later than the carried densities. Use this comparison as a
kinematic diagnostic only. It provides no replacement velocity gradient.

### Contributions from each initial gas row

Use the optional `--sources` diagnostic at the weighted midpoints.
Group donors by their initial lattice depth from the nearest box face,
keeping the first four rows separate and the rest together. These
fixed labels describe which gas supplied the signal. They never
affect the trajectory or its operators.

With geometry, volumes and the CRK fit held fixed, write $S_i(v)$ for
the tangential diagonal of either the real or reflected velocity
difference gradient. Let $b$ be the indicator of one donor group and
$v_t$ the tangential component of velocity. On a stationary flat face
free slip preserves that component. Each image is then linear in the
same scalar as its donor. Its contribution from group $b$ is

$$
 S_i(bv_t)-v_{t,i}S_i(b)
 = \sum_j b_j (v_{t,j}-v_{t,i}) g_{ij,t},
$$

where the weight includes the volume and corrected kernel gradient.
This removes the query subtraction for the masked field and restores
the actual query velocity for every donor. Both components can be
probed together because the box reflections are axis aligned.
A neighbouring face that reversed the tangential component could
invalidate this identity. Verify that summing the groups recovers the
measured real and reflected diagonals separately at every midpoint.
The output reports positive tangential expansion and positive
compression with opposite sign conventions.
