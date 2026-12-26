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
