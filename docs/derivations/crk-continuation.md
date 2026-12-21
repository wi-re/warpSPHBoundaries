# Analytic CRK support completion with live gas supports

This derivation concerns the single-material, one-dimensional CRK control
with a reflecting solid endpoint, the B7 kernel, unweighted Owen support
selection and the legacy summation density. Gas particles retain their
individual masses and supports. Each incident solid interval represents a
homogeneous continuation of a face-local gas state for the support sums.
The force through the physical wall requires a separate pressure and
compatible-work law.

## Gas state at the face

Use $b$ for the physical face, $w_b$ for its signed velocity and
$H_j^{\mathrm{in}}$ for the live gas supports on entry to the stage. For
an endpoint reached by the gas, form the positive scatter weights and take
their normalized mean of the gas supports,
$$
s_{bj}=W(b-x_j,H_j^{\mathrm{in}}),
\qquad
H_b=\frac{\sum_{j\in G} s_{bj}H_j^{\mathrm{in}}}{\sum_{j\in G}s_{bj}} .
$$
Here and below $G$ contains only the gas on this side of the physical
wall. The source support $H_b$ lies between the smallest and largest
contributing gas supports. With the resulting single face radius, use the
positive gather weights $g_{bj}=W(b-x_j,H_b)$. Define
$$
\begin{split}
\lambda_g(b,H_b)&=\int_{\Omega_g} W(b-y,H_b)\,dy, \\
n_b&=\frac{\sum_{j\in G}g_{bj}}{\lambda_g(b,H_b)},&
\rho_b&=\frac{\sum_{j\in G}m_jg_{bj}}{\lambda_g(b,H_b)}, \\
V_b&=1/n_b,&
m_b&=\rho_b/n_b
    =\frac{\sum_{j\in G}m_jg_{bj}}{\sum_{j\in G}g_{bj}}, \\
v_b&=\frac{\sum_{j\in G}v_j g_{bj}}{\sum_{j\in G}g_{bj}},&
v_s&=2w_b-v_b .
\end{split}
$$
The gas occupancy $\lambda_g$ equals $1/2$ when only the local
endpoint cuts the face support. For a finite gas interval use its exact
occupancy on that same radius. Equal gas masses imply the same fictitious
donor mass, including under compression. This state approximates the
one-sided gas by its local mean and extends that mean throughout the
incident solid. For a nonuniform or discontinuous gas, this gives a homogeneous
approximation to the reflected state. The physical wall remains impermeable.

The formula uses two distinct positive estimators. The first determines a
source radius from the incoming support field. The second uses that radius
for count, conserved mass and velocity, with a geometry correction for
the occupied fraction of the face stencil. Using an apparent CRK volume
or the corrected summation density to build these estimators would
import the result that they are intended to complete. The face requires
positive scatter and gather support and positive gas occupancy. As the
gas trace approaches vacuum, $V_b=1/n_b$ becomes unresolved and the
factor $n_bV_b=1$ still supplies a nonvanishing scatter measure. The
homogeneous closure is unresolved in that limit.

For the explicit stage model, evaluate the face tuple once from incoming
gas positions, independently retained masses, velocities and supports.
Freeze it through the Owen iteration, the final volume and the fit,
density and velocity gradient. The query radius $H_i$ still changes
each Owen iterate, and the gas source radii $H_j$ in the actual gas
scatter are their final values. Re-estimating $H_b$ only after Owen would
select a different continuation for the support solve and downstream sums
if its count and mass trace change. A self-consistent face trace from
final supports would require solving those extra dependencies in the
existing iteration and retesting the resulting model.

### Why the density trace uses independently retained mass

In summation evolution the stage's corrected density is an output.
Tracing that same output into the solid numerator defines an implicit
system. For one face write $Q_{ib}$ for its corrected solid shape
integral, and $N_i^g,D_i^g$ for the existing gas numerator and
denominator. Even with $H_b,n_b,Q_{ib}$ frozen, a same-stage linear
trace $\rho_b=\sum_j \alpha_j\rho_j$ would require
$$
(D_i^g+V_bQ_{ib})\rho_i
   -V_bQ_{ib}\sum_j\alpha_j\rho_j=N_i^g .
$$
Taking $\rho_b=\rho_i$ cancels both explicit solid terms in this
density equation. The completed fit can still change the gas ratio.
Positivity of a trace alone does not prove solvability of the coupled
problem because $Q_{ib}$ follows a signed affine correction.
An incoming independently evolved continuity density could enter a trace
without this algebraic cycle. A previous accepted summation density could
also enter explicitly, with a stage lag. Both choices would change the
model. The count and mass trace above needs neither choice.

## Solid primitives and signs

For a solid interval $S_b=[a_b,c_b]$, use Core's displacement
$r=x_i-y$ and the compact radius of the term being evaluated,
$$
I_{kb}(H)=\int_{a_b}^{c_b} r^k W(r,H)\,dy,
\qquad
D_{kb}(H)=[r^k W(r,H)]_{r=x_i-c_b}^{r=x_i-a_b}.
$$
The units of $I_{kb}$ and $D_{kb}$ are $\mathrm{length}^k$ and
$\mathrm{length}^{k-1}$, respectively. For example, on the left solid
$[a_b,c_b]$ with $x_i>c_b$ and $a_b$ outside the support,
$D_{0b}=-W(x_i-c_b,H)$. For the mirrored right solid with
$x_i<a_b$ and $c_b$ outside the support,
$D_{0b}=+W(x_i-a_b,H)$. These signs are the negative of the solid
outward flux. Moving farther into the gas from either wall decreases the
solid occupancy.

At fixed source radius and fixed solid interval,
$$
\partial_{x_i}I_{kb}(H)=D_{kb}(H),\qquad
J_{kb}(H)=\int_{S_b}r^k\,\partial_{x_i}W(r,H)\,dy
         =D_{kb}(H)-kI_{k-1,b}(H),
$$
with the second term absent for $k=0$. Use $D_{kb}$ when adding
Core's differentiated scatter moments, which differentiate the basis
$r^k$. The older Maple lattice in 85/88 uses $y-x_i$ and stores
kernel-only derivatives at fixed basis. Convert each of its wall basis
rows by $(-1)^k$, and include the basis derivative when comparing to
Core. Reflection negates the odd moments and the even total derivatives.

Maple 77's clipped radial primitives evaluate these terms in finitely
many contractions of the four B7 polynomial bands. Its independent check
integrates the exact piece polynomials at the geometric knot locations.
Let $K_b(H)=\int_{S_b}|\partial_{x_i}W(r,H)|\,dy$. For an exterior
query and monotone B7 the interval lies on a fixed radial side, so
$K_b(H)=|D_{0b}(H)|$. Sum these magnitudes over intervals. Opposite
endpoints can cancel in the signed gradient while the Owen statistic
remains positive.

## Where each correction enters

The following formulas use per-unit transverse measure. $m_j$ has the
units of particle mass, $V_j$ is a length in the one-dimensional solver,
and pressure times physical face measure gives force.

| Existing operation | Solid addition |
| --- | --- |
| CRK gather number density before inverse | $n_b I_{0b}(H_i)$ |
| Unweighted Owen value at current iterate | $n_b H_i I_{0b}(H_i)$ |
| Unweighted Owen gradient norm at current iterate | $n_b H_i^2 K_b(H_i)$ |
| Scatter moments before the coefficient solve | $I_{kb}(H_b)$, for $k=0,1,2$ |
| Total derivatives of scatter moments | $D_{kb}(H_b)$, for $k=0,1,2$ |
| Legacy density numerator and denominator | $m_b Q_{ib}$, $V_b Q_{ib}$ |
| Corrected difference velocity gradient | $(v_s-v_i) Q'_{ib}$ |

The gather volume remains
$$
V_i=\left[\sum_{j\in G} W(x_i-x_j,H_i) +
              \sum_b n_b I_{0b}(H_i)\right]^{-1}.
$$
The scatter uses every real gas source's own support. In the constant
solid, the volume factor cancels its number density, $n_bV_b=1$.
For the 1D CRK shape $W_i^R=A_i(1+B_i r) W(r,H_b)$,
$$
\begin{split}
Q_{ib}&=A_i(I_{0b}+B_i I_{1b}),\\
Q'_{ib}&=A'_i(I_{0b}+B_i I_{1b})
       +A_i(B'_i I_{1b}+D_{0b}+B_iD_{1b}),
\end{split}
$$
where all geometric terms on the right use $H_b$. $Q_{ib}$ is
dimensionless. $Q'_{ib}$ has inverse-length units. Its velocity
contraction has inverse-time units. The difference form makes the solid
velocity-gradient contribution zero when the reflected donor velocity
equals the query velocity. The derivative holds the stage's face estimate
and actual source radii and volumes fixed, as the Core spatial derivative
does. It adds no derivative of the Owen iteration.

Legacy density assembles the gas and solid sums before division,
$$
\rho_i=\frac{
  \sum_{j\in G} m_j V_j W^R_{ij}+\sum_b m_b Q_{ib}
}{
  \sum_{j\in G} V_j^2 W^R_{ij}+\sum_b V_b Q_{ib}
}.
$$
An equivalent solid interpretation is
$n_b\int m_bV_b W_i^R\,dy$ and
$n_b\int V_b^2 W_i^R\,dy$. The units are mass over length.
Constant density is reproduced exactly when all real and fictitious
donors satisfy $m=\rho_0 V$. Fixed gas masses and apparent gather
volumes on a discrete lattice do not generally satisfy that condition.
A resolved positive density denominator and an adequate affine moment
fit remain mathematical requirements.

The unweighted Owen kernel statistics use number density $n_b$. Retain the existing update, bounds and termination
when applying the raw additions at each radius the solver may try. A
mass-density gather reused by the solver's support-volume clamp would
receive $\rho_b I_{0b}(H_i)$ before that clamp. The current default
`walls` clamp recognizes sampled wall state. Its application to analytic
walls must be resolved in the consumer. The expressions here do not cover
material-weighted Owen or the optional tabulated gradient-norm path.

The support completion leaves traction undetermined. It changes the gas
pair force through the apparent volumes and corrected gradients.
Applying the direct solid gradient as pressure force would imply a
particular wall pressure and an unverified resultant. Integrate and
distribute the chosen physical traction using the matching approach
weights and the same work and reaction accounting. Constant-pressure
balance remains an independent check.

## Existing consumers and interface gaps

The reference uses the actual CRK separation in
`warpSPH/modules/crk/terms.py`, `warpSPH/schemes/compressible/crkSPH.py`
and Core's `crk_volume.py`, `crk_moments.py`, `crk_density.py`.
The solver's existing `computeCRKTerms` takes raw moments, and
`crkFactors` accepts precomputed volumes. The volume kernel currently
returns the inverse count. The density kernel internally assembles and
divides the two raw sums. Neither boundary addends nor a public raw-sum
contract were found for those finalizations. The current fit limiter also
receives a discrete neighbor count. A homogeneous measure supplies
conditioned raw moments and no integer neighbors, so it cannot be
passed as fabricated neighbor rows.

The current sampled-wall `CompressibleWall.apply` uses Core's
`FluidToBoundary` Shepard gather, but places the queries on sampled
particles. It uses the sampled wall state for the support-volume clamp.
There is no face-local interpolation slot in that caller.
`solveStageSupport` and `evaluateOptimalSupportOwen` use the existing
list and grid paths. The optional `numberDensitySums` argument to the
stage handles number-density support only on the list path. It does not
provide the two Owen raw additions for the list and graph paths.
warpSPHPlotting owns profile rendering and replay visualization and
provides no term assembly or donor trace.

The boundary interface supplies the shared typed geometry, placement,
adjacency, requests and material fields. Its live contract does not include
a 1D solid interval with a physical endpoint or a source radius separate
from the live query radius. A query can be outside $H_i$ and inside
$H_b$ for the same wall, or the reverse. The candidate coverage must
include both reach directions and every allowed Owen iterate with the
existing capture and validity conventions. A candidate list based on the final gather support alone would miss
scatter-only rows. Solver admission and runtime qualification remain open.

## Exact closed-box check

Maple 91 uses Maple 77's shared B7 interval evaluator and the existing
lattice and density calculation from 85/88. The input is the nominal
registered `closedBox` resolution of 200 cells and 16 solid layers per
end. It freezes supports at four spacings and uses the mass from the
homogeneous control. With the spacing as the length unit, the first gas
row has solid occupancy $0.287165986602$ and fixed-source derivative
$-0.384484131344$ per spacing. With the prescribed geometric number
density, completing volume, fit and legacy density gives a peak relative
density bias of $0.00686133439305$, consistent with Maple 88. The
positive face estimator gives $n_b=1.00000122889$ per spacing and peak
relative density bias $0.00686186197334$. This is the nominal
equal-support limit.

Run `bash maple/verify_scripts.sh 90_crk_owen 91_crk_continuation` for
the [Owen statistics](crk-owen.md) and the scatter and density checks.
