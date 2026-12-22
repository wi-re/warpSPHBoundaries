# How the missing kernel measure reaches the CRK wall force

The [first live evaluation](crk-live.md#why-the-first-stationary-evaluation-accelerates-the-gas)
showed that the principal density error enters through the gas
apparent volumes. How much of the force error remains after that input
is exact? [Maple 98](../../maple/98_crk_rest_transfer.mpl) isolates
the dependence on volume and the differentiated fit by exchanging
complete input blocks between the existing interval and sampled
references. All calculations here are exact at the nominal lattice
before adaptive support, in units of spacing, gas particle mass and
initial pressure. No exchange is fed back into a simulation.

## Fixed support at rest

Take the left face at zero, gas positions $z_i=i+1/2$ for
$i=0,\ldots,167$, and $H=4$. The right face follows by symmetry.
The [lattice calculation](crk-lattice-defect.md) gives the full count
$S_\infty=1-2^{-21}$ and bulk volume $V_\infty=1/S_\infty$.
The face estimate $n_b=2\sum_i W(z_i)$ is slightly above one.
The interval reference uses $V_i=1/(N_i^g+n_b I_{0i})$, where $N_i^g$
is the gas count and $I_{0i}$ is the solid kernel integral.
The solid contributes geometric moments to the fit. The separate
solid volume in the legacy density denominator is $V_b=1/n_b$.

Write $\phi_{ij}$ for the fitted gas weights including donor volumes,
$G_{ij}$ for their full fixed-source spatial derivatives and
$Q_i=1-\sum_j\phi_{ij}$ for the solid partition. For common initial
specific energy and equal masses, the pressure relative to the
prescribed physical pressure is

$$
 P_i=\rho_i=\frac{\sum_j\phi_{ij}+Q_i}
 {\sum_j\phi_{ij}V_j+Q_iV_b},\qquad
 P_b=\frac{\sum_i W(z_i)P_i}{\sum_i W(z_i)}.
$$

The second equation uses the stationary, zero-speed pressure trace.
Hold the gas-only pair assembly and analytic endpoint split fixed
throughout. With the sign chosen positive towards the left wall,

$$
 C_{ij}=V_iG_{ij}-V_jG_{ji},\qquad
 d_i=\sum_j C_{ij},\qquad
 g_i=\sum_j\tfrac12(P_i+P_j) C_{ij},\qquad
 F_i=g_i-P_b b_i .
$$

Here $b$ projects $(d_0,\ldots,d_3)$ onto the nonnegative unit
simplex and vanishes elsewhere. The half-column sums of $d_i,g_i$
are exactly $V_\infty,1$ in every comparison. Pair antisymmetry
cancels internal forces, leaving only the bulk cut. Consequently
$\sum F_i=1-P_b$ regardless of the distribution.

| Inputs exchanged cumulatively | Peak $\lvert P_i-S_\infty\rvert$ | $P_b-1$ | Peak $\lvert F_i\rvert$ | Peak $\lvert F_i\rvert$ beyond row 3 |
|---|---:|---:|---:|---:|
| Interval reference | 0.00686234 | 0.00677577 | 0.00259479 | 0.000299008 |
| Bulk gas volumes | 4.93e−7 | −8.23e−8 | 9.41136e−5 | 3.48231e−5 |
| Bulk solid volume in density as well | 0 | −4.77e−7 | 9.41046e−5 | 3.48236e−5 |
| Sampled solid moments and derivatives as well | 0 | −4.77e−7 | 1.58946e−7 | 0 |

The gas volumes enter both the pair coefficient and the fit, so the
factor of 27.6 in the second row is conditional on recomputing both.
Uniform density still leaves a force outside the four-row patch.
A gas pair can see a neighbour whose fit has changed even though
its own support misses the wall.

With the sampled fit, only rows 0 through 2 have missing pairs.
The fourth row touches the first solid donor at the zero kernel rim.
The projection removes $(V_\infty-1)/3$ from each positive demand.
Since $g_i=S_\infty d_i$ and $P_b=S_\infty$, each active residual
is exactly $(1-S_\infty)/3$. Prescribing pressure one alone also
leaves unequal pointwise errors. At this single state the normalized
response $d_i/V_\infty$ with unit physical pressure would cancel
every row. The sampled solver itself has solid pairs and evolves
their state. The last row of the table still uses the interval
endpoint force.

For an imposed linear pressure $P(z)=z$ with zero endpoint value,
the maximum of $|1-\sum_j(z_i+z_j)C_{ij}/2|$ falls from 0.11692 to
0.10067. This probes the affine response of the frozen pair operator.
It excludes the derivative of the pressure trace and adaptive
support. Rest balance alone would leave a substantial slope error.

Run `bash maple/verify_scripts.sh 98_crk_rest_transfer` from the
boundary checkout. The calculation reuses the nominal
[fit and density](../../maple/crk_volume_lattice.mpl) and
[projection](../../maple/crk_trace_terms.mpl). Core and warpSPH
supply the actual particle operators and wall stages. Neither
they nor warpSPHPlotting provide this symbolic attribution.
