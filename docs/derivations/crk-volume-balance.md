# Apparent volume and pressure balance in the CRK closed box

On the nominal `closedBox` lattice, using full sampled-lattice apparent
volumes in the gas-only fit changes the largest endpoint pressure
residual from 1.66622% to 1.66621% of the pressure load on one end.
Gas-only apparent volumes increase it to 34.13915%. The frozen
occupancy-weighted volumes in warpSPH's `docs/crk-analytic-wall-model.md`
reduce that residual to 2.78590% and leave a 1.52019% legacy density
bias. All three estimates retain nonzero bulk forces on rows outside
endpoint support. [Exact calculation](../../maple/80_crk_volume_balance.mpl)

## Frozen support and volume choices

Use the same nominal registered case as the [geometric-volume check](crk-endpoint-trace.md#constant-pressure-on-the-closed-box-lattice).
The 200 lattice centres include sixteen sampled layers at each end.
The 168 gas centres lie between $-0.42$ and $+0.42$ with spacing
$\Delta x=1/200$, initial support $H=4\Delta x$, and initial gas state
$\rho_0=p_0=1$, $u_0=p_0/[(\gamma-1)\rho_0]$, and zero velocity. Use a
unit cross section and hold the centre locations, masses and supports
fixed. `closedBox` defaults to Monaghan. The calculation applies the CRK
formulas to that case's configured geometry and initial state, without
an Owen iteration or sampled wall-state update. [Registered case](../../../warpSPH/src/warpSPH/cases/compressibleWalls/closedBox.py) · [Initializer](../../../warpSPH/src/warpSPH/cases/compressibleWalls/common.py)

Write $z$ for distance from the left gas face in spacings,
$z_i=i+1/2$ for gas centres, $K(d)=\Delta x\,W(\Delta x\,d;H)$,
and $v_i=V_i/\Delta x$. The unweighted kernel count in spacing units
is $S_i=\sum_{j\in\mathrm{gas}} K(z_i-z_j)$. For the matching full
sampled lattice Maple gives $S_\infty=K(0)+2\sum_{k=1}^3 K(k)=1-2^{-21}$
where the stencil contains every active lattice offset. Thus
$v_\infty=1/S_\infty=2097152/2097151$. The gas-only reciprocal estimate
uses $v_i=1/S_i$. The frozen occupancy estimate uses
$v_i=(1-\lambda_i)/S_i$ with $\lambda_i$ the exact geometric solid
occupancy at $z_i$. At the first row the estimates give $v_i=1.382030762$
and $0.985158535$, respectively. Writing $\delta_i=S_\infty-S_i$
for the missing **sampled** count, the occupancy estimate satisfies

$$
v_i-1=\frac{2^{-21}+\delta_i-\lambda_i}{S_i}.
$$

The wall integral and the omitted lattice entries have different
sampling errors. The difference remains even when the integral is exact.
[B7 occupancy integral](crk-intervals.md#occupancy-and-signed-raw-moments)

The live Warp volume operation computes the reciprocal of the raw
gather sum. `crkFactors` accepts supplied volumes and uses them in the
source-supported moment and density operations. Its ordinary sampled
path recomputes factors after the wall state update. The occupancy
estimate is a frozen diagnostic from the solver's model review.
[Core apparent volume](../../../warpSPHCore/src/warpSPHCore/crk/crk_volume.py) · [warpSPH factors](../../../warpSPH/src/warpSPH/modules/crk/terms.py) · [Sampled CRK stage](../../../warpSPH/src/warpSPH/schemes/compressible/crkSPH.py)

## Legacy density and EOS

Let $\psi_j(z_i)=V_j W^R_{ij}$ be the gas-only reproducing shape
function at gas row $i$. Since $\sum_j\psi_j(z_i)=1$ and every source
has mass $m_j=\rho_0\Delta x$, the legacy density on this frozen gas
stencil is

$$
\frac{\rho_i}{\rho_0}
=\frac{\sum_j m_j\psi_j(z_i)}{\rho_0\sum_j V_j\psi_j(z_i)}
=\frac{1}{\sum_j v_j\psi_j(z_i)}.
$$

Unity reproduction makes the numerator constant. The varying source
volumes enter the denominator, including for rows whose own $v_i$ has
returned to $v_\infty$. In all checked stencils the denominator is
positive. Matching the uniform full-lattice volume gives the spatially
constant density ratio $S_\infty$ with either gas-only or full sampled
donors. If the ideal-gas EOS uses the initial $u_0$, then
$P_i/p_0=\rho_i/\rho_0$. Volume changes can therefore perturb the pressure
before a wall force is evaluated. [Core legacy density](../../../warpSPHCore/src/warpSPHCore/crk/crk_density.py)

## Row loads at prescribed uniform pressure

For the pressure calculation hold $P_i=p_b^*=p_0$, independent of the
density estimates above. Write $G_{ij}=\partial_z\psi_j(z_i)$ including
the derivatives of the reproducing coefficients. With the default
product-volume pair rule the bulk force on row $i$, divided by $p_0$
times cross section, is $-\sum_j(v_iG_{ij}-v_jG_{ji})$. The left endpoint
adds $\psi_i(0)$. This is the constant state where the two surface
prescriptions in the model review agree. The endpoint weights sum to
one for each volume choice. The box reflects the left-end values on the
right, reversing forces and preserving densities. [warpSPH pair force](../../../warpSPH/src/warpSPH/modules/crk/_warp_accel.py)

| Volume in the gas-only fit | Maximum density bias $\lvert\rho_i/\rho_0-1\rvert$ | Maximum row force residual / $p_0 A$ | Row 4 residual / $p_0 A$ |
| --- | ---: | ---: | ---: |
| Geometric, $v_i=1$ | 0 | 0.01666223 | $-1.42533\times10^{-5}$ |
| Matched full lattice, $v_i=v_\infty$ | $4.76837\times10^{-7}$ | 0.01666206 | $-1.42533\times10^{-5}$ |
| Gas-only reciprocal | 0.27049414 | 0.34139151 | $+3.03288\times10^{-4}$ |
| Occupancy-weighted | 0.01520192 | 0.02785898 | $-1.15957\times10^{-4}$ |

Here $A$ denotes cross section and rows start at zero. Row 4 is
$4.5\Delta x$ from the face, so its endpoint load is zero. Its bulk
force still samples neighbours whose reproducing fits depend on the
missing donors and, for the variable-volume choices, on perturbed source
volumes. Changing a single endpoint pressure leaves this force intact.

Uniform scaling of all volumes preserves $\psi$ and $G$ and scales the
bulk force alone. This explains why the matched constant $v_\infty$
barely changes the geometric row residual. For all three apparent-volume
choices, summing through a cut in the interior gives a bulk force of
$-v_\infty$. There are $k$ crossing pairs for each positive lattice offset
$k$, and the interior linear derivative identity is
$2\sum_{k>0}kG_{i,i+k}=1$. With the endpoint load of $+1$, the exact
section residual is $1-v_\infty=-1/2097151$. The near-zero section
residual coexists with the resolved local accelerations in the table.

With the full sampled donors also present in the fit and force, each
stationary gas row has exactly zero force at prescribed $p_0$ by reflection
of its full stencil. The sampled left wall contributes $+v_\infty p_0 A$
to the gas and receives the opposite load. If this uniform sampled state
instead uses the pressure from the frozen legacy density and $u_0$, then
the multiplicative factors $S_\infty$ and $v_\infty$ cancel in the left
wall load. This algebra uses uniform supports and unchanged masses.
In the gas-only variable-volume cases EOS pressure would vary by row,
so their prescribed-$p_0$ force residuals do not incorporate that feedback.

Maple integrates occupancy by exact pieces, checks the value and derivative
of the weighted affine reproduction identities, and checks the interior
section and sampled force balances in rational arithmetic. Run
`bash maple/verify_scripts.sh 80_crk_volume_balance` from the repository
root. [Row and section results](../../results/crk-volume-20261221/maple.log)

## What the endpoint cannot correct with the existing gas law

Keep the nominal supports, particle masses, gas-only gather volume and
legacy density above. With the registered uniform initial specific energy,
the ideal gas law gives $P_i/p_0=\rho_i/\rho_0$. This is the pressure
after the density update in the frozen calculation. It can differ from
the prescribed initial pressure. The pressure pair contribution on $i$
in units of $p_0 A$ is

$$
 f_{ij}=-\frac{P_i+P_j}{2p_0}(v_i G_{ij}-v_j G_{ji}).
$$

Endpoint weights vanish outside gas rows 0–3 at the left wall. Keep the
gas pairs fixed and let $C(k)=\sum_{i<k\le j} f_{ij}$. On rows 4–83,
skew symmetry gives $\sum_{i=4}^{83}\sum_j f_{ij}=C(84)-C(4)$.
This difference is independent of the pressure assigned to the endpoint
and how the endpoint distributes it over its four rows. The other end
has opposite sign, so the whole-box net force hides the error.

| Frozen gas-only force / $p_0 A$ | Row 4 | Sum on rows 4–83 |
| --- | ---: | ---: |
| Prescribed uniform pressure | +0.000303288 | +0.000298643 |
| Pressure from legacy density at fixed $u_0$ | −0.00286417 | −0.00312225 |

With sampled donors the force on every one of these rows is exactly
zero in both calculations. Removing those donors changes the gather
volume on rows 0–2. The fit and density see those volumes through row
5, and the pressure pairs extend the effect through row 8. Row 4 has
the largest residual outside endpoint support. In case units its
acceleration with the density update is about $-0.573$, using
$p_0/(\rho_0\Delta x)=200$. This is an initial spatial acceleration,
not a velocity measured along a trajectory.

The pressure update also gives $C(84)=-v_\infty S_\infty=-1$. A
physical unit traction therefore balances the **total** force on the
left half exactly in this frozen calculation. The remaining obstacle
is local. Changing only the endpoint pressure or weights cannot balance
the gas-only stencil. A wall treatment would have to account for the
missing donors earlier in the CRK evaluation or change the affected
near-wall pair forces. This calculation selects neither mechanism.

[Maple 84](../../maple/84_crk_fixed_rest.mpl) checks both halves and
the independent section sum. Reproduce with
`bash maple/verify_scripts.sh 84_crk_fixed_rest`.
[Exact checks](../../results/crk-rest-20261221/fixed-rest.log) ·
[Sampled CUDA control](../../results/crk-rest-cuda-20261221/README.md).
The latter evolves supports and sampled states. It supplies a rest
trajectory, without an analytic-wall time integration.
