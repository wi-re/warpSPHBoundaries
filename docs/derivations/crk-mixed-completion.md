# B7 moment completion with continuous solid donors

Adding exact geometric solid moments to the differentiated CRK fit changes
gas-pair forces beyond the wall support. It leaves a rest residual on those
rows. Using the same physical endpoint traction, the mixed fit reduces the
largest left-end slope error and increases the largest rest error. A direct
continuum extension of the skew pair force also gives the wrong total
traction at prescribed uniform pressure.

## Frozen input and conserved quantities

Use the nominal registered `closedBox`. The 200 cells include 16 wall
layers per end. The 168 gas rows are at $z_i=i+1/2$ in units of
$\Delta x=0.005$ from the left gas face. The right face is at $z=168$,
the support is $4\Delta x$ at every source, and the masses are
$m_i=\rho_0 A\Delta x$ for cross section $A$. The case initializes
$p_0=\rho_0=1$ and $u_0=p_0/[(\gamma-1)\rho_0]$ with zero velocity.
This is an exact spatial comparison at nominal initialization. The
registered case defaults to Monaghan. The sampled control applies the
CRK equations at the same nominal support with uniform sampled wall
donors. It provides no time or adaptive-support comparison.

For both gas-only and mixed fits keep the existing gas gather volume
$v_i=V_i/\Delta x=1/\sum_{j\in F}K(z_j-z_i)$, where
$K(d)=\Delta x\,W(\Delta x\,d)$. Only the raw RK fit moments change.
The sampled control includes the sampled donors in the gather sum and
gets $v_\infty=(1-2^{-21})^{-1}$. Its volume difference is a consequence
of supplying the missing sampled donors to the existing formula.

With $G_{ij}=\partial_{z_i}\psi_j(z_i)$ for source shape function
$\psi_j$, the force on $i$ from $j$, in units $p_0A$, is

$$
f_{ij}=-\frac{P_i+P_j}{2p_0}(v_iG_{ij}-v_jG_{ji}).
$$

This is the unchanged product-volume formula. The numerical pair
coefficients change when the gas correction factors do. Every pair
still cancels with its reverse. A physical endpoint contributes signed
row weights with sum one and the opposite reaction on the corresponding
body. In an impulse update its prescribed wall work is the sum of the stage impulses times
their own wall velocities. For a constant wall velocity this is
$u_b\sum_i J_{ib}$. The gas kinetic increment is
$\sum_i u_i^{\mathrm{mid}}\sum_b J_{ib}$ for those impulses. The
difference belongs in the compatible thermal update. The interior
antisymmetric pairs use the existing relative midpoint-velocity work.
The weak redistribution has zero net impulse and must carry the
corresponding row work in this accounting. These are spatial force and
algebraic work checks. A moving-wall stage or integration path was
outside this calculation.
[Existing compatible work algebra](../../maple/83_crk_rest_local.mpl) ·
[CRK pressure force](../../../warpSPH/src/warpSPH/modules/crk/_warp_accel.py)

## Completed moments and reciprocal gradients

At a reference query $z$ and its displacement $t$, write $d=s-z$ for a
fixed donor coordinate and use $(1,d)$ as the polynomial basis. For each
solid interval $[a,b]$ the additions to the value and gradient moments are

$$
 I_k=\int_a^b d^k K(d)\,ds,
 \qquad
 J_k=\int_a^b d^k\partial_z K(s-z)\,ds
     =(a-z)^k K(a-z)-(b-z)^k K(b-z)+k I_{k-1},
 \qquad k=0,1,2.
$$

The last term is zero for $k=0$. The derivative in $J_k$ holds the
basis coordinate fixed, while the derivative of the moving-origin value
moment is $J_k-kI_{k-1}$. Exact B7 pieces give $I_k$ and use the same
clipping as the solid interval identities. Let $M(t)$ be the moment
matrix from the gas sums plus solid integrals at query $z+t$. Its
entries are moments of orders $0,1,2$ and $M'(0)$ uses the fixed-basis
derivatives. The coefficients $c$ at $t=0$ and their derivatives are

$$
 M(0)c=(1,0)^T,\qquad
 M(0)c'=(0,1)^T-M'(0)c.
$$

For gas donors $\psi_j=v_j K(d_j)(c_0+d_jc_1)$. Its gradient includes
both $\partial_z K$ and $c'$. The continuum solid counterpart is
$\chi(z,s)=K(d)(c_0+c_1d)$ per unit geometric solid length in spacing
units. Maple checks the two value and two derivative identities of the
combined gas and solid measure exactly. The gas subset alone loses those
identities. For example, at the left endpoint its shape values sum to
$0.522512063$ and their first moment is $0.349689986$ spacings. They
cannot directly distribute unit traction or reconstruct an affine gas
trace at that endpoint.
[Fixed-support solid interval identities](crk-intervals.md)

The solid moments are zero at gas rows 4 and beyond on the left. Those
rows keep their original query gradients $G_{ij}$. Three reciprocal
gradients $G_{ji}$ change for row 4, two for row 5 and one for row 6.
For example $G_{1,4}$ increases by $3.39341833\times10^{-4}$.
Pairs through row 8 still carry the residual from gas-only donor volume
and pressure variations. A direct endpoint force or a solid interaction
using these supports reaches rows 0–3 only.

## Rest and slope response with physical endpoint traction

Use the same original gas-only RK endpoint weights for both analytic
comparisons. Their sums and first moments reproduce a constant and an
affine trace at the endpoints. The direct term on the gas has magnitude
$\psi_i^F p^*$ with the face-dependent sign. The weak comparison adds
$\psi_i^F (P_i-\widehat P)/2$ with that sign, where
$\widehat P=\sum_j\psi_j^F P_j$. This term sums to zero at each
face. Under prescribed uniform pressure the two endpoint methods agree.
For the EOS comparisons hold the physical wall pressure at the
nominal $p_0$. No gas-state extrapolation is needed for the prescribed
endpoint pressure. The solver's weak replacement formula uses a
gas-only partition. Applying its same redistribution weights to the
mixed bulk is a comparison of force responses.
The solver branch `codex/crk-analytic-walls` derives both formulas in
`docs/crk-analytic-wall-model.md`.

Three gas pressure inputs separate the effects. Prescribed $P_i=p_0$
isolates the constant-pressure pair response. The legacy density at
fixed $u_0$ gives $P_i/p_0=\rho_i/\rho_0$. Keep the same
legacy gas-only ratio of kernel-weighted masses and volumes, and
evaluate it with either fit. The mixed fit changes these weights on
rows 0–3. It reduces the maximum density bias from $0.270494136$ to
$0.214838685$ and leaves the biases on rows 4–5 exactly unchanged.
Evaluating the mixed fit at frozen gas-only EOS pressures isolates the
coefficient effect. The manufactured slope is the linear response to
$P(z)/p_0=z$, including the corresponding endpoint pressures. Its
reference is $-A\Delta x\,dp/dx=-p_0 A$ per row. In the sampled slope
comparison the pressure field is prescribed at all donors, including
sampled wall positions. It is a derivative probe of the pair force.
[Legacy CRK density](../../../warpSPHCore/src/warpSPHCore/crk/crk_density.py)

| Gas input | Fit | Maximum left row error, direct | Maximum left row error, weak | Maximum error on left rows 4–83 |
| --- | --- | ---: | ---: | ---: |
| Constant $p_0$ | Gas only | 0.341391506 | 0.341391506 | 0.000303288 |
| Constant $p_0$ | Mixed | 0.425110398 | 0.425110398 | 0.000271768 |
| Constant $p_0$ | Sampled | 0 | 0 | 0 |
| Legacy EOS | Gas only | 0.036551457 | 0.042281479 | 0.002864172 |
| Legacy EOS | Mixed | 0.578643617 | 0.616274658 | 0.002867185 |
| Frozen gas-only EOS | Mixed | 0.609960117 | 0.663111790 | 0.002911477 |
| Legacy EOS | Sampled | 0 | 0 | 0 |
| Affine slope | Gas only | 0.929681551 | 0.569438622 | 0.000181026 |
| Affine slope | Mixed | 0.141111480 | 0.222151927 | 0.000415793 |
| Affine slope | Sampled | 0.000000477 | 0.000000477 | 0.000000477 |

Errors are absolute force residuals in $p_0A$. The last column is
identical for both endpoint methods. The sampled rows use the existing
pair force without a separate endpoint term. For example, row 4 in the
mixed EOS comparison has signed acceleration
$-0.00286718455p_0/(\rho_0\Delta x)$, about $-0.57344$ in the case
units. At uniform prescribed pressure, the analytic sum in the left
half is $1-v_\infty$. With EOS pressure at $u_0$, the half-box sum is
exactly zero because the interior density ratio is $1/v_\infty$ and
the endpoint traction is $p_0 A$. The sampled left load is
$v_\infty p_0 A$ for prescribed pressure and exactly $p_0 A$ after EOS.
Its entire uniform slope response is $-v_\infty p_0 A$ per row.
[Exact Maple output](../../results/crk-weak-20261221/85_crk_mixed_completion.log)

## Conditional continuum pair force

To test what the completed fit itself supplies at constant pressure,
formally evaluate the same mixed fit at continuum solid queries $s$.
Setting pressure to the constant test datum on both sides of the
pair gives the candidate solid force on gas row $i$ in $p_0 A$

$$
  -v_i\int_S \partial_z\chi(z_i,s)\,ds
   +\int_S\partial_s\psi_i(s)\,ds.
$$

The direct query derivative is a finite contraction of $I_k,J_k,c,c'$.
The reciprocal integral on the left is $\psi_i(0)$ because the outer
endpoint is outside support. The exact left-end sums are $0.6394386924$
and $0.5225120630$, giving $1.1619507554$ instead of the required unit
load. Its opposite body reaction would conserve momentum exactly while
overstating the physical traction by 16.20%. Normalizing the total or using
physical endpoint traction would leave row 4's error in place.

For an affine prescribed test field the reciprocal term contains
$\int_S P(s)\partial_s\psi_i(s)\,ds$. Integrating by parts gives a
trace and $-\int_S P'(s)\psi_i(s)\,ds$. The mixed coefficient solve
varies with $s$, so the remaining integral involves its
geometry-dependent rational factors and is outside the fixed-coefficient
B7 interval contractions above. The constant-pressure result already
rejects this continuum pair candidate under the stated requirements.
A solver model for pressure, density, velocity and energy inside the
solid remains outside this diagnostic.

## Ownership and reproducibility

Core already evaluates particle CRK gather volumes, scatter moments,
density and kernel gradients. warpSPH already solves the correction
terms from the raw moments through `computeCRKTerms`, calls the EOS and
owns pair pressure, energy work and wall state. Its `crkFactors` path
forms the raw moment arrays and solves them before density. A mixed
completion would have to inject analytic contributions there and would
alter gas pair coefficients even though the pair formula stayed the
same. The shared boundary interface lacks a typed 1D solid interval
and its physical endpoint measure. There is no applicable integration or
conservation mechanism in warpSPHPlotting. No runtime implementation
or case setup change is proposed by this comparison.
[Core scatter moments](../../../warpSPHCore/src/warpSPHCore/crk/crk_moments.py) ·
[Solver factor chain](../../../warpSPH/src/warpSPH/modules/crk/terms.py) ·
[Boundary contract](../discretization-interface.md)

Maple integrates each B7 radial piece exactly. It checks the left solid
moments and their fixed-basis derivatives independently by summing
truncated powers, verifies reflection
and mixed affine reproduction, and checks the cut sums independently of
each row sum. Run `bash maple/verify_scripts.sh 85_crk_mixed_completion`
from the repository root.
