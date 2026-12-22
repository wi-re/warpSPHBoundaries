# Reflected CRKSPH gas at a translating piston

The 22 December 2026 experiment extends the [stationary interval](crk-reflected-live.md)
to a prescribed translation. It investigates the registered ideal-gas
`piston` case on the paired `codex/crk-analytic-walls` branches. The
sampled wall remains the default. The direct comparison uses unit area,
$\gamma=7/5$, $p_0=\rho_0=1$, gas initially at rest, and a left face
moving at $w=+1$ or $-1$. The right face stays at $0.92$. Its pressure
still contributes to momentum.

## Geometry, trace and force

At each evaluation use the body pose at that stage. For face position
$b(t)$, a reflected donor has

$$
 x'_j=2b-x_j,\qquad v'_j=2w-v_j,\qquad w=\dot b.
$$

The velocity follows by differentiating the image trajectory. The
spatial derivative in the fit still keeps the source fixed. The missing
velocity-gradient term uses $2w-v_j-v_i$. This vanishes under uniform
translation with the wall. The [other reflected sums](crk-reflected-live.md#the-one-model-change)
retain their original scalar data and support rules. The face is analytic.
The missing particle contributions are discrete, with no extra pressure
pair, solid mass or image evolution.

Let $n_b$ point out of the gas, with $n_L=-1$ and $n_R=+1$. Let
$z_{ib}$ be the existing nonnegative projected force shares summing
to one on each face. The pressure and density trace retain the common
face profile. The existing one-sided Riemann solve uses normal approach

$$
 a_b=n_b\sum_i z_{ib}(v_i-w_b),\quad
 F_{ib}=-n_b z_{ib}p_b^*,\quad R_b=-\sum_i F_{ib}=n_bp_b^* .
$$

Here $F$ acts on the gas and $R$ on the wall, both per unit area.
Initially $a_L=w$, so pushing compresses the gas. Withdrawing leaves
the force directed into the gas while reversing the sign of its power.
This distinguishes the rarefaction from a tensile pull.

## The work that must survive acceptance

The instantaneous predictor uses $m_i\dot u_i=\sum_b F_{ib}(w_b-v_i)$
for the wall contribution. On an accepted step with weights $\beta_s$
define the wall impulse and work

$$
 J_i=\Delta t\sum_{s,b}\beta_s F_{ib}^{(s)},\qquad
 Q_i=\Delta t\sum_{s,b}\beta_s w_b^{(s)}F_{ib}^{(s)}.
$$

Let $K_i$ be the impulse from other forces. With
$\bar v_i=(v_i^n+v_i^{n+1})/2$, the kinetic change is
$\bar v_i(J_i+K_i)$. The existing compatible gas-pair work accounts
for $K_i$. The wall must therefore contribute

$$
 m_i\Delta u_i\big|_{\rm wall}=Q_i-\bar v_i J_i.
$$

Using only the wall kick to form the average would leave an error
$J_iK_i/(2m_i)$. Adding a common velocity $D$ to wall and gas adds
$D J_i$ to both terms and leaves the thermal change invariant.
[Maple 107](../../maple/107_crk_piston_work.mpl) checks both identities.
This extends the compatible pair argument in
[Frontiere, Raskin and Owen, §3.3](https://arxiv.org/pdf/1605.00725#page=11).
[Spheral's thermal energy policy](https://github.com/LLNL/spheral/blob/116c71f2ea559d569456ba694194e5a6de3c75f7/src/Hydro/SpecificThermalEnergyPolicy.cc#L116-L141)
also uses half-step velocities. The prescribed endpoint power here is
specific to this formulation.

The solver retains one extra specific power per gas row in the current
attempt's `PairWork`. The same formula applies after a gas-pair replay.
The registered midpoint weights are $(0,1)$, so the last stage reaction
is the weighted reaction and the accepted gas budgets are

$$
 \Delta E=-\Delta t\,w R_L,\qquad
 \Delta P=-\Delta t\,(R_L+R_R).
$$

The stage search stores the midpoint face. The trajectory probe instead
records the accepted pose plus the body's local endpoint. Comparing a
midpoint search coordinate with the accepted gas would displace the
apparent piston by half a step.

## Independent wave states

For the push let $D_s$ denote the shock speed. Conservation of mass
and momentum in the shock frame gives
$\rho_* = \rho_0 D_s/(D_s-w)$ and $p_*=p_0+\rho_0 D_s w$.
Substituting into the enthalpy jump gives
$D_s^2-(\gamma+1)wD_s/2-c_0^2=0$ with
$c_0^2=\gamma p_0/\rho_0$. Take the positive root.
For withdrawal, the simple wave keeps $v-2c/(\gamma-1)$ constant.
Thus $c_*=c_0+(\gamma-1)w/2$ and the isentropic state has
$p_*/p_0=(c_*/c_0)^7$ and $\rho_*/\rho_0=(c_*/c_0)^5$.
The fan spans speeds $w+c_*$ through $c_0$. Its half-pressure point
travels at $c_m+2(c_m-c_0)/(\gamma-1)$ with
$c_m/c_0=[(1+p_*/p_0)/2]^{1/7}$. Both waves stay clear of the fixed end.

| Motion | Exact pressure | Exact density | Signed work at 0.6 |
|---|---:|---:|---:|
| Push | 2.92664991614 | 2.07915619759 | 1.75598994969 |
| Withdraw | 0.27358627217 | 0.39620915043 | −0.164151763303 |

The nominal $H/\Delta x=4$ B7 count $S=1-2^{-21}$ multiplies the
first summation density and pressure equally. Sound speed is unchanged
and the initial star pressure scales by $S$. The first density rate at
$\Delta x=0.005$ is $\pm159.732858905232$ on this lattice. The actual
Owen interpolation shifts $H$ slightly. The solver test evaluates
the [fixed-basis derivative](crk-reflected-live.md#independent-moving-check)
at the representable supports, including the moving image velocity.

## What the controls establish

Run `bash maple/verify_scripts.sh 107_crk_piston_work`. Follow
“Reproducing the piston comparison” in the paired solver's
`docs/crk-analytic-wall-model.md`. The [archive report](../../scripts/report_crk_piston.py)
checks the gas roster and dense midpoint history. It reconstructs EOS
pressure, measures the rightmost row past the half-pressure threshold,
and uses the registered plateau band. Its median averages the central
two values for an even count. The nominal budget starts at the prescribed
initial state. The first-saved budget omits the first step from both
sides and tests closure against measured transfer. Sampled runs have
no exported wall reaction.

The [CUDA controls](../../results/crk-piston-20261222/README.md) separate
conservation from pressure accuracy. Both directions close against
measured work to rounding accuracy. Compared with the exact waves,
the reflected push adds slightly too much energy and the withdrawal
removes too much. Both errors decrease on refinement. Halving the CFL
alone barely changes them. The sampled control has a smaller work error
on the push and a larger one on withdrawal.

For a fixed CFL the push reaches its smallest gap after about 1.30
initial cell crossings at both resolutions. Halving $\Delta x$ halves
the minimum physical gap and its time while leaving the gap near
$0.02475\,\Delta x$. The closest reconstructed midpoint is even nearer.
The first gas row rebounds and stays farther from the piston through
the end of these runs. Withdrawal can place 96% of the traction on one
row. Local entropy decreases occur despite positive gas states. These
are limits on extrapolation to stronger shocks, different timesteps or
other geometries. No force cap or interior correction was introduced.
