# Gas-side traces on a reflected shock

Which gas state should enter a wall Riemann solve? A linear reproducing
fit can extrapolate the opposite normal motion to **every** contributing
particle. In the registered Mach 2 reflection control this occurs during
withdrawal at the left face and compression at the right. Pressure and
density stay positive in these exports. A positivity check would miss
the change of wave branch.

This diagnostic evaluates the hypothetical endpoint state on exported
**sampled-wall** trajectories. It never feeds the result back into the
solver. The velocity of a physical impermeable interface is prescribed.
The reconstructed velocity here is the incoming gas velocity, before
applying that constraint.

## Reconstructing an exported state

Use `shockReflection` at its registered 400 rows, of which 368 are gas.
The two faces have positions $b=\pm0.92$ and gas outward normals
$n=\pm1$. At a saved time use each exported support $H_i$ in the B7
kernel. The volume estimate uses all sampled rows as in the CRK gather.
Only gas rows whose support contains $b$ contribute to its scatter fit.

$$
 V_i^{-1}=\sum_{j\;\mathrm{all}}W(x_i-x_j,H_i),\quad
 d_i=n(b-x_i),\quad
 \omega_i=V_i W(b-x_i,H_i),\quad
 m_k=\sum_{i\;\mathrm{gas}}\omega_i d_i^k.
$$

The two candidate weights are

$$
 \theta_i=\omega_i/m_0,\qquad
 \psi_i=\omega_i(m_2-m_1 d_i)/(m_0m_2-m_1^2).
$$

Apply each to pressure $p_i=(\gamma-1)\rho_i u_i$, density and
approach speed $a_i=nv_i$ at these stationary faces. Here $u_i$ is
specific internal energy and $\gamma=7/5$. A positive $a$ selects
compression and a negative $a$ selects recession. The mean with
$\theta_i$ lies within the range of the contributors. The signed
linear weights reproduce constants and the endpoint coordinate.
With just two contributing rows the linear estimate is
$(d_2 a_1-d_1 a_2)/(d_2-d_1)$, independent of positive volume and
profile weights. Changing those weights cannot remove that reversal
while retaining both reproduction conditions and the same two donors.

[Maple 81](../../maple/81_crk_reflection_trace.mpl) uses exact binary
ratios for the saved data and the wall position rounded to the archive
precision. It checks both reproduction identities and the two-row
formula, and records $\sum |\psi_i|$ and the dimensionless relative
Schur complement $(m_0m_2-m_1^2)/(m_0m_2+m_1^2)$ for conditioning.
A singular fit fails the check.

## Observed motion

| Face and approximate time | CUDA precision | Donor speeds along $n$ | Mean | Linear |
| --- | --- | ---: | ---: | ---: |
| Left, 0.01027 | FP32 | −0.82540 to −0.41249 | −0.41961 | +0.22508 |
| Left, 0.01027 | FP64 | −0.82541 to −0.41249 | −0.41961 | +0.22510 |
| Right, 0.30026 | FP32 | +0.05516 to +1.17592 | +0.08377 | −0.18335 |
| Right, 0.30026 | FP64 | +0.05505 to +1.17552 | +0.08365 | −0.18318 |

The dense FP32 trajectory has one frame for each of 1,059 accepted steps
through time 0.320052. Both faces had full-rank fits throughout. The
right trace opposed every donor for 78 consecutive steps from 0.280035
through 0.304796. The first deviations were very small. At 0.303482
the three donors approached at 0.3091 to 1.3567, the mean was +0.3697
and the linear trace was −0.2935. The inviscid shock arrival is
0.304256. A broadened numerical shock reaches the stencil earlier.
These observations concern the reconstruction, without presuming that
either estimate supplies the exact physical incident state.

On the left, 54 exports had only two donors. The largest absolute weight
sum was 4.1645. The [continuous half-line bound](crk-endpoint-trace.md)
does not apply to this discrete stencil. The lowest signed pressure and
density over both faces were 0.31223 and 0.86268 in case units.

## Reproduction and limits

Use the [sampled control settings and videos](../../results/crk-cuda-20261221/README.md).
From this checkout set `trajectory` to a single trajectory file and run
the following in the matching Warp environment. Use a separate output
directory for each run.

```sh
out=results/crk-trace-check
mkdir -p "$out"
python scripts/export_crk_reflection.py "$trajectory" > "$out/inputs.json"
CRK_REFLECTION="$out/inputs.json" bash maple/verify_scripts.sh 81_crk_reflection_trace > "$out/maple.log"
python scripts/check_crk_reflection.py "$trajectory" "$out/maple.log"
```

The [exporter](../../scripts/export_crk_reflection.py) checks the case
layout. The [comparison](../../scripts/check_crk_reflection.py) uses
Core's public `computeCRKFactors` with a distinct reference population,
`FluidToFluid` moments and `TrueAllToToAll` reference volumes. It uses
`warpOperation` for raw and corrected interpolation and warpSPH's
ideal-gas EOS. The two query rows are evaluation locations only.
The diagnostic reports errors against Maple on every frame, including
absolute approach errors near zero. It re-evaluates the gather for
interpolation because the public factors call does not return its
reference volumes. The repeated gather, grid construction and offline
reads do not establish a reusable solver path or graph eligibility.

Across 2,118 dense CUDA FP32 face evaluations, the maximum absolute
linear velocity error against Maple was $1.74\times10^{-5}$ or less.
The largest relative linear pressure error was $1.09\times10^{-4}$.
For the 86 CUDA FP64 face evaluations through 0.42 those errors were
below $4\times10^{-16}$ and $2.5\times10^{-14}$ respectively.
[Detailed comparison](../../results/crk-traces-20261221/README.md)

A nonnegative mean preserves the sign of unanimous incident motion.
It loses linear endpoint reproduction. Keep the choice of incoming gas
state separate from conservative traction distribution, the
[volume and density problem](crk-volume-balance.md), and accepted work.

## Which velocity does the wall pressure work against?

Let $n$ point out of the gas. At a single face with prescribed velocity
$w$ put $a_i=(v_i-w)\cdot n$. Write $a_r=\sum r_i a_i$ for the
approach used by the wall Riemann solve, $p_r$ for its incoming
pressure and $J=p^*-p_r$ for the pressure increment. Distribute this
increment with weights $t_i$ summing to one. Its force on the gas is
$-A J t_i n$, with the opposite total on the wall. The **mechanical
power removed per unit area** from the combined gas and wall by this
increment alone is

$$
 D=J\sum_i t_i a_i=J a_t .
$$

This is distinct from the work of the base pressure, which can be
reversible. In the sign convention of the [existing wall solve](../../../warpSPH/src/warpSPH/modules/compressibleWall/wall.py),
$J$ has the sign of $a_r$ for positive incident pressure and density.
For compression, setting $c^2=\gamma p_r/\rho_r$ and
$z=(\gamma+1)a_r/(4c)$ yields $J=\rho_r c a_r(z+\sqrt{1+z^2})$
by inverting the shock jump relation. For recession the pressure
ratio is $[\max(0,1+(\gamma-1)a_r/(2c))]^{2\gamma/(\gamma-1)}$.
Maple 81 uses these expressions at $\gamma=7/5$. The solver uses
the positive root of a quadratic in the pressure jump for compression.

For fixed normalized linear weights, **matching the two traces is
necessary and sufficient for nonnegative incremental dissipation for
every incident velocity**. If $r=t$, then $D=J a_r\ge0$. Otherwise
the normalized rows are linearly independent. There exists a velocity
vector mapping to $(a_r,a_t)=(1,-1)$, which makes $D<0$. This argument
allows signed weights. A separate requirement, preservation of the
sign of every unanimous set of incoming velocities, forces nonnegative
weights. A negative coefficient can reverse the sign by increasing
its donor speed. Thus a signed matched pair can pass the power check
and still reverse the physical branch.

At the right face of the dense control at $t=0.3037745059$, the
positive mean gives $p_r=4.82478$, $p^*=6.64677$ and
$a_\theta=0.36550$. The linear velocity is $a_\psi=-0.28427$.
For that **same pressure solve** the signed distribution gives
$D=-0.51793$ and the matched positive one gives $D=+0.66593$ in
case power per area. Both have identical total impulse. Using the
signed reconstruction throughout instead gives $p^*=3.58773$ and
nonnegative incremental dissipation, but selects the recession branch.
[Archived comparisons](../../results/crk-weak-20261221/README.md)

An algebraic option is to distribute the base pressure using the
reversible pressure operator's trace and the increment using the
weights that measured its approach. Both distributions must preserve
the resultant and the required moment of traction. At zero relative
velocity the increment vanishes, so it cannot repair a static error.
The reversible part must still have its own work balance. The proof
does not imply positivity of each particle's heat or a fully discrete
entropy inequality. In an accepted step the velocity conjugate to the
impulse is the average of the pre- and post-step velocities, which
need not equal a stage trace. For an isolated frozen wall impulse
$-A\Delta t\,J t_i n$ at a prescribed constant wall velocity,
the relative kinetic energy removed per area is exactly

$$
 \Delta t\,J a_t^n
 -\tfrac12 A (\Delta t\,J)^2\sum_i t_i^2/m_i .
$$

The second term follows by expanding each kinetic energy. Other
impulses introduce cross terms. This expression is not a timestep
criterion for the live multi-stage solver. The existing accepted
work identity uses the complete increment. No alternate flux was
fed back into the sampled run.

## Can the reversible and incremental distributions differ?

Let $b_i$ and $t_i$ be fixed unit-sum distributions for the base
pressure and increment. The inward row load per unit area is

$$
 L_i=p_r b_i+(p^*-p_r)t_i.
$$

If each row must see nonnegative contact pressure throughout the
Riemann range, the vacuum limit $p^*\to0$ forces $b_i\ge t_i$ for
every $i$. Since the two sums agree, $b=t$. Compression then requires
nonnegative entries. Conversely $b=t\ge0$ gives $L_i=p^*t_i\ge0$.
Together with the incremental power result, this selects **one common
nonnegative distribution** for approach and both force terms under
these assumptions. The gas pressure and density estimates still have
their own accuracy and admissibility requirements.

Distinct distributions remain an algebraic possibility if one admits
a separate internal redistribution with zero resultant and accounts
for its work. At vacuum that redistribution is $p_r(b_i-t_i)$. Any
nonzero such term necessarily pulls some rows toward the wall. It
cannot be treated as ordinary repulsive contact pressure. Likewise,
velocity-dependent weights are outside the fixed-linear-trace proof.
The [moving-stencil comparison](crk-shock-weights.md) measures what
the positivity requirement costs at constant pressure.
