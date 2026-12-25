# Pressure continuity when support crosses a wall

A geometric contribution can enter or leave a compact support without
any change of gas law. The limiting contribution must vanish, including
its effect on denominators, the distribution of the wall load and work.
Uniform pressure, exact force balance and containment are separate tests.

## Which switches matter in the reflected experiment?

The reflected warpSPH stage uses the same ideal-gas EOS, gas pressure
pairs and compatible work procedure for all real gas rows. Its `walls`
volume clamp applies to **every** gas row when the continuation exists.
The minimum of the trial support and the mass-gather bound can have
a kink. It does not switch formulas on entering a wall band. A matched
wall-free control needs the same clamp policy.

The outer B7 piece vanishes as $(1-r/H)^6$ and its spatial derivative
as $(1-r/H)^5$ at fixed $H>0$. The [reflected sums](crk-reflected-live.md)
therefore have continuous support limits provided that the list covers
all required sources, denominators stay positive and the fit stays
well conditioned and of fixed rank. A list rebuild should change no
physical value beyond rounding. A loss of rank or coverage falls outside
this argument. In [two dimensions](crk-planar-live.md) the analytic
wall gradient tends to zero as the overlapping arc or edge shrinks.
With bounded pressure and positive density bounded away from zero,
the corresponding traction vanishes. A centre passing through the
surface is a separate event. The [signed 2D maps](crk-planar-live.md#signed-contact-and-search-coverage)
retain the image contributions across zero gap, so a crossing is a
containment measurement independent of numerical validity. The 1D
face projection below has a different eligibility condition.

## A finite jump in the 1D wall shares

The 1D `compressibleWall/crkTraction.py` uses a separate
[unit-pressure demand](crk-shock-weights.md) $d_i$ made from the
real gas pairs with the image-completed fit. For a gas-side gap $s_i$
the face can allocate force to $I=\{i:0\le s_i<H_i\}$. Its normalized
shares solve

$$
 b_i=[d_i-\tau]_+ \quad(i\in I),\qquad
 b_i=0\quad(i\notin I),\qquad \sum_i b_i=1 .
$$

For fixed eligibility the projection is continuous even when a share
becomes zero. At $s_k=H_k$, however, $d_k$ is determined by real
neighbours. It need not vanish with the wall kernel. Compute $\tau_0$
without row $k$ and suppose other donors still cover the face. If
$d_k\le\tau_0$, admitting it leaves the solution unchanged. Otherwise
the threshold increases to $\tau_1\in(\tau_0,d_k)$ and the limiting
inside share $b_k=d_k-\tau_1$ is positive. Each old share decreases
or stays fixed. The total variation between the two normalized
distributions is exactly $b_k$. If the same $m$ other rows carry
positive shares on both sides, then $b_k=m(d_k-\tau_0)/(m+1)$.

Thus a particle can lose a finite force at the instant its support
ceases to touch the endpoint. The projection also determines the
velocity used for the Riemann approach. Writing $u_i$ for the wall-frame
normal velocity and $\delta_i=b_i^{\rm out}-b_i^{\rm in}$ for the other
rows, the inside-minus-outside change of approach is
$\sum_{i\ne k}\delta_i(u_k-u_i)$. It vanishes for common normal velocity.
The separately kernel-weighted incident density and pressure have smooth
zero limits for individual donors with a positive normalization. A jump
in allocation therefore need not produce a matching jump in the body
reaction. A small global work residual alone cannot establish continuity.

## Test on registered trajectories

[Export the brackets](../../scripts/export_crk_reflected_loads.py)
from the archived dense CUDA FP64 runs. The earliest reconstructed RHS
is the midpoint of the second accepted step. The previous accepted
position and velocity give the midpoint position. The accepted support
comes from the last RHS. A constant-velocity face is halfway between
its accepted poses. The exporter keeps consecutive midpoints whose
eligibility differs. This cannot detect two crossings between samples.

[Maple 123](../../maple/123_crk_face_crossings.mpl) first reconstructs
the normalized shares at **both** recorded ends from the independent
[B7 fit and real-pair pressures](../../maple/crk_reflected_basis.mpl).
It compares them with $-m_i a_i^{wall}/R_b$ using the signed measured
reaction $R_b$. Across six runs the maximum absolute discrepancy was
$5.19\times10^{-14}$ or less. It then interpolates the two sets of
positions, faces and retained supports on a straight segment. The
zero of $H_k-s_k$ lies at an exact rational fraction of that segment.
At the crossing it recomputes the common demands once and evaluates
the two limiting projections. No pressure, acceleration or reaction
is interpolated. These are conditional operator limits on observed
brackets. The intermediate geometry is neither a saved stage nor a
new step of the adaptive solver.

| Registered case | Largest share jump | Half CFL | Particle and transition at both settings |
| --- | ---: | ---: | --- |
| Shock reflection | 4.802% | 4.834% | 365 leaving right face |
| Piston push | 1.477% | 1.484% | 5 entering left face |
| Piston withdrawal | 1.846% | 1.858% | 2 entering left face |

At the baseline shock crossing, the recorded share went from 5.128%
to zero between steps 910 and 911. The total reaction magnitude went
from 1.274831 to 1.275629. The **4.802%** limit isolates eligibility
at common inputs. The difference of the two saved shares also includes
changing gas data. The half-CFL check supports a persistent spatial
discontinuity. These results do not attribute the shock overshoot or
2D penetration to that discontinuity.

## Consequence for a single gas law

Any future boundary trace should give a departing donor zero limiting
weight and continuous redistribution, including the incident velocity
and work. A gas-region flag would introduce a second transition to
qualify. No such flag or force correction was added.

The separate `codex/crk-fluid-consistency` note
`docs/crk-uniform-pressure.md` derives a single fixed-mass example.
Normalized kernel shapes $\phi_i=w_i/\sum_j w_j$ define both the moving
gas volumes and the wall trace. At fixed supports the pressure force is
$\int_\Omega(p_h-P_i)\nabla w_i/\sum_j w_j\,dx$ with
$p_h=\sum_i P_i\phi_i$. Constant pressure cancels pointwise and the body
receives $p_h n$ with $n$ pointing out of the gas. The wall power must
include the motion of the domain. [Maple 124](../../maple/124_crk_partition_work.mpl)
checks the differential algebra for three arbitrary symbolic weights.
It does not evaluate spatial integrals. The required overlapping-kernel
integrals, adaptive-support terms and shock closure remain unresolved.
No such gas model was used for the trajectory checks.

## Reproduce

Use a dense FP64 reflected run from the registered shock or piston
comparison with input ordering and one load record per accepted step.

```bash
d="$PWD/results/crk-switch-20261225"
mkdir -p "$d"
python scripts/export_crk_reflected_loads.py --donor-changes \
    results/crk-reflected-20261222/dense-shockReflection-float64-0.42 "$d/shock.json"
CRK_CROSSINGS="$d/shock.json" bash maple/verify_scripts.sh \
    123_crk_face_crossings 124_crk_partition_work
```

[Measurement files and six-run commands](../../results/crk-switch-20261225/README.md)
