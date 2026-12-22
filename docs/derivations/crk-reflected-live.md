# Reflected gas in the stationary 1D CRK experiment

The user approved this comparison on 22 December 2026 for flat 1D
walls. The registered `closedBox` and `shockReflection` cases accept
`wallRepresentation=reflected` on the paired experimental branches.
The default remains `sampled`. The `intervals` reference still uses a
[homogeneous solid](crk-continuation.md). All three use the same
initial gas cells. The [translating piston](crk-piston.md) extends
the same construction to prescribed motion and signed external work.

## The one model change

Replace the homogeneous continuation by the [planar image measure](crk-reflected-geometry.md)
of the current gas. The two stationary directed intervals still set
the analytic face locations and depth. Each gas donor supplies its own
mass, source support, volume and reflected normal velocity. There is no
new particle roster or pressure pair with an image. This is a discrete
continuation at an analytic wall. It is important to distinguish this
combination from exact integration of a continuous solid.

For gas query $i$ and wall $b$, take $r_{ij}=(x_i-b)+(x_j-b)$.
The missing terms for an image of $j$ on the solid side are

| Stage | Addition |
|---|---|
| Owen at trial $H_i$ | $H_i W(r_{ij},H_i)$ and $H_i^2 \lvert W'(r_{ij},H_i)\rvert$ |
| Mass bound at updated $H_i$ | $m_j W(r_{ij},H_i)$ |
| Inverse volume at retained $H_i$ | $W(r_{ij},H_i)$ |
| Scatter moments, $k=0,1,2$ | $V_j r_{ij}^k W(r_{ij},H_j)$ and the full fixed-source query derivative |
| Legacy density numerator and denominator | $m_j V_j W^R_{ij}$ and $V_j^2 W^R_{ij}$ |
| Difference velocity gradient | $(-v_j-v_i)V_j \partial_i W^R_{ij}$ |

Here $W^R_{ij}=A_i(1+B_i r_{ij})W(r_{ij},H_j)$ uses the completed
moments. The gas-only pair coefficients change with those inputs.
The [existing endpoint projection, Riemann pressure and work](crk-live.md)
are unchanged. The pressure trace retains its incident mean radius.
The clamp and count act before the fit. The fit precedes the EOS and
the velocity-gradient contribution to the existing limiter. The wall
reaction is computed once. Gas scalars reflect evenly and velocity
oddly as for a stationary free-slip plane.

The [published CRKSPH equations](https://arxiv.org/pdf/1605.00725#page=6)
supply the moment identities. [Spheral's planar boundary](https://github.com/LLNL/spheral/blob/116c71f2ea559d569456ba694194e5a6de3c75f7/src/Boundary/ReflectingBoundary.cc)
applies reflection to ghost fields and RK coefficients. Its
[CRK pair forces](https://github.com/LLNL/spheral/blob/116c71f2ea559d569456ba694194e5a6de3c75f7/src/CRKSPH/CRKSPH.cc)
differ from retaining the local endpoint force here. The combination
with the legacy density, one Owen iteration and analytic endpoint
projection is specific to this experiment.

## Independent moving check

[Export](../../scripts/export_crk_reflected_stage.py) the fourth
midpoint of the registered Mach-two case. The first donor's image
reaches the third query at the donor radius while missing its gather
radius. [Maple 105](../../maple/105_crk_reflected_rate.mpl) verifies
this strict inequality on the recorded coordinates. It reconstructs
all image positions directly. For each needed source $j$ it forms the
reciprocal volume from the full gather. For each query put $d=y-x_i$
at the original location and hold $p=(1,d)^T$ fixed. Define

$$
 M(t)=\sum_y V_j W(x_i+t-y,H_j)pp^T,\qquad
 M(0)c=(1,0)^T,\qquad M(0)c'=(0,1)^T-M'(0)c .
$$

The shape value and derivative are $V_j W p^T c$ and
$V_j(W' p^Tc+W p^Tc')$. Use them in the legacy ratio and
$\dot\rho_i=-\rho_i\sum_y(v_y-v_i)\partial_i\phi_y$.
Evaluate at exact binary positions, masses, velocities and retained
radii. This tests the conditional density and rate independently of
the solver's neighbour traversal and factored coefficient equations.
The stationary comparison with the actual sampled control checks
the retained radius separately.

```bash
set -eo pipefail
out=results/crk-reflected-20261222
mkdir -p "$out"
for device in cpu cuda:0; do
  for precision in float32 float64; do
    file="$out/rate-$device-$precision.json"
    python scripts/export_crk_reflected_stage.py --device "$device" --precision "$precision" "$file"
    CRK_RATE="$file" bash maple/verify_scripts.sh 105_crk_reflected_rate
  done
done
```

Use the matched warpSPH checkout in the Python path and the same
Warp environment as the [first-RHS comparison](crk-live.md). The
solver's `tests/test_crkIntervalWall.py` evaluates these identities
on the registered timestep sequence. No interpolation of the archived
trajectory is required.

## What improved at rest

For the initial lattice, images restore the same missing neighbours
as the undisplaced sampled gas extension. At $H/\Delta x=4$, the
[uniform count](crk-reflected-geometry.md) is $S=1-2^{-21}$. The
[fixed-radius calculation](crk-measure-transfer.md) gives an outward
residual per affected row of $(1-S)/3$ when the trace pressure is $S$
in units of the physical pressure. The moving implementation also
updates the support. Its first FP64 stage gives a peak force of
$1.58946\,10^{-7}$, against $0.00264395$ with the homogeneous solid.
The two-unit box peak speed falls from $0.0030101$ to $1.9667\,10^{-7}$.
This residual is measurable. Reflection does not prove exact rest,
hydrostatic balance or affine consistency on an arbitrary point set.

The Owen trial consumes the current gas grid or pair list. The mass,
volume and three scatter operations share Core's views of the **final**
pair list for this stage only. Each active source image contributes
one neighbour to the moment fit, including a self image when it lies
inside support. All six operations use existing fluxbridge interaction
rows. No reflected roster or second neighbour list is stored.

## Locating the shock maximum

For the [Mach-two control](crk-live.md), write
$c=\sqrt{1.4}$, $x_s=0.2$, $b=0.92$. The incident shock at speed
$2c$ leaves $(\rho_2,p_2,u_2)=(8/3,4.5,5c/4)$ behind it. Its
reflection leaves $(\rho_3,p_3,u_3)=(6,15,0)$. Mass conservation
gives the reflected speed magnitude $\rho_2 u_2/(\rho_3-\rho_2)=c$.
Before the rarefaction arrives, the material label initially at the
shock and the returning front meet when

$$
 x_s+u_2t_* = b-c(t_*-t_h),\qquad
 t_h=\frac{b-x_s}{2c},\qquad
 t_*=\frac{b-x_s+ct_h}{u_2+c}=0.405674\ldots,\quad x_*=0.8 .
$$

The initial spacing is uniform. It puts a mass ratio of $8/3$
between the last particle behind the shock and its neighbour ahead.
This is a material label in the discretization, not a second physical
jump in the exact post-shock gas. The [trajectory report](../../scripts/report_crk_live.py)
tracks the two masses, the exact front, the accepted distance to
either wall, the largest support in the column and the recorded
midpoint wall acceleration. It also searches directly loaded particles
separately. Reported times are accepted step ends.

At 400 and 800 cells the maximum is on the last heavy particle.
At the peak its offset from the exact front falls from 0.00416 to
0.00204. Its pressure rises slightly from 19.135 to 19.142. Halving
CFL at 400 cells gives 18.981 on the same particle. The largest
pressure among directly loaded rows is about 15.61 at either
resolution. The heavy particle stays beyond the largest support in
all saved states and has zero recorded wall acceleration. This rules
out a direct impulse on that particle at the measured peak. It does
not isolate the effects of earlier waves, dissipation or the gas
discretization.

Two diagnostics distinguish the height and extent of the error.
With $s/c_v=\log(p/\rho^\gamma)$ up to an additive constant,

$$
 \log(p/p_3)=\gamma\log(\rho/\rho_3)+(s-s_3)/c_v,\qquad
 E_+=\sum_i m_i\frac{(p_i-p_3)_+}{(\gamma-1)\rho_i}.
$$

At the coarse peak, the two logarithmic terms are 0.22472 and
0.01876. Most of the pressure ratio comes from density. $E_+$ is
the thermal energy above pressure 15 at the **measured** densities.
It is neither total energy drift nor an integral of the absolute
solution error. At the respective peak instants it falls from 0.03998
to 0.02014 on refinement. The maximum over the entire time window
falls less, from 0.05096 to 0.03318. Two resolutions do not establish
a convergence order.

See [measurements and reproduction](../../results/crk-reflected-20261222/README.md)
for the pressure, impulse, work, load concentration and cost comparisons.
Keep this combination opt-in. The large interior peak supplies no
direct justification for changing the endpoint pressure law.

## What would a cap on the largest load cost?

Freeze the two most concentrated midpoints of the FP64 shock. The
[exporter](../../scripts/export_crk_reflected_loads.py) obtains the
midpoint positions as $x_n+(t_{n+1}-t_n)v_n/2$. The registered gas
has $\dot x=v$. The integrator copies the last stage's retained support
to the accepted state. Its weights $(0,1)$ let us recover the last
stage's shares as $-n m_i\bar a_{i,w}/|P^*|$ with $n=\pm1$ the outward
normal. Reconstructing the time increment from successive saved clocks
can introduce roundoff. [Maple 106](../../maple/106_crk_reflected_loads.mpl)
uses these binary inputs, both image sets and the [fixed basis](../../maple/crk_reflected_basis.mpl)
above. If $G_{ij}=\partial_i\phi_j$ already includes $V_j$, then
the outward gas force at unit pressure on a unit area is

$$
 d_i=-n\sum_{j\ \mathrm{gas}}(V_iG_{ij}-V_jG_{ji}).
$$

The images enter the fit alone. The [simplex projection](crk-shock-weights.md)
$b_i=(d_i-\tau)_+$ on the incident rows reproduces the observed
shares within $6\,10^{-15}$. The projected weights include no
shock pressure factor. This calculation tests uniform-pressure balance
on the observed geometry, not the size of the actual shock acceleration.

For nonnegative shares $z$ summing to one, define $g_i=(\tau-d_i)_+$.
Since $d_i=b_i+\tau-g_i$ and $g_i b_i=0$,

$$
 \|d-z\|^2-\|d-b\|^2=\|z-b\|^2+2\sum_i g_i z_i .
$$

Here each face has three incident rows with shares $(s,1-s,0)$ in
decreasing order. For $1/2\le c<s$, a cap $z_i\le c$ forces a drop
$\delta=s-c$. The leading share at the optimum is $c$ since returning
any excess drop from a receiver to the leading row decreases the
objective. If $x$ goes to the inactive row with slack $g$, the excess
is $\delta^2+(\delta-x)^2+x^2+2gx$. The minimum occurs at
$x=(\delta-g)_+/2$ and equals $2\delta^2-(\delta-g)_+^2/2$.

The largest absolute row error is a separate objective. For tolerance
$t$ the intervals $[\max(0,d_i-t),\min(c,d_i+t)]$ must be nonempty
and their sum must contain one. These conditions suffice because any
intermediate total is attainable. Summing the lower limits gives
$t\ge\tau$. For ordered demands $d_{(1)}\le\cdots\le d_{(N)}$,
summing the upper limits requires
$kt\ge 1-(N-k)c-\sum_{j=1}^k d_{(j)}$ for every $1\le k\le N$,
and $Nc\ge1$. Together with $t\ge\max(0,-\min d_i,\max d_i-c)$
these give the exact optimum. At both events it is already attained
by the squared-error minimizer for the caps shown.

| Face | Largest share | Uncapped peak error | Best with 75% cap | Best with 50% cap |
|---|---:|---:|---:|---:|
| Left | 0.96347 | 0.01061 | 0.22408 | 0.47408 |
| Right | 0.93968 | 0.01273 | 0.20240 | 0.45240 |

The two peak shares occur at different times. A cap would sacrifice
uniform-pressure balance at both. This result concerns the existing
incident patch and unit-pressure gas operator. It says nothing about
a changed gas law or a larger patch. No cap was applied in the solver.

```bash
out=results/crk-reflected-20261222
python scripts/export_crk_reflected_loads.py "$out/dense-shockReflection-float64-0.42" "$out/cap.json"
CRK_CAP="$out/cap.json" bash maple/verify_scripts.sh 106_crk_reflected_loads
```
