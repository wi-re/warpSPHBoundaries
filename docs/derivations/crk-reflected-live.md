# Reflected gas in the stationary 1D CRK experiment

The user approved this comparison on 22 December 2026 for flat 1D
walls. The registered `closedBox` and `shockReflection` cases accept
`wallRepresentation=reflected` on the paired experimental branches.
The default remains `sampled`. The `intervals` reference still uses a
[homogeneous solid](crk-continuation.md). All three use the same
initial gas cells.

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
