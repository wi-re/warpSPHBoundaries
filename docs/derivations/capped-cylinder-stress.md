# Constant surface stress on a finite cylinder

Write $q$ for position relative to the query, with the cylinder axis at
$(d,0)$ in the transverse plane. Let $n$ be the physical outward normal and
let $\sigma$ be a constant Cartesian stress. With traction $\sigma n$, the
force is $\sigma\int n\,dA$. The existing side and cap normal moments give
that integral. The torque about the query also needs

$$
T_{ab}=\int q_a n_b\,dA,\qquad
\tau=\sum_b T_{\cdot b}\times\sigma_{\cdot b}.
$$

Use the force to translate the torque from the query to the body centre.
Normalized $T$ scales by the cube of the physical support radius. Under a
change of orthonormal frame $Q$, the tensor transforms as $QTQ^{\mathsf T}$.

## Sparse side and cap moments

On the cylindrical side, $q=(d+R\cos\phi,R\sin\phi,z)$ and
$n=(\cos\phi,\sin\phi,0)$. Reflection in $y$ leaves only

$$
q_xn_x=(d+R\cos\phi)\cos\phi,\qquad
q_yn_y=R\sin^2\phi,\qquad
q_zn_x=z\cos\phi.
$$

Each cap at height $c$ has normal $\eta e_z$, where $\eta=-1$ for the lower
cap and $\eta=1$ for the upper cap. Its only entries are $\eta\int x\,dA$
and $\eta c\int dA$ in the $xz$ and $zz$ positions. The existing signed
first moments of the flat footprint supply them.

## Shared lateral endpoint evaluation

Use the half-angle measured from the side nearest the query. Set
$p=\sin^2t$, $\cos\phi=2p-1$, $A=1-(R-d)^2$, and $S=4Rd$. The support
height is $\sqrt{A-Sp}$. On a positive axial band $[l,h]$, the angular
limit at height $z$ is $t_z=\arcsin\sqrt{\min(1,\max(0,(A-z^2)/S))}$.
For $j=0,1,2$, the radial and elementary primitives are

$$
J_j(t)=\int_0^t \sin^{2j}v\sqrt{1-(S/A)\sin^2v}\,dv,\qquad
E_j(t)=\int_0^t \sin^{2j}v\,dv.
$$

Axial integration separates the flat slab from the sphere-limited strip.
Their thickness contraction, before multiplying by $4R$, is

$$
D_j=(h-l)E_j(t_h)+\sqrt A[J_j(t_l)-J_j(t_h)]-l[E_j(t_l)-E_j(t_h)].
$$

The side entries follow as

$$
T_{xx}=4R[(d-R)(2D_1-D_0)+2R(2D_2-D_1)],\qquad
T_{yy}=16R^2(D_1-D_2).
$$

For $T_{zx}$ integrate $z$ over the axial strip using $(z_+^2-z_-^2)/2$.
In the flat part its value is $(h^2-l^2)/2$. In the sphere-limited part it
is $(A-l^2-Sp)/2$. Multiplication by $2p-1$ then uses the same elementary
moments through degree two. Reflect the negative axial band into the
positive one, adding its $xx$ and $yy$ and subtracting its $zx$. In a
full-ring band the two diagonal entries are $\pi R^2(h-l)$ and the axial
entry vanishes exactly.

The existing side chart uses a full-ring elliptic parameter $S/A$ or
rescales the partial arc to parameter $A/S$. Its Carlson coefficient pass
needs one extra fixed coefficient for the $\sin^4$ square-root moment.
This uses the third even moment of the inverse-square-root weight from
the same duplication. A second coefficient pass with unit radial factor
gives both elementary moments directly, including the small-angle limit
where subtracting $s^3\cos t$ from $3E_1$ would lose accuracy. At $S=A$
the square-root moments reduce to $\sin^{2j+1}t/(2j+1)$.

## Verification and measurement

The implementation shares the existing [capped surface endpoints](../../experimental/cylinder_moments/capped_surface.py).
Repository checks found no capped-cylinder lever-by-normal evaluator in
warpSPHCore, warpSPH or warpSPHPlotting. The solver's force and torque
assembly remains separate from these analytic moments.

The [Maple reference](../../maple/capped_cylinder_stress.mpl) uses Legendre
$F/E$ with a trigonometric moment recurrence for the curved side, elementary
integration for the slab, and query-polar rings for the cap. The controls
include a complete surface with $T=VI$, a clipped half-cylinder with exact
$T_{zx}=\mp\pi/8$, a coaxial rotationally invariant tensor, support tangency,
and narrow and nearly planar interactions. The stress contraction uses a
symmetric stress with all components active. The worst FP32 signal-relative
conditioning control was the side $yy$ response near the axial tip, where
the reference is $5.27\times10^{-9}$. The CUDA absolute residual there was
$6.09\times10^{-12}$.

~~~sh
mkdir -p results/capped-cylinder-stress
bash maple/verify_scripts.sh capped_cylinder_stress > results/capped-cylinder-stress/maple.log
for precision in float32 float64; do
    warpSPHCore_PRECISION=$precision python experimental/check_capped_cylinder_stress.py --device cpu --bench
    warpSPHCore_PRECISION=$precision python experimental/check_capped_cylinder_stress.py --device cuda:0 --bench
done
~~~

Use `--fields` in place of `--bench` to export the seven stress tensor
components on the shared $49\times105$ meridional surface grid. This writes
`field.npz` beside the device and precision's `controls.csv`.

At 1,048,576 interactions on the RTX PRO 6000 Blackwell, the side triplet
took 0.529/30.881 ms (FP32/FP64), giving 1980.42/33.96 million interactions
per second. The cap pair took 0.026/1.191 ms, giving 40743.65/880.49 million
interactions per second. Each interaction writes three side components or
two cap components. They are combined-request rates. The side used 70/126
registers per thread (50%/33.3% theoretical occupancy). The cap used 40/66
registers (100%/50%). Both report zero local/spill bytes and zero global
scratch. The capture reports theoretical occupancy and offline assembler
spill counts. The single-thread CPU wall latencies at 8,192 interactions
were 33.56/74.18 ms for the side triplet and 0.472/0.923 ms for the cap
pair (FP32/FP64).
