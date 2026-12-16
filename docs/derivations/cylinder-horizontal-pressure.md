# Horizontal pressure cuts and axial Hessian components

At height $c$ the support plane has a disk footprint of radius
$\sqrt{1-c^2}$. Its intersection with an offset cylinder is evaluated
with the same cap geometry and centered Carlson moments as a physical
end cap. All coordinates are in support units, and positive $X$ points
toward the cylinder axis. For a moving pressure plane within the
finite cylinder, the two nonzero possible components of the
gradient-weighted trace are

$$
C_X[K_1](c)=\int_{\mathrm{cap}(c)} X K_1\,d\widehat A,
\qquad
C_z[K_1](c)=c\int_{\mathrm{cap}(c)} K_1\,d\widehat A.
$$

The physical trace scales as $h^{-2}$. The moving-region derivative
supplies the separate factor $1/|\nabla p|$. The $Y$ component vanishes
by reflection. The moving-pressure calls admit the signed closed
interval $c_-\le c\le c_+$ of a positive-length solid. At a coincident
cap the returned area is the inward one-sided limit. The outward
limit is zero, so the moving-region derivative can have a jump there.
The Hessian flux uses the actual raw cap areas, including both
endpoints.

The compact radial tail of $K_1=-W'/r$ on each layer is $W(r)$.
Consequently $C_z[K_1]$ reuses the ordinary cap layer with its
polynomial tail replaced by the kernel layer. The $X$ component uses
the [cap's transverse first moment](capped-cylinder-bulk.md#odd-axial-moments):

$$
C_X[K_1](c)=16R^2d\int_0^\psi \sin^2t\cos^2t\,
             \frac{-W'(r(t))}{r(t)}\,dt.
$$

The centered polynomial uses $-W'(r)$ while the existing Carlson
contraction supplies the factor $1/r$. At the zero-radius transverse
endpoint the angular factor vanishes. Both $C_X[W]$ requests, the
physical surface weight and the mixed bulk gradient, use the same
function. The radius interval is formed as a difference of squares
divided by the sum of the endpoint radii.

For a constant spatial test on the closed solid, the Hessian component
$H_{iz}=\int \partial_i\partial_z W\,d\widehat V$ is the oriented
cap flux of $\partial_i W=-\xi_iK_1$. Thus

$$
H_{Xz}=C_X[K_1](c_-)-C_X[K_1](c_+),\qquad
H_{zz}=C_z[K_1](c_-)-C_z[K_1](c_+).
$$

The side has zero axial normal. Equal and opposite cap heights cancel
in $H_{Xz}$ and give twice the lower contribution in $H_{zz}$. Both
physical components scale as $h^{-2}$. This construction gives the two
axial components even when the transverse gradient of the volume
remains open.

Maple integrates $K_1$ from each global polynomial piece in radial bands,
using the independent Legendre cap reference for $Z$ and the transverse
polar first moment for $X$. The full-footprint Wendland2 slice at
$c=1/2$ independently gives $C_X=0$ and $C_z=2\pi c W(c)=63/32$.
The corresponding symmetric slab has $H_{zz}=-63/16$. The offset
partial disk checks both nonzero traces and their axial reflection.
[Maple checks](../../maple/cylinder_horizontal_pressure.mpl)

The measured chart has 5,145 normalized geometries per kernel and
term. All CPU and CUDA outputs were finite in both precisions. The
plane at $c=1/2$ with bounds $[-1/4,1/4]$ returned exact zero on both
devices. The table lists the largest absolute CUDA error across the
independent probes and the seven-kernel throughput range at
1,048,576 CUDA interactions.

| Request | FP32 error | FP64 error | FP32 M/s | FP64 M/s |
| --- | ---: | ---: | ---: | ---: |
| Pressure X | $5.52\times10^{-6}$ | $1.33\times10^{-14}$ | 170–634 | 5.69–20.8 |
| Pressure z | $7.99\times10^{-6}$ | $2.29\times10^{-14}$ | 260–996 | 8.27–29.8 |
| Hessian Xz | $5.52\times10^{-6}$ | $1.33\times10^{-14}$ | 86.6–327 | 2.92–10.3 |
| Hessian zz | $1.60\times10^{-5}$ | $2.29\times10^{-14}$ | 132–509 | 4.24–14.9 |

CUDA also measured 4,096 and 65,536 interactions with separate event
and wall times. At 4,096 interactions the FP64 runs dip below one
million/s, where launch latency and the low occupancy of the Carlson
contractions dominate. At 256 threads/block, the entries each have a
theoretical occupancy of 16.7%. Offline assembly reported no FP32
spills, and reported 48–584 B FP64 spill loads and 32–592 B spill
stores per thread across the four entries. There is no global scratch.
Achieved occupancy and executed local-memory traffic remain unmeasured.

Run `python experimental/check_cylinder_horizontal_pressure.py --reference`
and use the same driver with `--device cpu` and `--device cuda:0`
in each Core precision. Add `--hessian` to each command for the
signed cap-difference outputs. These are standalone normalized
controls. Solver qualification remains open.
[Pressure-plane results](../../results/cylinder-horizontal-pressure/) · [Hessian results](../../results/capped-cylinder-hessian/)
