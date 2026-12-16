# Finite-cylinder surface geometry and cap moments

Take support radius one. The cylinder axis passes through `(d, 0)` in
the transverse plane, and the two physical caps are at `z = c₋` and
`z = c₊`. Coordinates are relative to the query. The `X` axis points
from the query toward the cylinder axis and `Z` follows the cylinder
axis. The side and both caps have separate area, integrated normal,
and first-moment requests. Reflection in the XZ plane makes their
first Y moments and integrated Y normals zero. The side normal has
no axial component. Each cap normal is purely axial and equals
minus or plus its area for the lower and upper cap respectively.

An unweighted area or integrated normal scales as $h^2$. A first
surface moment scales as $h^3$. For a constant traction $\tau$, the
body-centred torque is $(\int q\,dA-A(x_b-x_i))\times\tau$, with both
terms restored to physical units. The existing consumer owns that
lever shift and contraction.

## End-cap area and centroid

At height $c$, the footprint of the support ball is a circle of radius
$H=\sqrt{1-c^2}$ centred at the query projection. In partial overlap
with the cap, divide the lens at the common chord. The support
segment lies toward positive $X$ and the cap segment lies toward
negative $X$ relative to its own centre. With half-chord $y$, their
first moments about their own centres are $+2y^3/3$ and $-2y^3/3$.
These cancel before evaluation, giving
$M_X=d A_{\mathrm{cap\ segment}}$. The remaining cap component
is $M_Z=cA$. Contained circles give their disk area and centroid
directly.

A minor segment of radius $r$ and half-angle $\theta$ has area

$$
r^2(\theta-\sin\theta\cos\theta)
=\frac23 [r\sin\theta]^2\sin\theta\,R_D(\cos^2\theta,1,1).
$$

This follows by substituting $v=\sin t$ into
$\int_0^\theta\sin^2t\,dt$. It evaluates the small angular residual
as a positive product. A major segment subtracts the reflected minor
segment from the disk. Both segments use the same existing Carlson
duplication.

## Lateral surface between fixed caps

For the side, let $t=\phi/2$ on one monotone half and set

$$
A=1-(R-d)^2,\quad S=4Rd,\quad Z(t)=\sqrt{A-S\sin^2t}.
$$

Reflect the negative axial slice so each interval has nonnegative
bounds $l,u$. Its occupied height is $u-l$ while $Z\ge u$,
$Z-l$ while $l<Z<u$, and zero otherwise. The axial first moment
uses $(u^2-l^2)/2$ and $(Z^2-l^2)/2$ on the same angular
intervals. The reflected interval contributes opposite axial
first moment and the same area to the other components. The
reflected azimuth gives the common multiplier $4R$.

The other angular weights are $n_X=2\sin^2t-1$ and
$X=(d-R)+2R\sin^2t$. The prefix integrals use $1$, $\sin^2t$,
$Z$ and $Z\sin^2t$. If $S<A$, use the physical half-angle and
elliptic parameter $S/A$. Otherwise substitute
$\sin t=\sqrt{A/S}\sin\theta$ and use parameter $A/S$.
After either substitution, the two square-root moments contract
$J_j=\int\sin^{2j}\theta/(\sqrt{1-m\sin^2\theta})\,d\theta$ for
$j=0,1,2$. The existing centred Carlson coefficient routine
provides the three moments from one duplication per active
endpoint. The Maple reference obtains them from the Legendre
periods and the derivative of
$\sin\theta\cos\theta\sqrt{1-m\sin^2\theta}$.
The coalesced roots give ordinary sine primitives and the
zero-offset interval is an elementary circumferential band.

## Kernel-weighted affine exposure on a cap

The cap $W$ trace uses the existing
[off-axis cap integral](capped-cylinder-and-one-sided-moments.md#off-axis-cap-trace-and-axial-gradient).
Its weighted first axial moment is $c \int W\,dA$.
For the weighted first X moment, let
$T_k(r)=\int_r^k sW_k(s)\,ds$ be the compact polynomial tail of
one kernel layer with knot $k$. In the cap plane,
$X W_k=-\partial_X T_k$. The support boundary has zero tail.
On the remaining circular rim, the outward normal has
$n_X=-\cos\phi$. Integrating the boundary expression by parts
in the side angle gives

$$
\int X W_k\,dA
=2R^2 d\int_0^{\phi_k}\sin^2\phi\,W_k(r(\phi))\,d\phi .
$$

The sine boundary term vanishes at the nearest and farthest
rim points and the tail vanishes at an interior knot endpoint.
In $r$, the angular weight factors as
$(r-N)(r+N)(F-r)(F+r)/(4R^2d^2)$, where $N^2=(R-d)^2+c^2$
and $F^2=(R+d)^2+c^2$. This gives four finite linear factors in the
existing centred radial coordinate. The runtime evaluates one
shared Carlson rim contraction per distinct endpoint and uses
each Core kernel layer in its knot-relative polynomial form.
The independent Maple reference integrates the query-polar
angle first and then uses the existing exact circular powers
on $[(R-d)^2,(R+d)^2]$ shifted by $c^2$.

The weighted cap scalar scales as $h^{-1}$ and its weighted
first moments are dimensionless. Together they supply a signed
affine scalar trace on the whole exposed cap. General positive-part
affine cuts and a weighted fixed-height side remain open.

## Checks and CUDA scaling

The independent [Maple driver](../../maple/capped_cylinder_surface.mpl)
checks elementary coaxial, contained and coalesced controls. It also
compares the zero-height weighted cap first moment against the 2D disc
reference, adjusted for the known 3D normalization. The 16 exact dyadic
configurations cover both caps, short bands, reflected cuts, a disjoint
support, the near axis and a near-planar lateral patch at $R/h=512$.
The [Warp driver](../../experimental/check_capped_cylinder_surface.py) launches
one scalar request at a time for 2,016 comparisons per device and
precision across seven kernels. It checks the signed cap normals and
the reflected first moments separately.

On CUDA, the largest FP32 absolute errors among the side geometry,
unweighted cap geometry, new weighted cap X moment and retained cap
weight were $1.03\times10^{-6}$, $2.72\times10^{-7}$,
$1.93\times10^{-7}$ and $1.55\times10^{-5}$ respectively.
The largest FP32 error divided by the associated term's peak was
$8.05\times10^{-5}\%$ for the side, $2.14\times10^{-5}\%$ for
unweighted cap geometry and $1.30\times10^{-4}\%$ for the
weighted cap X moment. The retained cap weight reaches
$8.11\times10^{-4}\%$. All CUDA FP64 absolute errors were below
$2.3\times10^{-14}$. These are stand-alone checks on exact geometry
inputs. All 2,593,080 values on the additional shared meridional field
were finite. The new weighted first X moment and unweighted areas
have no wrong-sign values there. The retained Wendland6 cap weight
reaches $-1.07803\times10^{-5}$ on CUDA FP32 at
$(R/h,d/h,|c|/h)=(3/4,1,29/32)$, against $+2.51545\times10^{-10}$
from Maple. Solver qualification remains open.

The table reports median warmed wall rates in million query–cylinder
interactions per second at 1,048,576 queries. Geometry uses the
Wendland2 timing pass as the common comparison because it has no
kernel dependence. Weighted ranges span the seven profiles. The
lower and upper cap requests use the same evaluation at the signed
cap height, so only the upper operation is timed. The CUDA sweep
includes 4,096 and 65,536 queries, per-trial timings, and CUDA event
measurements. [Generated measurements](../../results/capped-cylinder-surface/cuda-0/)

| Scalar request | CUDA FP32 M/s | CUDA FP64 M/s |
| --- | ---: | ---: |
| Side area | 2,323 | 114.8 |
| Side integrated normal X | 1,477 | 55.9 |
| Side first X | 1,578 | 69.6 |
| Side first Z | 4,222 | 369.5 |
| Cap area | 5,127 | 874.5 |
| Cap integrated normal Z | 5,980 | 879.2 |
| Cap first X | 5,300 | 874.5 |
| Cap first Z | 3,991 | 874.5 |
| Cap W | 376–775 | 11.8–24.2 |
| Cap xW | 311–566 | 10.3–20.8 |
| Cap zW | 365–775 | 11.9–24.1 |

The Cap xW row uses the shared transverse cap evaluator also used
by the capped bulk gradient. The other rows use the preceding
surface timing pass. The timed entry takes the request as a runtime scalar, so resource
allocations cover its combined code. At 256 threads/block the CUDA
driver reports 229/255 registers and 464/1,384 local bytes per thread
for FP32/FP64, with a 16.7% theoretical occupancy ceiling in both.
There is no explicit global scratch. Offline assembly gives
0/0 FP32 spill load/store bytes and 172/132 in FP64. The measured
wall and event times include the single-output launch. Achieved
occupancy and executed spill traffic were unavailable.

The single-threaded Warp CPU timing diagnostic also covers all
eleven measured branches and seven profiles in each precision.
At 8,192 interactions the observed ranges were 0.0536–16.19 M/s
in FP32 and 0.0301–8.14 M/s in FP64. The per-request batches are
in the [CPU results](../../results/capped-cylinder-surface/cpu/).

Run from the repository root with the Warp environment active.
Put the CUDA toolkit's `ptxas` on `PATH` for offline assembly.

```bash
set -o pipefail
mkdir -p results/capped-cylinder-surface
bash maple/verify_scripts.sh capped_cylinder_surface \
  | tee results/capped-cylinder-surface/maple.log
for precision in float32 float64; do
  warpSPHCore_PRECISION="$precision" python experimental/check_capped_cylinder_surface.py --device cpu --fields \
    --bench Wendland2 Wendland4 Wendland6 CubicSpline QuarticSpline QuinticSpline B7
  warpSPHCore_PRECISION="$precision" python experimental/check_capped_cylinder_surface.py --device cuda:0 --fields \
    --bench Wendland2 Wendland4 Wendland6 CubicSpline QuarticSpline QuinticSpline B7
done
```

## Kernel-weighted polynomial fields on the physical surface

`CappedFluxReference:-Surface(d,R,caps,alpha,kernel,face)` returns the integral of $q^\alpha W(|q|)$ on the requested side, lower cap or upper cap. Select `geometry` for an unweighted surface moment. The off-axis side uses the same transverse coordinate $u=x^2+y^2$ as the bulk reduction. Its surface measure for the two reflected halves is

$$
dA=\frac{2R\,du\,dz}{\sqrt{(u-(d-R)^2)((d+R)^2-u)}}.
$$

Each cap uses its own signed height $c$ in the polynomial test. Its scalar area measure is positive on both ends, including a cap through the query. The outward orientation enters a normal contraction separately. At the side, $n_x=(x-d)/R$ and $n_y=y/R$, so a normal factor adds at most one coordinate power. For a prescribed constant stress, the separate Warp evaluator integrates the lever times the normal on each physical surface. [Maple surface constructor](../../maple/capped_flux_reference.mpl) · [Constant-stress Warp terms](capped-cylinder-stress.md)

The mixed reference uses $R=1/2$, $d=3/4$ and $[c_-,c_+]=[0,1/2]$. For each of seven kernels the table includes $1,x,z,x^2,y^2,xz,z^2$ on each of the three faces. The remaining polynomials through degree two are odd in $y$ and have zero integral. The independently computed weighted side area and transverse gradient check the side zeroth and first moments. The equation $(x-d)^2+y^2=R^2$ checks the diagonal side moments. All 14 cap traces matched their independent Legendre values within $10^{-25}$. The 63 side and fixed-height checks had a maximum absolute discrepancy of $4.13\times10^{-43}$. Across all 147 values the largest change between 32 and 48 working digits was $2.77\times10^{-30}$. [Maple controls](../../maple/check_capped_surface_moments.mpl) · [Signed surface values](../../results/capped-surface-euler/surface.csv)

~~~sh
mkdir -p results/capped-surface-euler
bash maple/verify_scripts.sh check_capped_surface_moments > results/capped-surface-euler/surface.log
python experimental/capped_flux_euler_reference.py results/capped-surface-euler/surface.log --check-surface
~~~
