# Axial pressure and approach cuts on capped cylinders

In unit support, let $[l,u]$ be the signed cap interval intersected
with $[-1,1]$. An axial affine pressure $p_0+g_z z$ has one positive
interval. For $g_z>0$ retain the part above $-p_0/g_z$. For $g_z<0$
retain the part below it. With $g_z=0$, retain the interval when
$p_0>0$. A root at a cap or a support endpoint has zero volume.

For axial relative velocity $b_z$ and axial strain $S_{zz}$, the
strict approach inequality is $z(b_z-S_{zz}z)>0$. Its real roots
are $0$ and $b_z/S_{zz}$ when strain is nonzero. A positive strain
retains the open interval between them. A negative strain retains
the two exterior intervals. For $b_z=0$ and negative strain the
excluded point can be omitted from the volume computation. Rigid
axial motion retains the side of $z=0$ with the sign of $b_z$ and
zero relative motion produces no approach. The implementation
intersects these intervals with the supplied caps. It compares the
coefficient magnitudes before division when the nonzero root is
at or outside support.

In the coaxial geometry both transverse force components vanish
by reflection. Over the retained interval or union of intervals,
the axial pressure and projected approach contractions are

$$
P_z=p_0 I_z[K_1]+g_z I_{zz}[K_1],\qquad
J_z=b_z I_{zz}[W_r/r^3]-S_{zz}I_{zzz}[W_r/r^3].
$$

Both use the same signed coaxial interval primitive. For each
kernel layer they reuse one radial tail for the two axial powers
and for both disjoint intervals. The physical factors are
$h^{-1}$ for $P_z$ and $h^{-2}$ for $J_z$. Here $g_z$ and
$S_{zz}$ already include the support-length conversion from
the physical pressure slope and strain.

For an offset cylinder the same positive pressure interval supplies
the independently available contributions $g_z I_{Xz}[K_1]$ toward
the axis and $p_0 I_z[K_1]$ along the axis. The first is the complete
$X$ component for slope-only pressure and the second is the
complete $z$ component for constant positive pressure. The other
offset component along $Y$ is zero by reflection. Generic offset
pressure still requires $I_X[K_1]$ and $I_{zz}[K_1]$. The projected
approach evaluator applies to coaxial queries.
[Capped bulk dependencies](capped-cylinder-bulk.md)

The independent Maple reference solves the exact signed gate
polynomial for its real roots and tests an interior point of each
cell. It uses spherical-band moments on the resulting coaxial
domains. The offset parts use the independent Legendre and
transverse-polar cap references. Analytic Wendland2 controls give
$P_z=1/2$ for slope-only pressure over the positive half-ball,
$J_z=-7/3$ for rigid positive axial approach and $J_z=-19/12$
for $b_z=S_{zz}=1$. Reflecting that last case gives $+19/12$.
The comparison matrix includes both signs of every coefficient,
two exterior bands in both orders, exact cap coincidence, and
asymmetric empty controls for negative constant pressure and
positive strain with zero relative velocity.
[Maple verification](../../maple/capped_axial_restrictions.mpl)

The four scalar fields use 5,145 geometries each. The coaxial
chart varies the cylinder radius and axial position. The offset
chart varies the distance to the axis at radius $3h/4$. The
pressure fields use unit-coordinate coefficients $(1/8,3/4)$.
The approach field uses $(1/4,-1)$. Timings sample both signs
of the coefficients and include constant pressure and rigid
approach as one quarter of the inputs. Each kernel has 19
independent signed controls per output. The asymmetric empty
pressure and approach controls returned exact zeros. Both
CUDA precisions preserved the sign of every nonzero reference.

| Measured output | CUDA FP32 max absolute error | CUDA FP64 max absolute error | CUDA FP32 M/s | CUDA FP64 M/s |
| --- | ---: | ---: | ---: | ---: |
| Coaxial $P_z$ | $1.59\times10^{-5}$ | $2.26\times10^{-14}$ | 285–1,111 | 59.3–232 |
| Coaxial $J_z$ | $1.46\times10^{-4}$ | $1.54\times10^{-13}$ | 292–1,281 | 21.8–96.1 |
| Offset $g_z I_{Xz}[K_1]$ | $7.40\times10^{-8}$ | $2.72\times10^{-16}$ | 87.5–309 | 2.89–9.60 |
| Offset $p_0 I_z[K_1]$ | $7.26\times10^{-7}$ | $3.05\times10^{-15}$ | 104–389 | 3.32–11.2 |

Rates are the seven-kernel range at 1,048,576 interactions. The
4,096-interaction CUDA FP64 offset rates fell below 1 M/s for
most kernels, while batch scaling reached 2.89 M/s or more.
The shared offset entry carries both cap contractions and uses
255 registers and 1,544 B of compiler local memory in FP64,
with 16.7% theoretical occupancy and 400/308 B offline spill
load/store totals. The coaxial entries use 160–164 registers
and 272–584 B of compiler local memory with zero offline
spills. All entries allocate zero global scratch. The receipts
record separate CUDA event and wall times, with achieved
occupancy and executed traffic unmeasured.

The full scaling sweeps include CPU timings pinned to one CPU.
Generate the controls and resource records with
`python scripts/check_capped_axial_restrictions.py
--reference` followed by `--device cpu` and `--device cuda:0`
in each Core precision. These standalone diagnostics leave
solver qualification open.
[Fields, controls and timings](../../results/capped-axial-restrictions/)
