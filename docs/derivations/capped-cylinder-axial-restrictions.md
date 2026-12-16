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

## Full offset reference

Let $\beta$ be the Cartesian spatial test index and $e_a$ the selected
component index. For the exact retained signed bands, the vector formulas are

$$
\begin{aligned}
P_{a,\beta}&=p_0 I_{\beta+e_a}[K_1]+g_z I_{\beta+e_a+e_z}[K_1],\\
J_{a,\beta}&=b_z I_{\beta+e_a+e_z}[W_r/r^3]
 -S_{zz}I_{\beta+e_a+2e_z}[W_r/r^3].
\end{aligned}
$$

Each $I$ sums over the retained cells. The supported test degrees follow
from the largest spatial index with a nonzero coefficient. The radial
moment constructor admits indices through degree four. A nonzero
pressure slope supports quadratic tests, axial strain supports linear
tests, and rigid axial approach supports quadratic tests. A constant
pressure also admits cubic tests. The physical support factors are
$h^{|\beta|-1}$ for pressure and $h^{|\beta|-2}$ for the projected approach
term when $g_z$ and $S_{zz}$ have already been converted to support units.
Reflection cancels a moment with an odd total $Y$ exponent. An odd-$Y$
test can therefore select a nonzero $Y$ force even when the unweighted
force has no $Y$ component.

The Maple helpers `restrictedAxialPressure` and `restrictedAxialApproach`
take the cylinder radius, offset, signed caps, axial coefficients,
radial profile and optional spatial index. They return three
`[elementaryValue,residualRows]` pairs. The same
`positiveAxialCells` partition feeds each component, and all residual
rows use the [ungated side and cap constructor](capped-flux-reference.md)
on the signed bands. A whole slab or a disconnected union uses the same
profile and one exact contraction. The numerical checker can resolve
these moments from the independently evaluated Euler table when the
retained band is the exported $[0,1/2]$ or its reflection.
[Maple helpers](../../maple/capped_axial_restrictions_reference.mpl)

At $d=3/4$, $R=1/2$, the seven physical kernel checks evaluate both the
toward-axis and axial components with signed coefficients. Independent
tests use the side gradient, Legendre cap gradient, mixed cap $I_{Xz}$,
$I_{zz}[K_1]=I_0[W]-[zC[W](z)]$ and the trace identity
$\sum_a I_{\beta+2e_a}[W_r/r^3]=-I_\beta[K_1]$.
The mixed Wendland2 pressure gives approximately $(0.081673,0,0.026253)$
and the positive-slab projected approach gives
$(-0.118275,0,-0.059959)$. Reflection reverses the last component of the
approach vector and preserves the first. The same checks cover odd-$Y$
tests, coefficient zeros and two signed halves.

For a separated two-band exact control, use $d=1/4$, $R=1/8$,
caps $[-1/2,3/4]$, $b_z=1/4$, and $S_{zz}=-1$. The gate retains
$[-1/2,-1/4]\cup[0,3/4]$. For the polynomial control $W=r^4/4$,
which gives $W_r/r^3=1$ inside this support-contained cylinder, the
exact approach vector is $(43\pi/49152,0,167\pi/98304)$.
Separate Cartesian disk and axial band integrations verify each
component of the shifted-cylinder control, including polynomial tests
and the reversed signed bands. [Exact and seven-kernel receipts](../../results/capped-offset-axial-restrictions/)

## Direct Warp reductions and measured scope

For the unweighted axial pressure component, integration by parts
over the retained slab gives

$$
P_z=g_z I_0[W]+(p_0+g_z l)C[W](l)-(p_0+g_z u)C[W](u).
$$

The pressure is zero at any cap created by the pressure cutoff.
The transverse component remains $p_0 I_X[K_1]+g_z I_{Xz}[K_1]$.
Existing cap periods supply $I_z[K_1]$ and $I_{Xz}[K_1]$.
Completing the unweighted offset pressure also needs the full offset
occupancy and transverse gradient. For projected approach, odd axial
powers can reduce to signed cap tails using $z\,dz=r\,dr$, leaving
Laurent powers and possible radial logarithms. Even axial powers,
including the general $I_{zz}[W_r/r^3]$, retain bulk periods.
The remaining bulk periods still need a bounded-cost Warp evaluator.
[Capped bulk dependencies](capped-cylinder-bulk.md)

The measured offset Warp outputs are $g_z I_{Xz}[K_1]$ toward the axis
and $p_0 I_z[K_1]$ along the axis. The first is the full $X$ component
for slope-only pressure and the second is the full $z$ component
for constant positive pressure. The measured projected approach
evaluator uses coaxial queries.

The original standalone checker tests the coaxial contractions
against spherical-band moments. Its two offset parts use the
independent Legendre and transverse-polar cap references. Analytic Wendland2 controls give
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
`python experimental/check_capped_axial_restrictions.py
--reference` followed by `--device cpu` and `--device cuda:0`
in each Core precision. These standalone diagnostics leave
solver qualification open.
[Fields, controls and timings](../../results/capped-axial-restrictions/)

Regenerate the full offset vector controls after assembling the
[ungated Euler references](capped-flux-euler-export.md):

```sh
out=results/capped-offset-axial-restrictions
mkdir -p "$out"
bash maple/verify_scripts.sh capped_axial_restrictions > "$out/polynomial.log"
bash maple/verify_scripts.sh check_capped_offset_axial_values > "$out/seven-kernels.log"
sed -n 's/^CSV //p' "$out/seven-kernels.log" > "$out/mixed-vectors.csv"
```
