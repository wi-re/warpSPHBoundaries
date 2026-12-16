# Further cap reductions for axial field weights

Use unit support and let $X$ point towards the off-axis cylinder.
For a compact kernel layer with upper knot $k$, write
$T_W(r)=\int_r^k s W(s)\,ds$, extended by zero beyond the knot.
The functions $C[P]$ and $C_X[P]$ integrate $P$ and $XP$ on an
individual cap at height $c$. Brackets here denote a signed lower
cap contribution minus the upper contribution.

| Bulk request | Cap difference | Convert to physical units |
| --- | --- | --- |
| $I_{Xz}[W]$ | $[C_X[T_W]]$ | Multiply by $h^2$ |
| $I_{Xz}[\Delta W]$ | $[C_X[-rW'-W]]$ | Unit factor |
| $I_z[W_{rr}]$ | $[C[-rW'+W]]$ | Multiply by $h^{-1}$ |
| $I_{Xz}[W_{rr}]$ | $[C_X[-rW'+W]]$ | Unit factor |
| Axial linear-cone gradient | $(3/\pi)[C[1-r]]$ | Multiply by $h^{-1}$ |
| $H_{Xz}[z^2]$ | $[C_X[c^2 K_1+2W]]$ | Unit factor |
| $H_{zz}[z]$ | $[C[c^2 K_1+W]]$ | Multiply by $h^{-1}$ |

The first four follow by integrating the single $z$ factor in
the ordinary moment. Specifically $z\,dz=r\,dr$ on either signed
branch. Integrating $rW_{rr}$ gives $rW'-W$, and
$r\Delta W$ gives $rW'+W$. The corresponding cap radial tails
are $r^2W+3T_W$ and $r^2W+T_W$. For the normalized cone
$3(1-r)_+/\pi$, the axial gradient is proportional to $z/r$
inside support. Its signed primitive gives the cap profile $1-r$,
whose compact radial tail is $(1-r)^2/2-(1-r)^3/3$.

For the Hessian rows, integrate by parts in the $z$ derivative.
The identity $\partial_i W=-\xi_iK_1$ gives the weighted cap flux
and the residual $2 I_{Xz}[K_1]$ or $I_z[K_1]$. The existing signed
cap differences for those residuals give the fused profiles in the
table. Thus $H_{Xz}[z^2]$ integrates the numerator
$c^2(-W')+2rW$ against the original divided transverse measure.
$H_{zz}[z]$ uses the cap radial tail $c^2W+T_W$. Both cases evaluate
the elliptic seeds once per distinct cap and knot.

The mixed mass uses two extra polynomial degrees in the cap profile,
and the mixed weighted Hessian adds one. Both use the same
18-coefficient workspace. The alternate 17-coefficient Hessian
instantiation agreed with Maple in an isolated CUDA check. In the
combined FP64 module it lost the resolved Wendland6 value
$0.2369693655$ and returned $-5.61\times10^{-14}$ on the same inputs.
This establishes a disagreement between the two compiled entries.
The common-workspace benchmark compiles all the requests together.
Reproduce the archived comparison by giving only
`capped_hessian_xz_weighted_z2` a 17-coefficient workspace and running
the same driver in FP64.
The weighted cap surface and mixed bulk operators use the same
transverse rim contraction. The cone uses only the cubic cap tail.
[Retained width-17 measurements and binary hashes](../../results/capped-cylinder-additional/width17/)

Maple integrates each transformed polynomial on the original radial
bands with independent Legendre and transverse polar cap moments.
It also checks the cone gradient $1/2$ for a full-footprint
half-slab ending at $c=1/2$, a separately differentiated weighted
Wendland2 slab Hessian and $W_{rr}=\Delta W+2K_1$ at a partial
offset cap. [Maple identities](../../maple/capped_cylinder_additional.mpl)

The final common module returned finite fields on the 5,145-point
chart for every request and kernel in both precisions. On the
previously failing Wendland6 control, CUDA FP64 returned
$0.23696936552369074$ against Maple's $0.23696936552369065$.
Each CUDA precision's per-request receipts carry the same module
hash, including the cone entry. The table reports the largest
absolute errors across the eleven independent Maple probes per
kernel and the rates at 1,048,576 CUDA interactions.

| Request | CUDA FP32 error | CUDA FP64 error | CUDA FP32 M/s | CUDA FP64 M/s |
| --- | ---: | ---: | ---: | ---: |
| $I_{Xz}[W]$ | $2.28\times10^{-8}$ | $3.56\times10^{-17}$ | 15.3–55.1 | 2.18–7.48 |
| $I_{Xz}[\Delta W]$ | $8.71\times10^{-7}$ | $2.74\times10^{-15}$ | 91.8–321 | 2.91–10.3 |
| $I_z[W_{rr}]$ | $8.76\times10^{-4}$ | $1.73\times10^{-12}$ | 96.1–339 | 3.38–11.9 |
| $I_{Xz}[W_{rr}]$ | $7.30\times10^{-7}$ | $1.78\times10^{-15}$ | 91.9–321 | 2.92–10.3 |
| $H_{Xz}[z^2]$ | $7.27\times10^{-7}$ | $1.94\times10^{-15}$ | 15.4–55.1 | 2.20–7.51 |
| $H_{zz}[z]$ | $2.48\times10^{-5}$ | $1.20\times10^{-13}$ | 96.5–354 | 3.40–12.0 |
| Axial linear-cone gradient | $1.02\times10^{-7}$ | $1.39\times10^{-16}$ | 2,720 | 45.2 |

The error in FP32 $I_z[W_{rr}]$ comes from the Wendland6 coaxial
control, where the alternating cap-tail coefficients give
$3.9417081$ against $3.9408325$ in Maple. The two wider transverse
entries have the lowest large-batch rates. They allocate 824 B of
compiler local memory in FP32 and 6,720 B in FP64. Their offline FP64
spill load/store totals are 112/188 B per thread. The weighted
entries all cap theoretical occupancy at 16.7%; the cone uses
50.0% and 33.3% in FP32 and FP64. The 4,096- and 65,536-interaction
CUDA measurements record separate event and launch times. The
short FP64 batches fall below one million/s for most kernel
requests. Achieved occupancy and runtime traffic remain unmeasured.
All entries allocate zero global scratch. These normalized
measurements leave solver qualification open.

Run `python experimental/check_capped_cylinder_additional.py --reference`,
then use the same driver with `--device cpu` and `--device cuda:0` in
each Core precision. Add `--cone` to select the linear cone profile.
[Bulk measurements](../../results/capped-cylinder-additional/) ·
[Cone measurements](../../results/capped-cylinder-cone-z/)
