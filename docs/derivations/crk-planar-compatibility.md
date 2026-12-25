# Which pressure forces can a CRK wall supply?

There is an exact local construction for a uniformly spaced, aligned
plane. It needs pressure exchanges between gas particles as well as a
wall reaction. The registered `bowShock` also contains an off-centre
plane and a disc. On this geometry no redistribution of the exact
physical wall pressure among the particles can give both conservative
momentum and exact affine acceleration at every particle with the
current density. Even at constant pressure the disc leaves a small
gas torque that central exchanges inside its neighbourhood cannot remove.

These are pressure-operator tests at fixed particle data. The actual
startup has nonuniform gas pressure and a moving body. A constant test
field on these positions does not represent a steady Mach-three flow.
No force, EOS, case, time step or work update was changed.

## Read the missing force from the gas operator

Let $g_{ij}$ be the outgoing corrected gradient at $i$ with source
support $H_j$ and no volume factor. Use the differentiation-first
coefficient layout in [the pair derivation](crk-mirror-pair-work.md).
For the product weights and unrenormalized pressure gradient in this
case define

$$
 K_{ij}=\tfrac12 V_i V_j(g_{ij}-g_{ji}),\quad
 B_i=2\sum_j K_{ij},\quad
 M_i=\sum_j K_{ij}(x_j-x_i)^T.
$$

Here $B_i$ denotes the summed force coefficient, distinct from the
linear coefficient in the kernel fit. The sums contain real gas pairs
only. At $p_j=p_i+g\cdot(x_j-x_i)$ the pressure force is
$-p_i B_i-M_i g$. To obtain $-\Omega_i g$, the wall and any extra
gas exchanges together must supply

$$
 F_i^{\rm need}=p_i B_i+(M_i-\Omega_i I)g.
$$

The choices $\Omega_i=V_i$ and $\Omega_i=m_i/\rho_i$ test the CRK
volume force and the physical acceleration $-g/\rho_i$, respectively.
They differ in this calculation. $B_i$ has units of length, $M_i$
and $\Omega_i$ of area. Forces are per unit depth.

[Maple 115](../../maple/115_crk_planar_rows.mpl) first compares the
existing physical gas pressure, wall and total forces at 43 locations
against the live stage. It differentiates the B7 polynomial with
[the measured fit](../../maple/crk_planar_pairs.mpl) and integrates
the physical edges and disc using independent analytic primitives.
The separate measured viscous contribution enters the total only.
The fitted coefficients, density, support, volume and incident state
are inputs. This checks how they are used, without qualifying how they
were obtained. The remaining columns apply the pressure basis fields.
For the corner and interior the projections use Cartesian axes and
zero placeholder gap. They have no single-face trace interpretation.

## What a plane permits

Take the gas-side normal $n$, tangent $t$ and gap $d_i$. A wall acting
only along $n$ requires $B_t=0$ and $t^T(M_i-\Omega_i I)=0$.
A nonnegative load also needs $B_n\ge0$. Any fixed distribution of
the physical pressure trace on the plane, even a signed one, requires
$M_{nn}-\Omega_i+d_i B_n=0$ because a normal slope at fixed face
pressure changes no pressure anywhere on that plane.

On the aligned bottom row, the tangential response is short by 27.32%
and the normal trace identity misses by $-0.09632 V_i$. The
[aligned construction](crk-planar-affine.md) supplies the exact
discrete pressure resultant on the first row and uses two normal
nearest-neighbour stresses and tangential stresses in three layers.
It has bounded range and compatible work. A finite patch needs its end
fluxes. At arbitrary stage pressure the discrete length per column
is $L=V_\infty/\Delta x$, slightly different from $\Delta x$.

[Maple 118](../../maple/118_crk_planar_mirror.mpl) independently
completes the missing pressure pairs using the reflected fits. The
outgoing gradients reproduce the differentiated partition and linear
coordinates in both columns. At the bottom, even pressure reflection
restores constant balance and the tangential gradient to FP64 roundoff.
It loses 59.63% of the first normal response because an even extension
reverses a normal slope. Evaluating the affine field at each image
instead restores that response. At the top the first gap is
$3\Delta x/26$. Even the completed constant coefficients on the first
two rows are $-0.0378844$ and $-0.0653946$ in units of $\Delta x$.
The incoming part of the antisymmetrized gradient is unconstrained
by outgoing reproduction. The fifth row has no active images yet
$B_n/\Delta x=0.00153225$.

### Can exchanges between nearby rows close the gap?

Write $C_i=y_i B_{n,i}+M_{nn,i}-\Omega_i$ for normal depth $y_i$.
Putting $L p_w$ on the first gas row, a bond pushing row $r+1$ inward
and row $r$ outward must carry

$$
 J_r=\left(L-\sum_{i=0}^r B_{n,i}\right)p_w
       -g_n\sum_{i=0}^r C_i .
$$

This follows by summing the force demand through row $r$. It also
gives the required **total** extra flux across that cut for any
longer-range exchange. For a compact correction both coefficients
must vanish beyond the affected strip. Lateral flux cancels in a
translationally repeating column. [Maple 120](../../maple/120_crk_planar_sections.mpl)
compares the sum over the actual central column to a separate sum over
pairs reaching deeper than each cut. The difference retains the effect
of imperfect translation symmetry.

At the fifteenth cut the FP64 upper-column discrepancy between the two
sums is below $10^{-13}$ in the normalized units below. The constant
load agrees with $L$ on both sides. The slope sum plateaus from the
tenth cut onward.

| Wall | $\sum C_i/\Delta x^2$ using $V_i$ | Using $m_i/\rho_i$ |
| --- | ---: | ---: |
| Bottom | within $10^{-12}$ of zero | within $10^{-12}$ of zero |
| Top | 0.05207215 | 0.03766374 |

This is the difference between the area represented by the bulk cut
and the summed row areas. Extending the strip into more uniform gas
adds the same area to both sides. A mass-proportional residual gives
the [smallest possible peak acceleration error](crk-domain-resultant.md#flat-strip-and-the-sharp-force-bound)
for unconstrained redistribution. With 15 equal masses and the density
target at the top it is about 0.251% of $|g_n|/\rho_0$ in the repeated
strip. The column alone cannot exclude transfer to remote regions.

## Disc pressure and the direction of the required force

Let $x_i=C+r n$, $t=(-n_y,n_x)$ and $y=C+R u$ on the disc, where $u$
is the outward unit radial direction. A fixed scalar allocation
$d\mu_i$ of the physical pressure force $p(y)u$ must satisfy

$$
 B_i=\int u\,d\mu_i,\qquad
 M_i-\Omega_i I+rB_i n^T=R\int uu^T\,d\mu_i .
$$

This matrix must be symmetric even for signed allocations. Its
tangential diagonal must be nonnegative for positive allocations.
If the allocation is supported within distance $H_i$ and
$\cos\alpha=(r^2+R^2-H_i^2)/(2rR)>0$, the constant coefficient also
obeys $|B_t|\cos\alpha-B_n\sin\alpha\le0$ by the cone of available
normals. These tests impose different restrictions.

All eight disc probes violate symmetry. At the first-contact site
$(61,93)$, $B_n/\Delta x=0.688405$ and $B_t/\Delta x=0.079279$.
The constant vector fits inside the arc cone but the normalized skew
$(M_{nt}-M_{tn}-rB_t)/V_i$ is $-1.49012$. The tangential diagonal
$M_{tt}/\Omega_i-1$ is $-0.50809$ using the CRK volume and $-0.54521$
using the density target. At $(63,96)$ even the constant cone excess
is $0.00719346\Delta x$. At $(64,97)$ the required normal component
is negative. These are necessary tests for a direct pressure lift.
Additional real gas exchanges or gradient-dependent laws need their
own analysis.

### Does the constant-pressure torque cancel over the whole disc?

Let $X_i=x_i-C$, $r_{ij}=X_i-X_j$ and $a\wedge b=a_x b_y-a_y b_x$.
Consider a set $S$ of gas rows out to a circular cut surrounding the
disc, clear of the box. At constant $p$, expanding the pair force and
swapping the indices of the incoming part gives

$$
 \frac{\tau_S}{p}=-\sum_{i\in S,j\ {\rm real}} V_iV_j r_{ij}\wedge g_{ij}
 +\sum_{i\in S,j\notin S} V_i V_j
   (X_i\wedge g_{ji}-X_j\wedge g_{ij}).
$$

Call the second sum $T_{\rm cut}$. Each radial image has position
$Y_j=J_j X_j$ relative to the centre and area ratio
$J_j=2R/|X_j|-1$ on its active chart. Define

$$
 T_I=\sum_{i\in S,j\ {\rm images}} V_i J_j V_j
        (X_i-Y_j)\wedge g_{i\bar j}.
$$

The differentiated outgoing first moment over real and image donors
is $-I$ in the query-minus-source convention. Its skew vanishes.
Writing $E$ for the actual sum of real and image wedge terms, weighted
by query volume, gives $\tau_S/p=T_I+T_{\rm cut}-E$. The fit holds
sources, image positions, supports and Jacobians fixed, even for the
self image. This argument uses product volumes.

[Maple 122](../../maple/122_crk_disc_torque.mpl) sums the gas torque
directly and independently accounts for the directed cut and the
completed fit. At a gap of $12\Delta x$ the cut encloses 1,613 gas
rows. For the CPU FP64 inputs the net force components are below
$3\times10^{-14}p\Delta x$. In units of $p\Delta x^2$ the signed
gas torque is $-0.0007714904742$, with a sum of absolute row moments
of $58.5164$. The image contribution is $-0.0007714904743$,
the cut contributes $1.69\times10^{-13}$ and the fit residual is
$2.16\times10^{-15}$. CUDA FP64 gives the same signed torque to ten
significant figures. The net moment is only $3.26\times10^{-6}pR^2$.
It is resolved in FP64, and much smaller than the opposing moments.

A disc pressure has zero moment about its centre at every point.
Central gas exchanges wholly inside the cut also have zero net
moment. Exact constant balance with the frozen gas law therefore
requires some other moment contribution. A noncentral exchange
can in principle cancel the existing noncentral CRK torque while
preserving linear momentum. It would have to account for its work
and the combined moment. An exchange reaching outside the cut would
export the opposite reaction. Neither is supplied by a changed
scalar wall pressure alone.

### Does the noncentral component explain the local error?

For each distinct real pair resolve $K_{ij}$ along its separation
as $K^\parallel_{ij}=r_{ij}(r_{ij}\cdot K_{ij})/|r_{ij}|^2$.
The torque of this part alone must equal its crossing torque because
each interior pair is central. Maple 122 checks that equality. At the
outer cut its FP64 torque is below $2\times10^{-13}p\Delta x^2$.
Yet its contribution to $B_t/\Delta x$ at $(61,93)$ is 0.06420 out
of 0.07928. Across the entire disc neighbourhood the sum of absolute
tangential coefficients in spacing units is 2.554 for the parallel
part alone and 3.546 for the full force. The pair direction generally
differs from the disc radius. Removing transverse pair forces alone
would leave large local errors even if it eliminated the net couple.

## Why compensation elsewhere cannot repair the affine response

For a common affine field, every real pair and every additional
antisymmetric gas exchange cancels in the global force. The physical
pressure on the closed box and disc supplies $-|G|g$, while the
requested target sums to $-\sum_i\Omega_i g$. Thus exactness needs
$\sum_i\Omega_i=|G|$ regardless of the range of the exchanges.
See the [resultant and cut proof](crk-domain-resultant.md).

[Maple 121](../../maple/121_crk_domain_resultant.mpl) uses the
representable geometry and all 73,257 gas rows. For CPU FP64 the
physical area is 3.08858407346. The CRK volumes sum to 3.08761898752
and the density volumes to 3.08788511865. The deficits are 22.8423
and 16.5433 nominal cell areas, respectively, or 0.03125% and
0.02263% of the domain. Both signs persist on CUDA and in FP32.
This rules out simultaneous exactness, without implying a large
bulk error or failure to converge under refinement.

A nominal uniform collar gives a disc contribution of 2.17721 and
1.64161 cell areas on three enclosing squares. The nominal calculation
does not infer uniform gradients from similar volumes. Maple 122
also sums the actual gas coefficients at three circular cuts,
using $\sum_{i\in S}(M_i+B_i X_i^T-\Omega_i I)-\pi R^2 I$.
At $12\Delta x$ the FP64 diagonal deficits agree with the nominal
estimates and the off-diagonals are below $3\times10^{-13}\Delta x^2$.

## What remains feasible

The aligned construction is a useful check on force signs, work and
locality. For general walls the current data require an affine residual
if the physical force and conservation are retained. Treating that
residual as a measured error still leaves a separate constant-pressure
torque condition. Neither condition determines the incident shock
pressure or the trajectory of the gas.

In particular the [first midpoint](crk-planar-live.md#first-midpoint-overlap-in-the-registered-bow-shock)
drifts initially stationary gas with its old velocity while translating
the disc. An acceleration-only pressure correction cannot change
that predictor position at the registered step size. A distinct
[continuous containment bound](crk-pressure-budget.md) shows what gas
forces would be needed if the initial trace remained bounded by its
startup value. It imposes no cap on a subsequently evolving shock.
Containment of the moving disc and the Sedov blast remains open.

## Reproduction

Use the paired `codex/crk-analytic-walls` checkouts with the source
trees ahead of installed packages on the Python path. Run from the
boundary root with the Warp backend and a fresh process per precision.

```bash
d="$PWD/results/crk-pressure"
mkdir -p "$d"
bash maple/verify_scripts.sh 114_crk_planar_affine 117_crk_planar_bonds 119_crk_pressure_budget
for device in cpu cuda:0; do
    for p in float64 float32; do
        tag="$device-$p"
        export CRK_ROWS="$d/strip-$tag.json"
        export CRK_VOLUMES="$d/volumes-$tag.json"
        export CRK_BAND="$d/disc-band-$tag.json"
        warpSPHCore_PRECISION="$p" python scripts/export_crk_planar_rows.py "$p" "$CRK_ROWS" \
            --device "$device" --volumes "$CRK_VOLUMES" --disc-band "$CRK_BAND"
        bash maple/verify_scripts.sh 115_crk_planar_rows 118_crk_planar_mirror \
            120_crk_planar_sections 121_crk_domain_resultant 122_crk_disc_torque
    done
done
```

A successful script checks its stated identities or data integrity.
The nonzero pressure defects are reported measurements and remain
open. [Measurement notes](../../results/crk-pressure-20261225/README.md)
