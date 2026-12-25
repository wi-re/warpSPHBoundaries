# Constant and affine pressure forces at an aligned CRK wall

Exact cancellation of the constant-pressure row forces is possible with
nonnegative normal traction on the nominal bottom wall of `bowShock`.
The normal affine response needs a signed redistribution with zero
resultant. A tangential pressure gradient exposes a separate obstruction:
the missing CRK pair term has a resolved tangential component even at
a stationary flat slip wall.

This calculation uses the aligned, uniform, reflected B7 stencil of
[Maple 112](../../maple/112_crk_flat_residual.mpl). The spacing is
$\Delta x=13/2000$, the support is $H=4\Delta x=13/500$, the nominal
density is $\rho_0=7/5$ and the nominal pressure is $p_0=1$. The gas-side
normal is $n$, the wall tangent is $t$, and row $i$ is at
$y_i=H d_i=(i+1/2)\Delta x$ for zero-based $i$. This is a local flat
reference on the registered geometry. It holds positions, supports,
volumes and the completed CRK fit fixed, and applies exact pressure
basis fields to the pressure operator alone. The affine derivatives
can be taken about the positive uniform pressure.

## Start with the gas pair

warpSPH's `computeCrkSPHPair` in `modules/crk/_warp_accel.py` uses the
force $-(p_i+p_j)V_iV_j$ times the antisymmetrized corrected gradient.
The arithmetic-mean volume option gives the same product on this
uniform stencil. The usual CRK caller passes the stage volume and
correction from `modules/crk/operators.py`; Core supplies B7 point
evaluation and `computeKernelGradientCRK`. Equal fits and supports
reduce the antisymmetrization to a single odd gradient on this
lattice. With $z=(u,v)/4=(x_i-x_j)/H$, write it as
$C_2 K(z)/H^3$. Here $K=\nabla_z w+Dzw$, with
$D=H^2\partial_y B_y$ and $T=\sum w$, as derived in the
[constant-pressure check](crk-planar-live.md#what-exact-balance-would-require-on-that-lattice).
Using $V=H^2/(C_2 T)$, set $\sigma=V/\Delta x^2=1.000002218094611$.
Then $V^2 C_2/H^3=\sigma\Delta x/(4T)$.

Take the column centre at $x=0$ on the face. For
$p(x,y)=p_w+g_t x+g_n y$, the pair pressure is
$2p_w+H[2d_i g_n-z_t g_t-z_n g_n]$. Summing the complete stencil gives
$-V(g_t t+g_n n)$ by the differentiated CRK identities
$\sum K=0$ and $\sum K\otimes z=-T I$. The target is the **discrete**
affine force on volume $V$, in particular for a geometry where $V$
and $\Delta x^2$ differ.

The real-gas sum keeps $v\le i$. Its unique rowwise correction to
the complete result is the omitted force on $v\ge i+1$. Define all
sums below over those missing offsets and the full tangential stencil.

$$
f_i=-\frac{1}{2T}\sum K_n,\qquad
b_i^a=\frac{1}{4T}\sum z_a K_a,\qquad c_i=d_i f_i+b_i^n.
$$

Each term with one tangential factor is odd in $u$ and drops out.
The force per column and per unit out-of-plane depth is

$$
F_i^{\rm req}=\sigma\Delta x\left[
       f_i p_w n + H\left(c_i g_n n+b_i^t g_t t\right)\right].
$$

| Row | $d_i$ | $f_i$ | $c_i$ | $b_i^t$ | $H c_i/(\Delta x f_i)$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.125 | 0.8073669024 | −0.02407913720 | −0.06829876153 | −0.1192971232 |
| 2 | 0.375 | 0.1872925195 | +0.02274399269 | −0.007893221143 | +0.4857426820 |
| 3 | 0.625 | 0.005340578031 | +0.001335144508 | −0.0001047085543 | +1 |
| 4 | 0.875 | 0 | 0 | 0 | — |

An offset with positive $v$ enters exactly $v$ rows. The linear
reproduction identity along $n$ gives $\sum_i f_i=1$. For the normal
gradient, the same counting gives
$\sum_{i=0}^{v-1}d_i=v^2/8$ and
$\sum_{i=0}^{v-1}(z_n-2d_i)=0$ for each $v$. Thus
$\sum_i c_i=0$ exactly. For the completed startup state,
$p_w=p=p_0/\sigma$ from the original uniform specific energy and
$\rho=m/V$. The required constant force is therefore
$p_0\Delta x f_i n$ on each row and $p_0\Delta x n$ in total.
For an independently specified stage pressure $p_w$, the total is
$\sigma p_w\Delta x n$.

A normal-only traction keeps the tangential pressure-force error at
$-\sigma\Delta x H b_i^t g_t t$ regardless of its normal weights.
The first row loses $-4b_0^t=27.32\%$ of the complete tangential
force magnitude. The missing coefficients sum to $-0.0762966912240$.
With a pressure gradient of one pressure unit per metre,
$\sigma\Delta x H=1.69000374857989\cdot 10^{-4}\,\mathrm{m}^2$
and $m=5.915\cdot10^{-5}$ in mass per depth units. The first-row
correction is $-1.15425\cdot10^{-5}$ force per depth along $t$,
or $-0.195140\,\mathrm{m}\,\mathrm{s}^{-2}$, for the tangential
gradient. For the normal gradient it is $-4.06938\cdot10^{-6}$
force per depth, or $-0.0687977\,\mathrm{m}\,\mathrm{s}^{-2}$.
The normal changes are balanced by rows 2 and 3.

## Pressure trace, row location and moment

The normal slope can be recovered algebraically while preserving
the resultant. The coefficients $c_i$ move normal force between rows
and sum to zero. A fixed lift $f_i$ of a single wall trace $p_w$ supplies
only the first term. At fixed $p_w$, the exact gradient response has
both signs, so changing that single scalar trace cannot give the
required response on every row. For $f_i>0$, the effective pressure
sampling depth for the required normal row force is
$\ell_i=Hc_i/f_i$. It is the missing pairs' weighted mean midpoint
depth, since each pair multiplies the pressure at its midpoint by two.
The first row needs an affine extrapolation across the face
($\ell_0=-0.119297\,\Delta x$). Rows 2 and 3 sample at positive
effective depths.

A reconstructed **face pressure** has its own first moment. Exact
reconstruction from gas pressures at fixed positive depths needs
coefficients that sum to one and have zero depth moment. Positive
coefficients cannot give that moment. For an affine field in this
column, $(3p_{\rm near}-p_{\rm next})/2$ from the first and second gas
pressures gives the exact face trace.

The constant **force distribution** is applied to the gas row
positions. Its centroid is $\sum_i f_i y_i=0.6979736756045855\,\Delta x$.
Imposing a zero normal centroid on this distribution would contradict
exact constant-pressure balance row by row. A normal translation of
a force along its line of action leaves its torque and rigid rotational
work unchanged. For a normal reaction on the flat face, the lever
that matters is the tangential coordinate of the face pressure.
Replacing a finite face interval with a column-centred point
preserves the affine pressure resultant on that interval but changes
the torque about its centre by the resolved face pressure moment
$g_t\Delta x^3/12$. A tangential completion force at the gas row
would also have the lever $y_i$ about its projection onto the face.
That force cannot be attributed to physical normal pressure traction.

The flat calculation gives constraints on a closure. Extending them
to curved, disordered or evolving supports, or qualifying any
compatible work and containment law, remains open.


## A nearest-bond representation in the flat wall band

The missing force has an exact local representation as a normal wall load
and the divergence of stresses on the nearest real lattice bonds. This
factorizes the row deficit of the unchanged gas operator. The support lies
in the first three gas rows, with bonds one spacing long.

Orient each bond in the positive coordinate direction. A bond of scalar
force $J$ gives $-Je$ to its lower-coordinate endpoint and $+Je$ to
the other, where $e=t$ or $e=n$. The same formulas give pressure
impulses after time integration. Each bond is antisymmetric and central,
so it transfers linear momentum and produces zero net torque.

### Normal flux

For a column at $x_k$, write the wall trace as $p_w(x_k)=p(x_k,0)$.
Place the required column load $\sigma\Delta x\,p_w(x_k)n$ on row zero
and its reaction at $(x_k,0)$. These forces share a line of action.
For the normal bond $r\to r+1$, define the tail fractions

$$
A_r=\sum_{i>r} f_i,\qquad C_r=\sum_{i>r} c_i.
$$

With zero flux into the fourth row, the unique upward bond force with this
wall load is $J^n_{k,r}=\sigma\Delta x[A_r p_w(x_k)+H C_r g_n]$.
For an omitted vertical offset $v>r+1$, the tail contains $v-r-1$
rows and

$$
\sum_{i=r+1}^{v-1}(2d_i-z_n)=\frac{(r+1)(v-r-1)}4 .
$$

Substitution in the sums for $f_i,c_i$ gives
$C_r=(r+1)A_r/8$. Hence

$$
J^n_{k,r}=\sigma\Delta x\,A_r\,
     p\left(x_k,\frac{r+1}{2}\Delta x\right).
$$

The first bond uses the first gas pressure and $A_0=0.192633097573493$.
The second uses the arithmetic mean of the first two gas pressures and
$A_1=0.005340578031093$. Both are compressive for positive contributing
gas pressures, for either sign of $g_n$. Their magnitudes are bounded
by $\sigma\Delta x A_r$ times the larger of those pressures. Positivity
of the wall load separately requires $p_w(x_k)\ge0$. Even positive gas
pressures can extrapolate to a negative face trace. In this decomposition
$\sigma p_w\Delta x$ is the required discrete wall force at arbitrary
stage pressure, with the nominal physical $p_0\Delta x$ recovered at
startup.

Retaining the positive wall lift $f_i$ through the rows requires only
$J^n_{k,r}=\sigma\Delta x H C_r g_n$ on the normal bonds. In that
representation, the bond forces reverse sign with $g_n$.

### Tangential flux and the patch ends

Let $\bar p_{k+1/2,i}$ be the arithmetic mean of the two real gas
pressures at the ends of a tangential bond. Use

$$
J^t_{k+1/2,i}=-\sigma H b_i^t\,\bar p_{k+1/2,i}.
$$

The force on column $k$ is
$J^t_{k-1/2,i}-J^t_{k+1/2,i}=\sigma\Delta x H b_i^t g_t$.
The pressure means keep these stresses compressive for positive gas
pressure. The magnitudes are bounded by the larger endpoint pressure
times $-\sigma H b_i^t$, with multipliers per $\Delta x$ of
$0.2731956521$, $0.03157295460$ and $0.0004188351462$ on the three
active rows. Translating all stresses on a row by the same constant
preserves this force difference but changes the end flux and bond
work. The pressure mean specifies one such choice.

Summing over $N$ adjacent columns on any active row gives the required
tangential force $N\sigma\Delta x H b_i^t g_t$. It must equal the
difference of the two end stresses. This is momentum exchanged with the
surrounding gas through the end bonds. A closed patch has zero net
horizontal force from its internal bonds and normal wall forces, so it
cannot achieve the affine target for $g_t\ne0$, even with signed bond
forces. The restriction holds for each row because a normal bond carries
no tangential momentum. For a periodic closed row the same telescoping
condition applies. A nonzero globally affine slope is incompatible with
periodic pressure. Cropping a strip drops its end forces and relocates its
balance error to the end columns. The end stresses also carry the
tangential force's moment about the wall, with lever $y_i$.

### Pressure work

For a bond oriented along $e$ from $L$ to $R$, kinetic power is
$J(v_R-v_L)\cdot e$. The internal-energy increment must carry the
opposite power. For a compressive bond the gas heats during approach and
cools during separation. A semidiscrete equal split gives each endpoint
half of that internal power and yields a conservative total-energy flux
$J(v_L+v_R)\cdot e/2$ across the bond. Finite impulses use the velocity
midpoint from the common before-and-after state to match kinetic work
when multiple forces act in a step. For the normal wall force $F_w$
on row zero, the gas internal power is $F_w\cdot(u_w-v_0)$. This makes
the total power $F_w\cdot u_w$ and gives zero external work for a fixed
wall. Finite-step internal-energy positivity, entropy and the partition
of internal work are separate requirements.

These are pressure-driven exchanges. They act at positive clearance,
including when the gas velocity is zero. The gas pair law remains the
starting operator everywhere. The auxiliary exchanges act on the wall-band
deficit alone. In warpSPH, the existing `modules/compSPH/pairWork.py` and
`workReduction.py` account for compatible stage work, including external
wall work. The equal split verifies a mechanical identity for this
comparison. The bounds and exactness concern the aligned chart. Curved
patches, patch ends, evolved supports and live containment remain open.

## Reproduce

Run `bash maple/verify_scripts.sh 114_crk_planar_affine` from the
checkout. [Maple 114](../../maple/114_crk_planar_affine.mpl) imports
the exact fit and constant result from Maple 112 and independently
sums the existing real-gas and complete pair forces on each of the
three pressure bases. It checks each component and row, the normal
resultant, the face pressure extrapolation and the affine face moment.

Run `bash maple/verify_scripts.sh 117_crk_planar_bonds` for the bond
factorization. [Maple 117](../../maple/117_crk_planar_bonds.mpl) checks the
bond divergence against the direct pair-force deficit for each pressure
basis on a flat strip, including its end fluxes, the two pressure levers
and the mechanical work identities.
