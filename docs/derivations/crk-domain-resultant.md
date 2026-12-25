# Enclosed CRK pressure resultants and interior cuts

Freeze the gas positions, supports, apparent volumes and CRK fits. Apply
an affine pressure $p(x)=p_*+g\cdot(x-x_*)$ to the existing real-pair force

$$
F_{ij}=-(p_i+p_j)K_{ij},\qquad K_{ji}=-K_{ij},
$$

where $K_{ij}$ includes both volume factors and the antisymmetrized
corrected gradient. Take the exact row target as $F_i^*=-\Omega_i g$,
with the positive area weight $\Omega_i$ specified by the target. Keep
it distinct from the apparent volume in $K_{ij}$. For an acceleration
target $-g/\rho_i$, for example, $\Omega_i=m_i/\rho_i$. All planar
forces are per unit out-of-plane depth. Write $D_S$ for the target
minus the available net force on a set of gas rows $S$.

## Enclosed domain

The real-pair sum over the enclosed gas vanishes for every pressure
because its internal forces cancel in pairs. The same is true for
an antisymmetric auxiliary exchange confined to this gas. For the
gas region $G$ with outward normal $n_G$, the physical pressure force
on the gas is

$$
-\int_{\partial G}p n_G\,d\ell=-|G|g.
$$

Thus $D_G=(|G|-\sum_i\Omega_i)g$. Exact affine row forces with the
physical pressure load require $\sum_i\Omega_i=|G|$. For an enclosure
of area $A_{\rm box}$ containing a fully wetted disc of radius $R$,
$|G|=A_{\rm box}-A_D$ with $A_D=\pi R^2$. The gas force on the disc
interface is $+A_Dg$, since there $n_G$ points into the disc. The
disc receives $-A_Dg$. The outer boundary contributes
$-A_{\rm box}g$ to the gas. At constant pressure both closed boundary
resultants vanish independently. Hence the resultant condition
allows constant equilibrium even when individual row forces fail it.

## Square cut enclosing a disc

Let $Q$ be an interior square aligned with the uniform bulk lattice,
with cuts halfway between rows of spacing $\Delta x$. It contains
the whole disc and has a bulk collar wide enough that every real pair
crossing the cut has exactly the uniform bulk data, including the fit,
support and apparent volume $V_\infty$. Let $N_Q$ be the number of sites
in the complete square, so $A_Q=N_Q\Delta x^2$.

For the cut resultant, fill the hole algebraically and consider the
complete uniform lattice. This leaves the crossing pairs unchanged.
On the complete lattice, constant pressure gives zero force by parity
and the discrete first moment gives each site's affine force
$-V_\infty g$, as in the [aligned derivation](crk-planar-affine.md#start-with-the-gas-pair).
Summing over the filled square cancels its internal pairs, including
pairs near the artificial cut corners. The original gas therefore
receives the unchanged cut force

$$
F_{\rm cut}=-N_Q V_\infty g=-\sigma A_Q g,
\qquad \sigma=V_\infty/\Delta x^2.
$$

Together with the physical disc load the deficit is

$$
D_S=(\sigma A_Q-A_D-\sum_{i\in S}\Omega_i)g,
\qquad S=\{i:x_i\in Q\cap G\}.
$$

The cut samples the discrete bulk stress, while the disc area is the
physical $\pi R^2$. If all retained $\Omega_i=V_\infty$, write
$N_{\rm miss}=N_Q-|S|$. The coefficient becomes
$N_{\rm miss}V_\infty-\pi R^2$, or
$\sigma N_{\rm miss}\Delta x^2-\pi R^2$. With different target
areas near the disc, use their actual sum. Disc position can affect the
sites removed and the target areas. Increasing the square preserves the
deficit when the added rows all have $\Omega_i=V_\infty$. If the cut
collar differs from uniform bulk, use the actual crossing-pair sum.

A conservative gas correction wholly contained in $S$ cannot supply
$D_S\ne0$. Supplying it through additional flux across the cut transfers
$-D_S$ to the exterior gas. Exact row targets there would then require
a compensating exchange. A nonzero whole-domain deficit rules out
such compensation inside the enclosure. For $g=0$ the cut and disc
forces both have zero resultant, a separate test from row equilibrium.

## Flat strip and the sharp force bound

On a flat strip, let $y_i$ be the distance from the physical face,
$n$ the gas-side normal, and $p=p_w+g_n y$ with fixed face pressure
$p_w$. Define $B_{n,i}=2\sum_j K_{ij}\cdot n$ and
$M_{nn,i}=\sum_j(K_{ij}\cdot n)(y_j-y_i)$. The gas force on row $i$
along $n$ is $-p_w B_{n,i}-g_n(y_i B_{n,i}+M_{nn,i})$. The sums over
the strip satisfy

$$
\sum_{i\in S}(y_i B_{n,i}+M_{nn,i})
   =\sum_{i\in S,j\notin S}(K_{ij}\cdot n)(y_i+y_j).
$$

At fixed $p_w$ the physical face load has zero derivative in $g_n$.
The strip deficit due to the normal slope is therefore
$D_n=g_n\sum_{i\in S}(y_i B_{n,i}+M_{nn,i}-\Omega_i)$. Include every
crossing pair for a finite strip, including the lateral cuts. The
constant-pressure deficit is separately
$p_w(\sum_{i\in S}B_{n,i}-L)$, where $L$ is the wall length assigned
to the strip.

For a laterally repeating strip of $N$ layers per column, with first
centre at depth $\delta$ and $\Omega_i=V_\infty$, opposite lateral
contributions cancel. Suppose the upper cut is in uniform bulk.
For a query-minus-source offset with normal component $r_n<0$,
there are $-r_n/\Delta x$ crossing pairs per column. Their mean
midpoint is at the cut $y_c=\delta+(N-1/2)\Delta x$. Oddness of the
pair gradient and the normal moment $-\sum_r K_n(r)r_n=V_\infty$
give

$$
2\sum_{r_n<0}(-r_n/\Delta x)K_n(r)=V_\infty/\Delta x.
$$

The gas force across the upper cut is therefore
$-(V_\infty/\Delta x)(p_w+g_n y_c)$ per column.
This yields $D_n=g_n(V_\infty/\Delta x)(\delta-\Delta x/2)$, which
vanishes at the half-spacing phase.

Let $e_i$ be the signed normal force error after any redistribution
with the same resultant. Since $\sum_i e_i=-D_n$, the acceleration
error satisfies

$$
\max_i \frac{|e_i|}{m_i}
  \ge \frac{|D_n|}{\sum_{i\in S}m_i}.
$$

The bound is sharp over unrestricted signed redistributions with this
resultant. Take $e_i=-m_i D_n/\sum_jm_j$. After subtracting the
corresponding common acceleration defect, the remaining zero-sum
normal correction on an aligned column can be decomposed into
[nearest normal bonds](crk-planar-affine.md#normal-flux) by cumulative
sums. Positivity, a specified torque or a smaller support may make the
bound unattainable for a particular class of wall closures.

## Torque

Use $x\wedge F$ for planar torque and take moments about $c$. The
physical pressure torque on the enclosed gas is
$-\int_G (x-c)\wedge g\,dA$. The discrete target is
$-\sum_i\Omega_i(x_i-c)\wedge g$. The real-pair torque is
$\sum_{i<j}(x_i-x_j)\wedge F_{ij}$ and must be retained when the
corrected gradients are noncentral. Central auxiliary exchanges add
zero net torque. If the real-pair torque vanishes, exact torque for
every $g$ additionally requires equality of the discrete and physical
first area moments.

For the disc cut, the physical disc force has moment
$A_D(c_D-c)\wedge g$, where $c_D$ is the disc centre. If the uniform
bulk pairs are central, the same filled-square argument gives cut
moment $-\sigma\int_Q(x-c)\wedge g\,dA$. Compare these moments and the
internal real-pair torque with the discrete torque target for
$S$. A vanishing force deficit alone leaves this comparison open.
