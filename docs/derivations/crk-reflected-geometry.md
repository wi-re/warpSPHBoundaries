# What the planar reflected control can establish

The [moving comparison](crk-moving-measure.md) found a discrepancy
even after allowing the phase and spacing of a uniform lattice to
vary freely. The existing reflected-query control retains the actual
gas geometry. Its search and sign conventions extend to the raw CRK
moments. The user approved the [live 1D comparison](crk-reflected-live.md)
on 22 December 2026. It changes the missing measure and keeps the
physical endpoint traction and work laws.

## Candidate coverage

Let $b$ be a stationary planar face with unit normal $n$ toward the
solid. Write $d_i=n\cdot(b-x_i)>0$ and let $R=I-2nn^T$ reflect a
vector. The image of $x_j$ is $y_j=x_j+2d_j n$. Then

$$
 \|x_i-y_j\|^2=\|x_i-x_j\|^2+4d_i d_j.
$$

A contributing image at radius $H_i$ or $H_j$ therefore has an
ordinary gas pair within $\max(H_i,H_j)$. In 1D the two distances
are $d_i+d_j$ and $|d_i-d_j|$. This includes $i=j$ when $2d_i<H_i$.
The self image has nonzero separation. Dropping it along with
zero-distance gas gradients is incorrect.

Core's compact hash search uses the maximum support for
`SuperSymmetric`. The solver builds that list in the Owen iteration
or uses its existing grid, then obtains the stage pair list after
the support update. Clamping only shrinks support. The inequality
proves coverage for a valid gas list at the radius of each operation.
It does not prove list lifetime, finite precision at a support rim,
or that a particular kernel consumes self pairs. It cannot justify
using a stale list after growth. No second neighbour list, duplicate
particle state or global fit is mathematically necessary on a plane.

For a finite planar patch the reflected point must also belong to
the intended solid. Corners, overlapping caps, periodic images,
curved boundaries and moving-wall work require separate analysis.
See the [translating piston](crk-piston.md) and the
[disc search and startup force](crk-disc-reach.md).
The two registered 1D intervals have disjoint caps and sufficient
depth on the checked inputs.

## Signed moments and derivatives

In 1D let $r=x_i-y_j$ and $u=(2b-x_i)-x_j=-r$. Define
$F_k(r,H)=r^k W(r,H)$, $k=0,1,2$. Reflecting the **query** against
the original gas gives

$$
 F_k(r,H)=(-1)^k F_k(u,H),\qquad
 \partial_{x_i} F_k(r,H)=(-1)^{k+1} F_k'(u,H).
$$

As in the CRK spatial derivative, hold the donor positions, volumes,
radii and face fixed while differentiating, including for a self
image. The variation of an entire particle configuration is a
different derivative. The gradient norm in Owen is unsigned.
Gather uses $H_i$. Scatter uses $H_j$ and the source volume $V_j$.
An even extension of source mass and volume would supply the
same factors $m_j V_j$ and $V_j^2$ in the two legacy density sums.
Reflecting the normal velocity about a prescribed speed $w$ gives
$2w-v_j$ in 1D. None of these identities supplies a new face
pressure, a second pressure force or a reason to omit wall work.

[Maple 102](../../maple/102_crk_reflected_geometry.mpl) checks the
two signs on every B7 panel and counts directed image contributions
at the recorded incoming radii. On the reflecting side of the
43-frame FP64 shock export, 392 scatter pairs are active. Of these,
41 lie outside the query radius and 26 reach a query whose own
radius misses the face entirely. The peak skipped $H_j W$ is
0.01711. In the 1,059-frame FP32 export the counts are 6,712,
411 and 231 respectively. Filtering by gather alone loses signal.
The experiment's existing single solid source radius $H_b$ and
homogeneous density are distinct from this donor-wise scatter.

## A positive equilibrium distribution for common support

Consider the nominal stationary lattice, all lengths in spacings,
with one common $h=H/\delta$. Reflection fills the missing lattice
exactly. The full gas plus image count $S=\sum_k W(k,h)$ and
absolute gradient statistic are independent of row. Thus one
deterministic unweighted Owen lookup at identical input supports
gives the same trial radius on every row. For a common trial radius
in $[2,6]$, the registered equal-mass clamp gives
$\min(h,4/S)$, still in $[2,6]$ because $S<2$. This statement
depends on using the same full measure for the clamp. It gives
no bound on a general Owen update or an evolving nonuniform cloud.

Use $h$ now for the retained common radius. Define $W_k=W(k,h)$,
$T_k=-\partial_k W(k,h)$ for positive offsets, and

$$
 M=2\sum_{k>0} k^2W_k,\qquad L=2\sum_{k>0} k T_k .
$$

The uniform apparent volume is $1/S$. In a fixed donor basis
$(1,k)$, the linear fit has diagonal moment matrix
$\operatorname{diag}(1,M/S)$. Its derivative has off-diagonal
entry $L/S$. Differentiating the reproduction equations with
right-hand side $(1,x)$ at $x=0$ gives the derivative of the
shape at a positive donor offset,

$$
 G_k=\frac{T_k M+k W_k(S-L)}{S M},\qquad
 G_{-k}=-G_k,\qquad 2\sum_{k>0} kG_k=1 .
$$

[Maple 103](../../maple/103_crk_uniform_support.mpl) proves $G_k>0$
for every active positive offset throughout $2\le h\le6$.
Multiply $W_k,T_k$ by $h^7$ to clear denominators and split at
every support entry and B7 knot. On each of nine panels all
Bernstein coefficients of the scaled numerator are nonnegative
with a positive coefficient. Check panel endpoints separately.
A newly admitted site has zero weight exactly on the rim.
At $h=4$ the derivatives also match the direct differentiated
moment solve. The interval is an analysis range around the
registered radius, with no proposed runtime cutoff.

After the equal-energy legacy density update, $P_i=S$ in units
of physical pressure. For gas row $i\ge0$ at $i+1/2$ from the
left face the missing inward load in physical units is

$$
 B_i=2\sum_{k>i}G_k\ge0,\qquad
 \sum_i B_i=2\sum_{k>0} kG_k=1.
$$

The pressure and volume factors cancel. Each positive offset
crosses the cut exactly $k$ times. These are the unique loads
that would cancel every row at this state with unit physical
reaction. The live trace at uniform EOS pressure would give $S$,
so any unit-sum allocation of that trace leaves total residual
$1-S$. At $h=7/2$ it vanishes. At the registered $h=4$ it is
$2^{-21}$. The [fixed-support comparison](crk-measure-transfer.md)
resolves the actual projection error at this radius. Positivity
of the equilibrium distribution does not carry over to arbitrary
particle positions, and the force identity does not establish
stability, entropy production or affine consistency.

## Reproduction and scope

Use the inputs from the [moving comparison](crk-moving-measure.md).

```bash
set -eo pipefail
in=results/crk-continuation-20261221
out=results/crk-rest-20261222
for file in "$in"/support-*-cuda.json "$in"/dense32.json; do
    name=$(basename "$file" .json)
    CRK_SUPPORT="$file" bash maple/verify_scripts.sh 102_crk_reflected_geometry > "$out/$name-102.log"
done
bash maple/verify_scripts.sh 103_crk_uniform_support > "$out/103-uniform.log"
```

The existing [replay](../../scripts/export_crk_support.py) uses
Core particle search at reflected queries. Core already owns B7
point evaluation and the CRK moment solve. warpSPH supplies
the support update, clamp, interval continuation and wall loads.
The existing mDBC reflected velocity samples serve a different
closure. The initial survey found no reflected CRK scatter stage or
support-wide sign proof in Core, warpSPH or warpSPHPlotting. The
paired solver branch now includes the approved 1D scatter experiment.
The geometric checks above remain independent of its implementation.
