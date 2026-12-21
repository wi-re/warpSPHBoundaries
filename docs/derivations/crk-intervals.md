# One-dimensional B7 wall integrals for CRKSPH

Let the fixed solid interval be $E=[a,b]$ with $a<b$, allowing either
endpoint to be infinite. Let $x$ be the query, $s$ the source point,
$r=x-s$ the signed displacement used by Core, and $H>0$ a fixed support.
In one dimension $W(r;H)=C_1 b_7(|r|/H)/H$, where

$$
t_j=(7-2j)/7,\qquad c_j=(-1)^j\binom{7}{j},\qquad
b_7(q)=\sum_{j=0}^3 c_j(t_j-q)_+^6,\qquad C_1=823543/92160.
$$

Here $(z)_+=\max(z,0)$. The exact Maple normalization integrates the
existing B7 polynomial on each of its four radial spans and recovers
Core's $C_1$. The formulas below use geometric length measure. [Core B7](../../../warpSPHCore/src/warpSPHCore/kernels/kernelFunctions/B7.py) · [Maple profiles](../../maple/kernel_profiles.mpl)

## Occupancy and signed raw moments

Define $M_k=\int_E r^k W(r;H)\,ds$ for $k=0,1,2$. Let
$l=\operatorname{clip}((x-b)/H,-1,1)$ and
$u=\operatorname{clip}((x-a)/H,-1,1)$. The change of variable $r/H$
reverses the endpoints. Split $[l,u]$ into its negative and positive
parts. On the positive radial axis the corresponding intervals are
$[l_-,u_-]=[-\min(0,u),-\min(0,l)]$ and
$[l_+,u_+]=[\max(0,l),\max(0,u)]$. For $0\le L\le U\le1$ define

$$
J_k(L,U)=\sum_{j=0}^{3}c_j\sum_{m=0}^k(-1)^m\binom{k}{m}t_j^{k-m}
\frac{(t_j-L)_+^{7+m}-(t_j-U)_+^{7+m}}{7+m}.
$$

Expanding $q^k=(t_j-(t_j-q))^k$ on each active layer and integrating
gives $J_k(L,U)=\int_L^U q^k b_7(q)\,dq$. Thus

$$
M_k=C_1H^k[J_k(l_+,u_+)+(-1)^k J_k(l_-,u_-)].
$$

$M_0=\lambda$ is dimensionless. $M_1$ has units of length and is
positive for a wall to the left of the query. It equals $-m_1$ in the
boundary interface, which uses $s-x$ for value moments. $M_2$ has units
of length squared. An empty clip gives zero. Full support gives
$(1,0,H^2/21)$. The same clips apply to a left or right half-line and
the moments add on disjoint intervals. The finite sum uses four layer
deficits per radial endpoint shared by all moment orders. For close
endpoints the difference of powers can be factored by the difference of
the two deficits. [Boundary moment conventions](../discretization-interface.md#term-requests-plan-step-11)

## Spatial derivatives and the oriented point trace

For a finite endpoint $e$, define $F_k(e)=(x-e)^k W(x-e;H)$ and the
oriented trace $T_k(e)=n_E(e)F_k(e)$, with $n_E(a)=-1$ and $n_E(b)=+1$.
One-dimensional surface measure assigns unit weight to each endpoint.
Infinite endpoints and endpoints at or beyond the support have zero
trace. At fixed $a,b,H$, $\partial_x(r^k W)=-\partial_s(r^k W)$, giving

$$
\partial_x M_k=F_k(a)-F_k(b)=-[T_k(a)+T_k(b)].
$$

This includes the derivative of the explicit displacement power. In the
boundary interface, $\partial_x M_0=G$ and $\partial_x M_1=\lambda-C$.
The derivative of $M_k$ and each oriented point trace have units
$L^{k-1}$. The support boundary introduces no term because $W(H)=0$.
Traces at internal cuts cancel when adjacent intervals have the same
weight. The gas-side normal of an impermeable interface is opposite the
solid-side normal used here. These traces are inputs to a surface model.
[Core raw CRK moments](../../../warpSPHCore/src/warpSPHCore/crk/crk_moments.py)

## Owen scalar gradient norm

Maple verifies $-b'_7\ge0$ by converting the derivative on each radial
span to Bernstein coefficients. The coefficients are nonnegative, so
integration of the absolute kernel gradient reduces to endpoint values on
the two radial intervals. In physical units the result is

$$
U_E=\int_E |\partial_x W|\,ds
=\frac{C_1}{H}\left[b_7(l_-)-b_7(u_-)+b_7(l_+)-b_7(u_+)\right].
$$

For a single side $U_E=|G|$. With full support $G=0$ and
$U_E=2W(0;H)>0$. The length integral has units $L^{-1}$. A continuum
contribution to the one-dimensional Owen statistic would use
$H^2\int_E\nu(s)|\partial_x W|\,ds$, with number density $\nu$ in
$L^{-1}$, before any lookup. The apparent-volume count uses
$\int_E\nu(s)W\,ds$ before taking the reciprocal. Scatter moments use the
measure $\nu(s)V(s)\,ds$ and source supports from the wall state. A
constant factor $\nu V$ would multiply the geometric moments at fixed
source $H$. A varying support moves the kernel cuts and changes the
integrals. The registered solver uses gather for the Owen statistic and
apparent volume, and scatter for the raw CRK solve. [Owen statistic](../../../warpSPH/src/warpSPH/modules/adaptiveSupport/_warp_psi0.py) · [CRK factor calls](../../../warpSPH/src/warpSPH/modules/crk/terms.py)

## Exact checks on the registered geometry

`woodwardColellaWalls` defaults to 1D CRKSPH with B7 and Owen. Its 1032
cell centres include sixteen sampled wall layers at each end of gas in
$[-0.5,0.5]$. The spacing is $\Delta x=10^{-3}$ and the configured
initial support before the stage's Owen iteration is $H=4\Delta x$.
The end solids occupy $[-0.516,-0.5]$ and $[0.5,0.516]$ in the geometric
reference. For the four intersecting rows on each end the solid is
equivalent to its half-line within the initial support. [Registered case](../../../warpSPH/src/warpSPH/cases/compressibleWalls/woodwardColellaWalls.py) · [Initializer](../../../warpSPH/src/warpSPH/cases/compressibleWalls/common.py)

At the first nominal left row, Maple yields $M_0=0.2871659866$,
$M_1=2.988995188\times10^{-4}$, $M_2=3.639193386\times10^{-7}$ in
their respective length units, and $\partial_x M_0=-384.4841313$ in
inverse length. The right row reverses $M_1$ and $\partial_x M_0$.
Maple compares the layer formulas against direct symbolic integration of
the original pieces in world coordinates, including differentiation of
the full integrand. The checks also cover point traces, reflection,
the gas and solid complement, contact, tangency and a finite interval
with both endpoints in support. These checks establish geometric
integrals at fixed support. The gas closure, RK surface weighting, and
momentum and energy coupling require separate model and consumer checks.
[Exact derivation and checks](../../maple/77_crk_interval.mpl)

```sh
bash maple/verify_scripts.sh 77_crk_interval
```

The initializer was also run on Warp CPU in separate FP32 and FP64
processes. The four intersecting fluid rows and one exterior-support row
on each end were passed to `checkWallRow` as exact binary rationals. The
wall endpoints at $-0.5$ and $0.5$ are exactly representable. For example,
the first FP32 row on the left gives $M_0=0.2871570123$ and the first
on the right gives $M_0=0.2872028474$ from the slightly asymmetric
initialized positions. Those are exact-input reference values for the
geometric integrals. [Initializer inputs](../../results/crk-interval-20261221/initial-state.log) · [Maple evaluation](../../results/crk-interval-20261221/maple.log)

To capture the inputs, run this Python snippet from the checkout with the
warpSPH environment, once per `precision` value. Pass the printed Maple
statements to `checkWallRow` in the same session after reading the reference
script. Keep the output under `results/`.

```python
from warpSPHBootstrap import bootstrap

precision = "float32"  # or "float64" in a fresh process
bootstrap(precision=precision)

from warpSPH.cases.compressibleWalls.woodwardColellaWalls import woodwardColellaWallsCase as case
from warpSPH.runner import CaseSpec, prepareContext

spec = CaseSpec(caseName=case.name, scheme=case.scheme, params=dict(case.params))
spec = spec.merged(**case.defaults).merged(device="cpu", precision=precision)
state = case.buildSystem(prepareContext(case, spec)).state
for row in (*range(16, 21), *range(1011, 1016)):
    xn, xd = state.positions[row, 0].item().as_integer_ratio()
    hn, hd = state.supports[row].item().as_integer_ratio()
    print(f'checkWallRow("{precision}",{row},{xn}/{xd},{hn}/{hd}):')
```
