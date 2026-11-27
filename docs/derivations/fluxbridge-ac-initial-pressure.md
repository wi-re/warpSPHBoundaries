# ACSPH dam-release initial pressure

For a rectangular initial column `0 < x < B`, `0 < y < H`, release from rest
has the continuum pressure problem

\[
\nabla^2p=0,\quad p(B,y)=p(x,H)=0,\quad
p_x(0,y)=0,\quad p_y(x,0)=-\rho g.
\]

The top and right faces are exposed to atmosphere. The left wall and bed
impose zero normal initial acceleration in `a = g - grad(p)/rho`.
A hydrostatic column alone violates the right-face condition and therefore is
not a balanced dam-release initial pressure.

Subtract the hydrostatic particular solution and expand the right-face data:

\[
p=\rho g\left[H-y-\sum_{n=0}^{\infty}
\frac{2}{Hk_n^2}\cos(k_n y)
\frac{\cosh(k_n x)}{\cosh(k_n B)}\right],\qquad
k_n=(n+\tfrac12)\pi/H.
\]

The stable ratio is `(exp(k*(x-B))+exp(-k*(x+B)))/(1+exp(-2*k*B))`.
The benchmark initializer uses 256 modes in the input tensor's device/type;
there is no conversion or host assembly. This is an optional diagnostic
**initial pressure**, outside the runtime integration implementation. No
kernel moment, integral profile or coefficient table is supplied by it.

Finite truncation is checked at the actual particle centres. The nx=24 column
has eight by sixteen half-cell-centred sites, `B=2/3`, `H=4/3`, `dx=1/12`.
The regression compares 256 against 512 modes at the unchanged FP32/FP64
budgets, and independently checks the continuum Laplacian, wall derivatives,
top pressure and right-face refinement. Convergence is slower directly on the
right boundary than at interior cell centres. This check does not qualify
arbitrary resolutions/aspect ratios without further refinement checks.

The solution is a continuum initial guess, not an exact equilibrium of the
discrete SPH operator. Density, particle positions, wall planes, physical
models, pseudo-time cap and residual tolerance are held fixed in comparisons.
For a full-width still pool, use hydrostatic pressure with its zero at the
prescribed physical fill plane; the highest particle centre is half a spacing
below that plane.

`scripts/bench/fluxbridge_ac_startup.py` observes selected pseudo-iterations,
initial acceleration/diffusion, surface flags and pressure-extreme locations.
Its explicit readbacks and external snapshots are diagnostics and cannot be
used as throughput or whole-path execution qualification.
