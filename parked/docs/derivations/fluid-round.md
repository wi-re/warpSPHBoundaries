# Ordinary-fluid circle and infinite-cylinder evaluators

## Contract and use

`fluxbridge.CircleEvaluator` and `CylinderEvaluator` provide the complete
`baseline(2)` (15 channels) and `baseline(3)` (28 channels), respectively:

- occupancy `lambda = integral W`;
- source-minus-query first and symmetric second spatial moments;
- kernel gradient `G = integral grad_x W`;
- first kernel-gradient moments `Cov_ij = integral y_i partial_xj W`;
- symmetric kernel Hessian. Sum its diagonal for the kernel Laplacian.

These are ordinary solid boundary integrals. Requests can select, reorder or
repeat entries; combined moment plus derivative degree must be at most two.
Kernel derivatives do not differentiate the moment weight `y = source-query`.
For example, `partial_xj m_i = Cov_ij - delta_ij lambda`.

```python
import numpy as np
from warpSPHBoundaries.fluxbridge import CircleEvaluator, CylinderEvaluator, baseline

# Existing radial-family convention: signed distance to the surface, outward
# from the solid. h is the actual support radius, not half the support radius.
circle = CircleEvaluator(kernel="w2", precision="float32", device="cpu")
values = circle.evaluate([0., .2], [.6, .8], 1., radii=.5)  # (2,15)

axis = np.array([0., 0., 1.])
x = np.array([[.7, 0., 3.], [.2, .3, -5.]])
c = np.array([0., 0., 0.])                    # any point on the axis
radial = x-c-((x-c) @ axis)[:, None]*axis
rho = np.linalg.norm(radial, axis=1)
normal = radial/rho[:, None]
cylinder = CylinderEvaluator(kernel="w2", precision="float32", device="cpu")
batch = cylinder.prepare(rho-.5, normal, 1., radii=.5, axes=axis)
batch.launch()                              # reusable allocation-free Warp action
values = batch.numpy()                      # explicit readback, shape (2,28)
requests = baseline(3)                      # defines output column order
```

Use accurately supplied `d=rho-R` near large-radius surfaces: already-rounded
world coordinates cannot recover a lost small distance. Radii, supports and
directions broadcast over the query count. At the centre/axis, choose any unit
radial normal (perpendicular to the cylinder axis); the result is independent
of that choice. `solid="outside"` returns the full-support integrals minus the
filled-circle/cylinder integrals, representing a circular fluid cavity/tube.
Finite wall thickness needs separate inner/outer radii and their difference.

Supported kernels are W2, W4, W6 and cubic. Default arithmetic is fp32; fp64 and
paired fp32 are explicit alternatives. The default Gauss order is 24, except
for fp64 cubic cylinders, which use 32. Orders 8 through 64 are explicit options;
lower orders do not inherit the default-order acceptance results. Fp64 uses
three fixed arc panels when `|d/h|<1/8`, otherwise one; fp32 modes use one.
Each mode additionally splits at a physical kernel knot when needed.
No per-query quadrature preparation is needed. Frozen launches do not allocate
or perform host dispatch per query. Reprepare after host geometry changes.

Input policy requires finite data, positive radius/support, `d >= -R`, unit
normals/axes and perpendicular cylinder directions. Host preparation normalizes
accepted directions; the unit/perpendicular tolerance is 1e-6 for fp32 modes and
1e-12 for fp64. Radius/support must lie in `[1e-2,1e4]` for fp32 modes and
`[1e-4,1e4]` for fp64. Support square and inverse square must fit the storage
precision. These are conditioning policies, not certified accuracy bounds.

## Dimensional reduction

Let `a` be a unit axis, `n` the outward radial query direction, and `t` the
circumferential direction. Geometry is determined by `rho/h,R/h`; `a,n` only
rotate the invariant outputs. No axial query coordinate enters.

For unit support and transverse radius `s`, integrate the **3D** kernel along
the axis:

```
w(s) = integral W(sqrt(s²+z²)) dz
p(s) = -integral z² W(sqrt(s²+z²)) dz
l(s) = integral (W'(r)/r) dz
M(s) = integral_0^s u w(u) du
A(s) = integral_0^s u p(u) du.
```

All axial integrals have compact integration limits
`|z| <= sqrt(1-s²)`, split at physical kernel knots. Integration by parts gives
`p'(s)=s w(s)`, and `w'(s)=s l(s)`. Thus these are precisely the potentials
needed by the ordinary 2D circle flux identities, with `Phi=p`.

Projection preserves normalization, so `M(1)=1/(2pi)`. Let
`v=integral_R3 y_z² W dy`; then `A(1)=-v/(2pi)`. For the circle boundary in the
transverse plane, with outward normal `b`, transverse source displacement `y`
and arc measure `dl`, the invariant integrals follow from

```
lambda = integral (b.y) M(s)/s² dl
m_i    = integral b_i p(s) dl
m_ij   = integral b_i y_j p(s) dl - delta_ij integral (b.y) A(s)/s² dl
G_i    = -integral b_i w(s) dl
Cov_ij = delta_ij lambda - integral b_j y_i w(s) dl
H_ij   = integral b_i y_j l(s) dl.
```

The additional axial second moment is

```
m_aa = integral_disk (-p(s)) dA = -integral_circle (b.y) A(s)/s² dl.
```

Axial first moments and kernel gradients vanish by reflection symmetry.
Integration by parts along the entire infinite axis gives `Cov_aa=lambda` and
`H_aa=0`. Reflection also removes mixed axial/transverse invariant entries.
Tensor reconstruction therefore uses three projectors:

```
T = T_r n n^T + T_t (I-a a^T-n n^T) + T_a a a^T.
```

This distinguishes a genuine 3D cylinder from applying the ordinary 2D kernel
to a cross section. Every physical output scales once by
`h**(|alpha|-derivative_order)`.

## Runtime representation

Circle profiles are the existing exact-rational kernel/potential polynomials
converted to conditioned Chebyshev form. Cylinder preparation integrates
factored 3D kernel profiles on the host, then builds reusable degree-24
piecewise Chebyshev profiles. Graded intervals resolve logarithmic derivatives
at zero, the projected cubic knot and fractional powers at support tangency.
The regular `M/s²,A/s²` profiles are built by integrating from zero, avoiding
subtraction of nearly equal compact tails. Kernel-profile construction is cached
per kernel in the process and is independent of particle geometry. Static
coefficients are stored in the explicitly selected device precision (paired
high/low coefficients for paired fp32). Trailing Chebyshev coefficients are
omitted when their absolute sum is at most 1e-9 in fp32 modes or 1e-15 in fp64.
Since `|T_k|<=1`, this directly bounds the additional absolute profile
perturbation on each interval; it is not a completed-integral error bound.

Native evaluation performs only one-dimensional arc quadrature and tensor
reconstruction. Half-angle geometry preserves the supplied distance near the
surface. Occupancy, moment and derivative sums use compensated accumulation.
The regular potentials retain exterior `1/s²` tails: the complete far-arc flux
is integrated analytically and added to occupancy and all second moments,
including the axial moment. Exact containment/disjointness branches and a
centre branch avoid degenerate angle formulas.

`round_functions(kind, precision, solid)` exposes `element` and `select` as
composable `wp.func` functions. Use the evaluator's static `plan`, disjoint
`work[row,0:10]` scratch, and unit Cartesian directions. `element` takes
`(distance,radius,h,plan,work,row)`; `select` takes
`(work,row,normal,axis,degree,i,j,derivative_order)`. Circle callers supply a zero
axis and use only 2D Cartesian indices. Low-level callers own input validation,
scratch sizing and the requested accuracy policy.

## Verification and reproduction

Circle checks reuse the independent arbitrary-precision volume-shell fixtures.
The cylinder reference uses a separate volume-shell domain, with analytic
axial monomial primitives at 50 decimal digits and adaptive fp64 outer vector
quadrature. Its stored estimates describe that outer rule; final fixture
values are **not** arbitrary-precision integrals. The 108 cylinder cases check
all ten invariants across four kernels, centre/near-centre queries, both sides
of the surface, small/large radii, full containment and near tangency.

Tests additionally check physical scaling, complement identities, poisoned
scratch/reuse, request selection, empty batches, rotated Cartesian derivatives,
axial translation and axis reversal, and higher-order circle-rule refinement.
CUDA tests exercise captured batch launches when hardware is available.

```bash
PY=/home/lu26029/miniconda3/envs/warp/bin/python
XDG_CACHE_HOME=/tmp/fluxbridge-cache $PY scripts/make_fluxbridge_cylinder_fixtures.py
XDG_CACHE_HOME=/tmp/fluxbridge-cache $PY -m pytest tests/fluxbridge/test_round.py -q
XDG_CACHE_HOME=/tmp/fluxbridge-cache $PY scripts/studies/fluxbridge_round_acceptance.py \
  --device cpu --precision float32 --precision float64 \
  --output /tmp/fluxbridge-round-evidence/cpu
XDG_CACHE_HOME=/tmp/fluxbridge-cache $PY scripts/studies/fluxbridge_round_acceptance.py \
  --compile-only float32 --arch 80 --output /tmp/fluxbridge-round-evidence/compile
```

The study separates cached plan setup, first prepared launch, warm evaluation,
allocation/upload, readback, complete calls and accepted batch-array storage.
Accuracy checks run first, so setup/launch timings can reuse profile/JIT caches.
Circle comparisons use matching outputs and precision from the older refined
arc evaluator. Timings begin with supplied reduced geometry; they exclude
centre-line projection, neighbour search, solid aggregation and any solver.
Compiler evidence does not establish GPU execution or throughput. Finite
reference gates and quadrature refinement do not provide universal error or
positivity bounds. These evaluators do not install a fluid solver, material law,
permeability coupling, finite-cylinder caps, or shape derivatives.
