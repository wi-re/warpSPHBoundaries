# W2/W6 material profiles: cancellation before contraction

Both Wendland C2 (`w2`) and C6 (`w6`) material producers use the collected
mean/first/higher tangential formulas below. The algebra is shared; each profile
supplies its own exact coefficients. This adds no numerical profile preparation,
global table, workspace, precision mode or iteration.

The ordinary C2 reconstruction fixture (constant resistance, P1 skeleton,
three particles per triangle) exposes a shared mean bias that is small per query
but accumulates in the body reaction couple. On its local reference triangle,
the couple was 0.205595940351 against independent 0.205598901079. Applying the
existing collection gives 0.205598880847; maximum isolated moment error falls
2.13436e-6 to 7.10079e-8. The full consumer's 3,072-particle body-torque error
falls 1.16400e-5 to 3.75752e-7, at the unchanged 1e-5 budget. This is the reason
for enabling the same algebra for W2; subsequent reduction cannot recover a
biased input moment. `test_reconstructed_body_accuracy.py` preserves both
material modes and selected precisions. The motivating W6 case follows.

The retained ordinary workload is a right triangle `(24,76),(26,76),(24,78)`
with 32 distinct particles and P3 material controls. Query 23 is
`(24.420000076293945,76.22000122070312)`. No thin-mesh or artificial-domain
assumption is involved. The original FP32 mixed quartic moment
`integral W*zeta1*zeta2^3` was `2.9802158679e-6`, versus the independent oracle's
`2.7956304335e-6`. Its error contributed `1.60710e-5` to physical power.

Splitting the three finite edges identifies `1.84583e-7` of the total
`1.84585e-7` moment error on the diagonal. Its **mean** profile primitive, rather
than its fourth tangential term, caused almost all that error: it subtracted
terms around `13.31` to obtain about `0.00445`. Later field contractions cannot
recover that information. The failure also exists before the radial-recurrence
repair; its separate truncation certificate does not bound this cancellation.

## Collect the existing logarithm identity

Let `r=sqrt(s^2+c^2)`, `t=s/r`, and let the radial profile be `G_k(r)`.
Its even raw primitive is

```
F_m(s) = s Q_m(r,c^2) + C_m(c^2) atanh(t),  m=0,2.
```

Use the same exact rational `primitive`, `add` and `shift` compiler algebra as
`triangle_plan.py`, substituting `c^2=r^2*(1-t^2)`. With `K=6`, collect the first
six logarithm terms into a polynomial **before rounding**:

```
F_m(s) = t H_m(1-r,t^2) + C_m(c^2) R_6(t)
R_6(t) = t^13 sum[j>=0] (t^2)^j/(13+2j).
```

The shared endpoint remainder is evaluated once per edge, for all degrees and
both raw moments. Its chart requires opposite endpoint signs, both radii at
least `1/2`, and `max(t0^2,t1^2)<=1/4`. Endpoint subtraction then adds opposite
sign contributions. Outside that chart the existing rationalized primitive is
retained. This is an elementary-function remainder, not sampled integration,
a fitted profile or a long special-function iteration.

FP32 uses 12 remainder coefficients; FP64 emits 24. After `n` coefficients,

```
abs(remainder omitted) <= abs(t)*(t^2)^(6+n)
                         / ((13+2n)*(1-t^2)).
```

On the chart, `(abs(t0)+abs(t1))/L<=4`, with `L` the half-edge length.
For both supported profile weightings, every degree through nine and `m=0,2`,
exact compiler algebra bounds `sum(abs(C coefficients))<=8627/16`.
Consequently the absolute omitted **raw primitive divided by L** is below
`1.131e-9` for FP32 and `4.089e-17` for FP64. These are truncation bounds only;
rounding and downstream errors require independent checks. No new FP64 runtime
qualification follows from the symbolic bound.

## Higher tangential terms

Correcting the mean fixes single-query power but leaves a 32-query nodal reaction
failure. On the existing long-interval chart `C<=A`, where
`A=|half-edge|^2` and `C=|midpoint|^2`, collect raw profile primitives through the
requested degree. Here `abs((sl+su)/2)/L<=1`; a finite binomial shift produces the
centred tangential moments. This reuses dead radial-vector entries in descending
order. Other intervals keep their existing higher radial moments.

High radial powers need the canonical endpoint charts: evaluate in `r` below
`1/2` and in `1-r` above it. Expanding a high power in `1-r` near the origin
causes a new cancellation, so that rejected version is not retained. Close odd
endpoint differences use the existing rationalized radius difference and a
polynomial divided difference when the endpoints share a chart.

Only exact compiler coefficients and selected-type scalar arithmetic are added.
There is no new vector, global scratch, uploaded profile table, profile fitting,
precision conversion or runtime numerical integration. Both material schemes
use the same producer. The public material models, units and input guards stay
in force.

## Validation and remaining scope

`tests/fluxbridge/test_material_profile_primitives.py` independently integrates
raw edge primitives in both orientations, checks the exact remainder bound,
and retains single-query/all-32-query physical regressions in the standard test
suite. `scripts/bench/fluxbridge_material_moment.py` independently projects all
moment errors into physical power. The explicit conditioning study retains the
original thin/clipped/exterior cases and unchanged physical budgets.

Both schemes pass these FP32 CPU/CUDA checks. The quartic's final absolute error
is `2.78e-10`; its remaining power contribution is `-2.42e-8`. This is physical
budget qualification on the tested inputs, not a claim of one-ULP relative
accuracy for every small moment or arbitrary meshes. Current accuracy/cost
numbers and remaining expanded storage costs are in the
[material contract](../fluxbridge-direct-material.md). Detailed experiments,
rejected variants and exact sources are in the
[external receipt](../../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-f5-quartic-20261118/README.md).
