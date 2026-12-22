# Uniform apparent volume with a nonnegative continuous wall profile

Fix the gas positions and query supports. The apparent-volume law is
`V_i = 1/(G_i + A_i)`, where `G_i` is the gas-only number count and
`A_i = ∫ W(d_i+t,H_i) f(t) dt` is the wall contribution at depth
`t≥0` for a single isolated face. The B7 count has units of inverse
length and `f` has units of inverse length. The two faces have disjoint
support neighborhoods in the stationary box. This analysis preserves the
gas volume law. It concerns count only and does not establish density,
force, fitted moments, support selection, or time evolution.

## Nominal exact fixed supports

Use one gas spacing `δ` as length unit. At `H=4δ` the full midpoint
lattice count is `K=(1−2⁻²¹)/δ`. A wall-invisible row fixes the only
possible common volume to `1/K`. Therefore the existing law cannot
produce the physical geometric volume `δ=m/ρ₀` exactly, regardless
of the wall measure. The fractional difference is about `4.77e−7`.

Matching the count deficits to `K` is feasible on the nominal lattice.
Each of the three visible sampled donor depths `t_j=j−1/2` is at the
support cutoff of its first farther gas row. Put a unit-integral
nonnegative smooth bump immediately deeper than each donor, in
`(t_j,t_j+ε)`. Row 4 has zero target and sees none of the bumps. For
rows 3, 2, 1 in that order the response matrix is lower triangular with
a positive diagonal. As `ε→0⁺` it converges to the nonsingular matrix for
the three original atoms, whose weights are `(1,1,1)`. It follows from
continuity of the inverse that all three weights remain positive for
sufficiently small positive `ε`. Reflection uses the same profile
at both faces. The rest of each interval is invisible or receives zero
weight in this proof.

As an exact continuous witness, the Maple script uses normalized
quadratic pulses `6(t−a)(b−t)/(b−a)^3` on each `[a,b]`, zero outside,
with `b−a=10⁻⁵` spacings. The positive coefficients are about
`1.00003000045, 0.999056084137, 1.04811361347`. This is an existence
proof and specifies no viable physical profile. Row 4's zero count also
requires that any nonnegative continuous solution vanish on the first
half spacing. A constant positive solid profile cannot meet this condition.
The [joint count and Owen constraints](crk-profile-bound.md) and the
raw fit impose stronger conditions.

## Exact evaluation on representable inputs

Use the exported binary-rational gas positions from the existing initial
RHS comparison and the face coordinates and initial uniform support
from the corresponding sampled initializer export. The four overlapping
gas positions at each face agree exactly. Also check the saved retained
first-RHS support at those same gas positions. All builds have 160 of
168 wall-invisible gas rows in both checks. Their B7 counts are unequal
when evaluated exactly as rationals. The initial and retained spreads
are respectively about `0.000952057` and `0.000952068 m⁻¹` at FP32,
and both about `2.6455e−12 m⁻¹` at FP64. The exact minimum worst relative
error in volume to a common scalar in the unaffected interior is
`(G_max−G_min)/(G_max+G_min)`, about `2.38e−6` and `6.61e−15`.
This obstruction applies even to distinct, signed, or atomic wall
profiles. It is a sensitivity at the scale of representable positions
and supports. It does not explain the much larger live force errors. No device arithmetic
comparisons are implied by these exact sums. At the common initialized
radius, the fourth row on both faces also has gas count strictly above
the nominal full-lattice target, so a nonnegative profile cannot match
that target there even if interior rows are excluded.

A separate objective is exactly reproducing the *sampled donor count*
on the representable inputs. In FP32 the left fourth clearance is
strictly smaller than the right at the same initial radius. B7 is
nonincreasing, so any common nonnegative depth profile produces at
least as much count on the left. The sampled fourth row has zero left
and positive right (about `2.92e−34 m⁻¹`). This is a bilateral
obstruction for exact count alone and is negligible as an absolute
error. Each FP32 face admits a continuous nonnegative solution
individually, proved by choosing pulses in successive cutoff bands and
integrating them exactly. For FP64 the four relevant clearances and
their sampled missing counts are the same on the two faces. The
single-face pulse solution is also a common profile for both. These
binary results do not override the bulk variation result about uniform
volumes.

## Adaptive width or changing phase

Matching an entire support sweep is a stronger requirement than matching
the finite initialized stencils. Hold the uniform nominal lattice and
the face fixed and vary a common `H` through the first missing donor
admission for one selected query. The wall-invisible bulk sets the target
count `K(H)` at each width. The wall count needed at that query equals
the sampled missing count because the gas sums cancel exactly. Write
`H*=d+t₁`, with `t₁>0` the first donor depth. Zero wall count for
widths up to `H*` forces any nonnegative profile to vanish almost
everywhere at depths below `t₁`. For `η=H−H*>0` small, the first
donor is the only active missing sample and all of the new visible band
lies in the outer B7 branch. Since `W=C₁(H−d−t)^6/H^7`, divide the
profile contribution by `C₁η⁶/H⁷` to obtain
`∫_[t₁,t₁+η] (1−(t−t₁)/η)^6 f(t) dt`.
This tends to zero by local integrability, while the normalized sampled
count is one. For a nonnegative locally finite measure the same limit
equals its atom mass at `t₁`. This argument also applies at fixed
positive `H` when the clearance moves the support rim through
`t₁`. A continuous common profile cannot give the exact per-width
volume target on such a sweep. This observation alone says nothing
about feasibility on a finite set of retained adaptive supports, a
profile that changes with the state, or accuracy within a chosen
nonzero tolerance.

## Reproduction

[Maple 101](../../maple/101_crk_volume_only.mpl) uses the
[initial RHS observations](crk-live.md#why-the-first-stationary-evaluation-accelerates-the-gas)
and [sampled initializer](crk-profile-bound.md#reproduction-and-limits)
on CPU and CUDA in both precisions. It checks the count sums with the
existing B7 point polynomials and integrates the quadratic pulses
exactly. The triangular solves are mathematical existence witnesses
only. No fitted coefficients enter a case or runtime path. No
equivalent feasibility proof was found in Core, warpSPH or
warpSPHPlotting.

```bash
CRK_REST_DIR=results/crk-rest-20261222 bash maple/verify_scripts.sh 101_crk_volume_only
```
