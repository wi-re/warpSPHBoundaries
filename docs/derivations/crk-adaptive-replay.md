# Testing a local continuation on moving CRK stencils

Use the [face model](crk-continuation.md) to complete the
[Owen sums](crk-owen.md), density bound, volume estimate and
differentiated CRK fit together. Each measurement starts afresh from an
accepted **sampled-wall** state. All rows retain their recorded positions,
velocities, energies and incoming radii. The output of one evaluation
never becomes the next frame's input. This isolates the effects of
support completion from changes in shock trajectory.

## Four ways to assign a solid number density

All four comparisons use the same incoming scatter mean $H_b$, the
same mass $m_b$ and the same reflected mean velocity at each physical
face. Define $g_j=W(b-x_j,H_b)$ and $\bar f=\sum g_j f_j/\sum g_j$.
The incident gas has half of the face kernel on these geometries.
Hold the chosen $n_b$ fixed within the evaluation and use $V_b=1/n_b$
and $\rho_b=m_b n_b$ consistently. The models differ by one input.

| Label | $n_b$ | Interpretation |
|---|---|---|
| `fixed` | $1/\Delta x$ | Continue the initial number per unit length even as the gas moves. |
| `count` | $2\sum g_j$ | Estimate the number per unit length from the occupied half of the face kernel. |
| `scale` | $4/H_b$ | Assume the source support already spans the target four spacings. |
| `density` | $\bar\rho_{\rm in}/m_b$ | Use the incoming recorded gas density, which includes past sampled-wall evolution. |

The count model uses no previous density. Since $m_b=\bar m$, its
solid mass density is exactly $2\sum m_jg_j$. At an isolated face this
equals the mass sum at the face after reflecting all gas positions.
Away from that point the continuation is homogeneous. The next gas
particle sees a continuous mass distribution in the solid rather than
the reflected discrete configuration. In particular, coinciding at
the face does not force agreement of the interior gradient norms.

The reflected control uses the same live gas operators. With a planar
face $b$ and a query-supported radial kernel, the distance from $x_i$
to the image of $x_j$ equals the distance from $2b-x_i$ to $x_j$.
Evaluate the missing gather against the original gas at this reflected
query. This also holds for the gradient **magnitude**. The source
support in a scatter is a different question. No reflected particle
roster is generated. The control tests geometric reflection of the
recorded gas and is not an exact solution of the shock problem.

## Sequence and independent checks

1. [Export](../../scripts/export_crk_support.py) the production Warp
   gather statistics at the saved support on the gas, full sampled
   roster and reflected queries. The archive stores initial masses in
   FP32. Recover gas masses at the configured precision from the
   registered initializer and check its archived positions, masses,
   kinds and UIDs. The sampled donor mass changes during the live run
   and is unavailable in the static header. The sampled control ends
   at the unweighted Owen update.
2. [Maple 92](../../maple/92_crk_support_replay.mpl) evaluates the
   analytic addends from exact binary inputs. The [replay](../../scripts/update_crk_support.py)
   feeds the summed gradient statistic to the existing
   `updateSupportFromPsi`. Both registered cases use a single Owen
   iteration, target 4 and the lattice table. Check the gas and sampled
   controls against the complete `evaluateOptimalSupportOwen` call.
   Preserve the existing lookup, including `fromPsiH`'s internal
   FP64 interpolation in FP32 runs. A future canonical boundary path
   must resolve that inherited precision dependency. No alternate
   calibration or support update is used.
3. At the resulting $H_i^+$, Warp evaluates the gas mass-density
   gather $R_i$. [Maple 93](../../maple/93_crk_retained_support.mpl)
   evaluates the solid mass contribution **at the new radius** and the
   mathematical bound
   $H_i^{\rm kept}=\min(H_i^+,4m_i/(R_i+\rho_b I_{0b}(H_i^+)))$.
   Round the result to the archive precision before evaluating the
   final count. Use the measured reflected mass sum in the mirror
   control and zero in the gas-only control. The live
   `clampSupportsToVolume` has no analytic mass input. This reference
   evaluates its positive-density formula independently, so it is
   not a bitwise replay of a future device implementation.
4. [Rebuild the gas fit](../../scripts/check_crk_continuation.py) on
   the retained radii using Core's Verlet list and its raw moments,
   warpSPH's `computeCRKTerms`, and Core's corrected interpolation
   of mass and volume. Add the solid terms before inversion, solution
   and division, respectively. In the gas-only control compare the
   result with `crkFactors`. The incoming internal energy is held
   fixed through the existing ideal-gas EOS. Use only the pressure
   component returned by `computeCrkSPHAccelWarp`. Viscosity, energy
   increments and physical wall impulse are not measured.
5. Verify mixed partition, zero gradient of a constant and unit
   derivative of the coordinate field. With $R^s=A(I_1+B I_2)$ the
   first corrected solid displacement moment, the solid contribution
   to the difference gradient of $x$ is $Q-\partial_x R^s$.
   This follows by differentiating the explicit $x-y$ factor in
   $R^s$. These tests check the derivative signs separately from the
   pressure-pair error.
6. [Export the patch forces](../../scripts/report_crk_continuation.py)
   and use [Maple 94](../../maple/94_crk_continued_traction.mpl) to
   evaluate the [nonnegative distribution](crk-shock-weights.md) on
   the rows reaching the endpoint with their own retained radii.
   Compute weights from unit pressure alone. The closed box applies
   those same weights at prescribed physical pressure one to the gas
   forces after the EOS update. Include the residual outside the wall
   patch. In the shock, only the unit-pressure response has this
   interpretation. Actual shock pressure varies in space.

The exported files mediate independent diagnostics. They are never
inputs to a simulation. The analytical expressions are local. Core's
existing CRK volume and density calls invert or divide internally,
and the support and pressure-work interfaces do not consume the
required analytic additions. The current placement, search and
admission gaps are listed in the [interface review](crk-continuation.md#existing-consumers-and-interface-gaps).
This study establishes no runtime throughput, CUDA graph support or
stability of a coupled trajectory.

## What the measurements support

**Use the gas count as the candidate for a controlled 1D experiment.**
It responds to both compression and separation without feeding a prior
density estimate back into the new density. In the 43-frame FP64 shock
replay, the largest retained-support discrepancies from reflected gas
were 2.17% on the left and 1.92% on the right. They were 23.79% and
49.37% with the initial number per length. The local count was also the
most accurate support estimate across the denser FP32 impact export.
The reflected control tests support, so these percentages do not
measure shock location, pressure accuracy or wall impulse.

At rest, the count model gives peak density bias 0.703% and peak force
error 0.502% of one wall load on the two archived closed-box states.
A physical load of one is prescribed on each side. In the gas-only
calculation the corresponding errors are 31.81% and 46.24%. The wall
cannot cancel the residual of 0.0315% beyond its support in the completed
FP64 calculation. Exact rest remains open.

For the moving gas the closest radii do not guarantee the smallest
force errors. Over 2,118 dense FP32 faces, the mean of the per-face
peak constant-pressure errors is 0.853% for the count and 0.447% for
the support-scale estimate. Their worst errors are both about 4.84%.
At $t=0.01472524$ the leftmost gas centre is 0.01304 from the wall,
the face radius is 0.04039, and the count falls to 34.80 per unit
length from its initial 200. Two gas supports reach the face. The
minimax split then puts 98.98% of the load on one particle. At the
right face its largest share is 89.82%. Sampling only at intervals of
0.01 misses the worst of the left-side concentration and the largest
short-lived differences in right-side support.

A source-radius search is required even in 1D. Across the 43 FP64
frames the count model had 33 row/face occurrences in scatter alone
and 37 in gather alone after the clamp. The measured gather versus
scatter distinction is independent of any solver admission decision.

The [recorded comparisons](../../results/crk-continuation-20261221/README.md)
include the complete matrix and controls. The next physical question
is whether a matched, nonnegative velocity and force distribution can
tolerate the concentration during separation while preserving the
accepted energy balance. The control does not prescribe a live
Riemann pressure, justify a fitted stabilizer, or qualify an active
analytic wall.

## Reproduction

Use a Warp environment with the matching warpSPH branch, Core,
integrators and plotting. Start with the archived
[closed box](../../results/crk-rest-cuda-20261221/README.md) and
[reflection](../../results/crk-cuda-20261221/README.md) controls.
Set `trajectory` to one `trajectory.h5` with its original `caseSpec.json`
and `device` to `cpu` or `cuda`. Give each run a unique `base` path under
`results/`. Use `frames=(--endpoints)` for the first and last closed-box
states, and `frames=()` for reflection. Run from the boundary checkout
in Bash.

```bash
set -euo pipefail
export WARPSPHCORE_BACKEND=warp WARPSPHCORE_OPERATORS=warp
mkdir -p "$(dirname "$base")"
python scripts/export_crk_support.py "$trajectory" "$base.json" --device "$device" "${frames[@]}"
export CRK_SUPPORT="$base.json"
bash maple/verify_scripts.sh 92_crk_support_replay > "$base-92.log"
sed '1d;$d' "$base-92.log" > "$base-92.csv"
export CRK_UPDATED="$base-updated.json"
python scripts/update_crk_support.py "$trajectory" "$base-92.csv" "$CRK_UPDATED" --device "$device" "${frames[@]}"
bash maple/verify_scripts.sh 93_crk_retained_support > "$base-93.log"
sed '1d;$d' "$base-93.log" > "$base-93.csv"
python scripts/check_crk_continuation.py "$trajectory" "$base-93.csv" "$base-post.csv" --device "$device" "${frames[@]}"
python scripts/report_crk_continuation.py "$base" > "$base-summary.log"
CRK_PATCH="$base-patch.json" bash maple/verify_scripts.sh 94_crk_continued_traction > "$base-94.log"
```

The verifier rejects Maple errors even if Maple exits successfully.
The two `sed` calls remove the shell banner and the final pass line
from verified output, retaining the CSV header. The 93 table stores
one common interior record for rows outside both supports and per-model
records near the wall. Aggregate support errors over the same union
of incoming, trial and face reach for every comparison. The 94 table
reports one row per state, face and preparation. Average its `peak`
column for mean peak error. `forced_single` counts exact equality in
the bound on the exported forces. Its blank rest columns in the
shock are intentional.
