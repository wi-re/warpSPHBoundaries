# How much of a reflecting wall load must one gas particle carry?

The [closed-box calculation](crk-wall-options.md) found positive weights
on a particular completed lattice. Positivity of the same algebra on
moving gas is a separate question. Use the stored positions, velocities
and support radii of the registered sampled `shockReflection` case.
Evaluate the **unit-pressure** response at that geometry, holding the
support field fixed. This probes how a distribution would respond to a
constant pressure. It does not measure the acceleration from the actual
shock pressure field.

## What the gas operator asks of the wall

Take $n=\pm1$ pointing out of the gas. The gas-only pair force on
row $i$ at uniform pressure $p_0$ is $F_i$. Let $I$ be the gas rows
whose own support contains the endpoint. Write $d_i=nF_i/(p_0A)$.
The wall adds $-np_0A\beta_i$ with $\sum_I\beta_i=1$. The normalized
outward force left on a supported row is $d_i-\beta_i$. Rows outside
$I$ retain their full error. By pair reciprocity $\sum_I d_i$ equals
the normalized force through the cut from $I$ to the rest of the gas.
The exporter measures both expressions separately.

Without a sign constraint, equalizing the row errors gives
$\beta_i=d_i+(1-\sum_I d_j)/|I|$. A negative coefficient permits a
normal velocity trace outside the donor range, even with this optimal
constant-pressure error. The next two constructions forbid negative
coefficients. Both are local to one endpoint.

### Two nonnegative constructions

Let $D_+=\sum_i\max(d_i,0)$ and $D_-=\sum_i\max(-d_i,0)$.
The smallest possible sum of absolute errors is
$D_-+|1-D_+|$. Each negative demand already contributes its magnitude
and each unit of weight put there adds one to that error. Apply the
triangle inequality on the other rows to obtain the bound. For
$D_+>0$, proportional shares $\max(d_i,0)/D_+$ attain it. This
formula is undefined when there is no positive demand.

For a sharper peak bound let $m_i>0$ denote the row mass, or set every
$m_i=1$ to compare **forces**. Define

$$
 \tau=\max_{\varnothing\ne S\subseteq I}
       \frac{\sum_{i\in S}d_i-1}{\sum_{i\in S}m_i},\qquad
 \beta_i=\max(0,d_i-m_i\tau).
$$

The maximum sum of $d_i-m_i\tau$ over subsets is one, by definition
of $\tau$. It is attained by taking all positive entries. Thus the
weights sum to one, and one only needs prefixes sorted by decreasing
$d_i/m_i$. For equal masses this is Euclidean projection onto the unit
simplex. The formula also covers $D_+=0$.

Any candidate whose largest $|d_i-\beta_i|/m_i$ is $t$ must satisfy

$$
 t\ge\max\left(
 \frac{|1-\sum_I d_i|}{\sum_I m_i},\quad
 \max_i\frac{-d_i}{m_i},\quad \tau\right).
$$

The three bounds follow from the total residual, nonnegativity, and
summing $d_i-\beta_i\le m_i t$ over any subset. The displayed weights
attain the bound. Active rows have scaled residual $\tau$. Inactive
rows have $d_i/m_i\le\tau$ and are bounded below by the second
condition. If $\tau<0$, all residuals are nonpositive and their
absolute sum is $1-\sum_I d_i$. Otherwise the positive demands can
only decrease, with all negative demands receiving zero. Either way
the absolute sum also attains its minimum. With actual masses, multiply
the peak by $p_0 A$ for acceleration.

At the optimum $t_*$ every minimizing distribution must assign at least
$d_i-m_it_*$ to each row. **If this lower bound reaches one, the
entire load must go to that row.** Reducing its share by $\epsilon$
then raises the achievable peak by at least $\epsilon/m_i$.
No change to the local optimizer can remove this cost.

## What happens on a moving shock

The [exporter](../../scripts/export_crk_wall_forces.py) uses Core's
Verlet adjacency, the published warpSPH `crkFactors` and
`computeCrkSPHAccelWarp` pressure output, and the existing CSR row sum.
It recomputes the volume and fit with either the full sampled roster
or only the gas rows. Both measurements exclude all wall pairs from
$F_i$ and exclude artificial viscosity. The recorded masses are
constant within each observed endpoint patch, though different at left
and right. [Maple 89](../../maple/89_crk_trace_patch.mpl) compares
forces with $m_i=1$ and treats the exported floating-point quantities
as exact rationals. It checks both optimality identities, the
resultant and the velocity bounds. The measured cut mismatch includes
roundoff in the Warp pressure evaluation and the two reductions.

The table uses CUDA forces. A reversal means that the signed equal-error
velocity points opposite to **every** donor. Single-row counts use the
nonnegative simplex distribution. The next column counts where the
bound forces this choice for *any* peak minimizer. Peaks are the worst
supported-row force errors in units of the applied load, taken across
all listed faces.

| Preparation | Saved faces | Reversals | Single row | Forced | Peak, simplex | Peak, proportional | Peak, kernel |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gas only, FP64 | 86 | 15 | 86 | 81 | 0.89259 | 0.89259 | 0.96638 |
| Sampled donors, FP64 | 86 | 0 | 0 | 0 | 0.02571 | 0.03816 | 0.11118 |
| Gas only, FP32 | 86 | 11 | 86 | 81 | 0.89257 | 0.89257 | 0.96638 |
| Sampled donors, FP32 | 86 | 0 | 0 | 0 | 0.02567 | 0.03816 | 0.11117 |
| Gas only, dense FP32 | 2,118 | 227 | 2,118 | 1,988 | 0.91935 | 0.91935 | 1.06545 |
| Sampled donors, dense FP32 | 2,118 | 0 | 0 | 0 | 0.07269 | 0.07269 | 0.11679 |

The two 43-frame exports reach time 0.42. The dense FP32 export
covers 1,059 steps through 0.320052. The sign counts include small
velocities. A resolved right-wall event occurs at $t=0.3002558391$
in FP64. Every gas donor approaches at 0.05505 or faster. With gas-only
preparation the signed projection gives −0.21386, the kernel mean
+0.07791 and the simplex trace +0.05505. In dense FP32 the signed
projection with sampled donors also leaves the donor range on 21 faces,
without reversing a unanimous sign. The fitted volumes alone therefore
give no general sign guarantee.

These results separate two issues. Positivity can prevent an incorrect
wave direction. On an incomplete stencil a small force residual can be
impossible even for the best positive distribution. Conversely the
sampled fit is evidence for completing the stencil. Its behavior does not establish the accuracy of an
analytic extension at variable support. The
[homogeneous solid continuation](crk-wall-options.md) was evaluated
only on the initial closed box. No pressure model for shocked gas
inside a solid was supplied here.

## Reproduction

Use each [registered trajectory](crk-reflection-trace.md#reproduction-and-limits)
with the Warp backend, a fresh output directory under `results/` and the
same precision as the stored run. Repeat with CUDA visible and hidden.

```sh
mkdir -p "$out"
python scripts/export_crk_wall_forces.py "$trajectory" "$out/forces.json"
CRK_REFLECTION="$out/forces.json" bash maple/verify_scripts.sh 89_crk_trace_patch > "$out/forces.log"
```

Each log contains the donor extrema, signed, kernel, proportional and
simplex approaches, both nonnegative residuals, the largest weight,
the sharp lower bound on the largest-demand row and the discrepancy
across the cut. [Recorded CPU and CUDA comparisons](../../results/crk-weak-20261221/README.md)
