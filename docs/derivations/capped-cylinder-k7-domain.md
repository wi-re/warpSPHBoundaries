# Capped-cylinder K₇ · domain and calls

The special-function session owns the numerical evaluation of one dimensionless scalar, `capped_cylinder_k7(g, q, c)`, at Core FP32 and FP64. The boundary caller supplies one active knot and one positive axial prefix. It owns cap signs, kernel coefficients, the seven ordinary elliptic corrections used to recover lower moments, and the physical side flux. Numerical approximations for the seed belong in the special-function workstream. [Side reduction and kernel orders](capped-cylinder-side-period.md#orders-for-the-other-kernels)

## Which inputs reach the function?

Let $H>0$ be the **current knot radius**, $R>0$ the cylinder radius, $d$ the perpendicular distance from the query to the cylinder axis, and $Z$ a signed axial cap offset **relative to the query**. In a Warp function the positive-prefix call is

```python
value = capped_cylinder_k7((d - R) / H, H / (H + d + R), wp.abs(Z) / H)
```

Write $g=(d-R)/H$, $A=|g|$, $B=(d+R)/H$, $q=1/(1+B)$ and $c=|Z|/H$. The entire nonzero off-axis domain is

$$
-1<g<1,\qquad 0<q<\frac{1}{1+|g|},\qquad 0<c<\infty.
$$

The strict upper bound on $q$ is exactly $B>A$. Conversely every such point gives a physical cylinder and query via $R/H=(B-g)/2$ and $d/H=(B+g)/2$. The seed is even in $g$. Heights $c\ge1$ all give the value at $c=1$, so $0\le c\le1$ suffices as the canonical range. For signed bounds $Z_-\le Z_+$ the caller differences the two signed prefixes, $\operatorname{sgn}(Z_+)K_7(c_+)-\operatorname{sgn}(Z_-)K_7(c_-)$, with $g,q$ fixed.

On a whole rim ($B<1$), the physical operator already knows $r=R/H$ and $s=d/H$. It calls the same seed as `capped_cylinder_k7_whole(g*g, B, 4*r*s, (1-A)*(1+A), (1-B)*(1+B), c)`. Passing the span $4rs$ directly preserves narrow rims near the axis. For example, $r=3/4$, $s=2^{-24}$ is a nonempty rim whose rounded FP32 compact coordinate can fall outside the strict inequality above.

| Boundary | Caller or seed behavior |
|---|---|
| $c=0$, or $A=1$ with $B>A$ | Return zero. For $A>1$ the caller skips the side. |
| $g=0$, $B>0$ | Ordinary required call, query on the cylindrical wall. The logarithm at the nearest point is integrable. |
| $q\to0^+$ | Arbitrarily large cylinders at fixed gap. Every finite physical $B$ gives positive $q$. |
| $q\to1/(1+A)$ from below | Required for off-axis intersections arbitrarily close to the axis or to the zero-radius limit. At exact equality $d=0$ or $R=0$ and the arc coordinate collapses. The caller handles the axis separately. A zero-radius cylinder is outside the geometry contract. |

## Exact value and all arc/cap combinations

Put $a=A^2$, $b=B^2$, $U=\min(1,b)$, $w=U-a$, $\kappa=w/(b-a)$ and $u=a+wT$. Return

$$
K_7=U\int_0^1
\frac{T^7}{\sqrt{T(1-\kappa T)}}\,
\operatorname{asinh}\!\left(\frac{\min(c,\sqrt{1-u})}{\sqrt u}\right)\,dT .
$$

The prefactor $U$ matters on the whole rim. The three rim cases cross the cap cases as follows. Let $c_f=\sqrt{1-U}$ (height at the far end of the intersecting arc) and $c_n=\sqrt{1-a}$ (height at the near end).

| Rim | $U,\kappa$ | Fixed cap throughout | Cap then sphere | Sphere throughout |
|---|---|---|---|---|
| Clipped, $0<q<1/2$ | $U=1$, $0<\kappa<1$ | Only zero height | $0<c<c_n$ | $c\ge c_n$ |
| Far-rim tangency, $q=1/2$ | $U=1$, $\kappa=1$ | Only zero height | $0<c<c_n$ | $c\ge c_n$ |
| Whole rim, $1/2<q<1/(1+A)$ | $U=b<1$, $\kappa=1$ | $0<c\le c_f$ | $c_f<c<c_n$ | $c\ge c_n$ |

On a mixed arc the change occurs at $T_c=(1-c^2-a)/w$. The zero-width piece disappears continuously at either cap equality. Whole rim and tangency both have $\kappa=1$ but have different $U$ and different far-end heights. For testing a chosen clipped width, pick $0\le a<1$, $0<\kappa<1$ and set $g=\pm\sqrt a$, $q=1/(1+\sqrt{a+(1-a)/\kappa})$. This reaches both sides of the existing $5/8$ implementation cutoff. That cutoff has no geometric significance.

## Reproduce the calls

Three Maple values for direct calls with exactly representable inputs are shown below. At the handoff baseline (`45c7d80`), all three returned NaN on CPU and CUDA in FP32 and FP64.

| Geometry | `(g, q, c)` | Maple $K_7$ |
|---|---|---:|
| Wide clipped arc, saturated | `(1/4, 15/32, 1)` | 0.07153454963620561 |
| Far-rim tangency, shallow cap | `(1/4, 1/2, 1/4)` | 0.10861606127849749 |
| Whole rim, fixed cap | `(1/8, 5/8, 1/2)` | 0.18480413109453795 |

From the checkout root, use a Python environment with Warp, warpSPHCore and mpmath. Set `MAPLE_BIN` to the local Maple executable. The block rounds each tuple to the selected Core precision **before** sending the same inputs to Warp and the independent Maple Euler reference. It prints every row, including NaNs. On this host the environment is `~/miniconda3/envs/warp` and Maple is `~/maple2026/bin/maple`.

```sh
export MAPLE_BIN="$HOME/maple2026/bin/maple"
for precision in float32 float64; do
  PYTHONPATH="src:scripts:../warpSPHCore/src${PYTHONPATH:+:$PYTHONPATH}" warpSPHCore_PRECISION="$precision" python - <<'PY'
import os
from pathlib import Path
import warp as wp
from check_capped_cylinder_k7 import evaluate, reference
from check_capped_cylinder_log import measure
from check_straight_moments import typed

cases = {                           # (signed gap g, compact far radius q, positive height c)
    "clipped, ordinary mixed":      (1/4, 1/9,   1/2),
    "clipped, wide mixed":          (1/4, 15/32, 1/2),
    "clipped, wide saturated":      (1/4, 15/32, 1),
    "tangent, shallow mixed":       (1/4, 1/2,   1/4),
    "tangent, saturated":           (1/4, 1/2,   1),
    "whole, cap throughout":        (1/8, 5/8,   1/2),
    "whole, mixed":                 (1/8, 5/8,   7/8),
    "whole, saturated":             (1/8, 5/8,   1),
    "whole, inside mirror":         (-1/8, 5/8,  7/8),
    "whole, on wall":               (0,   5/8,   1/2),
    "whole, zero height":           (1/8, 5/8,   0),
    "near-rim contact only":        (1,   3/8,   1/2),
}
precision = os.environ["warpSPHCore_PRECISION"]
points = [tuple(typed(x, precision) for x in p) for p in cases.values()]
out = Path("results/capped-cylinder-k7/handoff") / precision
out.mkdir(parents=True, exist_ok=True)
expected = reference(points, os.environ["MAPLE_BIN"], out)
devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
for name in devices:
    actual = measure(points, wp.get_device(name), evaluate)
    for case, p, v, ref in zip(cases, points, actual, expected, strict=True):
        print(precision, name, case, p, "Warp", v, "Maple", ref)
PY
done
```

For a domain sweep, include representable neighbors on both sides of $q=1/2$, $c_f$, $c_n$ and the current $\kappa=5/8$ cutoff. Approach $A=1$ from inside, $B=A$ from above, $q=0$ from above, and include positive heights tending to zero. Classify each **rounded** input by the inequalities above. For an intersecting nonempty prefix the mathematical result is positive, even where a particular representation underflows. Compare errors on represented inputs and record nonfinite counts separately from errors on finite values.

The [interactive sweep](../../results/capped-cylinder-k7/index.html) includes whole-rim and wide clipped slices and requires finite values at every grid point. CUDA timing separates the matched and newly covered inputs and rejects a sample pool containing a nonfinite value. The [Maple export](../../maple/capped_log_k7.mpl) supports all three rim cases and checks saturated tangency independently. Include a saturated tangent control when calling the [reference helper](../../scripts/check_capped_cylinder_k7.py).
