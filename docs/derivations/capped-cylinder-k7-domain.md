# Capped-cylinder K₇ domain

[Side reduction and kernel orders](capped-cylinder-side-period.md#orders-for-the-other-kernels)

Let $H>0$ be the **current knot radius**, $R>0$ the cylinder radius, $d$ the perpendicular distance from the query to the cylinder axis, and $Z$ a signed axial cap offset **relative to the query**.

Write $g=(d-R)/H$, $A=|g|$, $B=(d+R)/H$, $q=1/(1+B)$ and $c=|Z|/H$. The entire nonzero off-axis domain is

$$
-1<g<1,\qquad 0<q<\frac{1}{1+|g|},\qquad 0<c<\infty.
$$

The strict upper bound on $q$ is exactly $B>A$. Conversely every such point gives a physical cylinder and query via $R/H=(B-g)/2$ and $d/H=(B+g)/2$. The seed is even in $g$. Heights $c\ge1$ all give the value at $c=1$, so $0\le c\le1$ suffices as the canonical range. For signed bounds $Z_-\le Z_+$ the caller differences the two signed prefixes, $\operatorname{sgn}(Z_+)K_7(c_+)-\operatorname{sgn}(Z_-)K_7(c_-)$, with $g,q$ fixed.

On a whole rim ($B<1$), write $r=R/H$ and $s=d/H$. Passing the span $4rs$ directly preserves narrow rims near the axis. For example, $r=3/4$, $s=2^{-24}$ is a nonempty rim whose rounded FP32 compact coordinate can fall outside the strict inequality above.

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

On a mixed arc the change occurs at $T_c=(1-c^2-a)/w$. The zero-width piece disappears continuously at either cap equality. Whole rim and tangency both have $\kappa=1$ but have different $U$ and different far-end heights. For testing a chosen clipped width, pick $0\le a<1$, $0<\kappa<1$ and set $g=\pm\sqrt a$, $q=1/(1+\sqrt{a+(1-a)/\kappa})$.
