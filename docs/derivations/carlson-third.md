# Real Carlson third-kind endpoints

The [normalized cylinder and cap charts](boundary-coupling-integrals.md#infinite-cylinder-inputs)
give two arguments for the complete-cylinder seed and three for the
fixed-height cap seed.

| Endpoint | Carlson arguments | Chart |
| --- | --- | --- |
| Cylinder | $R_J(0,rq,r,1)$ | $q=1-m$, $r=a/U$, $0<q,r\le1$ |
| Cap | $R_J(X,Y,1,P)$ | $0\le X\le P\le Y\le1$, $P>0$ |

Pass the complements and the ratio $r$ from geometry. The cylinder first
step uses $r\sqrt q$ as the duplication shift. This preserves the dependence
on $q$ even when forming $rq$ as one scalar would underflow. A vanishing
$q$ or $r$ is a singular limit of the cylinder seed. On the cap, $P=0$
implies $X=0$ and the seed diverges. These are seeds for the assembled
physical limits at tangency and on the axis.

## Duplication and the first cap correction

With $s_x=\sqrt x$, $s_y=\sqrt y$, $s_z=\sqrt z$, and
$\lambda=s_xs_y+s_xs_z+s_ys_z$, one duplication adds
$3 R_C(\alpha^2,\beta^2)$ and one quarter of $R_J$ on the shifted
arguments $(x+\lambda,y+\lambda,z+\lambda,p+\lambda)/4$, where

$$
\alpha=p(s_x+s_y+s_z)+s_xs_ys_z,\qquad
\beta=\sqrt p(p+\lambda).
$$

The identity $\beta^2-\alpha^2=(p-x)(p-y)(p-z)$ is nonnegative in
both charts and stays so under duplication. Use the circular $R_C$
formula with square-root arguments, including its equality limit.
Writing $d=\sqrt{(1-a/b)(1+a/b)}$ for $a<b$ gives
$R_C(a^2,b^2)=\operatorname{atan2}(d,a/b)/(bd)$.
[Carlson duplication](https://dlmf.nist.gov/19.26.E22) · [Elementary reduction](https://dlmf.nist.gov/19.2.iv)

On the cap, divide both correction roots by $\sqrt P\sqrt Y$
algebraically. The roots become

$$
\alpha'=\frac{\sqrt P}{\sqrt Y}(\sqrt X+\sqrt Y+1)+\frac{\sqrt X}{\sqrt P},
\quad
\beta'=\frac{P}{\sqrt Y}+\frac{\sqrt X}{\sqrt Y}+1+\sqrt X.
$$

Accumulate $P R_J$, starting with the correction
$3(\sqrt P/\sqrt Y)R_C({\alpha'}^2,{\beta'}^2)$. This keeps the first
correction on bounded roots even for subnormal $P$. Divide by $P$
at the end to obtain the seed. The report distinguishes overflow of that
final scalar from a mathematical singularity.

The iteration uses the same degree-five tail for $R_D$ and $R_J$.
Each duplication reduces absolute spread by a factor of four. Once
the first argument is positive, its ratio to the largest of the three
ordinary arguments grows by at least $\sqrt{x/z}/(1+\sqrt{x/z})$.
After the first cylinder step that ratio is
$\sqrt q/(1+\sqrt q)$ and after the first cap step it is at least
$\sqrt P/(1+\sqrt P)$. These estimates first bound the rounds to
reach $x/z\ge1/6$ in at most nine FP32 or eleven FP64 duplications.
Since $z$ falls by at most a factor of four per round and the cylinder
duplication branch starts above $r=2^{-26}$ or $2^{-55}$, respectively,
$x$ then exceeds $2^{-47}$ or $2^{-80}$. The cap starts at $z=1$,
which gives the same lower bounds. From there $x$ is nondecreasing
while the spread is at most $4^{-j}$ after $j$ total duplications.
This gives bounds of 26 and 45 rounds in exact arithmetic, within
the fixed caps of 36 and 48 at Core precision.
[Duplication and tail](https://arxiv.org/pdf/math/9409227)

## Small cylinder ratio

For small $r$ use
$3R_F(0,q,1)/\sqrt r-3\pi/2$. For $t>0$ and $0<q\le1$,
$t/(t+r)\le t/\sqrt{(t+rq)(t+r)}\le1$. Applying those inequalities
to the integral of $3R_F-R_J$ shows that the omitted correction lies in

$$
\left[0,\frac{3\pi}{2}\frac{\sqrt r}{1+\sqrt r}\right].
$$

Since $R_F(0,q,1)\ge\pi/2$, the relative error before floating-point
rounding is bounded by $r/(1-r)$. The thresholds $2^{-26}$ and $2^{-55}$
in FP32 and FP64 keep this contribution below the rounding scale.
This uses the existing complete first-kind evaluation and bounds the
work as $r$ tends to zero.

## Reproduction

The [standalone checker](../../experimental/check_carlson_third.py) compares
the exact binary arguments against [Maple Legendre references](../../maple/carlson_third_reference.mpl)
evaluated in mpmath. Use `--oracle maple` to evaluate the same identities
directly in Maple.
The cap fields show slices at $X/P=0,1/2,1$ and the numerical sweep checks
additional interior ratios. The interactive evaluation gives each chart
its own tab. Work estimates count source-level formula operations,
with at most one circular correction per duplication and no count
assigned to the small-cylinder relation, which uses the existing $R_F$
evaluator.

```bash
bash maple/verify_scripts.sh 50_carlson_third
for precision in float32 float64; do
    for function in cylinder cap rc; do
        warpSPHCore_PRECISION="$precision" python experimental/check_carlson_third.py "$function" --device cpu
        warpSPHCore_PRECISION="$precision" python experimental/check_carlson_third.py "$function" --device cuda:0 \
            --reference "results/carlson-third/$function-cpu-$precision/maple-values.csv"
    done
done
python scripts/special_function_report.py
```
