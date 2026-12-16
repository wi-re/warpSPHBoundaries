# Export of capped-cylinder flux rows to Euler factors

The [Maple exporter](../../maple/capped_flux_euler_export.mpl) turns
the [exact side and cap rows](capped-flux-reference.md) into powers
of distances from algebraic roots and at most one continuous
logarithm. This is an offline representation. It uses no quadrature
and adds no evaluator to the Warp path.

## Charts and phase

A bare coefficient or a constant logarithm stays in $u$. For a
fixed-cap $\operatorname{asinh}$ row with signed height $c$, take
$t=\sqrt{u+c^2}+\sqrt u$. Then

$$
\sqrt u=\frac{t^2-c^2}{2t},\qquad
\sqrt{u+c^2}=\frac{t^2+c^2}{2t},\qquad
\frac{\sqrt{u+c^2}+c}{\sqrt u}=\frac{t+c}{t-c}.
$$

The fixed-height inverse tangent uses $t=\sqrt u$. The radial log
on a cap uses $t=\sqrt{u+c^2}$. At a sphere endpoint of radius $K$,
use $t=\sqrt{K^2-u}/(K+\sqrt u)$. This maps both $u$ and the signed
axial endpoint rationally and reverses the interval. Its positive
oriented Jacobian is included in the coefficient. The signs and
powers of the log factors come from the original signed endpoint,
including for the two complex roots of the inverse tangent.

The exporter expands additive coefficients before squaring each
individual algebraic atom. Its square is rational in the selected
chart. Exact polynomial factorization supplies roots and divides
their signed multiplicities by two to recover the original powers.
For a radial logarithm, the exporter derives its multiplicity from
the literal argument's logarithmic derivative in the positive chart.
This preserves the equality between $\log t$ and $\tfrac12\log(t^2)$
when Maple chooses the latter representation.
It splits at interior real roots, and determines each remaining
constant phase by evaluating the unsquared atom at the panel's
interior midpoint. For the logarithm, the original branch value at
that midpoint anchors the sum of root logarithms. Exact algebraic
equality identifies roots that are panel endpoints before decimal
output.

## Record formats

`REQUEST case kernel term constant` declares a scalar even when its
value is elementary or symmetry gives zero. An Euler row is

```text
EULER case kernel term boundary chart left right CRe CIm logFlag logRe logIm | rootRe rootIm exponent endpoint ... | rootRe rootIm multiplicity endpoint ...
```

The first root list belongs to the algebraic atom. The second belongs
to the optional log. An endpoint tag `L` or `R` identifies the
exact panel boundary. A hyphen identifies an ordinary root. In the
interior the differential is

$$
C\prod_j |t-r_j|^{\nu_j}
\left(L_m+\sum_j n_j \log\frac{t-s_j}{m-s_j}\right)\,dt .
$$

for a log row, where $m$ is the midpoint. Omit the parenthesized
factor when the log flag is zero. Exact rationals are serialized as
rationals, and other numbers are printed to 72 digits.

`REF case kernel term value` supplies an independent value from the
[horizontal cap periods](../../maple/capped_bulk_reference.mpl), the
[exact cap trace](../../maple/cap_trace_reference.mpl), or the
[Legendre clipped-volume reference](../../maple/capped_cut_volume_reference.mpl).
The manifest `MOMENT term family i j k` identifies an independent
radial component. For a weighted Hessian use
`HESSIAN case kernel term Dterm Aterm K1term` as $D-A-K_1$, with
a hyphen for the absent diagonal term. `ZERO` records the Cartesian
components that vanish by reflection across the transverse plane.

## Mixed-geometry export and checks

The export uses $d=3/4$, $R=1/2$ and cap interval $[0,1/2]$ in
unit-support coordinates. The base contains 23 scalar requests per
kernel with five independent references per kernel. The expansion
adds 50 independent nonzero Cartesian components per kernel and one
kernel-independent axial cone-gradient component. Together they cover
all 66 even-transverse-index components of $W$, $K_1$, $W_{rr}$ and
the Laplacian through degree two, plus the projected and angular inputs
at ranks two through four. The manifest assembles 34 independent
weighted Hessian components per kernel. The off-axis test does not
exercise the query-on-rim limit $u=0$.

The checker verifies all six chart forms by reconstructing original
side, cap and volume differentials at interior points distinct from
their phase and log anchors. It also checks that independent reference
values have negligible imaginary parts. The numerical evaluator reads these records and compares the signed totals with the independent values.

```sh
mkdir -p results/capped-flux-euler/extra-verified
bash maple/verify_scripts.sh capped_flux_euler_manifest > results/capped-flux-euler/moment-manifest.log
bash maple/verify_scripts.sh check_capped_flux_euler > results/capped-flux-euler/base-final.log
for kernel in Wendland2 Wendland4 Wendland6 CubicSpline QuarticSpline QuinticSpline B7; do
    CAPPED_EULER_EXPORT=extra CAPPED_EULER_KERNEL="$kernel"  bash maple/verify_scripts.sh check_capped_flux_euler > "results/capped-flux-euler/extra-verified/$kernel.log"
done
```

## Complete numerical reference

The [offline evaluator](../../experimental/capped_flux_euler_reference.py) computes the signed Euler integrals at 32 and 48 working digits. On this cylinder there are 66 independent bulk components per profile before Hessian assembly. The largest change of a reference value between precisions was below $7.5\times10^{-30}$. All 35 independent volume and cap checks passed. The direct Laplacian, the traces of both angular inputs, the two independently integrated weighted Hessians, and the independently constructed transverse gradient give another 168 checks. Their maximum absolute residual using the exported values was $8.0\times10^{-35}$. These precision comparisons apply at this geometry. [All 1,177 named values and their provenance](../../results/capped-flux-euler/bulk-values.csv) · [Check summary](../../results/capped-flux-euler/full-check.log)

For example, Wendland2 gives occupancy $0.0588321696316522$, transverse gradient $0.3514209605670524$, axial gradient $0.1584625306358852$ and direct Laplacian $0.6476289557429764$ in support units. The construction covers a general off-axis cylinder symbolically. This numerical table exercises a mixed cap/side intersection. Its arbitrary-precision series runs outside Warp.

Run these commands after the Maple exports above.

~~~sh
python experimental/capped_flux_euler_reference.py
for source in results/capped-flux-euler/extra-verified/*.log; do
    python experimental/capped_flux_euler_reference.py "$source"
done
python experimental/capped_flux_euler_reference.py --assemble results/capped-flux-euler/base-final.log results/capped-flux-euler/extra-verified/*.log
~~~
