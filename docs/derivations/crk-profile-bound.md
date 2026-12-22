# Which wall statistics require a sampled donor in the stationary box?

Matching the sampled B7 gather and unweighted Owen gradient on the
nominal registered closedBox initial state requires three atoms at each face.
Matching the raw differentiated scatter fit requires atoms on the
checked binary FP32 and FP64 initial states as well. These statements concern
the raw closure observables at frozen supports.

## Nominal gather and Owen

Use spacings as length units. The gas clearances are $d_i=i-1/2$,
$i=1,\ldots,4$, the solid donor depths are $t_j=j-1/2$, $j=1,\ldots,16$,
and the common support is $H=4$. Consider any common nonnegative wall
number measure $\mu$. Equal sampled donor masses make mass gather a
constant multiple of count gather. The unweighted Owen value is
also a constant multiple of count at this fixed support.

Define $s_i=1-(d_i+t)/H$, $P_i=HW_i/C_1$ and
$Q_i=H^2|\partial_x W_i|/(6C_1)$, where $C_1$ is the 1D B7
normalization. On the outer band $0<s_i\le 2/7$, the normalized
kernel value and gradient are $P_i=s_i^6$ and $Q_i=s_i^5$. Both
vanish outside the support. Row 4 has zero sampled count.
Since $P_4>0$ on $0\le t<1/2$, matching it requires
$\mu([0,1/2))=0$.

The third row's remaining active interval is $1/2\le t<3/2$.
Here $0<s_3\le1/4$ and the sampled ratio of the two normalized
moments is $Q_3/P_3=4$. The linear combination
$Q_3-4P_3=s_3^5(1-4s_3)$ is positive throughout the interval
except at $t_1=1/2$. A measure matching the two moments must
integrate this combination to zero. The count fixes its
weight at $t_1$ to one. Subtract that atom from the two nearer
rows. On row 2 the remaining active interval begins at $3/2$
with the same range of $s_i$ and the same ratio. Matching row 2
forces a unit atom at $3/2$. Row 1 then forces the unit atom at
$5/2$. The surviving measure on the entire visible interval,
$0\le t<3.5$, is exactly the restriction of the sampled one.

If the density is capped by $B$ per spacing, there is also a
conditional gradient gap. Preserve the zero count on row 4 and
the exact sampled count on row 3. Put $u=t-1/2$ and let $f$
denote the wall density, with $u\in[0,1]$. Dividing by the two
sampled moments leaves count $\int(1-u)^6 f(u)\,du=1$ and
gradient $\int(1-u)^5 f(u)\,du$. The count is feasible only for
$B\ge7$. The minimum gradient fills the shallowest interval at
density $B$ until its count is one, because gradient per unit count
increases with depth. The resulting gradient ratio is

$$
\frac{B}{6}\left[1-(1-7/B)^{6/7}\right]>1.
$$

The registered model specifies no general cap. Smooth approximate
atoms can approach all nominal target moments simultaneously, so
exact nominal incompatibility supplies no positive tolerance floor
for uncapped profiles.

## Separately weighted raw fit

Core's raw linear scatter fit uses $1,r,r^2$ at fixed source
support. Its moments share the fit's positive donor-volume measure
$\nu$, distinct from the unweighted number gather. Ordinary
depth-varying volume weights times a continuous number density
give an absolutely continuous $\nu$. In the nominal closedBox
initial state, the third row sees one donor with signed displacement
$r_*$. The zeroth fit moment is positive. The three raw fit
moments require

$$
\int W_3(r-r_*)^2\,d\nu=0.
$$

The integrand is positive throughout the active interval except
at that donor, so the volume-weighted fit measure needs an
atom there. The same test applies on both binary FP64 faces and
the binary FP32 left face where row 3 still sees exactly one
sampled donor. This uses only the fit measure and never equates
volume weight with number weight.

### Binary FP32 right face

Here the third row sees two sampled donors and the fourth sees one.
The farther of the third-row donors and the sole fourth-row donor
sit just inside the rim. Use $s=s_3(t)$, $a=(d_4-d_3)/H$,
$s_1=s_3(t_1)$ and $s_2=s_3(t_2)$. The initial positions satisfy
$0<s_2<a<s_1<2/7$. The certificate is

$$
D(s)=(s-2s_2)P_3+s_2^2Q_3-L(s)Q_4,
$$

where $L$ is the tangent at $s_1$ to
$g(s)=s^5(s-s_2)^2/(s-a)^5$ for $s>a$. The coefficient of
$P_3$ is affine in signed displacement. The product $L(s)Q_4$
is a linear combination of $P_4,Q_4$ because $P_4=(s-a)Q_4$
on row 4's entire active interval. Each exterior row has one
gradient sign. The query derivative of its raw zeroth fit
moment supplies the $Q_i$ integral after common rescaling.
The dual therefore uses raw fit moments in $1,r$ and the
derivative of the zeroth moment on row 3, plus the zeroth
moment and derivative on row 4. All observations use $\nu$.

On $0<s\le a$ the certificate is $s^5(s-s_2)^2$ and on
$a<s\le2/7$ it is $(s-a)^5(g(s)-L(s))$. In $w=s-a>0$,
$g=(w+a)^5(w+a-s_2)^2/w^5$ has positive coefficients
at powers $-5$ through $2$ and is strictly convex. In the
inward band $s\ge2/7$, the exact binary data give $L(2/7)<0$
and $L'<0$. There $s-2s_2>0$ and $P_3,Q_3$ are positive.
Thus $D$ is nonnegative everywhere and is zero in row 3's active
interval only at the two sampled depths. Its sampled integral is
zero. Any matching nonnegative $\nu$ can put weight only at
those two depths within row 3's active interval. Its zeroth and
first moments determine the two original positive weights.

### Exact binary FP64 gather and Owen

The nominal argument meets the support rim at each sampled
depth. After exact evaluation on binary FP64 inputs, all three
marginal donor depths are strictly outside the next farther
row's support, with gap $8.6736\cdot10^{-16}H$. Thus each
sample can be replaced by a smooth positive bump in a tiny
open interval about the sampled depth, without entering any
farther row's support. Use the bump's centre and mass as
parameters. At zero bump width the Jacobian of count and
gradient at the nearest active query is nonsingular because
$P_i^2\,d(Q_i/P_i)/dt>0$ there. In the order from row 3
inward the full Jacobian is block triangular. The implicit
function theorem permits exact equality of all gather and
Owen moments on this binary-real reference for sufficiently
small positive bump width. This is an existence statement.
It gives no qualified physical profile and does not meet
the differentiated-fit constraints.

## Reproduction and limits

[Export the initial state](../../scripts/export_crk_profile.py) in
the paired checkout environment. Run [Maple 97](../../maple/97_crk_profile_bound.mpl)
on each device and precision. The algebra uses exact rational values of
the initialized coordinates and common support. It does not simulate
rounding of later kernel operations or the adaptive support solve.

```sh
out=results/crk-rest-20261222
mkdir -p "$out"
for device in cpu cuda:0; do
  for precision in float32 float64; do
    file="$out/profile-${device%:0}-$precision.json"
    python scripts/export_crk_profile.py --device "$device" --precision "$precision" "$file"
    CRK_PROFILE_INPUTS="$file" bash maple/verify_scripts.sh 97_crk_profile_bound
  done
done
```

Core already supplies the B7 evaluators and CRK moments.
warpSPH supplies the registered initializer, Owen stage and
sampled-wall support. warpSPHPlotting supplies rendering. No
corresponding profile certificate was found in those three
repositories. This derivation changes no model and introduces
no runtime path. It does not rule out equilibrium with continuous
walls, matching selected physical outputs within a tolerance, or
a different closure that does not match these raw observables.
