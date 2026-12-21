# A one-sided CRK trace can reverse the sign of pressure

A wall force needs a distribution over fluid rows. A wall Riemann problem
needs an admissible gas state. Linear reproduction alone cannot justify
using the same weights for both tasks. This calculation quantifies that
limitation for the B7 profile in the registered 1D compressible cases.
It describes a continuous half-line of gas at fixed compact support $H$.
It does not estimate the error of a particular particle cloud.

## Which side of the wall?

Place the origin at either endpoint and let $q\ge0$ be distance **into**
the gas divided by $H$. At a left wall $q=(s-x_L)/H$, while at a right
wall $q=(x_R-s)/H$. The physical normal points out of the gas. The
traction on the gas is $-p^*n$ per unit cross section at either end.
The scalar reconstruction below is independent of that choice of normal.

For unit geometric volume weight the normalized 1D B7 profile is

$$
 w(q)=\frac{823543}{92160}
 \sum_{j=0}^3(-1)^j {7\choose j}(1-2j/7-q)_+^6 .
$$

Here $W=w/H$ and the integral measure is $H\,dq$. In particular,
$\int_0^1w\,dq=1/2$. Write $\mu_k=\int_0^1 q^k w(q)\,dq$.
Each truncated power with knot $t$ contributes $t^{7+k}k!6!/(7+k)!$
before multiplication by its coefficient. Hence

$$
 (\mu_0,\mu_1,\mu_2)=
 \left(\frac12,\frac{113149}{1290240},\frac1{42}\right).
$$

The constant and linear reproducing conditions for the endpoint trace
$Tf=\int_0^1 \phi(q)f(q)\,dq$ are $T1=1$ and $Tq=0$. Restricting the
multiplier of $w$ to degree one gives the unique solution

$$
 \phi(q)=\frac{\mu_2-\mu_1 q}{\mu_0\mu_2-\mu_1^2}w(q).
$$

The determinant is positive by strict Cauchy–Schwarz. The weight changes
sign at $q_0=\mu_2/\mu_1\simeq 0.271500411$. The same obstruction holds
on any finite one-sided cloud with strictly interior donors. A
nonnegative normalized combination of their inward distances has
strictly positive mean and cannot reproduce distance zero at the wall.

## Sharp bound for bounded positive data

Let $N=-\int_{q_0}^1\phi(q)\,dq$. The positive weight integrates to
$1+N$. A second evaluation of the negative tail uses
$\int_{q_0}^t(q-q_0)(t-q)^6\,dq=(t-q_0)^8/56$ for $t>q_0$.
For B7, $N\simeq0.229107042$ and the maximum amplification of a bounded
additive error is $1+2N\simeq1.458214084$.

If $0<p_{\min}\le p\le p_{\max}$, the smallest possible trace is

$$
 \min Tp=(1+N)p_{\min}-Np_{\max}.
$$

It is attained by taking the lower pressure on the positive part and
the higher pressure on the negative part. The pressure estimate can
reach zero at contrast $p_{\max}/p_{\min}=1+1/N\simeq5.364771994$ and
can be negative above it. This is a sharp worst-case bound for this
continuous trace. It is neither a threshold on particle data nor a
proposed runtime guard.

For scale, the Mach 2, $\gamma=7/5$ case `shockReflection` has ideal
pressures $1, 9/2, 15$ ahead of the shock, behind it and after reflection.
The incident jump alone lies below the continuous bound. The factor of
15 across all three states says nothing about which states coexist in
one wall support. In `woodwardColellaWalls` the initial nearest pressure
jumps are 0.1 from either wall, far outside the nominal $H=0.004$.
A large global contrast therefore supplies no evidence of negative wall
pressure in either run.

Keep the gas-side state, the distribution of traction, and the energy
update separate in the model review. A positive mean can supply a
positive pressure but loses first-order endpoint reproduction. Conversely,
signed traction weights can preserve total force while some rows receive
oppositely directed impulses. Test individual row work and accepted
thermal energy as well as the total load. The
[discrete pressure balance](compatible-pressure-traction.md) also
requires compatibility with the bulk pair operator.

## Reproduction

Run `bash maple/verify_scripts.sh 78_crk_endpoint_trace` from the repository
root. [Maple 78](../../maple/78_crk_endpoint_trace.mpl) integrates the
[shared radial pieces](../../maple/kernel_profiles.mpl) exactly, checks
the independent beta moments and tail, and verifies reproduction and
the sharp contrast bound with rational arithmetic. The [interval derivation](crk-intervals.md) gives the corresponding
fixed-support solid moments and oriented traces. The one-dimensional
normalization differs from the planar constant in the profile table.

## Constant pressure on the closed-box lattice

There is a separate problem even before pressure varies. Consider the
nominal geometry of warpSPH's registered `closedBox` at rest. The 200
cells include 16 sampled layers on each side, leaving 168 gas centres.
The faces are at $\pm0.42$, $\Delta x=1/200$, $H=4\Delta x$ initially,
and $p=\rho=1$ in the case units. Use a unit cross section. To isolate
the spatial identity, take the exact geometric volumes $V=m/\rho=\Delta x$
and a fixed support. This is a consistency calculation on the ideal
lattice. It does not predict the sampled solver's apparent volumes,
floating-point initialization or adaptive trajectory.

Measure $z$ in spacings from the left face. The gas centres are
$z_j=j+1/2$. At a query $z+t$, set $d_j=z_j-z$ and
$w_j=b_7(|t-d_j|/4)$. For $m_k=\sum_j w_j d_j^k$, the affine fit is

$$
\psi_j(z+t)=w_j
\frac{m_2-m_1 d_j+t(m_0 d_j-m_1)}{m_0m_2-m_1^2}.
$$

Differentiate the entire expression in $t$ at zero, including the
moments. Write $G_{ij}=\psi'_j(z_i)$, where the prime is in spacing
units. The product-volume CRK pressure force on row $i$, divided by
pressure times area, is $-\sum_j(G_{ij}-G_{ji})$. The factor
$V/\Delta x=1$ cancels the conversion of the derivative to physical
units. The endpoint adds $+\psi_i(0)$ on the left and
$-\psi_i(168)$ on the right. The weak and direct surface prescriptions
coincide here because the numerical and interior pressure traces agree.

| Gas row from left | Bulk force | Left endpoint | Residual |
| ---: | ---: | ---: | ---: |
| 0 | −1.4265993420 | +1.4346131910 | +0.0080138490 |
| 1 | +0.3527141462 | −0.3693763750 | −0.0166622288 |
| 2 | +0.0743557256 | −0.0650868222 | +0.0092689034 |
| 3 | −0.0004563998 | −0.0001499935 | −0.0006063933 |
| 4 | −0.0000142533 | 0 | −0.0000142533 |
| 5 | +0.0000001230 | 0 | +0.0000001230 |
| 6 | 0 | 0 | 0 |

The residuals sum to zero **exactly** at each end. Row 1 still has a
residual of 1.67% of the physical load on one end. Rows 4 and 5 lie
outside the endpoint support but couple to neighbours whose fits are
truncated. Changing only the pressure at that endpoint cannot restore
rest balance on those rows. The opposite wall gives the reflected
forces with reversed signs. Bulk and surface consistency must be
checked together before adopting a wall law.

Run `bash maple/verify_scripts.sh 79_crk_rest_balance`.
[Maple 79](../../maple/79_crk_rest_balance.mpl) checks the value and
derivative reproduction identities, the interior section load, both
faces and exact cancellation with rational arithmetic.
