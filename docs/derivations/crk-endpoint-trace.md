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
