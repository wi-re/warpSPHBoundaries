# Initial pressure budget for the bow-shock disc

The registered first-contact gas row needs a peak total force of at least $5.22752$ before $3.38432\,10^{-5}$ in case time units to remain outside the translating disc. The entire initial scalar pressure load around the disc is $3.01742$. A nonnegative allocation confined to the row's B7 arc can supply at most $0.897373$ from that trace. These are forces per unit cylinder length. The pressure values apply to the uniform incident startup data. Using them over a time interval is a separate frozen-budget assumption.

## Continuous containment scale

The initially resting gas has $\rho_0=7/5$, $p_0=1$, lattice spacing $\Delta x=13/2000$ and B7 support $H=4\Delta x$. The extruded row mass per unit length is $m=\rho_0\Delta x^2=5.915\,10^{-5}$. The disc has radius $R=1/10$ and translates at $U=3$ along $x$. Row $(61,93)$ has initial disc-relative position $(399/4000,31/4000)$. Its ballistic first contact is at $t_c=(399-\sqrt{159039})/12000$. At $T=2t_c$, the free trajectory lies a distance $D=5.06120\,10^{-5}$ inside the disc. Any continuously accelerated trajectory outside at $T$ differs from the free trajectory by at least $D$, even if the direction of its acceleration rotates. Writing $F_i(t)$ for its total force per unit length, this implies

$$
 mD\le\left|\int_0^T (T-t)F_i(t)\,dt\right|
 \le\frac{T^2}{2}\sup_{0\le t\le T}|F_i(t)|,
 \qquad \sup_{0\le t\le T}|F_i(t)|\ge \frac{2mD}{T^2}=5.22752078864\ldots .
$$

This is a necessary peak over the witness interval. The force at startup alone need not meet it. An explicit midpoint predictor that crosses before using its first acceleration in the position has a separate timestep obstruction. [Registered first-contact calculation](crk-planar-live.md#first-midpoint-overlap-in-the-registered-bow-shock) · [Maple 111](../../maple/111_crk_bow_startup.mpl)

## Whole-disc scalar load

Let $\theta$ be the polar angle from the direction of motion and $z=|\cos\theta|$. At startup the normal mirror Riemann pressure on the advancing half is

$$
 p_+(z)=p_0+\rho_0 U z\big(kz+\sqrt{c^2+k^2z^2}\big),
 \qquad k=(\gamma+1)U/4 ,
$$

where $c=1$ and $\gamma=7/5$. The factor multiplying $z$ is positive and increasing on $[0,1]$. Therefore $p_+(z)-p_0\le z(p_+(1)-p_0)$. The receding fan has $0\le p_-(z)=p_0(1-3z/5)^7\le p_0$. The maximum pressure anywhere is $p_{\rm nose}=p_+(1)=17.2083293\ldots$. Integrating these bounds gives

$$
 S_0=\int_\Gamma p^*(s)\,ds
 \le 2\pi R p_0+2R(p_{\rm nose}-p_0)
 =3.86998439440\ldots .
$$

The exact scalar integral is $S_0=3.01742047927\ldots$. In the front integral, the part involving $\cos\theta\sqrt{c^2+k^2\cos^2\theta}$ reduces with $u=\sin\theta$ to a circular-sector primitive. The rear term is a degree-seven pressure polynomial in $\cos\theta$, integrated with the cosine moments. The signed longitudinal force uses an additional normal projection and is a different diagnostic. [Uniform startup pressure and signed thrust](crk-disc-reach.md#an-exact-startup-reference-for-the-force-and-power) · [Maple 110](../../maple/110_crk_disc_startup.mpl) · [Maple 119](../../maple/119_crk_pressure_budget.mpl)

Suppose a pressure wall takes this prescribed traction $p^*n$ on the gas and distributes every surface contribution among rows with nonnegative shares $\psi_i(s)$ summing to one pointwise. A single row then has $|F_i^w|=|\int_\Gamma\psi_i p^*n\,ds|\le S_0$, even if it receives every surface contribution. This cap uses the scalar load, so it already allows the row to benefit from avoiding the cancellations in the signed thrust. A distribution with signed shares, or a method that produces a different pressure or total wall load, is outside this estimate.

## B7 arc and force from the gas

An exterior query with radial distance $r\ge R$ from the centre can use only points within distance $H$ for a support-local B7 traction lift. Let $\varphi$ be the angular difference from the radial query. The squared distance from query to wall point is $(r-R)^2+4rR\sin^2(\varphi/2)$. For $r-R<H<2R$ the length of the overlap arc obeys

$$
 \ell(r,H)=4R\arcsin\sqrt{\frac{H^2-(r-R)^2}{4rR}}
 \le 4R\arcsin\frac{H}{2R}.
$$

The first-contact row's initial arc is $0.0521342\ldots$. The bound for any exterior row at $H=0.026$ is about $0.05215$. Multiplying the latter by $p_{\rm nose}$ gives $|F_i^w|\le 0.897373\ldots$. This allows the row to take every contribution in its arc and replaces their pressures by the nose maximum. It requires that its allocation remain confined to this physical support, even if the search list covers a larger radius. If the support grows, the bound needs the larger radius.

Write $F_i=F_i^w+F_i^g$ for pressure wall and all nonwall force. If the prescribed wall trace and share bounds held throughout $[0,T]$, the necessary inequality would imply $\sup |F_i^g|\ge 5.22752-\sup |F_i^w|$. The gas-pair pressure force, if it were the only nonwall contribution, would have to supply at least $2.210100\ldots$ with the exact whole initial trace permitted, or $4.330147\ldots$ with the startup support-local cap. The weaker bound from monotonicity alone leaves $1.357536\ldots$ even with the whole disc. These are necessary force magnitudes and allow the two contributions to align optimally. They supply no containment guarantee if reached. They also place no bound on the gas pair residual or on the wall load after the incident gas evolves and develops shock pressures. The calculation uses the existing startup pressure data and changes no force law or case. [Maple 119](../../maple/119_crk_pressure_budget.mpl)
