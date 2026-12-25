# Pressure from reflected CRK pairs at a plane

At an isolated plane the pressure part of the existing CRK pair law supplies a discrete candidate for the missing stress. Reflection makes its resultant normal to the wall. On the aligned, reflected lattice, the individual forces split exactly into a central exchange on an existing gas edge and two same-sign normal wall loads. This split recovers the missing row forces and places the wall reaction where its torque and rigid work agree with the gas forces. The argument below covers a frozen planar chart with the reflected measure already used for the fit. It gives no general nonuniform balance or moving shock closure.

## Reflect the completed fit

Let the plane have point $b$ and unit normal $n$ into the gas. Put $d_i=n\cdot(x_i-b)>0$, $s_i=x_i-d_i n$, $N=nn^T$ and $R=I-2N$. The image $\bar i$ has position $x_{\bar i}=s_i-d_i n$. Its mass, pressure, apparent volume and support are those of $i$. Use completed moments from the full gas and its images. Reflection permutes that cloud, so the scalar, vector and tensor moments obey $M_{0,\bar i}=M_{0,i}$, $M_{1,\bar i}=RM_{1,i}$ and $M_{2,\bar i}=RM_{2,i}R$. In a neighbourhood of the image, the query derivative transforms by the chain rule with the donor cloud and supports held fixed. Consequently the image fit has

$$
 A_{\bar i}=A_i,\qquad B_{\bar i}=RB_i,\qquad
 \nabla A_{\bar i}=R\nabla A_i,\qquad D_{\bar i}=RD_iR ,
$$

where $D_{gc}=\partial B_c/\partial x_g$ is Core's differentiation-first layout. These identities also preserve a rank-deficient fit made with an orthogonally equivariant pseudo-inverse wherever the fit has the prescribed derivative. They require reflection of the **full support** of the fit. A fit with other wall terms can use this argument only when its complete local cloud has the same reflection symmetry. Freezing the coefficients' derivatives or copying the donor's vector coefficients unchanged generally breaks the identity.

Let $g_{ia}=\nabla_i[A_i(1+B_i\cdot(x_i-x_a))W(x_i-x_a,H_a)]$, with no source volume included. In the existing pressure law with product volume weights and without query-specific gradient renormalization, the force on $i$ from $a$ is $-\tfrac12 V_iV_a(p_i+p_a)(g_{ia}-g_{ai})$. The second gradient uses $H_i$. Each gradient vanishes outside its own support. Equivariance of the kernel and the fit gives $g_{\bar j i}=R g_{j\bar i}$. Thus the force $f=f_{i\bar j}$ and its partner obey

$$
 f=-\tfrac12 V_i V_j(p_i+p_j)(g_{i\bar j}-R g_{j\bar i}),
 \qquad f_{j\bar i}=-Rf .
$$

This is the pressure part of the gas law. A symmetric alternative volume multiplier preserves the reflection algebra but changes the coefficient. Query-specific left multiplication of both gradients by a renormalizer generally destroys the required antisymmetry. The standard reflected search bound $|x_i-x_{\bar j}|^2=|x_i-x_j|^2+4d_i d_j$ guarantees these evaluations have an existing real gas edge for $i\ne j$, on a valid list covering the larger support. The self image has finite separation and contributes once whenever active. It is already normal since $f_{i\bar i}=-R f_{i\bar i}$.

## Separate the wall reaction from the gas exchange

For distinct donors the two forces on gas rows are $f=f_T+f_n n$ and $-Rf=-f_T+f_n n$. The wall resultant is $-2f_n n$. Treating each directed force as a full wall traction would attribute opposite tangential loads to the wall. Their cancellation in the resultant leaves a possible couple. With $\Delta=s_i-s_j$ and $c$ the body centre, the gas moment of the mirror forces is

$$
 (s_i+s_j-2c)\wedge f_n n+
 \Delta\wedge f_T+(d_i-d_j)n\wedge f_T .
$$

In 3D, the component of $\Delta\wedge f_T$ about $n$ cannot be supplied by any distribution of normal forces on the plane. Even in 2D the moment can force the resultant line of action outside the face or give a nonzero couple at zero resultant. Linear reproduction imposes no pairwise alignment of $f_T$ with $\Delta$ on a disordered cloud.

There is an exact split when the mirror force is central, $f=\lambda(x_i-x_{\bar j})=\lambda[\Delta+(d_i+d_j)n]$. On the actual gas edge use $q=\lambda(x_i-x_j)$ on $i$ and $-q$ on $j$. The two remaining loads are

$$
 w_i=2\lambda d_j n,\qquad w_j=2\lambda d_i n,
 \qquad f=q+w_i,\quad -Rf=-q+w_j .
$$

The wall receives $-w_i$ at $s_i$ and $-w_j$ at $s_j$. For a nonzero resultant this is rigidly equivalent to a single reaction at

$$
 s_* = \frac{d_j s_i+d_i s_j}{d_i+d_j},
$$

the intersection of $[x_i,x_{\bar j}]$ with the plane. Because $q$ is central, it carries no couple. Shifting each normal load from its gas point to its projection leaves its moment unchanged. Both normal loads have the sign of $\lambda$. Repulsion requires $\lambda\ge 0$ and does not follow from the pressure sum alone. The self image is a single normal load with reaction at $s_i$, with no real-edge exchange.

For a generic pair with $\Delta\ne 0$, exact preservation by a central real exchange and two normal loads requires $f_T=\lambda\Delta$. It then uses $w_i=[f_n-\lambda(d_i-d_j)]n$ and $w_j=[f_n+\lambda(d_i-d_j)]n$. Both are repulsive only if $f_n\ge |\lambda(d_i-d_j)|$. If $\Delta=0$, any $f_T\ne0$ is incompatible with this split. For a central mirror force this formula gives the loads at $s_i,s_j$ above. Centralizing a noncentral mirror force by holding its normal component and setting $\lambda=f_n/(d_i+d_j)$ changes the original row forces and can amplify the tangential component at small total depth. A different normal-only candidate replaces the two gas forces by $f_n n$ on each row. It preserves their normal components and resultant and has a wall reaction at $(s_i+s_j)/2$. It discards the tangential exchange and its moment. Neither alteration establishes pressure consistency on a general cloud.

## Pressure work and slip

Write $U(s)=U_c+\Omega(s-c)$ for the instantaneous rigid wall velocity, with $\Omega$ skew. For the central split the external power delivered to the gas is $P_w=U(s_i)\cdot w_i+U(s_j)\cdot w_j=U(s_*)\cdot(w_i+w_j)$. This uses the same wall wrench as the reaction. Differentiating gas kinetic energy from the two row forces gives $v_i\cdot w_i+v_j\cdot w_j+(v_i-v_j)\cdot q$. The paired thermal power is therefore

$$
 \dot E_{\rm th}
 =-(v_i-v_j)\cdot q
   +(U(s_i)-v_i)\cdot w_i+(U(s_j)-v_j)\cdot w_j .
$$

Each wall term depends only on relative normal velocity. The real exchange can do pressure work on tangential shear between donors. For a translating plane, $v_{\bar j}=U+R(v_j-U)$, and the total expression is $-(v_i-v_{\bar j})\cdot f$. For the self image this ghost expression counts twice and the wall expression uses one half of it. For instantaneous rigid rotation the same ghost form holds for a central mirror force with $v_{\bar j}=U(x_{\bar j})+R[v_j-U(x_j)]$. To see this, use $w_i^\mathrm{rel}=v_i-U(x_i)$, differentiate kinetic energy relative to the selected wall power, and note $[U(x_i)-U(x_{\bar j})]\cdot f=0$ by centrality. Generic noncentral forces lack this identity for the physical pressure wrench.

At acceptance let $I_q$ and $I_{w_i},I_{w_j}$ be the corresponding stage-weighted impulses and $Q_w$ the time integral of the wall power with the same weights. Using $\bar v_k=(v_k^n+v_k^{n+1})/2$, the compatible total thermal increment is $Q_w-\bar v_i\cdot I_{w_i}-\bar v_j\cdot I_{w_j}-(\bar v_i-\bar v_j)\cdot I_q$. The last term takes complementary real-gas pair shares. Both pressure force routes enter the predictor and the accepted work. With zero relative normal velocity on each participating row the physical wall terms do no relative work, for arbitrary tangential slip. The exchange can still do internal work. If the entire missing pressure operator were required to do zero work under arbitrary independent tangential virtual velocities, every total tangential row force from that operator would have to vanish. That is a stronger requirement than zero tangential wall traction.

This balance conserves total work for the prescribed wrench. It gives no sign constraint on the thermal increment or row entropy. It is a compatible CRK energy statement and does not impose the reversible adjoint identity on the live gather volume. Even pressure extensions supply an arithmetic pressure sum here. A mirror Riemann pressure, or a pressure chosen from a moving face state, would select a different force multiplier. Momentum pairing survives a multiplier shared by both reflected edges, while force consistency, shock pressure and work still require their own evidence.

## Exact lattice result and affine reach

In the interior of an aligned square half-lattice with common support and completed reflected measure, the full lattice is translation invariant and has coordinate reflections and permutations. The uniform inverse-count volume $V$ gives $A=1$, $B=0$ and $\nabla A=0$. The frozen-source derivative $D$ is a scalar times the identity. Both the radial kernel gradient and $D(x_i-x_a)W$ are central. The force split above is therefore exact pair by pair for arbitrary scalar pressures on that frozen lattice. The gas list contains its real exchange by the search bound.

For constant pressure, the pressure law on the complete lattice sums to zero in each row by parity. Adding the mirror forces recovers precisely the missing part of that sum. Purely normal projection also balances this constant state, since the missing sum in each row has zero tangential component by the tangential reflection symmetry of its neighbours. The full split retains the tangential pair exchanges which individually need not vanish. At the nominal B7 radius $4\Delta x$ on the straight bottom of `bowShock`, this yields the four wall-region **total mirror** row fractions $0.807367$, $0.187293$, $0.005341$ and exactly zero in [Maple 112](../../maple/112_crk_flat_residual.mpl). The sum of the wall-only loads in the split matches the resultant. Their per-row values can differ from these fractions due to the real-edge term. Per tangential lattice cell the normal force is $pV/\Delta x$. Indeed an offset at distance $k\Delta x$ in the normal direction crosses the plane $k$ ways, and the differentiated first-moment identity fixes the first normal stencil moment. The registered equal-energy state gives $pV=p_0\Delta x^2$ from the EOS and mass, so this equals the nominal force $p_0\Delta x$. At a frozen pressure shift with $V$ fixed, the area represented by the stencil is $V/\Delta x$.

For a pressure affine in the tangential coordinates the even extension is affine on the full lattice. Write $\alpha=\nabla p$, and for full-lattice donor $a$ use $r=x_i-x_a$ and $g(r)=g_{ia}$. The CRK identities $\sum_a Vg(r)=0$ and $\sum_a Vg(r)r^T=-I$, with $g_{ai}=-g_{ia}$, give $F_i=-V\alpha$ using the original real pairs plus the full split. Replacing that split by the normal projection omits the tangential force from the missing cloud and does not give this guarantee. Although the force is affine-exact in this sense, the cross-pair pressure factor uses $p((s_i+s_j)/2)$, which can differ from $p(s_*)$ at unequal depths. This row-gradient identity does not make the individual wall loads exact pressure integrals over a finite face.

An affine pressure with nonzero normal slope $a_n=n\cdot\alpha$ instead continues as an even cusp. Its image pressure differs from the affine continuation by $2d_j a_n$. The force error compared with the full affine stencil is $-2 a_n V^2\sum_{j\,\mathrm{images}}d_j g(x_i-x_{\bar j})$. There is no first-moment identity forcing this missing-cloud sum to vanish. This limits the construction to the tangential affine patch test and the zero-normal-slope equilibria it represents. In particular, it supplies no general affine test for accelerating walls.

With an irregular mirrored cloud, reproduction fixes $\sum_a V_a g_{ia}=0$ in each row. At constant $p$ the full pressure residual is $pV_i\sum_a V_a g_{ai}$. The transpose sum generally survives even with the wall terms completed, since the donor derivatives evaluate different fits. A normalized physical traction cannot repair an arbitrary mismatch with the interior stress, and limiting the gas exchange to existing edges does not remove that constraint. [Interior cut and patch conditions](weak-traction-review.md)

## Existing execution and scope

The checked revisions were warpSPH `4c83e594` on `codex/crk-analytic-walls`, Core `16e463e`, and warpSPHPlotting `d491b4f`. Core owns super-symmetric particle adjacency, periodic vectors and the corrected-gradient evaluator in `crk/kernel.py`. Fluxbridge's `reflection.py` and warpSPH's `modules/crk/reflectedScatter.py` already compute reflected samples and complete the moments. The pressure branch of warpSPH's `modules/crk/_warp_accel.py` evaluates real-pair forces, while its `modules/compressibleWall/crkTraction.py` takes a separate face or element traction after the gas acceleration and predictor work. No shared call feeds a reflected pressure force and its split into both the existing real-pair evaluator and the wall ledger. The latter already carries stage-weighted wall acceleration and power in `modules/compSPH/pairWork.py`, and the rigid-body stage load code reduces element force and moment. warpSPHPlotting supplies visualization and replay and has no operator for this work.

The split uses a single plane, matched reflection charts and an existing gas edge. A curved radial image has a geometry-dependent area factor and no fixed orthogonal transformation of the full fit. A double reflection at a corner also cannot use the one-plane reaction argument to assign a normal load to each face. This derivation neither changes the closure nor qualifies those geometries, the nonuniform traction, or containment. [Current planar and disc trial](crk-planar-live.md)
