# Wall moments on tetrahedra and oriented planar meshes in 3D

A tetrahedron, a planar-faced hexahedron and a watertight oriented polygon mesh use **one volume-to-face reduction**. Each planar face then uses the same face-to-edge integral, regardless of its number of sides. A single exposed triangle carrying traction uses that face calculation directly with surface measure. [General coupling inventory](boundary-coupling-integrals.md#summary-of-the-core-moment-integrals) · [Infinite cylinders](cylinder-moments.md) · [Shared affine approach contraction and cut intervals](capped-cylinder-and-one-sided-moments.md#3-a-common-radial-cut-for-rigid-and-straining-walls)

[Open the interactive 3D field report](../../results/polyhedral-face/tetrahedral-local-fields.html) for the measured slices, term formulas, reference frame and Maple probes. Rebuild it with `python scripts/polyhedral_report.py` after gathering the measurements.

**The six [step 11 wall requests](../discretization-interface.md) are elementary.** They request neither the split projected tensor nor the Hessian. The separate particle projected-viscosity law in warpSPH contracts the projected tensor with relative velocity. Constant slip along coordinate $k$ selects column $k$, so returning only the contracted vector still requires the exceptional integral for that law. Both dilogarithm arguments fit the existing imaginary-part evaluator. [Particle operator](../../../warpSPH/src/warpSPH/modules/deltaSPH/_warp_viscosityDelta.py) · [Endpoint arguments](boundary-coupling-integrals.md#dilogarithm-inputs-for-planar-faces) · [Warp special function](../../src/warpSPHBoundaries/fluxbridge/math/dilogarithm.py)

**One projected-viscosity component has no general elementary formula, even on a tetrahedron.** Its quadratic kernel term survives on a single edge and requires a dilogarithmic primitive in general. The assembled Hessian cancels that term. General affine approach-only clipping leaves a separate open integral. [Counterexample and proof](#a-projected-component-has-no-general-elementary-formula) · [Domain restrictions](#operators-domains-and-measures)

## Status by term

$y=s-x_i$, $r=\lVert y\rVert$, $S=E\cap B_h(x_i)$ and $I_\alpha[K]=\int_S y^\alpha K(r)\,dV$. Use the **3D** kernel shape and normalization $W=C_3 h^{-3}w_3(r/h)$. The table records analytic coverage. The internal [ordinary moment matrix](#ordinary-moment-matrix) adds Warp measurements. Frontend integration and solver qualification are open.

| Request | Exact result for a planar-faced solid |
| --- | --- |
| Occupancy, polynomial wall fields and bulk porous loads | $\textcolor{#3979B8}{I_\alpha[W]}$ is elementary on each edge. Products of trial fields, resistance, nodal tests and levers change the polynomial weight. |
| Continuity, contact pressure and projection | $G_j=\textcolor{#AD651E}{I_{e_j}[K_1]}$ and affine $C_{ja}=\textcolor{#AD651E}{I_{e_j+e_a}[K_1]}$ are elementary, $K_1=-W_r/r$. Pressure and divergence assembly use the same signs and body ownership as the general inventory. |
| Unregularized Morris, direct viscosity and torque | $\textcolor{#AD651E}{I_\alpha[K_1]}$ and $\textcolor{#B45471}{I_\alpha[W_{rr}]}$ are elementary. In 3D $L_\alpha=I_\alpha[W_{rr}]-2I_\alpha[K_1]$. |
| Projected viscosity and Hessian | The two **separate** angular moments can require one logarithmic edge integral expressible with dilogarithms. The **assembled kernel Hessian is elementary**, including polynomial weights. |
| Positive affine pressure and its moving cutoff | Clip by a plane. The new face uses the same evaluator and its physical surface measure. Both the active pressure integral and the regular moving-interface integral are elementary. |
| Approach-only projected viscosity | Rigid or constant relative velocity gives a plane cut and the ordinary projected integral above. General affine strain gives a quadric cut. Its exact reduced target is given below. A common special-function basis for that cut is open. |
| Coverage | For a specified linear 3D cone kernel its gradient is elementary. Unweighted support volume and sectors bounded by planes are elementary. Unweighted circular-cone coverage is also elementary by [plane areas and spherical arcs](#circular-directional-coverage). Angular aperture and the 3D classification law are consumer inputs. |
| Prescribed surface traction, torque and membrane flux | Polynomial traces on exposed planar polygons are elementary, including ball clipping. Net force, torque and tested normal flux use the same face moments. |

The parked work describes a tetrahedral/triangle-face analytic reference, FEM contractions and a separate tetrahedral quadrature implementation. The current shared Warp frontend is planar. The projected-tensor and clipping reductions below extend the inventory of the older face derivation. [Parked face reduction](../../parked/docs/derivations/tet-face-edge-chain.md) · [Parked surface and field coverage](../../parked/docs/derivations/tri-mesh-surfaces-3d.md) · [Historical implementation matrix](../../parked/docs/fluxbridge-coverage.md)

## Scope of a tetrahedral evaluation and visualization pass

The first numerical comparison isolates a single signed edge contribution in its face plane. Face and tetrahedron sums then show how those errors propagate. At unit support put the query at the origin, take the outward unit normal $n_f$, and write $a_f=y\cdot n_f$. Define two face moments on the support-clipped face,

$$
T_f[P]=\int_{f\cap B_1} P W\,dA,\qquad
U_f[P]=\int_{f\cap B_1} P K_1\,dA,\qquad K_1=-W_r/r .
$$

Let $I[P]=\int_S P W\,dV$. Integration by parts, using $W=W_r=0$ at the support rim, gives a short list of elementary targets for the surveyed callers.

| Consumer output | What must be evaluated |
| --- | --- |
| Rigid continuity, constant-contact pressure and contact projection | $G_j=-\sum_f n_{f,j} T_f[1]$. One scalar per face yields all three components. Central pressure reaction reuses the force and particle lever. |
| Density, linear fields and polynomial permeable drag | $I[P]$ by the regular volume flux below. Occupancy is $I[1]$. Linear interpolation adds $I[y_k]$. For products use the monomials actually present in resistance, velocity, tests and work. |
| Affine pressure or gradient correction | $C_{jk}=\delta_{jk}I[1]-\sum_f n_{f,j}T_f[y_k]$. This also gives an independent assembly to compare with the bulk $K_1$ moments. |
| Direct viscosity and its distributed torque | $L[P]=-\sum_f(a_f U_f[P]+T_f[\partial_nP])+I[\Delta P]$. For $P=1$ only $U_f[1]$ enters. For $P=y_j$ add $U_f[y_j]$ and $n_{f,j}T_f[1]$. For the quadratic lever $P=y_jy_k$, the volume contribution is $2\delta_{jk}I[1]$. |
| Density diffusion and unregularized Morris | Use bulk $I_\alpha[K_1]$ at the degrees of the supplied wall extensions. In particular, the scalar Morris weight requires its degree-zero bulk moment. |
| Prescribed traction, normal membrane flux and surface loads | Integrate the supplied polynomial on the exposed face with its specified area measure and physical footprint. Torque adds one spatial factor. Internal tet faces cancel in bulk sums with matching traces and carry no exposed-surface traction. |

A direct-viscosity consumer and one that requests the full projected-viscosity tensor are different physical laws. For the combined Hessian, cancel the quadratic kernel coefficient algebraically as shown below. For the separate tensor, an ungated component can already require a dilogarithm. A rigid approach-only gate adds a plane cut. General affine strain adds a quadric whose remaining one-dimensional integral has no established evaluator here. Affine positive-pressure release requires a new planar face and is elementary. A circular directional coverage cone requires a specified 3D aperture and treatment of conic intersections. These extensions have different prerequisites from the ordinary pressure and direct-viscosity slice.

### Seven edge integrals for the wall requests

Use $a=y\cdot n$ **with its sign**, $q=y-an=t\tau+w\mu$ and the face tangent projector $P_f=I-nn^T$. Let $T[g]$ denote the face integral of $gW$ and $U[g]$ that of $gK_1$. Define $J(r)=-\int_r^1 sW(s)\,ds$ and $F(r)=-r^{-3}\int_r^1 s^2W(s)\,ds$ inside unit support, both zero outside. For a radial profile $g$ the signed face integral supplied by one edge is

$$
E[g]=w\int_{t_0}^{t_1}\frac{\int_{|a|}^{r(t)} s g(s)\,ds}{w^2+t^2}\,dt,
\qquad r(t)^2=a^2+w^2+t^2 .
$$

| Quantities measured separately | Use in the wall requests |
| --- | --- |
| $E[W],\ E[K_1]$ | Sum to $T[1],U[1]$ for $G,L_0$. |
| $D=\int_e W\,dt,\quad D_t=\int_e tW\,dt$ | $U[q]=-\sum_e\mu D$ and $U[qq^T]=P_fT[1]-\sum_e\mu(\tau D_t+w\mu D)^T$. These identities follow by integrating $\nabla_f W=-qK_1$. |
| $D_J=\int_e J\,dt,\quad E[J]$ | $T[q]=\sum_e\mu D_J$ since $\nabla_f J=qW$. The volume first moment is $m_1=\sum_f n\sum_e E[J]$ since $\nabla J=yW$. |
| $aE[F]$ | Compact occupancy flux. Add the [material winding or tangent-cone fraction](#local-sidedness-and-solid-winding) once to obtain $\lambda$. At $a=0$ the face flux vanishes. |

Expanding $y=an+q$ now supplies $T[y],U[y],U[yy^T]$ for $C,L_j,L_{jk}$ and its trace by the assembly identities above. A single oriented edge can give an asymmetric share of a symmetric moment. These seven fields measure the independent edge arithmetic before the face and volume sums.

For a polynomial layer $W=\sum c_j(R-r)_+^j$, the code evaluates all fields from the shared clipped line moments and face basis. Inside the layer, the regular volume profile $\int_0^1 v^2W(vr)\,dv=\sum f_k(R-r)^k$ has coefficients

$$
f_k=(k+1)(k+2)\sum_{j=k}^p\frac{c_jR^{j-k}}{(j+1)(j+2)(j+3)} .
$$

Subtracting $R^3 f_0/r^3$ gives the compact profile. Its solid-angle term uses the same half-angle as the face basis. The collinear limit uses $r=|t|$ and $c^2\int dt/r\to 0$ for $c^2=a^2+w^2$; the line integrals can remain nonzero there. The independent Maple reference instead integrates radial powers on their exact knot intervals.

### Interval-scaled edge recurrences

On the clipped interval $[t_0,t_1]$, let $\ell=t_1-t_0$, $a$ be the absolute face height, and $\overline T_k,\overline U_k,\overline Q_k$ be the interval averages of $(R-r)^k$, $(R-r)^k/r$, and $w(R-r)^k/(r+a)$. Evolve the line deficit $D_k=R\overline T_k-c^2\overline U_k$ and the angular deficit $B_k=(c+a)\overline Q_k-w\overline T_k$. If $u_i=R-r_i$, define $b_k=(u_1^k-u_0^k)/\ell$. The exact updates are

$$
\begin{aligned}
b_{k+1}&=u_0 b_k-\frac{t_0+t_1}{r_0+r_1}u_1^k,\\
\overline T_{k+1}&=\frac{u_0^{k+1}+t_1 b_{k+1}+(k+1)D_k}{k+2},\\
D_{k+1}&=R(\overline T_{k+1}+D_k)-(R^2-c^2)\overline T_k,\\
B_{k+1}&=(R+a)B_k+w\bigl((R-c)\overline T_k-\overline T_{k+1}\bigr).
\end{aligned}
$$

The radial divided differences consume $\overline Q_k=(B_k+w\overline T_k)/(c+a)$. Factoring $\ell$ also lets the tangent line moment use $-b_k$ directly in its primitive. The area contribution outside the clipped chord still carries the saturated radial primitive. The regular limits at a zero-width chord or at $c=0$ supply the collinear cases.

Let $L=r_0+r_1$, $x=\ell/L$, and $H=\operatorname{atanh}(x)/x-1$. The exact logarithm identity $2\operatorname{atanh}(x)=\log(1+x)+\log(1+x/(1-x))$ gives $H$ as a combination of divided logarithms. Rationalizing the denominator $L-\ell$ avoids subtracting nearly equal lengths. Put $\Delta_r=t_0^2/(r_0+c)+t_1^2/(r_1+c)$. The first line deficit is $D_0=(R-c)+c(\Delta_r-2cH)/L$.

For the angular seed, let $v_i=t_i/(r_i+c)$, $p=v_0v_1$, and $\eta=|w|/(c+a)$. Then $\gamma=(1-p)/(1+\eta^2p)$ and $z=\eta x\gamma$. The signed solid-angle term is $2\operatorname{sign}(w)\arctan z$. With $M=\arctan(z)/z$, write $1-\gamma M=((1+\eta^2)p+(1-p)(1-M))/(1+\eta^2p)$. The normalized angular deficit is

$$
B_0=\frac{2w}{L}\left((c+a)H-\frac{\Delta_r}{2}+a(1-\gamma M)\right).
$$

The shared arctangent supplies the compact occupancy solid-angle term and the angular deficit. These are finite polynomial moment updates at Core precision. Maple checks the exact seed identities and the recurrences. [Edge calculation](../../scripts/polyhedral/edge.py) · [Independent identities](../../maple/51_polyhedral_face_traces.mpl)

At $z/h=0.875$, the matched $129^2$ CUDA FP32 Wendland6 partition has a maximum gap of 0.1250% of the ordinary-height FP64 field peak. The archived evaluator reached 0.4690% against the same field. The single-tet and exterior-mesh maxima are 0.1250% and 0.1223%, respectively. These values exceed the 0.1% comparison threshold. The new comparison includes the shared-face ordering change in the tetrahedral partition. The isolated face maximum moves from 0.0992% to 0.0504%. [Targeted matrices and Maple controls](../../results/polyhedral-accuracy/targeted/) · [Archived support-local matrices](../../results/polyhedral-face/)

### Ordinary moment matrix

The [internal Warp driver](../../scripts/plot_polyhedral_face.py) assembles 27 scalar components at unit support. It records occupancy, $G$, $m_1$, the nine entries of $C$, $L_0$, the three entries of $L_j$, the six independent entries of the symmetric $L_{jk}$, and its trace. The auxiliary vector field in the viewer shows $\lVert m_1\rVert$. The matrix is a joint diagnostic. Each output's rate covers the measured shared launch for its geometry.

The face matrix supplies the compact volume-flux share. A face that misses support supplies zero. Closed assembly adds the occupied fraction once per tetrahedron or per local mesh row. This fraction also enters $C$ as $I\lambda$ and $L_{jk}$ as $2\delta_{jk}\lambda$. At exact contact the fraction is the area of the local material cone on the unit sphere divided by $4\pi$. A single face's matrix displays its signed compact share. Its two area traces are measured separately.

Remove a radius-$\varepsilon$ sphere about the query and integrate the compact radial field. Its divergence is $W$ away from the query. On the inner sphere the punctured solid has outward normal $-y/r$. The inner flux tends to $(4\pi)^{-1}$ times the area of the occupied directions because the full normalized kernel mass is one. This gives

$$
\lambda=\sum_{f\cap B_1\ne\varnothing} a_f E_f[F]+\frac{\Omega_{\mathrm{local}}}{4\pi}.
$$

The whole-face regular integral remains the independent Maple solid reference. Maple checks the compact share separately when displaying an individual face.

A tetrahedron determines interior and exterior by its four outward plane signs even if the support misses its faces. At face contact it contributes a hemisphere. At edge contact it contributes the convex wedge angle and at vertex contact the solid angle of the other three vertex rays.

For a mesh row with support-intersecting faces, the row includes the global closest boundary point and every triangle incident to its feature. For off-boundary queries the nearest point's outward pseudonormal is the face normal, the sum of the two normals at an edge, or the angle-weighted sum of normals at a vertex. Its dot product with the displacement from the feature to the query gives the side. The implementation matches by exact represented endpoint coordinates, which allows both shared vertex indices and separately indexed triangles. An exactly tangent finite face qualifies for sidedness and has zero compact flux. A row without support candidates produces zero for the surface-only scope. [Nearest-feature side theorem](https://orbit.dtu.dk/en/publications/signed-distance-computation-using-the-angle-weighted-pseudonormal/)

At an edge the fraction is $(\pi-\operatorname{atan2}(t\cdot(n_1\times n_2),n_1\cdot n_2))/(2\pi)$, where the first face traverses the shared edge along $t$. At a vertex the incident directed great-circle arcs bound the material link. For an outward face with outgoing and incoming unit rays $u,v$, the link direction is $v\to u$. The signed fan triangle with anchor $b$ contributes

$$
2\operatorname{atan2}\bigl(b\cdot(v\times u),1+b\cdot v+v\cdot u+u\cdot b\bigr).
$$

The anchor is opposite the midpoint of the first arc. Its antipode is in that arc's interior and away from every other link arc on an embedded manifold. The limiting first triangle contributes $2\pi$ modulo $4\pi$. Summing once over the incident arcs and reducing modulo $4\pi$ gives the material solid angle, including reentrant vertices. The face scans are linear in the supplied row. This calculation assumes a closed, embedded, consistently oriented manifold in the feature neighborhood.

An indexed tetrahedral mesh uses a single numerical chart for each shared face. For vertices with indices $i<j<k$, evaluate the compact flux on $(v_i,v_j,v_k)$ and multiply by the sign of the permutation to the cell's outward winding. The two cells incident on an internal face then compute identical primitive values with opposite signs. Their accumulation into a running sum can still round. The same outward sign must multiply both the canonical face height in the containment test and the canonical normal in the edge-angle calculation. On the Wendland6 $z/h=0.875$ CPU grid, fixing this chart alone reduced the largest single-tet versus four-tet difference across the 27 components from 0.382% to 0.000039% of the respective ordinary-height peaks. Both decompositions still share the error of the exterior faces.

The existing oblique tetrahedron is measured in three representations. The four-cell partition connects its four exterior triangles to the centroid and visits 16 faces per query. The single tetrahedron visits four faces and determines their winding from its vertices. The exterior mesh visits the four supplied oriented triangles. Query–element rates count tetrahedra for the volume representations and triangles for the skin representation. The [viewer](../../results/polyhedral-face/tetrahedral-local-fields.html) shows the joint matrix by component and kernel, the absolute difference, the error relative to the FP64 peak, and the sampled Maple comparisons. The flag marks errors above 0.1% of the selected peak. The [focused report](../../results/polyhedral-face/tet-local-moments.html) contains the three solid representations. The [dense cross-representation checks](../../results/polyhedral-face/) separately compare both volume decompositions to the exterior mesh in each precision.

```bash
bash maple/verify_scripts.sh 51_polyhedral_face_traces
for device in cpu cuda:0; do
    for precision in float32 float64; do
        for kind in --face-moments --tet --partition --mesh; do
            warpSPHCore_PRECISION="$precision" python scripts/plot_polyhedral_face.py measure "$kind" --all-slices --device "$device"
        done
        warpSPHCore_PRECISION="$precision" python scripts/plot_polyhedral_face.py matrix-timings --device "$device"
    done
    for kind in --face-moments --tet --partition --mesh; do
        python scripts/plot_polyhedral_face.py plot "$kind" --all-slices --device "$device"
    done
    python scripts/plot_polyhedral_face.py compare-matrix --device "$device"
done
python scripts/polyhedral_report.py --tet-only
```

The matrix chart has $129^2$ queries at each of $z/h=0, 0.25, 0.875$. The CUDA sweep times 4,096 to 1,048,576 queries, while the CPU sweep reports wall time. The `probe` action compares all three representations against Maple at a rotated query, with power-of-two support preserving the represented unit chart. Use `--rotate --vertex 0 --support .5` for a coincident vertex. With `--rotate --point .13 -.17 .27 --support 2` it checks a translated off-grid query. Each run uses Core's selected scalar type.

The former regular whole-face diagnostic and its timing files remain available with the archived [focused report](../../results/polyhedral-face/tet-moments.html). The support-local measurements use the `*-local-*` files in the same results directory. The timing sweep includes the closest-feature scan over the supplied faces and compact evaluation only on the support-intersecting faces. [FP32 CUDA scaling](../../results/polyhedral-face/matrix-local-timings-cuda-0-float32-z0.25.json) · [FP64 CUDA scaling](../../results/polyhedral-face/matrix-local-timings-cuda-0-float64-z0.25.json)

At 1,048,576 queries, the joint single-tet sweep spans 59.6–213 million query–tet interactions/s in FP32 and 13.1–46.9 million/s in FP64. The closed mesh spans 223–915 million query–face interactions/s in FP32 and 52.0–153 million/s in FP64. In the dense FP32 comparison of the exterior mesh with the partition, the largest disagreements are 0.345% of the slice peak on CPU and 0.368% on CUDA. Both occur on Wendland6 quadratic Laplacian components at $z/h=0.875$. [CPU dense comparison](../../results/polyhedral-face/matrix-local-comparison-cpu.json) · [CUDA dense comparison](../../results/polyhedral-face/matrix-local-comparison-cuda-0.json)

To regenerate the static CUDA resource receipts, run `measure --resources --size 129 --height .25 --device cuda:0` for `--face-moments`, `--tet`, and `--mesh` in each precision. The partition uses the same compiled entry as a single tetrahedron. The three compiled entries use 128, 166, and 165 registers per thread in FP32 and 254, 255, and 255 in FP64 respectively. FP64 static local storage is 480, 768, and 744 bytes per thread. The compiled tetrahedral and mesh entries spill in FP64. The receipts give theoretical occupancy and static spill bytes.

The [support-only controls](../../scripts/check_polyhedral_local.py) supply only the four notch-wall triangles at and near a reentrant edge, and the ten incident top and notch triangles at the reentrant vertex. Indexed and separately indexed triangles use the same exact represented coordinates. Reflected spherical sectors give independent analytic references at the contact points. The off-surface interior probe uses Maple's regular full-surface reference. An enclosing filled tetrahedron with no support-intersecting faces and a surface row with interior tangency both give the exact full-ball moment matrix. Exterior tangency, a finite triangle that misses in the tangent plane, and the empty surface row all give the exact zero matrix.

```bash
mkdir -p results/closed-moment-controls
maple -q maple/closed_moment_controls.mpl > results/closed-moment-controls/final-reference.csv
python scripts/check_polyhedral_local.py --build-reference
for device in cpu cuda:0; do
    for precision in float32 float64; do
        warpSPHCore_PRECISION="$precision" python scripts/check_polyhedral_local.py --device "$device"
    done
done
```

All 945 exact containment and tangency components per device and precision match the independent reference exactly. The maximum absolute error on the reentrant controls is $3.82\times10^{-5}$ for Warp CPU FP32, $2.18\times10^{-5}$ for CUDA FP32, and $4.39\times10^{-14}$ for FP64 on both devices. [CPU FP32](../../results/polyhedral-face/support-local-controls-cpu-float32.csv) · [CPU FP64](../../results/polyhedral-face/support-local-controls-cpu-float64.csv) · [CUDA FP32](../../results/polyhedral-face/support-local-controls-cuda-0-float32.csv) · [CUDA FP64](../../results/polyhedral-face/support-local-controls-cuda-0-float64.csv)

### Independent reference evidence

- The existing Maple scripts verify elementary endpoint derivatives, 306 compact moment identities, 630 radial Laplacian identities, an independently integrated translated box against its six tets, and normalized Wendland2 octant occupancy and gradient. They also check the exceptional projected tetrahedron and the Hessian cancellation. Reproduce from the repository root with `bash maple/verify_scripts.sh 22_mesh3d 23_radial_terms_3d 33_spatial_wall_moments 34_unit_support_and_cuts`. [Face primitives](../../maple/22_mesh3d.mpl) · [Radial derivatives](../../maple/23_radial_terms_3d.mpl) · [Polyhedral checks](../../maple/33_spatial_wall_moments.mpl) · [Unit restoration](../../maple/34_unit_support_and_cuts.mpl)
- At tag `pre-cleanup-20261128`, `src/warpSPHBoundaries/mesh3d/reference.py` contains arbitrary-precision face, tetrahedron and closed-surface formulas for cubic and three Wendland profiles. The old slice study plots true plane sections. Its companion `mesh3d/oracle.py` uses adaptive quadrature. The native and quadrature performance records measure different implementations. [Historical analytic scope](../../parked/docs/derivations/tet-face-edge-chain.md)
- The [3D Maple reference](../../maple/polyhedral_reference.mpl) now exports `FaceTraces(vertices,query,h,kernel)` returning the physical integrals of $W$ and $-W_r/r$ over a triangular face, and `TetMoments(vertices,query,h,kernel)` returning $[G,L_0,m_1]$ over a tetrahedron in either winding. Both take rational vertices, query and positive support. They share the seven shapes and knots with the planar oracle and derive each $C_3$ by exact full-ball normalization. The [independent checks](../../maple/51_polyhedral_face_traces.mpl) use disk polar integrals, a partially clipped disk, an octant and direct Cartesian polynomial integration of an oblique tetrahedron at nonunit support. They evaluate residuals at 55 and 95 digits. Run `bash maple/verify_scripts.sh 51_polyhedral_face_traces`. For a single normalized edge, `EdgeInventory(query,length,kernel)` also evaluates the seven edge primitives above. Its additional tests integrate the B7 centre polynomial directly on a line, a triangular face and a tetrahedral cone, including an independent solid-angle correction. [Core definitions](../../../warpSPHCore/src/warpSPHCore/kernels/kernelFunctions)
- `FaceMatrix`, `TetMatrix`, and `SolidMatrix` provide the ordinary matrix in physical units. Maple uses exact radial powers on knot intervals and adds the full triangle solid angle for the occupancy tail. Independent radial and angular integrals check each matrix component on a support-clipped octant for every kernel. Independent Cartesian simplex integration of B7's central polynomial checks all components on an oblique tetrahedron at nonunit support, its exact centroid partition, and its oriented exterior triangles.

### Further 3D measurements

1. Expand the geometry set to right and moderately flattened tetrahedra, and record the longest edge / shortest altitude and minimum dihedral angle. Use feature-aligned cuts through edges, zero-height faces, and exact tangencies at both support and interior knots. Exercise fully contained supports and rotations. Preserve ordinary mesh quality separately from degeneracy diagnostics.
2. Compare unequal material traces across a shared tetrahedral face, so both weighted contributions survive when the unweighted face terms cancel. Compare a box skin with its tetrahedral partition to exercise subdivision of planar polygon faces.
3. Identify a registered 3D element-wall consumer with its configured mesh, units and load scale. The current 2D frontend and the analytic comparisons leave physical wall-load qualification open.

## One volume integral for all closed polyhedra

Face heights, edge distances and radial knots can all be expressed in units of the query support. Restore the requested bulk or surface moment with the [unit-support scaling rule](boundary-coupling-integrals.md#evaluate-the-moments-at-unit-support).

Rotate or translate a supplied polynomial into query-centred coordinates and integrate one homogeneous monomial $P=y^\alpha$ of degree $m$ at a time. For a kernel piece $c_n r^n$, the five scalar inputs are as follows. The last two indices already include the two direction factors.

| Moment | Spatial index | Radial factor $K$ |
| --- | --- | --- |
| Kernel value | $\beta$ | $c_n r^n$ |
| $K_1$ | $\beta$ | $-n c_n r^{n-2}$ |
| $W_{rr}$ | $\beta$ | $n(n-1)c_n r^{n-2}$ |
| Projected tensor $A_{jk}$ | $\beta+e_j+e_k$ | $n c_n r^{n-4}$ |
| Angular second derivative $D_{jk}$ | $\beta+e_j+e_k$ | $n(n-1)c_n r^{n-4}$ |

Define $B_m(r)=\int_0^{\min(r,h)}v^{m+2}K(v)\,dv$ and $f_m=B_m/r^{m+3}$. Each nonzero piece $c r^p$ has $m+p+3>0$. Integrate the power on its own knot interval and carry the endpoint value into the next interval. Euler's identity gives $\nabla_s\cdot(yP f_m)=PK$ inside support and zero outside. The flux of a shrinking sphere tends to zero. Writing $a_f=y\cdot n_f$ for the constant signed height of an outward face gives

$$
I_\alpha[K]=\sum_f a_f\int_f P(y) f_m(r)\,dA .
$$

This regular flux uses **whole faces**, including the exterior tail $B_m(h)/r^{m+3}$. A face through the query has zero volume flux. Its surface integral can still be nonzero. Equivalently use the compact flux $(B_m-B_m(h))/r^{m+3}$ inside support and add $B_m(h)\int_{D_x}P(e)\,d\Omega$ over locally occupied unit directions. At an edge or vertex this is a tensor angular moment when $P$ is nonconstant. Exterior solid occupancy is the full-support moment minus the bounded cavity moment.

A tetrahedron supplies four faces. Shared faces cancel for equal field traces, coefficients and tests. Preserve the two weighted contributions when these differ. Closed meshes may be nonconvex and may enclose cavities if oriented consistently. A boundary trace by itself does not specify an interior polynomial. Planar polygon faces may be subdivided without changing the sum. A warped bilinear hexahedral face or a general trilinear isoparametric field needs its actual map. Triangulating a warped face chooses a different surface. These assumptions delimit reuse for hexahedra and polymeshes.

### Local sidedness and solid winding

Order the vertices $(a,b,c)$ of each boundary triangle so that $N_f=(b-a)\times(c-a)$ points **out of the material**, including into a cavity. For a nondegenerate face the signed predicate is $\sigma_f(x)=N_f\cdot(x-a)$. Positive is the outward side of the plane, negative the material side, and zero is coplanar. Local crossing through the relative interior of the triangle changes sides. Coplanarity alone does not put a point on the finite triangle. Keep this sign for one-sided surface laws and the outward orientation for signed fluxes; bulk flux assembly can require contributions from either side of a face.

For a bounded solid with an embedded, closed, consistently oriented boundary, a point off the boundary has material indicator

$$
\chi_E(x)=\frac{1}{4\pi}\sum_f\Omega_f(x),\qquad
\Omega_f(x)=\int_f\frac{(s-x)\cdot n_f}{\lVert s-x\rVert^3}\,dA.
$$

This winding is one in material and zero in the exterior or a cavity. It defines membership in the exact volume identity above. Only support-intersecting faces contribute its compact face flux. The directional correction uses the full or empty sphere off the boundary, a hemisphere in a face interior, and the material tangent cone at an edge or vertex. For higher moments it integrates $P(e)$ over those directions.

For a local surface-wall interaction, adjacency pairs the particle with candidate faces. Each face supplies its orientation and owning body. If the support reaches no face, there is no surface interaction to assemble. Discovering the containing body for bulk drag deep inside a solid represented only by its skin would be a separate body-containment query, outside this surface-wall request. A permeable volume represented by tetrahedra already has particle–element pairs wherever support intersects the material. [Particle–element adjacency](../discretization-interface.md#adjacency-and-update-lifetime) · [Permeable bulk terms](boundary-coupling-integrals.md#5-permeable-bulk-material)

For an indexed manifold mesh, a boundary edge with one incident face identifies an open seam at any geometric scale. Two incident faces traverse a shared edge in opposite directions on an oriented manifold. This incidence test concerns connectivity; coincident coordinates with distinct vertex IDs can still form a seam in the supplied topology. A closed tunnel or cavity has no such boundary edge. An open patch still defines oriented surface terms. Its generalized winding can be fractional away from the patch. Choosing a region such as $w>1/2$ defines an additional volume model whose boundary can include surfaces absent from the input; integrating flux only on the supplied faces would omit those contributions. [Jacobson, Kavan and Sorkine-Hornung, generalized winding numbers](https://igl.ethz.ch/projects/winding-number/)

For example, each outward cube face subtends $4\pi/6$ at its centre. Removing one face gives $w=5/6$ there even in exact arithmetic. Roundoff in a nearly coplanar orientation test is a separate issue from this change of domain; a geometric distance tolerance cannot establish mesh connectivity. [Maple cube check](../../maple/33_spatial_wall_moments.mpl)

## One face integral, including the exceptional radial power

Write $y=a n+q$ in a face, with $q$ tangential, $\rho=\lVert q\rVert$, and $r^2=a^2+\rho^2$. For a volume flux the face profile is $f_m$; for an actual surface load it is its supplied profile. On each radial layer both reduce here to sums of powers of $r$. Split the polynomial in the face into finite angular modes using $q_1\pm i q_2=\rho e^{\pm i\theta}$. For a mode $P_l$ with $l\ne0$, let $J$ be rotation through $+\pi/2$ in the oriented face. Then

$$
\nabla_f\cdot\left(\frac{Jq}{i l} P_l(q) f(r)\right)=P_l(q) f(r).
$$

The flux is tangential to every knot circle. On a straight edge $q=w\mu+t\tau$ with outward conormal $\mu$, only polynomials in $t$ times integer powers of $r=\sqrt{a^2+w^2+t^2}$ remain. They are elementary line primitives.

The angular mean is a sum of $\rho^{2s}$. Its regular face flux is $qH/\rho^2$, where

$$
H(r)=\int_{|a|}^{r} v(v^2-a^2)^s f(v)\,dv,\qquad
\int_f \rho^{2s} f(r)\,dA
=\sum_e w_e\int_e\frac{H(r(t))}{t^2+w_e^2}\,dt .
$$

Carry $H$ continuously across knots and integrate each finite edge interval. For $f=r^p$ its primitives are powers except when $p+2j+2=0$ for an index $0\le j\le s$, when one term is $\log r$. For a volume tail $p=-m-3$ with $2s\le m$ this resonance is impossible. For the five requested profiles it occurs only at $p=-2$ in the angular rows, from $n=2$. Nonlogarithmic edge integrands are rational in $t$ and $\sqrt{a^2+w^2+t^2}$, hence elementary by rationalization. For the remaining term it suffices to evaluate one family

$$
\mathcal D(a,w;t_0,t_1)=\frac{w}{2}
\int_{t_0}^{t_1}\frac{\log(a^2+w^2+t^2)}{t^2+w^2}\,dt .
$$

For $w\ne0$, factor the quadratic inside the log and split the denominator at $t=\pm i|w|$. Each term has the form $\int\log(t-A)\,dt/(t-B)$. For $A\ne B$ a primitive is $\log(B-A)\log(t-B)-\operatorname{Li}_2((t-B)/(A-B))$, with continuous logarithm branches along the interval. For $A=B$ use $\tfrac12\log^2(t-B)$. Combine conjugates and endpoint constants consistently to obtain a real value. A reference length inside the log only changes the elementary constant in $H$. Take zero-height limits of the complete flux. On an open face through the query combine the spatial and radial powers before evaluating a singular seed. [NIST dilogarithm definition](https://dlmf.nist.gov/25.12#i)

A tetrahedron shows why the logarithm matters. Take the query at the origin and vertices $(0,0,0),(0,0,1),(L,0,1),(0,L,1)$, with support containing the cell. For the projected quadratic kernel term $y_3^2/r^2$, three faces have zero radial flux. On the remaining face the two edges through its projected origin also have zero flux. The entire moment comes from one edge,

$$
\int_T \frac{y_3^2}{r^2}\,dV
=\frac16\int_{-1}^1
\frac{\log(1+L^2(1+t^2)/2)}{1+t^2}\,dt .
$$

The same result follows by slicing parallel to the base. Differentiating in $L$ gives an elementary upper-edge integral and the value at $L=0$ is zero. Thus a cancellation between different faces cannot be assumed for a separately requested tensor component.

### A projected component has no general elementary formula

Call this tetrahedron moment $M$ and use the algebraic shape parameter $x=L/\sqrt{2+L^2}$, $0<x<1$. Differentiating under the integral and integrating the resulting rational function of $t$ gives

$$
\frac{dM}{dx}
=\frac{x}{3(1-x^2)}\int_{-1}^1\frac{dt}{1+x^2t^2}
=\frac{2}{3}\frac{\arctan x}{1-x^2}.
$$

Here is the obstruction for the definite moment as a function of shape. Write $T=\arctan x$, so $T'=1/(1+x^2)$. In the differential field $\mathbb C(x,T)$, Liouville's elementary integration theorem would express $M'$ as a rational derivative plus a constant linear combination of logarithmic derivatives. Expand these at $T=\infty$. Logarithmic derivatives of rational functions have no positive powers of $T$, and the derivative of a proper rational part stays proper. Hence the coefficient of $T$ must come from differentiating a polynomial in $T$ with rational coefficients in $x$. Its degree is at most two: at degree $n>2$ the leading coefficient must be constant, and cancelling the next coefficient would require a rational primitive of a nonzero multiple of $T'$, which has simple poles with nonzero residues at $x=\pm i$. At degree two the leading coefficient is again constant. Matching the linear coefficient therefore requires

$$
\frac{2}{3(1-x^2)}=A'(x)+\frac{k}{1+x^2},
\qquad A\in\mathbb C(x),\quad k\in\mathbb C .
$$

At $x=1$ the left side has residue $-1/3$. A rational derivative has zero residue there, and the last term is regular. Thus no elementary shape formula exists for this component, even on the interval $0<x<1$. This is a statement about a family of tetrahedra; individual symmetric configurations and tensor contractions can simplify. [Rosenlicht, Liouville's theorem on functions with elementary integrals](https://msp.org/pjm/1968/24-1/pjm-v24-n1-p16-p.pdf)

For the kernel Hessian at weight $y^\beta$ the assembly is $H_{jk}=D_{jk}-A_{jk}-\delta_{jk}I_\beta[K_1]$. The two angular coefficients subtract **before** evaluation, giving $n(n-2)c_n r^{n-4}$. This kills the entire resonant $n=2$ term. The trace of projected viscosity also simplifies to $-I_\beta[K_1]$. Individual projected components retain the exceptional family in general.

## Operators, domains and measures

For $\Gamma=\partial E\cap B_h(x_i)$ and outward $n$, integration by parts gives

$$
G=-\int_\Gamma Wn\,dA,\qquad
\int_S P\Delta_iW\,dV=\int_\Gamma
\left(P(y\cdot n)W_r/r-W\partial_nP\right)dA+\int_S W\Delta P\,dV .
$$

The kernel and its first derivative vanish at support. Surface force, torque about a specified point $c_b$, and membrane flux use $\int_\Gamma \tau\,dA$, $\int_\Gamma(s-c_b)\times\tau\,dA$ and $\int_\Gamma N_A j_n\,dA$. Apply the physical surface law on its exposed area. Open sheets supply area and orientation. Occupancy, per-volume drag and the volume direct Laplacian require a defined solid side and volume. For normalized 3D $W$, value moments on volume and surface have units $L^m$ and $L^{m-1}$, respectively.

For $p_b=p_0+g\cdot y$, keep $p_b>0$ and include its cut face with outward normal $-g/\lVert g\rVert$. The moving-interface term is $\int_{S\cap\{p_b=0\}}y_jK_1\,dA/\lVert g\rVert$ at regular offsets. For relative velocity $b+B y$, approach means $b\cdot y+y^T B y>0$. Rigid motion removes the quadratic part. For general $B$, in direction $e$ the additional radial endpoint is $r_*=-b\cdot e/(e^T B e)$ wherever positive and finite. The exact restricted moment is

$$
\int_{\mathbb S^2} P(e)\sum_{[l,u]}[B_m(u)-B_m(l)]\,d\Omega ,
$$

with occupied radial intervals clipped to the support, the actual faces and that inequality. Planar intersections give $r=a_f/(n_f\cdot e)$ on finite faces. Split where endpoint order changes. Stereographic coordinates make $e$, $d\Omega$ and these endpoints rational. On each angular cell one coordinate can therefore be integrated by rational partial fractions between algebraic bounds, leaving a one-dimensional integral. Degenerate rays use the original linear inequality in $r$. A general tractable endpoint evaluator for the remaining integral is open.

For a 3D extension of the normalized linear cone, $W_c=3(1-r/h)_+/(\pi h^3)$ and $\nabla_i W_c=3y/(\pi h^4r)$ inside support. A dihedral wedge or polyhedral sector clips by planes. A circular sector of half-angle $\eta$ about unit $k$ restricts the angular integral above to $e\cdot k\ge\cos\eta$. A true circular direction cone clips planar faces by a conic and has zero radial flux on its generators. Its area/volume count requires the chosen directional domain. No extra shifting integral arises from a geometric no-penetration projection.

### Circular directional coverage

For the **unweighted count**, let $D=E\cap B_R(0)\cap\{y\cdot k\ge |y|\cos\eta\}$ in support units. Apply divergence to $y/3$. Write $A_f$ for the clipped area on a physical face of signed height $a_f$, and $Q=\{e\in\mathbb S^2:Re\in E,\ e\cdot k\ge\cos\eta\}$. The cone side has zero flux, including at oblique incidence. Thus

$$
|D|=\tfrac13\left(\sum_f a_f A_f + R^3 |Q|\right).
$$

In oriented plane coordinates $(u,v)$, $A_f=\frac12\oint(u\,dv-v\,du)$. The boundary consists of straight segments and conic arcs. A rational parametrization on each conic makes this a rational differential. Split at parametrization poles and retain the requested nappe when intersecting the squared cone equation.

On the unit sphere each boundary arc lies on $e\cdot n_j=c_j$ for a unit normal $n_j$. In a right-handed frame about $n_j$, use the signed azimuth increment $\Delta\phi_j$ along the oriented boundary, with the patch on the left. The signed geodesic curvature integrates to $c_j\Delta\phi_j$. At a corner of incoming/outgoing unit tangents $t_-,t_+$ let $\tau=\operatorname{atan2}(e\cdot(t_-\times t_+),t_-\cdot t_+)$. Gauss–Bonnet gives

$$
|Q|=2\pi\chi(Q)-\sum_{\rm corners}\tau-\sum_j c_j\Delta\phi_j .
$$

The Euler characteristic counts components and holes and gives $4\pi$ for the whole sphere. Full circles retain their signed $2\pi$ sweep. Clip and orient actual finite arcs and handle coincident or tangent boundaries before applying the formula. This closes the integration for any specified circular aperture. A robust intersection and loop builder remains to be implemented. Maple checks a band cut by the support sphere, an oblique spherical lens with corners, and an oblique elliptical plane footprint against independent sections. [Gauss–Bonnet for regions with boundary](https://www2.math.upenn.edu/~shiydong/Math501X-7-GaussBonnet.pdf) · [Exact checks](../../maple/53_polyhedral_cuts.mpl)

### Affine approach with axial symmetry

Write the relative velocity as $b-Sy$ in unit coordinates, dropping its skew part **in the scalar gate**. For $b=b_z e_z$, $S=\operatorname{diag}(s_\perp,s_\perp,s_\parallel)$ and $\mu=e_z\cdot e$, the gate changes sign at

$$
r_*=\frac{b_z\mu}{s_\perp+(s_\parallel-s_\perp)\mu^2}.
$$

For an axial slab, optionally cut by fixed azimuth wedges, all radial bounds depend only on $\mu$. Partition at crossings of $r_*$, knot radii and plane heights divided by $\mu$, applying the original inequality at zeros of the denominator. After radial integration each monomial separates into a trigonometric azimuth integral and a rational integral in $\tan(\theta/2)$, $\mu=\cos\theta$. For the projected force the two spatial factors ensure the radial powers have elementary power primitives on each kernel piece. This also covers a polyhedron wherever its other faces clear the active region.

For example $z>x^2+y^2+2z^2$, $z\ge1/8$ has $1/\sqrt7<\mu\le1$ and $1/(8\mu)<r<\mu/(1+\mu^2)$. Horizontal sections independently give $0\le x^2+y^2<z-2z^2$ for $1/8\le z<1/2$. The normalized Wendland2 projected axial force $\int z(z-x^2-y^2-2z^2) W_r/r^3\,dV$ is $-0.345171898513195$ before scheme coefficients. Maple verifies exact equality by both integrations for each power in $(1-r)^3$.

For unequal transverse strains even the **knot intersection** can have a quartic radical. On the unit sphere the gate $4z=x^2+2y^2+3z^2$ gives $X=x^2=2-4z+z^2$ and $Y=y^2=4z-1-2z^2$. In the positive quadrant $d\phi=(XY'-YX')\,dz/[2(1-z^2)\sqrt{XY}]$. Maple checks that $XY$ has four simple roots. This identifies a genus-one curve in event geometry. Whether its periods survive in the final force, and which additional primitives suffice for arbitrary faces and strains, remain open. [Exact checks](../../maple/53_polyhedral_cuts.mpl)

**Verification.** Maple checks the face modes and logarithmic primitive, the $n=2$ cancellation, and the agreement of a hexahedron's oriented boundary with its tetrahedral partition and an independent Cartesian volume integral. It also checks a normalized kernel on a support-clipped tetrahedron. [3D inventory checks](../../maple/33_spatial_wall_moments.mpl) · [Earlier Maple face checks](../../maple/22_mesh3d.mpl)
