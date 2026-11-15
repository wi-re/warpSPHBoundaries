# FluxBridge frames and periodic walls

This contract covers the current Warp primal path: 2D triangle-area material
actions and world body loads, plus 2D/3D query/vector/rank-two tensor transforms.
3D preparation/search is available; 3D integration/body loads remain later work.
Native and AD execution are deferred. The full F3–F6 gates remain open.

The tables below are pinned to the frame/wall milestone source recorded here.
The subsequent [F3 qualification](fluxbridge-fields.md) changes polynomial
origins/packing and provides matched current-source channel measurements;
frame/image and world-load conventions are unchanged.

## Vector and tensor components

A framed search owns one centre and proper rotation R. Geometry and prepared
field/material coefficients stay body-local. Coordinates transform as
R^T(world-centre); physical vector components transform with R^T or R. This
changes the component basis, not the velocity law or the material's anchoring.

Same-type device conversions write caller-owned outputs:

```python
search.vectors_to_local_device(world_velocity, out=local_velocity, status=status)
search.vectors_to_world_device(local_force, out=world_force, status=status)

search.tensors_to_local_device(world_gradient, out=local_gradient, status=status)
search.tensors_to_world_device(local_resistance, out=world_resistance, status=status)
```

Vectors have scalar shape (N,D); rank-two tensors have scalar shape (N,D,D),
D=2 or 3. Tensor conversions compute R^T A R and R A R^T. This applies to
resistance matrices, physical velocity gradients and scalar Hessians. It does
not promise conversion of arbitrary higher-rank differential bundles.

Read-only inputs may be strided, including zero-copy views of packed material
integrals. Outputs must be contiguous and cannot overlap inputs or retained
state. Material controls with extra leading axes can use metadata-only reshape
views. All arrays retain their FP32/FP64 dtype and device; mismatches reject
before work. Invalid frames/nonfinite results produce status 4 and NaN outputs.
Empty conversions preserve frame status. Status diagnostics are explicit.

Each call uses two kernels and one device status copy, with no retained
transformed-field workspace or warmed allocation/readback/synchronization.
Conjugate tensor work A:B and vector work are tested under rotation.

Callers still choose which components their inputs use. A body-attached
resistance remains unchanged in local coordinates when the body rotates. A
world-attached resistance must be converted and passed through the compiled
material's explicit control update when its local components change. Pose
updates do not guess that physical choice or silently rebuild every material.

## Semi-periodic top/bottom walls

For an x-periodic channel, use periodic flags [True, False]. Supply one
triangulated source tile of each wall over one x period. A tile may move across
the seam. Do not preduplicate overlapping periodic copies: the existing image
search supplies those copies.

The body-wide compact-size rejection is removed. Queries retain Core's existing
nearest-centre displacement. For each element image, search expresses its
lattice offset relative to that same query image and rotates the offset into
body coordinates. Existing integration then consumes local_query - local_shift
against the original local element. Compact interactions keep zero effective
shift; spanning-wall seam interactions keep their required nonzero shifts.

This extends the existing element-image/count/scan/fill pipeline. There is no
second particle hash, public image mode, per-query winding buffer or new
per-interaction storage. Existing CSR image shifts already provide three
scalars/pair. Support remains strictly below half each periodic extent; no
numerical integration, promotion or oversized-support extension is introduced.

Tests include both finite .25-thick wall strips and .5-thick exterior bands with
support .4, spanning x in [0,4], fluid y in (0,2). For interior fluid queries the
thicker bands include the entire kernel reach and exactly represent the solid
top/bottom half-spaces. No y images are created. This establishes the
triangle-area frame/image behaviour; it does not introduce a box facade or
qualify missing no-slip/profile closures.

Independent circle/strip area quadrature, confined to validation, checks density,
kernel gradient, P1 interpolation, point/affine force, reaction balance, power,
gradient loads and body force/torque. Tests move the source tile and particles
through the seam and replay separate motion/action CUDA graphs.

## World body force and torque

The existing material-batch body reducer now follows a framed batch's pose:

```python
loads = batch.prepare_body_loads(element_body, body_count, torque=True)
batch.apply_device(local_velocity, masses, local_velocity_gradient)  # affine
world_force, world_torque = loads.apply_device(world_body_centres)
```

Ownership is an int32 device element-to-body array. Body count is static integer
metadata; device tensor counts reject before scalar extraction or allocation.
Centres are same-type/device (B,2) arrays; strided read-only views are allowed.
Point batches omit the velocity gradient. Force-only P0 reductions use
torque=False and omit centres. P0 torque still rejects because those reactions
do not reproduce position; P1–P3 do.

If local nodal positions/reactions are y_a/r_a and the search pose is c,R, the
loads about the supplied world centre C are:

- Force: R sum(r_a).
- Torque: sum((R y_a + c - C) cross (R r_a)).

In 2D, the scalar torque is invariant under a proper rotation. The reducer
transforms the centre into local coordinates and rotates the final force.
It rereads only the final bounded force chunk for the second component; it
allocates no transformed nodal-position or reaction field. The original two
partial-load buffers are reused. Added retained state is one int64 frame
generation, eight bytes per framed body-reduction object.

Periodic reactions map back to the supplied source nodes. A source body and its
image use correspondingly translated centres, so their lattice offsets cancel
from torque lever arms. For a domain-spanning wall, output is the force/torque of
the chosen source tile about its supplied centre. An infinite periodic wall has
no finite total torque; this API does not invent one or silently choose a
different minimum-image lever arm.

Units remain force M L T^-2, torque M L^2 T^-2 and material dissipation rate
M L^2 T^-3. Reactions already include particle mass. No second mass factor,
centroid-force torque approximation or corrective couple is added.

Material/search errors and stale poses invalidate loads. Saved body results
retain their own frame generation: recomputing a material action after motion
cannot validate an old body reduction. Invalid inputs/nonrepresentable results
gate all outputs; valid reruns recover. check() is an explicit synchronizing
diagnostic; warmed actions and graph replay do not synchronize or allocate.

## Accuracy and cost

All rates below use median wall time; nine samples. CPU I=22528/N=8192, CUDA I=360448/N=131072.

The channel keeps dx=dy=.125, support=.4 and .25 wall cells fixed; N grows the domain length. All actual particles are distinct. World control refreshes geometry/material coefficients from supplied device vertices. Framed action reuses local coefficients. Complete includes Core producer, pose/geometry, coefficient refresh where required, CSR, frame conversion, analytic material action and world body loads. No supplied-vertex generation is timed.

| Device/type | Consumer | World rebuild complete M interactions/s | Framed complete M interactions/s | Framed action M interactions/s | Retained world/framed MiB |
|---|---|---:|---:|---:|---:|
| CPU FP32 | point | 0.262 | 0.270 | 0.306 | 14.43/14.64 |
| CPU FP32 | affine | 0.201 | 0.221 | 0.238 | 25.29/25.50 |
| CPU FP64 | point | 0.234 | 0.233 | 0.253 | 25.75/26.17 |
| CPU FP64 | affine | 0.182 | 0.196 | 0.212 | 47.47/47.89 |
| CUDA FP32 | point | 81.926 | 94.331 | 125.866 | 230.78/234.15 |
| CUDA FP32 | affine | 68.636 | 83.073 | 110.639 | 404.53/407.90 |
| CUDA FP64 | point | 14.581 | 14.838 | 15.878 | 411.97/418.72 |
| CUDA FP64 | affine | 13.534 | 14.005 | 14.728 | 759.47/766.22 |

Retained memory is a union of reachable Warp buffer address spans, including source models, preparation plans, compiled snapshots, producer/search/adjacency and caller inputs; aliases count once. It is not allocator-reserved or whole-driver peak memory. The simple per-category sum omitted retained preparation owners; the metadata census above includes them. Existing per-interaction primitive workspace is 60 MiB FP32 / 120 MiB FP64 at the largest GPU case. The existing material storage/reduction work remains F5; the new frame consumers do not close it.

| Device/type | Consumer | Prep/search M/s | Material M/s | Body phase M/s | Complete launches world/framed |
|---|---|---:|---:|---:|---:|
| CPU FP32 | point | 2.823 | 0.308 | 243.0 | 143/92 |
| CPU FP32 | affine | 2.779 | 0.237 | 235.6 | 183/94 |
| CPU FP64 | point | 2.746 | 0.257 | 245.9 | 143/92 |
| CPU FP64 | affine | 2.597 | 0.213 | 249.3 | 183/94 |
| CUDA FP32 | point | 271.430 | 138.585 | 1293.8 | 186/135 |
| CUDA FP32 | affine | 271.855 | 121.567 | 1683.2 | 226/137 |
| CUDA FP64 | point | 198.750 | 16.469 | 731.7 | 186/135 |
| CUDA FP64 | affine | 197.295 | 15.272 | 746.3 | 226/137 |

Phase rates normalize by the same actual interaction count. The body phase reduces element/nodal reactions, not interactions; its own load rates are below. All measured warm calls have zero allocation, readback and synchronization calls. Geometry, basis and compiled coefficients are unchanged by local frame-only motion.

CPU complete rates below one million/s are suspicious and remain a measured F5 cost. In affine rows the existing moment kernel takes about 64–73 ms and contraction about 20 ms; conversions and body reduction are each around .1 ms. Raw state-correct kernel-stage timings are in the receipts. No long iterative replacement, promotion or tolerance change was added.

CUDA complete framed scaling (N=4096/16384/65536/131072):
- float32 point: 6.8 → 26.1 → 71.3 → 94.3 M interactions/s.
- float32 affine: 6.4 → 24.2 → 63.8 → 83.1 M interactions/s.
- float64 point: 2.9 → 10.6 → 13.7 → 14.8 M interactions/s.
- float64 affine: 2.6 → 10.1 → 13.1 → 14.0 M interactions/s.

No peak/plateau claim: FP32 still scales; FP64 gains are smaller. Earlier scaling uses the same compiled kernels before a metadata-only read-layout relaxation; final endpoints are paired final-source measurements.


Supplementary compact-frame search regression (no material integration):

| Device/type | 2D complete M interactions/s | 3D complete M interactions/s |
|---|---:|---:|
| CPU FP32 | 1.697 | 0.767 |
| CPU FP64 | 1.656 | 0.738 |
| CUDA FP32 | 663.302 | 563.358 |
| CUDA FP64 | 527.983 | 405.965 |

These are median wall rates, including pose, Core producer, query transform and forward/reverse CSR. CPU N=49152/I=43008; CUDA N=1048576/I=917504. Three sizes pass exact forward/reverse candidate checks. This older fixed 4096-element grid repeats query locations as N increases: it checks cost/regression of the existing compact-body path, not realistic channel scaling or a peak-throughput reference. The channel measurements above instead grow physical length at fixed resolution with distinct particles. CPU 3D below one million/s remains suspicious: count/fill take 12.75/14.49 ms in FP32 and 13.17/14.94 ms in FP64, traversing 884736 cell tasks; reverse-CSR merge work adds further cost. Source and raw stages are in qualified/search.

| Device/type | Dimension | World→local M matrices/s | Local→world M matrices/s |
|---|---:|---:|---:|
| CPU FP32 | 2 | 143.8 | 145.8 |
| CPU FP32 | 3 | 56.6 | 58.2 |
| CPU FP64 | 2 | 140.1 | 138.7 |
| CPU FP64 | 3 | 58.4 | 57.9 |
| CUDA FP32 | 2 | 17453.1 | 18099.2 |
| CUDA FP32 | 3 | 8787.6 | 8881.0 |
| CUDA FP64 | 2 | 14758.5 | 14505.1 |
| CUDA FP64 | 3 | 6778.9 | 6895.3 |

Matrix rates count matrices, not interactions. CPU uses N=49152 and CUDA N=1048576, with three-size scaling. Caller-owned input/output storage is separate from zero retained conversion scratch.

| Device/type | Basis | World reduction M nodal reactions/s | Framed world reduction M nodal reactions/s |
|---|---:|---:|---:|
| CPU FP32 | P1 | 132.6 | 132.7 |
| CPU FP32 | P3 | 150.0 | 150.3 |
| CPU FP64 | P1 | 118.5 | 116.2 |
| CPU FP64 | P3 | 141.4 | 124.1 |
| CUDA FP32 | P1 | 12950.7 | 12688.0 |
| CUDA FP32 | P3 | 18076.9 | 18100.4 |
| CUDA FP64 | P1 | 5477.3 | 6448.5 |
| CUDA FP64 | P3 | 3181.8 | 3448.1 |

These isolated reductions consume already assembled reactions; no integration is counted. CPU E=65536, CUDA E=1048576, B=64, three sizes, exact integer/rational references. Frame/world reductions reuse the same bounded workspace. CPU FP64 P3 is slower in this campaign; no universal speedup is claimed.

Nsight Compute 2026.3, separate profiled runs (their timings are excluded):

| Type/kernel | Registers/thread | Achieved occupancy % | Local load/store sectors |
|---|---:|---:|---:|
| float32-channel-count_cells | 44 | 63.89 | 0/0 |
| float32-channel-fill_cells | 45 | 62.67 | 0/0 |
| float32-loads-finish | 40 | 12.84 | 0/0 |
| float32-loads-tiles | 56 | 16.43 | 0/0 |
| float32-tensor-2d | 40 | 83.06 | 0/0 |
| float32-tensor-3d | 48 | 74.88 | 0/0 |
| float64-channel-count_cells | 56 | 51.32 | 0/0 |
| float64-channel-fill_cells | 56 | 51.20 | 0/0 |
| float64-loads-finish | 38 | 12.74 | 0/0 |
| float64-loads-tiles | 72 | 16.65 | 0/0 |
| float64-tensor-2d | 40 | 85.35 | 0/0 |
| float64-tensor-3d | 48 | 74.27 | 0/0 |

The body hierarchy uses relatively few long-lived worker chunks; finish has only 64 body rows. Their low occupancy is visible above, not hidden as a register-residency claim. No local traffic was observed in these profiled kernels; material integration/spills are not covered by that statement.

Accuracy: 304 targeted CPU/CUDA tests pass, including packed tensor views, ordinary compact motion, 2D/3D spanning-image candidates, mixed periodic flags, both channel wall models, graph/lifetime and P0-force/P1/P3 hierarchical loads. Broad regression: 467 pass, two unchanged strict ordinary P3 FP32 product failures (1.31347e-5 vs 1e-5). Independent quadrature refinement is below 1e-12. Maximum channel errors are 6.58e-7 FP32 and 8.87e-15 FP64; throughput workloads remain within 1e-5/1e-10. Both compiler audits cover 204 modules with zero opposite-precision instructions. No expected failure is accepted support.

Source snapshots, driver copies, commands, raw samples, accuracy, stages, profiles and storage-census runs: [/tmp/fluxbridge-channel/qualified](/tmp/fluxbridge-channel/qualified/summary.json); preceding scaling/reduction/profile receipts: [/tmp/fluxbridge-channel/evidence](/tmp/fluxbridge-channel/evidence). Storage runs use one sample and are excluded from throughput references.

Boundaries runtime SHA256: `1ba017fdbcf84a3c78aa76bbfeb2071f9b202f11a7b2cf916243d338afc1da2b`.
Core runtime SHA256: `4f629491de400fdf203e50589f7a86b8f941457cfcc17b90c824c3d0347e2ce3`.
