# Local affine-pressure contraction

For a triangle/image interaction write

\[
 I=\int W\,dx,\qquad G_j=\int\partial_{q_j}W\,dx,
 \qquad C_{ij}=\int(x-q)_i\partial_{q_j}W\,dx.
\]

The hydrostatic contribution for a supplied pressure gradient H is
`A[j] = sum(H[i]*C[i,j])`. I and C are dimensionless; G has units L^-1.
Both `p*G` and A therefore have pressure/length units. Packing, the pressure
limiter, optional normal projection, density and mass scaling remain solver
policy in warpSPH. None of these changes replace the pressure model.

The direct primitive originally contracted H inside the edge flux and then
added `H*I`. For C4 FP32 the current implementation completes C's four physical
components before applying H, using the existing gradient/covariance primitives
inside the same action kernel. Other profiles/types retain the cheaper shared
edge-flux contraction. These small results are local to the interaction;
there is no retained matrix, moment table, profile pack or new global scratch.
The primitive calls can recompute endpoint quantities between them. Their cost
is included in the complete consumer comparison; no register-residency or
optimal-fusion claim follows from the small return type.

Applying the componentwise recipe to every profile reduced measured C2 FP32
pressure throughput from 62.3 to 37.4 million interactions/s. The selected
per-profile implementation measured 50.7 million/s on the shared GPU; the
complete consumer baseline records the matched workloads and all final rates.

This order matters in the recorded W4 FP32 two-body workload. Small local
errors survive cancellation in a body's total force/couple. At 196,608 and
786,432 queries with original per-particle masses, the earlier body-load error
reached 1.10e-5 against the unchanged 1e-5 budget. Componentwise contraction and
reuse of final element forces reduce the measured maximum to 7.17e-6. The
independent reference integrates the original typed geometry, not another Warp
path. Explicit FMA alone did not improve the witness. A six-output shared-edge
trial also failed it and was rejected; it is not current support.

Body force now sums the final requested element reactions on device, using the
existing bounded workers. It is not independently reconstructed from pressure
parameters. Body torque still uses the query/image lever and the local physical
reaction: a final element force does not determine that couple. Periodic images
retain their source-tile lever; neither a centroid shortcut nor minimum-image
substitution is introduced. The final outputs are reused, not cached across
actions, and live pressure changes recompute them.

The regression is
`warpSPH/tests/fluxbridge/test_direct_constant_consumers.py::test_w4_large_original_mass_body_force_reuses_current_element_reactions`.
Exact failed/current sources, independent values and complete costs are in the
[consumer-chain archive](../../../warpSPHDevelopment/curvatureBoundaries/results/direct-consumer-chain-20261121T130615Z/README.md).
