# ACSPH analytic-wall integration

External Michel shifting and field transport are qualified in the
[separate shifting contract](fluxbridge-acsph-shifting.md); package 2 is closed.

The canonical fixed-wall consumer now runs the complete **unshifted ACSPH
pseudo-time step**, including default AC-2L pressure smoothing. This extends the
previous pressure-rate and signed-momentum operators; a supplied diffusion field
is no longer required to run the scheme. Sun-2017 remains connected through the
existing deltaSPH path, [documented separately](fluxbridge-delta-simulation.md#sun-2017-preset).

## Accepted configuration

Current qualification is a fixed, nonperiodic, rectangular 2D C2 tank with
ordinary selected-type contiguous CPU/CUDA FP32/FP64 inputs, uncalibrated physical
particle volumes, signed `nonConservative` pressure, reflected physical
Monaghan–Gingold viscosity, AC-2L smoothing and no shifting. Operator tests cover
free/no slip and per-query viscosity; complete trajectories below use free slip
and the existing RK2 pseudo-time tableau. The existing solver retains its BDF
history, real-step integration and convergence-check schedule.

The full-step guard explicitly rejects unsupported selectors before preparation.
Surface detection may be disabled; when active it requires the shared Barecasco
detector with LambdaGrad normals. The current domain does not qualify another
geometry, pressure selector or model merely because its configuration exists.
Native and AD remain deferred. Requested derivatives are primal quantities.

## Analytic operators and physical units

With `y = x_wall - q`, wall packing `mu` and physical particle volume `V_j=m_j/rho_j`,

\[
G=\int_{\Omega_s}\nabla_qW\,dA,\qquad
M_{ja}=\int_{\Omega_s}y_a\partial_{q_j}W\,dA,\qquad
T=\int_{\Omega_s}\frac{W'(r)}{r^3}yy^T\,dA.
\]

The stationary pressure continuation is `p_wall=p_i+rho0*g.y`, including negative
pressure. With supplied or internally computed fluid divergence `D_f`,

\[
r_p=-k_1\rho_iD_f+2k_1\rho_i\mu\,v_i\cdot G+k_2tD^p,
\]

where optional taper `t` multiplies only smoothing. The wall acceleration is

\[
a_w=-\frac{\mu}{\rho_i}(2p_iG+\rho_0Mg)
 +\frac{16\mu\rho_0\nu_i}{\rho_i}TRv_i.
\]

`Rv=(v.n)n` for free slip and `Rv=v` for no slip. Free slip selects the nearest
directed rectangle feature; exact ties choose bottom, right, top, left. Normals
are computed locally. This is the reflected MG model, not Morris viscosity or
the quadratic geometric no-slip closure. `G`, `M` and `T` have units `1/length`,
`1` and `1/length^2`; `nu_i` has units `length^2/time`. Pressure rate and acceleration
keep their physical units and current density is never replaced by unity.

For AC-2L, let `a=rho0*g`, `K_ij=grad_i W_ij` and

\[
C_f=\sum_jV_jK_{ij}(x_j-x_i)^T,\qquad
b_f=\sum_jV_j(p_j-p_i)K_{ij},\qquad
g_i=(C_f+\mu M)^+(b_f+\mu Ma).
\]

The selected-type symmetric 2x2 spectral pseudoinverse uses the existing
`2*eps*max(abs(eigenvalues))` cutoff. The fluid flux is the existing renormalized
pressure-difference flux. Its radial wall contraction reduces analytically to
`D_w=mu*(a-g_i).G`; it vanishes for affine hydrostatic pressure on a full-rank
completed stencil. See the [derivation, origin limit and reduction identity](derivations/fluxbridge-ac2l.md).
No numerical integration, fitted profiles or additional tables are used.

The canonical fluid pressure force separates pressure differences from the
constant-pressure geometry sum. Two selected-type local reduction corrections
stabilize the latter. This repairs the measured FP32 hydrostatic cancellation
without changing the physical force, widening products or allocating buffers.

## Execution, storage and integration

Pressure evolution alone requests `Gx/Gy`. Momentum and AC-2L share nine analytic
quantities: two gradients, four first moments and three symmetric MG components.
An active full-step surface detector adds two cone gradients and support area,
for **12 components**. Disabled detection retains nine. Neither layout fabricates
W^5 or Laplacian requests. All use the canonical prepared polygon evaluator and
Core device hash/search; no old provider bridge is involved.

AC-2L has two fluid-CSR passes. Its gradient temporarily occupies the existing
two-component acceleration output, and diffusion consumes it before residuals
reuse that output. The scalar smoothing result stays live across the pseudo-time
RK stages, separately from pressure rate. Physical rate/acceleration/smoothing
outputs together use **16 bytes/query FP32, 32 FP64**. Analytic integration
workspace is **zero bytes**; requested pair/query moments, CSR/hash, surface
outputs and ordinary solver state remain real separately counted allocations.

Each pseudo-iteration uses current positions and pressure for the completed
covariance/gradient and smoothing. Smoothing is frozen across that iteration's
RK stages, as in the existing scheme. Canonical stages bypass sampled ghost
pressure/velocity closures. Surface flags follow the configured existing
real-step policy. BDF position updates use ordinary selected-type increments;
there is no position-low compensation field on this path. Convergence norm,
ratio and logarithm stay in the selected type.

The numerical pseudo-iteration passes the resident guard with host numerical
libraries, transfers, casts and synchronization blocked. Complete warmed
smoothing-plus-residual actions also pass allocation and pointer-reuse checks,
including changed inputs. **The whole solver is not allocation-free or graph
qualified:** ordinary RK tensors are still allocated, and its scheduled scalar
convergence readback is an explicit host checkpoint. Diagnostic trajectory
readbacks are outside stepping. These are not whole-solver F6 acceptance claims.

## Correctness and complete simulations

Independent refined polar wall integration and separate fluid-pair sums check
G/M/T, signed force, dissipative viscosity, the completed pressure gradient and
AC-2L flux. Coverage includes walls/corners/interior, lengths .7/1/2, hydrostatic
and quadratic pressures, non-unit density, changed queries/coefficients and
per-query viscosity, CPU/CUDA and both process precisions. Runtime imports none
of these oracles. Unchanged scaled-error budgets are **1e-5 / 1e-10**.

The large hydrostatic FP32 benchmark exposed a `1.013e-5` force error before the
pressure-reduction repair. The correction is guarded by a focused translated
stencil test and the large independent pair reference. Final errors are tabulated
below; a failed candidate remains diagnostic evidence, not accepted support.

| Device/type | Simulated s / steps | All solves meet −6 | Iterations median / max | Maximum crossing, dx | Final max speed | Final kinetic energy | Run seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu-float32 | 0.3 / 600 | 600/600 | 40 / 276 | 0.000000 | 4.152326 | 1.958354 | 186.04 |
| cpu-float64 | 0.3 / 600 | 600/600 | 40 / 276 | 0.000000 | 4.152370 | 1.958381 | 170.33 |
| cuda0-float32 | 1.0 / 2000 | 2000/2000 | 42 / 276 | 0.238924 | 7.904990 | 3.578973 | 313.30 |
| cuda0-float64 | 1.0 / 2000 | 2000/2000 | 42 / 276 | 0.241119 | 7.902604 | 3.579468 | 665.76 |

The reference driver uses an explicit **400-iteration cap** with the unchanged
`epsilon_v <= -6` target. Startup needs 276 iterations; the library default stays
200. Initial 200-cap trials are archived as diagnostics because their first step
did not converge. Every reported final step meets the target. Density stays
exactly at rest density by this scheme's model; this is not an independent
compressibility-error measurement. The diagnostic `nPenetrating` counts only
crossings beyond **0.5 dx**. Nonzero maximum crossings below that threshold remain
reported, and strict containment is not claimed.

These 512-particle trajectories qualify integration and impact behavior, not GPU
throughput. GPU access was shared; elapsed run times include compilation/startup
and are not isolated device ceilings. Chaotic trajectory drift is diagnostic,
consistent with the user's comparison policy.

## Accuracy, cost and memory baseline

| Device/type | Queries | Complete ms | M fluid+wall interactions/s | AC-2L ms | Prepared-diffusion residual ms | Scaled error | Retained MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| cpu-float32 | 32,768 | 117.823 | 13.394 | 71.260 | 40.028 | 1.850e-06 | 31.072 |
| cpu-float64 | 32,768 | 96.290 | 16.389 | 64.524 | 24.312 | 5.514e-13 | 42.699 |
| cuda0-float32 | 1,048,576 | 3.542 | 14463.934 | 2.239 | 1.345 | 3.103e-06 | 999.706 |
| cuda0-float64 | 1,048,576 | 32.943 | 1555.194 | 18.822 | 13.445 | 5.512e-13 | 1371.707 |

| Device/type | Preparation incl. compile/CSR/search, s | Moments ms | Reduction ms | Query refresh + action ms | Physical output MiB |
|---|---:|---:|---:|---:|---:|
| cpu-float32 | 0.336 | 4.580 | 0.726 | 123.237 | 0.500 |
| cpu-float64 | 0.302 | 5.576 | 0.716 | 102.367 | 1.000 |
| cuda0-float32 | 0.015 | 0.209 | 0.081 | 4.399 | 16.000 |
| cuda0-float64 | 0.078 | 0.558 | 0.187 | 33.907 | 32.000 |

| CUDA queries | FP32 complete M/s | FP64 complete M/s | FP32 complete ms | FP64 complete ms |
|---:|---:|---:|---:|---:|
| 32,768 | 2787.124 | 806.044 | 0.566 | 1.958 |
| 262,144 | 10767.189 | 1299.956 | 1.186 | 9.825 |
| 1,048,576 | 14463.934 | 1555.194 | 3.542 | 32.943 |

Rates count unique fluid CSR pairs plus live query-edge interactions once per
complete action, despite three fluid sweeps. Wall interactions are also reported
separately in receipts; dividing only their small count by the whole fluid action
would mislabel the workload. Query refresh includes wall search/recomputation but
reuses the fluid CSR within its validity domain. Preparation includes initial
compilation and fluid CSR construction. Separate stage medians are not additive.

The previous isolated pressure-only and nine-quantity wall baselines remain
below for comparison. Their repeated wall distribution is different from the
resolved fluid lattice: **3,178 M/s pressure-only and 791 M/s momentum** are CUDA
FP32 query-edge rates. Added AC-2L requires
two fluid neighbor passes; the complete-fluid rates count those pairs separately
from wall candidates. CPU optimization stays deferred to native multicore.

The complete operator has **eight counted Warp launches**; changed-query actions
have 37 on CPU / 79 on CUDA, including the existing hash/search pipeline. Native
warmed allocation count/bytes and CUDA pool growth are zero. Preparation timing
includes cached loading/compilation and CSR/search; it is not a cold-JIT bound.

| CUDA kernel | FP32 registers / stack bytes | FP64 registers / stack bytes | Spill stores / loads |
|---|---:|---:|---:|
| AC-2L completed gradient | 46 / 24 | 82 / 48 | 0 / 0 |
| AC-2L diffusion | 45 / 24 | 80 / 48 | 0 / 0 |
| Complete residual | 82 / 88 | 128 / 96 | 0 / 0 |
| Actual twelve-component analytic producer | 212 / 0 | 216 / 0 | 0 / 0 |

The compiler also reports 1 KiB shared storage per audited kernel. This is
compiler storage, separate from zero user-allocated analytic workspace. Audits
find no opposite-precision instructions. Hardware occupancy and executed
local-memory/traffic counters remain unavailable. The scalar FP64/FP32 peak
ratio is 1/64; these mixed pipelines are not a pure peak comparison. Full-step
512-particle CUDA median times are **147.16 ms FP32 / 267.27 ms FP64**, with a
median 42 pseudo-iterations. Repeated small launches, stage search and ordinary
RK tensor operations remain; small-batch tuning is deferred by user direction.

Exact sources, commands, scaling rows, stage timing, allocation/pool peaks,
compiler output, rejected candidates and initial capped runs are in the
[step archive](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-acsph-step-20261120/README.md).
The [earlier operator archive](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-acsph-momentum-20261120/README.md)
retains the pressure/momentum measurements below.

## Requested contact geometry: package 1

[Requested contact geometry and solid-support flags](fluxbridge-acsph-contacts.md)
now pass the fixed-rectangle package-1 gates on CPU/CUDA in both types. Defaults
retain no contact outputs; requested results add 21 / 37 bytes/query, zero
analytic workspace. The separate contract gives exact semantics, complete
geometry/search rates, memory and paired live-step qualification.

## Explicit optional extensions

The [ordered 2D completion plan](../parked/plan-fluxbridge-acsph.md) assigns every restriction
below to an implementation package and acceptance gate; 3D is excluded from that
continuation, and native/AD retain their later sweeps.

| Configuration | Status |
|---|---|
| Default AC-2L and complete unshifted step | Connected and checked in the domain above. |
| AC-2, AC-4, JST smoothing | Reject; their distinct analytic wall closures are not implemented. |
| External Michel shifting and pressure/vector transport | Connected and checked; see the [shifting contract](fluxbridge-acsph-shifting.md). |
| Sampled bounce, edge relaxation, no-penetration shifting | Reject; not analytic substitutes. |
| Contact/cavitation projections, isolated-pressure fix, dyngpusph reference | Reject in this canonical step. |
| Other pressure selectors or surface detectors | Reject; no silent signed-pressure/Barecasco substitution. |
| k3, tilde advection, shifting inside pseudo-loop | Preserve the existing explicit model guards. |
| Calibrated volumes, whole-step CUDA graph | Reject for this integration. |
| Moving/periodic/3D walls, other kernels, native/AD | Outside this fixed C2 consumer qualification. |

Reproduce complete integration with `scripts/bench/fluxbridge_delta_simulation.py
--scheme artificialCompressible --device cuda:0 --precision float32 --nx 48
--steps 2000 --dt .0005 --ac-max-pseudo 400 --output /tmp/ac-step.json`.
Reproduce the resolved operator sweep with `scripts/bench/fluxbridge_ac_residual.py
--smoothing --device cuda:0 --precision float32 --counts 32768 262144 1048576
--repeats 7 --output /tmp/ac2l.json`. Process precision is set before Core imports.

## Earlier isolated operator baseline

These prior measurements are unchanged. The wall distribution has 1.5 live
query-edge interactions/query, with 32,768 CPU and 1,048,576 CUDA queries.
Pressure-only has two analytic components; momentum has nine. Resolved residual
rates instead use the actual fluid CSR lattice and supplied diffusion. Detailed
scaling/stage/launch/storage tables remain in the linked operator archive.

| Operator / unit | CPU FP32 | CPU FP64 | CUDA FP32 | CUDA FP64 |
|---|---:|---:|---:|---:|
| Pressure-only complete wall action, M edge interactions/s | 1.902 | 1.280 | 3178.415 | 71.590 |
| Pressure-only refresh plus action, M edge interactions/s | 1.570 | 1.144 | 231.042 | 59.605 |
| Momentum bundle complete wall action, M edge interactions/s | 0.846 | 0.722 | 790.884 | 109.503 |
| Momentum bundle refresh plus action, M edge interactions/s | 0.776 | 0.649 | 173.064 | 49.204 |
| Supplied-diffusion complete residual, M fluid+wall interactions/s | 35.842 | 53.385 | 36501.468 | 3625.301 |
| Supplied-diffusion residual scaled error | 6.760e-8 | 2.666e-16 | 3.237e-7 | 2.980e-16 |
| Analytic workspace bytes | 0 | 0 | 0 | 0 |

The submillion CPU momentum rates are flagged: analytic moments dominate; native
multicore tuning remains deferred. Pressure-only has six counted launches;
query refresh has 31. Momentum's analytic CUDA producer uses 205/216 registers
(FP32/FP64), zero stack/spills; its physical contraction uses 48/64 registers,
zero stack/spills. The earlier complete residual uses 80/120 registers and
88/96-byte stack, zero reported spill stores/loads. No opposite-precision
instructions appear in those audits. Current AC-2L resources are reported above.

Prior complete-residual retained totals are 30.947/42.449 MiB CPU and
995.706/1363.707 MiB CUDA (FP32/FP64), including all inputs, CSR/hash and requested
results. They exclude the new scalar smoothing output. Native warmed allocations
and CUDA pool growth are zero. GPU timing uses shared access; these achieved
rates are not isolated ceilings. The scalar FP64/FP32 peak ratio is 1/64;
these mixed pipelines are not pure floating-point peak measurements.
