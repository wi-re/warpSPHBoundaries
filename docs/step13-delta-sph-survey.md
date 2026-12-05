# Step 13 sampled-wall δ-SPH survey

The measured case is the registered `movingObstacle` with one fixed sampled
disc, radius `0.25`, centre `(0, −0.296875)`, and no rotation. It retains the
periodic box of side `2`, `nx=128`, `Δx=1/64`, rest density `1`, mean-flow
target `1` and relaxation time `0.5`. The probe selects the same midpoint
RK2 as `obstaclePair`. The active scheme is the generic `deltaSPH`, with
Wendland C4, compact support `H=4Δx`, `c₀=17.271244667215353`, and
`Δt=0.0005`. The configuration has no gravity or free surface. The wall
velocity mode is `constant`, which leaves the sampled wall at its physical
velocity of zero. [Case](../../warpSPH/src/warpSPH/cases/wallBounded/movingObstacle.py)
· [Shared defaults](../../warpSPH/src/warpSPH/cases/common/weaklyCompressible.py)
· [Run configurations and traces](../results/step13-delta-sph-survey/)

## Equation audit

Write `xᵢⱼ=xᵢ−xⱼ`, `uᵢⱼ=uᵢ−uⱼ`, `Vⱼ=mⱼ/ρⱼ`, and `∇W=∇ᵢWᵢⱼ`. Core
uses the periodic minimum image and the physical kernel support. The force
and continuity sums include fluid and solid sample rows. The reflected
interpolation nodes serve the boundary reconstruction. They are filtered
out of those physical sums. The pair operators request super-symmetric
support, which agrees with gather/scatter at the case's equal supports.
[Stage order](../../warpSPH/src/warpSPH/schemes/weaklyCompressible/deltaSPH.py)
· [Kind filter](../../warpSPHCore/src/warpSPHCore/util/directionality.py)

| Equation or step | Active implementation and comparison |
| --- | --- |
| Sampling and initial state | A regular lattice fills the fluid and the solid. The SDF partitions it at zero. `m=ρ₀Δx²`, `ρ=ρ₀` and `u=0` initially. The first RHS uses the initial density, and RK advances fluid density thereafter. `gridsnap` sets the ghost depth to half-integer multiples of `Δx` outside the contour, with a depth cap. This differs from the exact nearest-surface reflection `x_g=2x_s−x_b` in the original fixed-ghost construction. [Sampling](../../warpSPH/src/warpSPH/regions/sample.py) · [Initial state](../../warpSPH/src/warpSPH/initializers/weaklyCompressible.py) · [Ghost placement](../../warpSPH/src/warpSPH/rigidBody/ghostParticles.py) · [Marrone et al. 2011 §2.1](https://doi.org/10.1016/j.cma.2010.12.016) |
| Continuity | `dρᵢ/dt=ρᵢ∑ⱼ Vⱼ uᵢⱼ·∇W + Dᵢ`. The kinematic term matches Sun 2017 Eq. (1), including the query density. English 2025 Eq. (5) uses `mⱼ` in place of `ρᵢVⱼ`. Its wall term uses the rigid velocity, which is zero here. Marrone's reflected normal velocity would give a different wall contribution. [Continuity call](../../warpSPH/src/warpSPH/modules/momentum/inconsistent.py) · [Sun et al. 2017](https://doi.org/10.1016/j.cma.2016.10.028) · [English et al. 2025](https://doi.org/10.1016/j.compfluid.2025.106870) |
| Density diffusion | Default `fourtakas2019` uses `Dᵢ=δc₀(H/ξ)∑_{j∈fluid} Vⱼ ψᵢⱼ·∇W`, with `ψᵢⱼ=−2(ρⱼ−ρᵢ)xᵢⱼ/‖xᵢⱼ‖²` here. The hydrostatic term vanishes with gravity off. The original δ-SPH/Sun 2017 Eq. (4) also subtracts the two renormalized density gradients in `ψᵢⱼ`. That subtraction cancels an affine density field pair by pair. The default difference alone generally leaves a residual at a truncated fluid stencil. The existing `deltaSPH` diffusion option restores the gradient term, retains the fluid-only outer sum, and obtains the gradients with sampled walls. Both use `δ=0.1` and the Core factor `H/ξ` (`ξ≈3.56735` for 2D Wendland C4). [Prefactor and filtering](../../warpSPH/src/warpSPH/modules/deltaSPH/densityDiffusion.py) · [Fluxes](../../warpSPH/src/warpSPH/modules/deltaSPH/_warp_densityDelta.py) · [Fourtakas et al. 2019 Eqs. (15)–(19)](https://www.sciencedirect.com/science/article/pii/S0045793019301859) |
| EOS | The active relation is `p=c₀²(ρ−ρ₀)` with zero background pressure, matching Marrone 2011 and Sun 2017. English 2025 uses the Tait EOS for the fluid and the linearized conversion in its wall clone. The sampled path carries the wall density perturbation directly into the stage EOS to retain small pressure signals in FP32. [EOS](../../warpSPH/src/warpSPH/modules/eos/weaklyCompressible.py) · [English et al. 2025 Eqs. (7) and (9)–(11)](https://doi.org/10.1016/j.compfluid.2025.106870) |
| Ghost density and wall pressure | The centred Liu system supplies the value component `ρ_g−ρ₀` at the ghost, with the paper's scaled infinity-norm criterion `Δx² ‖A_g‖∞‖A_g⁻¹‖∞ ≤50`. Adding `ρ₀(g−a_b)·(x_b−x_g)` to `p_g` follows the DualSPHysics implementation, including its displacement sign. The wall density is reconstructed as `ρ₀+p_b/c₀²`. Ill-conditioned rows use a repository-specific neighbour-count ramp on the Shepard estimate. DualSPHysics checks kernel sum and determinant as well. On this fixed disc `g=a_b=0`; `p_b=p_g` and the fit's gradient is not carried to the wall by Eq. (10). The older mDBC density Taylor extrapolation is a separate closure. [Warp reconstruction](../../warpSPH/src/warpSPH/modules/mdbc/english2025.py) · [English et al. 2022](../../warpSPH/literature/english2022_mdbc-general-purpose-sph.pdf) · [DualSPHysics pressure cloning and fit](https://github.com/DualSPHysics/DualSPHysics/blob/ef3721a861fda961f0e2f9ec4cd317b19de99086/src/source/JSphCpu_mdbc.cpp#L338-L522) |
| Pressure acceleration | `aᵖᵢ=−∑ⱼ Vⱼ Cᵢⱼ∇W/ρᵢ`, with `Cᵢⱼ=pⱼ+pᵢ` for `pᵢ≥0` or near free surface and `pⱼ−pᵢ` otherwise. The former matches the original δ-SPH pressure and English 2025 Eq. (6); the switch matches Sun 2018 Eq. (9). The lack of a free surface does not disable the negative-pressure branch. Both crossing particles use the positive-pressure branch at both stages. Pressure-gradient renormalization is off. [Pair force](../../warpSPH/src/warpSPH/modules/pressure/_warp_surfaceAware.py) · [Sun et al. 2018](https://doi.org/10.1016/j.cpc.2017.11.016) |
| Wall velocity and viscosity | The sampled force uses `αc₀(H/ξ)ρ₀∑ⱼ Vⱼ [uᵢⱼ·xᵢⱼ/(‖xᵢⱼ‖²+10⁻¹⁴H²)]∇W/[(ρᵢ+ρⱼ)/2]`, with the mean-density denominator applied **per pair**. `α=0.01` and both approaching and separating pairs contribute. The projected velocity factor and `α` match Sun 2017 Eqs. (1), (3), while the pair denominator and length convention differ. The case uses `uⱼ=0` at the sampled wall for continuity and viscosity. This is English's **vel 0** comparison. Its newer closure uses the physical wall velocity in continuity and the reflected tangential ghost velocity in viscosity. The paper's viscosity is also a physical shear-carrying term, unlike this projected artificial viscosity. [Sampled viscosity](../../warpSPH/src/warpSPH/modules/deltaSPH/_warp_viscosityDelta.py) · [Velocity modes](../../warpSPH/src/warpSPH/modules/mdbc/velocity.py) · [English et al. 2025 §2.1](https://doi.org/10.1016/j.compfluid.2025.106870) |
| Applied force | `a_drive=((U_target−mean(u_x)),−mean(u_y))/τ`. This vector is uniform over the fluid at each RK stage. It acts in momentum and is absent from the pressure clone's `g−a_b`. Treating this drive as a uniform body force in wall-normal pressure balance would contribute `ρ₀ a_drive·(x_b−x_g)`. The full pressure gradient also depends on the unsteady flow, wall curvature and viscous balance. [Mean-flow forcing](../../warpSPH/src/warpSPH/cases/common/weaklyCompressible.py) · [RHS force assembly](../../warpSPH/src/warpSPH/schemes/weaklyCompressible/deltaSPH.py) |
| Time integration and loads | `ẋ=u`, `ρ̇=continuity+diffusion`, `u̇=pressure+viscosity+forcing` in these impulse-off traces. Kinematics, EOS, forcing, and diffusion are recomputed at the midpoint. The full step uses the midpoint slope. Sun 2017 uses RK4 with density and velocity diffusion frozen across stages. The case back-solves `c₀` from its configured timestep and acoustic CFL. The fixed wall rows have no fluid rates, and the pressure reaction is recorded separately from pose integration. The sampled δ-SPH viscosity call supplies no sampled viscous reaction in `StageLoads`. [Assembly](../../warpSPH/src/warpSPH/modules/deltaSPH/updates.py) · [Diffusion stages](../../warpSPH/src/warpSPH/modules/deltaSPH/stages.py) · [Midpoint tableau](../../warpSPHIntegrators/src/warpSPHIntegrators/schemes/coefficients/explicit.py) |
| Particle shifting | The active update is post-step, as in Sun 2017. The raw term is `∑ⱼ [0.5mⱼ/(ρᵢ+ρⱼ)] [1+R(Wᵢⱼ/W_ref)^4]∇W`, scaled by `−2 CFL Ma (H/kernelScale)²` with `R=0.25`. Sun 2017 uses `R=0.2`, `W(Δx)`, and `(2h)²` with `h` the paper's smoothing length. The paper prints `mⱼ/(ρᵢ+ρⱼ)` in Eq. (7) and describes `2mⱼ/(ρᵢ+ρⱼ)` in §3. At the same `h` the current coefficient is one quarter of the printed result or one eighth of the prose result, before the differing kernel reference, CFL and limiter. The actual raw kernel uses `W_ref=W(Δx/kernelScale)`, including in the named Sun 2017 preset. The wall participates in the sum, but the `freeSurface=False` branch skips projection, and there is no sampled solid-normal restriction. The active config also leaves both of Sun 2019's transport corrections off. [Raw sum](../../warpSPH/src/warpSPH/sample/_warp_deltaShift.py) · [Scaling](../../warpSPH/src/warpSPH/modules/shifting/delta.py) · [Transport](../../warpSPH/src/warpSPH/modules/shifting/transport.py) · [Sun et al. 2019 Eqs. (7)–(9) and §2.5](https://iris.cnr.it/bitstream/20.500.14243/387033/2/prod_411129-doc_184199.pdf) |
| No-penetration impulse | The enabled mode adds an averaged wall-neighbour velocity adjustment after shifting. It uses distance and inward relative velocity, with `r_ib < 1.25Δx`, a signed normal-distance threshold and a length limit on the ghost offset. It acts along each normal as a vector; English 2025 Eq. (13) gives componentwise scaling and a distance threshold based on the ghost offset length. The impulse can operate outside the true contour and does not move the particle. The exact disc gap is evaluated separately by the probe. [Eligibility and impulse](../../warpSPH/src/warpSPH/modules/mdbc/_warp_nopenshift.py) · [Finalization](../../warpSPH/src/warpSPH/modules/mdbc/corrections.py) |

## First crossing

In both traces the same two symmetric upstream particles are already inside
at the end of RK integration. With shifting on, the first particle is at
`−0.000827 Δx` immediately before the shift and `−0.000586 Δx` after it. The
shift pushes it slightly outward. Without shifting, the crossing is earlier
and the gap is `−0.000629 Δx`. At the crossing, the two particles have
positive query pressure and all logged wall candidates use the matrix fit.
The scaled condition number is at most `0.868`, and measured wall densities
agree with `ρ₀+p_b/c₀²` within `6×10⁻⁸` absolute.

Normal accelerations below are for one of the two particles at the first
crossing, at the midpoint stage. Positive points out of the solid. Fluid
pressure is the total pressure force minus the measured sampled wall term.
The other particle has the same budget to the shown precision except for
rounding in the pressure terms.

| Shifting | Step | Wall pressure | Fluid pressure | Viscosity | Mean-flow drive | Net | Accepted inward speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| On | 182 | +25.515 | −23.927 | +0.149 | −1.613 | +0.124 | 0.0294 |
| Off | 169 | +27.808 | −26.075 | +0.138 | −1.633 | +0.238 | 0.0278 |

The small net outward acceleration changes normal velocity by roughly
`0.000062` and `0.000119`, respectively, over one step. The particles still
carry substantial inward velocity when they reach the contour. At the
unshifted midpoint, continuity adds `+0.02173` density per unit time and
diffusion contributes `−0.03207`; with shifting on the rates are `+0.00663`
and `−0.03721`. Both midpoints have `p_b=p_g` on the recorded rows.

Two sensitivity evaluations reuse the recorded states. Using `ρ₀` only for
wall **volume** increases the sampled wall acceleration by about `0.036`
with shifting or `0.044` without it. Including the pressure increment from
the mean-flow acceleration, and updating the wall volume consistently,
increases the outward wall acceleration by about `1.60` or `1.62`. The latter
is comparable to the local normal drive and much larger than the residual
braking acceleration. It is a frozen-stage calculation with the same
particle positions and fluid solution. Neither sensitivity changes the
trajectory. [Shifted trace](../results/step13-delta-sph-survey/rates-shifted/)
· [Unshifted trace](../results/step13-delta-sph-survey/rates-unshifted/)

Halving the timestep with shifting and the impulse off and holding `c₀`
fixed gives the first crossing at `t=0.08425` (step 337), compared with
`t=0.08450` (step 169) at the stock timestep. Both have a maximum depth
of `0.06705 Δx` over the same `0.125` time units. The shifted, unshifted,
and half-timestep traces with video took `12.7`, `11.9`, and `20.2 s`
(`50.8`, `47.6`, and `40.5 ms/step`), including the tracing overhead.
[Half-timestep trace](../results/step13-delta-sph-survey/half-timestep/)

Switching only the existing density diffusion to `deltaSPH`, with shifting
and impulse off, moves the first crossing from step 169 to 170. Over 2,000
steps the number inside changes from 763 to 760 and the maximum depth from
`0.1035 Δx` to `0.1016 Δx`. The run took `34.6 s` (`17.3 ms/step`) with
video. [Renormalized diffusion comparison](../results/step13-delta-sph-survey/antuono-diffusion/)

## Consequences for the Step 13 callers

- The sampled baseline has a weak near-wall normal force balance even with
  well-conditioned ghost matrix fits. The mean-flow term in the pressure clone
  and the sampled wall-velocity closure are two concrete model differences
  to isolate. The measured acceleration cancellation establishes how the
  crossing occurs. It does not identify a unique upstream cause.
- The read-only element pressure uses `p_c=p_i+∇p_i·(x_c−x_i)` with the
  existing renormalized field gradient and contracts the selected pair
  pressure with `G`. This is a different pressure closure from sampled
  mDBC. The optional renormalization of the **force** gradient is separate
  and remains opt-in. Its reaction is unmeasured. [Element pressure](../../warpSPH/src/warpSPH/modules/pressure/elementWall.py)
- The read-only element continuity rate `−ρ_i(u_b(x_i)−u_i)·G` follows the
  rigid-wall velocity convention in the sampled target. The mirror
  viscosity `−2ρ₀ν_α L₀(u_i−u_b(x_i))/ρ_i` supplies the selected analytic
  closure and its force reaction. It differs from the zero-velocity,
  pair-projected sampled viscosity, and its distributed torque is open.
  [Continuity](../../warpSPH/src/warpSPH/modules/momentum/elementWall.py)
  · [Viscosity](../../warpSPH/src/warpSPH/modules/deltaSPH/elementWall.py)
- The element shift only projects an existing displacement. It cannot fix
  a crossing already present after RK advection. The exact disc gap verifies
  containment independently of corrections, and the signed surface normal
  requirement for recovery remains open. [Projection](../../warpSPH/src/warpSPH/modules/shifting/elementWall.py)

## Reproduce the CUDA traces

Run the existing probe in FP32 with `--single-disc --mode off --video`.
Use `--trace-shift --steps 250` for the two stage traces, adding
`--no-shifting` for the unshifted leg. Use `--steps 500 --trace-shift
--no-shifting --target-dt 0.00025 --sound-speed 17.271244667215353` for the
half-timestep leg. Use `WARPSPH_DEFAULT_DDT=deltaSPH` with `--steps 2000
--no-shifting` for the existing renormalized diffusion option. Pass a
separate `--output` directory for each leg. The wall-pressure sensitivities
are computed only on the recorded crossing stages. [Probe](../scripts/check_wall_impulse_band.py)

## Freestream and stationary no-slip disc

The registered `movingObstacle` case accepts `--flowDrive freestream` with
`--obstacleShape circle --obstacleOmega 0`. In this setup `U_target` is the
freestream speed. A standard Dirichlet condition prescribes only the
streamwise velocity within one support of the streamwise periodic seam.
The flow has no bulk drive. The initial velocity is the curl of a smooth
streamfunction from the parked `cylinderWake`, which gives zero velocity
on the disc contour and uniform freestream beyond the blend region.
The stationary disc uses the existing sampled mDBC no-slip closure during
the solve. [Case setup](../../warpSPH/src/warpSPH/cases/wallBounded/movingObstacle.py)
· [No-slip reconstruction](../../warpSPH/src/warpSPH/modules/mdbc/velocity.py)

The disc diameter is `0.5` in a `2 × 2` periodic box, giving a 25% transverse
blockage ratio. Although the far-field startup speed is `1`, the blended
streamfunction produces lobes of speed up to `2.673` beside the disc at
`t=0`. These runs simultaneously change the startup field, seam drive and
sampled wall velocity closure relative to the mean-driven baseline. They
establish containment behaviour for this compact startup diagnostic. The
geometry and initial peak speed limit comparison with an isolated,
low-blockage wake or attribution to the drive alone.

At the same FP32 resolution, RK2 timestep and disc position as above, the
completed run recorded exactly zero rigid-body velocity and zero streamwise
speed error on all 1,021 fluid rows in the inlet buffer at the final step.
The sampled boundary still crosses with its geometric impulse disabled.

| Particle shift | Impulse | First penetration step | Outcome | Wall time |
| --- | --- | ---: | --- | ---: |
| On | Off | 326 | Non-finite velocities at `t=0.5715` | 21.7 s |
| Off | Off | 183 | Non-finite velocities at `t=0.3050` | 12.5 s |
| On | On | — | Completed 2,000 steps. The impulse fired on every step. Minimum clearance `0.00686 Δx`. | 35.6 s |

The first-crossing traces show zero body-force acceleration for both
particles on both RK stages. The shifted run's first crossing is already
`0.00343 Δx` inside before shifting, and the shift takes it outward to
`0.00105 Δx` inside. At that midpoint the wall pressure contributes
`+14.14` outward, but the total pressure is `−1.54` and viscosity adds
`+0.224`, leaving an inward normal acceleration of about `1.32`. Without
shifting, midpoint pressure is `−1.123` and viscosity adds `+0.074`.
The short traces took 17.6 s for 350 steps and 11.1 s for 200 steps,
respectively, with video and stage tracing.

For the comparison, add `--freestream` to the probe's `--single-disc`
invocation. The probe saves containment measurements through the finite
portion of a diverged run and returns a failure status. It preserves the
registered wall model and controls the impulse and particle shifting
independently. [Run data, logs and videos](../results/step13-freestream/)

## Volume loss and collective wall failure

In the compact runs with the impulse off, the maximum observed counts were
254 particles inside the disc with shifting and 313 without it. Those
maxima include the approach to divergence. The first recorded crossings
involved two particles, and the later trajectories show collective loss of
containment.

The compact impulse-on replay completed 2,000 steps, but its represented
fluid volume `V=Σ_i m_i/ρ_i` fell to `0.987741 V(0)` by step 1,951, or
`t=0.9755`. With constant particle masses this is a density increase even
though the signed gap stayed positive. The volume budget uses the
midpoint-stage rates `V̇_i=−m_i ρ̇_i/ρ_i²`. Trapezoidal integration of the
samples spaced 50 steps apart gives the following changes, in percentage
points of the initial represented volume.

| Particle locations at the sampled midpoint | Continuity | Density diffusion |
| --- | ---: | ---: |
| Within one kernel support of the disc | −0.029 | +0.002 |
| Streamwise seam buffer | −0.074 | −0.047 |
| Remaining fluid | −1.077 | +0.019 |
| **Total** | **−1.180** | **−0.025** |

The integrated estimate is `−1.21%`, compared with the measured `−1.23%`.
The kinematic continuity rate dominates the loss, and most of its integral
is carried by fluid outside the two boundary bands. In the continuity
sum, exchanging a fluid pair reverses both the velocity difference and
the kernel gradient. The two contributions to the volume rate have the
same sign, so pair symmetry provides no discrete global volume constraint.
The regional budget locates the compression in the sampled states.
Its source could still be a boundary disturbance that propagates through
the box.

There is a separate equation mismatch at the wall. The single sampled
boundary velocity field supplies both continuity and viscosity in warpSPH.
English 2025 uses the physical wall velocity in continuity and the mirrored
tangential value in viscosity. On the frozen compact stages, replacing
sampled wall velocities by the physical zero velocity in continuity gives
an estimated additional `0.23` percentage points of contraction over the
interval. That algebraic substitution changes the near-wall rate. Its
effect on an evolved trajectory is open. [Volume and continuity samples](../results/step13-wake-audit/compact/)

## Low-blockage sampled cylinder wake

The registered sampled `cylinderWake` uses a `30D × 15D` periodic domain
with the disc centre `10D` from the streamwise inlet and `20D` from the
downstream edge. Each streamwise edge has a one-support Dirichlet buffer
for the streamwise velocity. The transverse seam remains freely periodic.
The case keeps `D=0.5`, `Δx=D/32`, and the sampled δ-SPH operators and
startup field of the compact comparison. This changes the room for the
flow to develop while preserving the near-disc resolution and physical
parameters. [Registered setup](../../warpSPH/src/warpSPH/cases/wallBounded/cylinderWake.py)

With the impulse off, 1,000 FP32 steps reached `t=0.5` in 57.3 s
(`57.3 ms/step` with video and volume diagnostics). The first crossing was
at step 363. Up to 36 fluid particles were inside at once, and the deepest
reached `13.57 Δx` inside a disc of radius `16 Δx`. The inlet speed and
rigid wall velocity remained exact in the final state. By step 951 the
represented fluid volume had fallen by `0.0249%` across the larger box.
The global density statistic averages over much more fluid, while the
disc still loses containment locally. The run covers startup through one
disc-diameter advection time. [Low-blockage measurements and video](../results/step13-wake-audit/wake/)

At step 363 the first particle pair is already `0.00324 Δx` inside before
the shift, which moves it outward to `0.00085 Δx` inside. At the midpoint
the first particle has negative pressure and uses the Antuono difference
force. The outward-normal acceleration from wall pressure is `+13.81`,
from fluid pressure `−15.08`, and from viscosity `+0.245`, giving a net
acceleration of `−1.02` with zero body forcing. The local ghost fits all
pass the matrix conditioning check. Re-evaluating the same states with the
older wall-density extrapolation slightly weakens the outward wall term.
This identifies a pressure-balance failure at the first crossing. It
does not establish which earlier change in the flow created that pressure
field. The 400-step replay took 29.5 s (`73.9 ms/step`) with tracing and
video. [Low-blockage crossing trace](../results/step13-wake-audit/wake-crossing/)

Run `scripts/check_wall_impulse_band.py --cylinder-wake --mode off --steps
1000 --trace-density --video` to reproduce the larger case. The density
trace samples the midpoint stage every 50 steps. For each region it
records continuity, density diffusion, and the difference between the
actual continuity rate and the rate evaluated with zero velocity on the
solid samples, expressed as rates of change of initial fluid volume.

Add `--closeup` to the impulse-off video run for a disc-centred particle
view. The left panel shows fluid density on a fixed `0.90–1.10` scale. The
right panel marks fluid rows with strictly negative signed distance in red.
The black curve is the disc surface in both panels, and the axes are in
disc diameters. The 1,000-step close-up replay took 50.0 s (`50.0 ms/step`)
and reproduced the original containment measurements exactly.
[Close-up images and video](../results/step13-wake-closeup/)

## Freely decaying wake ablations

`--cylinder-wake --freely-decaying --mode off` releases the registered wake
from the same velocity and density fields as the freestream run. The
streamwise Dirichlet buffer is cleared before the first RK stage. Both seams
remain periodic, and the stationary sampled no-slip wall remains active.
The experiment retains the same `D/32` spacing, FP32 precision, midpoint
RK2, sound speed and `Δt=0.0005`. Each ablation runs from the same initial
condition through the same requested 1,000 steps.

The probe's `--ablate` option changes one term in an eager diagnostic run.
The wall-pressure ablation selects fluid-to-fluid pairs in the existing
pressure operator. The wall-continuity ablation selects
fluid-to-fluid pairs in the existing divergence. The wall-drag ablation
uses the existing fluid-only viscosity operator. The full continuity cut
is a deliberately degenerate control. With uniform density and zero
initial pressure, it removes the compression that generates pressure.
Density diffusion and shifting use their existing configuration controls.

The freely decaying baseline reproduced the driven run's containment
measurements exactly through step 1,000. First entry was at step 363, the
maximum simultaneous interior count was 36, and the deepest entry was
`13.57 Δx`. The final represented fluid volume was `0.999738 V(0)` and
the fluid kinetic energy was `0.999901 K(0)`. The saved configuration
has no boundary forcing conditions, body force or gravity. [Decaying baseline](../results/step13-decaying-wake/baseline/)

| Term omitted | First step inside | Peak count inside | Deepest entry (`Δx`) | Final volume change | End of run | Wall time |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Reference | 363 | 36 | 13.571 | −0.0262% | `t=0.5` | 56.3 s |
| Wall pressure | 77 | 441 | 15.925 | — | Non-finite velocities at `t=0.2440` | 29.6 s |
| Fluid–fluid pressure (destructive control) | 131 | 2 | 0.250 | −1.3227% | `t=0.5` | 54.6 s |
| Wall continuity | 318 | 91 | 15.982 | −0.0814% | `t=0.5` | 56.8 s |
| All continuity | 434 | 126 | 5.976 | 0 | `t=0.5` | 53.5 s |
| Wall drag | 345 | 30 | 15.511 | −0.0292% | `t=0.5` | 56.4 s |
| Density diffusion | 246 | 26 | 15.317 | −0.0326% | `t=0.5` | 56.4 s |
| Particle shifting | 206 | 359 | 15.929 | — | Non-finite velocities at `t=0.4545` | 49.8 s |

Peak counts and depths cover the observed finite measurements before
stopping. The two runs that diverged ran at `60.7 ms/step` and
`54.8 ms/step`, respectively, including the probe and video. For completed
runs of 1,000 steps, the wall times in seconds equal milliseconds per step.
[Wall-pressure stop log](../results/step13-decaying-wake/wall-pressure.log)
· [Shifting stop log](../results/step13-decaying-wake/shifting.log)

Removing wall pressure greatly worsened both containment and boundedness.
The earlier fluid–fluid pressure cut destroyed the bulk pressure response.
Its peak density of `16.49 ρ₀` and highly compressed upstream fluid make
it a destructive control. The physically relevant pressure comparisons
below retain both sets of neighbours.

Removing wall continuity made penetration deeper and increased the number
of particles inside. Removing all continuity held the volume sum exactly
constant under this initial condition, yet 126 fluid particles entered the
disc at once. Removing wall drag or density diffusion still allowed
particles to approach the disc centre. Removing shifting moved the first
crossing 157 steps earlier and led to divergence within the test window.
The upstream cause of the near-wall pressure imbalance remains unresolved.

## Pressure and EOS comparisons on the full stencil

The freely decaying wake comparison uses the complete sampled wall and
fluid stencil in all runs. `--pressure-form sum` selects `pᵢ+pⱼ`,
`--pressure-form difference` selects `pⱼ−pᵢ`, and `--tait` uses the
nonlinear EOS `p=ρ₀c₀²[(ρ/ρ₀)⁷−1]/7` with the default pressure form.
The Tait relation and the baseline linear EOS have the same derivative
`c₀²` at `ρ₀`. The case's ghost-density reconstruction stays active and
its ghost-to-wall pressure increment vanishes for this stationary,
gravity-free disc. [Probe](../scripts/check_wall_impulse_band.py)

| Pressure form and EOS | First step inside | Peak count inside | Deepest entry (`Δx`) | Final volume change | End of run | Wall time |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Antuono, linear | 363 | 36 | 13.571 | −0.0262% | `t=0.5` | 56.3 s |
| Sum, linear | 248 | 28 | 4.712 | −0.1004% | `t=0.5` | 56.0 s |
| Difference, linear | 362 | 26 | 15.515 | −0.0413% | `t=0.5` | 56.4 s |
| Antuono, Tait | 362 | 36 | 11.128 | — | Non-finite velocities at step 1,000 (`t=0.5`) | 56.8 s |

The sum form crossed earliest and limited the depth to `4.71 Δx` over
the observed window. At the last step its peak density was `1.047 ρ₀`,
versus `2.200 ρ₀` for Antuono and `5.732 ρ₀` for the difference form.
The sum form also produced the largest final change in represented
volume of the completed runs. The Tait run's maximum speed grew from
`6.93` at step 988 to `81.5` at step 992 before velocities became
non-finite. Its penetration statistics use the 999 finite observations.
[Sum trace](../results/step13-decaying-wake/pressure-sum/impulse-band-cylinder-wake-decay-pressure-sum-off-1000-float32.json)
· [Difference trace](../results/step13-decaying-wake/pressure-difference/impulse-band-cylinder-wake-decay-pressure-difference-off-1000-float32.json)
· [Tait trace](../results/step13-decaying-wake/tait/impulse-band-cylinder-wake-decay-tait-off-1000-float32.json)
· [Close-up at `t=0.4905`](../results/step13-decaying-wake/pressure-eos-closeup.png)

Use `--cylinder-wake --freely-decaying --mode off --steps 1000
--trace-density --video --closeup` with each pressure or EOS selection
to reproduce these runs. The quoted wall times include tracing and video.

The unmodified first crossing at step 363 has query pressure `−1.253`.
At the midpoint, wall pressure contributes `+13.81` outward and fluid
pressure contributes `−15.08`. Together they give `−1.265`. The baseline
Antuono switch is already on the pressure-difference branch there.
Re-evaluating the recorded full-stencil state with the pressure-sum form
gives `−5.176` outward, i.e. a stronger inward acceleration. An imposed
constant unit pressure gives zero with pressure difference and an
outward acceleration of `3.123` with pressure sum. The difference form
recovers a unit normal affine pressure gradient as `1.0185` normal and
`0.0121` tangential on the same stencil. These are operator diagnostics
on frozen geometry and volumes. [Frozen stage trace](../results/step13-decaying-wake/stencil/)

On that same state, the actual continuity rate on the crossing particle
is `−0.245`. Using the physical zero wall velocity in continuity while
retaining the fluid velocities gives `+3.050`. This is a separate,
local sensitivity of pressure formation to the wall velocity convention.

### Timestep sensitivity

The linear and Tait EOS runs with the Antuono force were repeated at
`Δt=0.00025` for 2,000 steps, through the same physical time `t=0.5`.
The fixed reference sound speed and initial conditions match the first
runs. Tait's local acoustic speed is `c₀(ρ/ρ₀)³`, so it grows to `8c₀`
at `2ρ₀`. Matching `c₀` therefore matches the initial acoustic stiffness.

| EOS at `Δt=0.00025` | First entry time | Peak count inside | Deepest entry (`Δx`) | Final peak density (`ρ₀`) | Final volume change | Wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear | 0.20000 | 10 | 0.689 | 1.019 | −0.0221% | 127.0 s |
| Tait | 0.20075 | 9 | 0.720 | 1.031 | −0.0202% | 127.8 s |

Both runs completed with finite velocities, and both first crossings
were visible before shifting. Halving the step largely removed the deep
penetration and high density peaks for both equations of state while
leaving a smaller containment error. At first crossing, midpoint
continuity rates on the first entering particle were `+0.053` with the
linear EOS and `+0.057` with Tait. Evaluating continuity on the same
states with physical zero wall velocity gave `+2.909` and `+2.910`.
[Linear trace](../results/step13-decaying-wake/linear-half-dt/impulse-band-cylinder-wake-decay-off-2000-dt0.00025-float32.json)
· [Tait trace](../results/step13-decaying-wake/tait-half-dt/impulse-band-cylinder-wake-decay-tait-off-2000-dt0.00025-float32.json)

To reproduce, use `--steps 2000 --target-dt 0.00025 --sound-speed
17.271244667215353 --trace-density --trace-shift` in the freely decaying,
impulse-off case, with `--tait` for the nonlinear EOS.

The wake uses `Δx=0.015625`, support radius `H=4 Δx=0.0625`, and the
2D Wendland C4 kernel scale `s=2.171239`. warpSPH's acoustic CFL is
`Δt c₀ s/H`. It is `0.300` at `Δt=0.0005` and `0.150` at
`Δt=0.00025` for both EOS at rest. On the unscaled support radius
the values are `0.1382` and `0.0691`. The advective CFL `Δt U/Δx`
at the initial freestream speed `U=1` is `0.032` and `0.016`.
[Timestep formula](../../warpSPH/src/warpSPH/modules/timestep/weaklyCompressible.py)

The registered case back-solves `c₀=17.271244667` from the coarse
timestep and its nominal acoustic CFL. All subsequent comparisons pin
that value. The freestream starts at `U/c₀=0.0579`, while the startup
field near the disc reaches a logged maximum of `2.584`, or `0.150 c₀`.

The linear EOS keeps its local acoustic speed at `c₀`. For Tait the
local acoustic CFL multiplies the nominal value by `(ρ/ρ₀)³`. The
coarse Tait run at `t=0.494` had peak fluid density `2.245 ρ₀`,
corresponding to a local acoustic CFL of about `3.39`.
The fine Tait result at `t=0.5` had peak fluid density `1.031 ρ₀`,
corresponding to `0.164`. The probe used prescribed steps throughout.
Shifting also runs each step, with both a per-step displacement model
and a timestep-dependent cap, so changing the timestep changes the
cadence of the particle redistribution as well as the acoustics.

### Wake through four cylinder advection times

The `t=0.5` comparisons were one-advection-time startup diagnostics
(`D/U=0.5`). The wake was rerun with a target of `t=2`, using 8,000
prescribed steps at `Δt=0.00025`, the same `c₀=17.271244667`, and the
same Antuono pressure force. The probe retained the full wall stencil,
shifting, and the freely decaying initial condition. Use `--steps 8000
--target-dt 0.00025 --sound-speed 17.271244667215353 --trace-density
--video --closeup` with the freely decaying impulse-off case, and add
`--tait` for the nonlinear EOS.

| EOS | Finite observations | End time | Peak count inside | Deepest entry (`Δx`) | Outcome | Wall time |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Linear | 8,000 | 1.99990 | 16 | 15.714 | Completed with deep penetration | 428.9 s |
| Tait | 7,028 | 1.75717 | 19 | 13.395 | Non-finite velocities | 378.6 s |

The linear run's peak logged fluid density was `9.462 ρ₀` at `t≈1.158`,
and its top speed was `24.32`, or `1.41 c₀`. Its deepest entry was nearly
the disc's `16 Δx` radius. Tait reached `38.76` (`2.24 c₀`) at `t≈0.841`
before the later terminal runaway. These speed ratios use the same
reference `c₀`. The shorter run missed both late failures. Both EOS
fail to contain the fluid at the sampled disc under this setup.
[Linear trace](../results/step13-decaying-wake/t2/linear/impulse-band-cylinder-wake-decay-off-8000-dt0.00025-float32.json)
· [Tait trace](../results/step13-decaying-wake/t2/tait/impulse-band-cylinder-wake-decay-tait-off-8000-dt0.00025-float32.json)
· [Logged density and speed](../results/step13-decaying-wake/t2/wake-stability-to-t2.png)

The first crossings were replayed at the same resolution, `Δt` and
reference sound speed with a frame for every completed step from 780
through 840. The linear EOS first admits two fluid centres on the
downstream shoulders at step 800 (`t=0.20000`). Tait admits the same
pair at step 803 (`t=0.20075`). Both pairs are already inside before
shifting. Shifting moves them outward but leaves their signed gaps
negative. The close-up marks the centres in red and the plot resolves
the signed gaps in thousandths of a particle spacing.
[First-crossing video](../results/step13-decaying-wake/first-crossings/first-crossings.mp4)
· [First-crossing frames and signed gaps](../results/step13-decaying-wake/first-crossings/first-crossings.png)

To reproduce the frame sequence and gap data, use `--steps 840
--target-dt 0.00025 --sound-speed 17.271244667215353 --trace-shift
--video --closeup --closeup-window 780 840` in the freely decaying,
impulse-off case, adding `--tait` for the nonlinear EOS.

### Matched wake with the no-penetration impulse

The low-blockage, freely decaying cylinder was replayed with the existing
sampled-wall `impulse` mode. These replays target the same `t=2` and use
the same 8,000 prescribed steps, `Δt=0.00025`, `c₀=17.271244667`, and
Antuono pressure force as the impulse-off runs. Particle shifting stays
enabled and the inlet and body forces stay off. The earlier impulse-on
test in this survey used the compact driven geometry.

For this comparison, use `--mode impulse` with the same freely decaying
`--cylinder-wake` invocation and video settings. The probe reports the
runner's stop reason separately from the exact signed-gap measurements
and counts the number of steps with an actual nonzero velocity impulse.

| EOS, impulse on | End time | First entry time | Deepest entry (`Δx`) | Steps with an impulse | Peak logged fluid density (`ρ₀`) | Final represented volume change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear | 1.99990 | 0.77125 | 0.02947 | 7,992 / 8,000 | 1.025 | −0.0807% |
| Tait | 1.99990 | 0.64425 | 0.00862 | 8,000 / 8,000 | 1.027 | −0.0773% |

Both impulse-on runs completed 8,000 steps with finite velocities. Each
had at most one fluid centre inside at a time, and both started applying
impulses at step 1. Peak logged fluid speeds were `2.585` and `2.584`,
respectively. The impulse prevented the large density and speed excursions
seen in the matched off runs, while shallow penetration persisted. The
linear run's represented volume change was similar with impulse on
(`−0.0807%`) and off (`−0.0787%`).
[Linear trace](../results/step13-decaying-wake/t2-impulse-on/linear/impulse-band-cylinder-wake-decay-impulse-8000-dt0.00025-float32.json)
· [Tait trace](../results/step13-decaying-wake/t2-impulse-on/tait/impulse-band-cylinder-wake-decay-tait-impulse-8000-dt0.00025-float32.json)
· [Density and speed comparison](../results/step13-decaying-wake/t2-impulse-on/impulse-comparison.png)

### Comparison with published δ⁺-SPH

The registered `cylinderWake` selects generic `deltaSPH`, with midpoint
RK2, Wendland C4, Fourtakas density diffusion, and the English 2025
sampled-wall density closure. Its stored no-slip ghost velocity reverses
the tangential fluid velocity relative to the wall and sets the normal
component to the wall velocity. The current RHS passes that reconstructed
field into both continuity and viscosity. At the first half-timestep
crossing, evaluating continuity with the physical stationary wall
velocity raised the density rate from `+0.053` to `+2.909` on the same
state. This was a frozen evaluation with the same fluid velocities.
The diffSPH predecessor restores the rigid wall velocities for
continuity after evaluating viscosity with a reconstructed field.
[Wake registration](../../warpSPH/src/warpSPH/cases/wallBounded/cylinderWake.py)
· [Velocity reconstruction](../../warpSPH/src/warpSPH/modules/mdbc/velocity.py)
· [diffSPH stage](../../diffSPH/src/diffSPH/schemes/deltaSPH.py#L149-L170)

Sun et al. 2017 Sec. 2 specifies antisymmetric velocity mirroring for
the viscous term at no-slip walls, gradient-renormalized density
diffusion, and RK4 with diffusion frozen across stages. These earlier
replays used generic `deltaSPH`. Sun et al. 2018 Sec. 3.3 used fixed
ghost boundaries and `D/Δx=400`
near the circular cylinder at `Re=9500`. Marrone et al. 2013 Fig. 24
used their ghost-fluid method at `D/Δx=80` for `Re=200`. The present
startup diagnostic uses `D/Δx=32` and artificial viscosity. These are
different validation workloads.
[Sun et al. 2017](https://doi.org/10.1016/j.cma.2016.10.028)
· [Sun et al. 2018](https://doi.org/10.1016/j.cpc.2017.11.016)
· [Marrone et al. 2013](https://doi.org/10.1016/j.jcp.2013.03.011)

Two single-change replays used the same freely decaying startup, linear
EOS, `Δt=0.00025`, and no impulse. Both completed their 1,700-step
window through `t=0.425` with finite velocities. The baseline's deepest
entry through `t=0.5` occurred at step 1,576 and therefore also applies
to this common window.

| Configuration | First entry time | Deepest entry (`Δx`) | Wall time | ms/step |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.20000 | 0.689 | — | — |
| Wall density extrapolated with its fitted gradient | 0.18400 | 7.810 | 110.7 s | 65.1 |
| Renormalized δ-SPH density diffusion | 0.19875 | 0.704 | 120.6 s | 70.9 |

The extrapolated-wall run used the existing `ramped` closure. At the
first-entry midpoint the sampled wall pressure acted inward in both
runs (`−2.684` baseline, `−1.734` extrapolated). The outward fluid
pressure contribution also fell, from `+2.050` to `+0.763`, making the
net pressure acceleration more inward in the extrapolated run. Each
budget is measured on its own trajectory. The fixed-state continuity
sensitivity remained comparable in both replays, with the entering
particle's density rate increasing from roughly `+0.05` to `+2.9`–`3.0`
when using the physical wall velocity in continuity. Its trajectory
effect remains unmeasured.
[Wall-gradient trace](../results/step13-decaying-wake/classic-diagnostics/gradient-wall-pressure/impulse-band-cylinder-wake-decay-off-1700-ramped-dt0.00025-float32.json)
· [Density diffusion trace](../results/step13-decaying-wake/classic-diagnostics/renormalized-density-diffusion/impulse-band-cylinder-wake-decay-off-1700-dt0.00025-float32.json)
· [Matched close-up video](../results/step13-decaying-wake/classic-diagnostics/wake-containment-comparison.mp4)

Use the half-timestep replay command above with `--steps 1700
--video --closeup`. Add `--mdbc-density ramped` for wall extrapolation,
or set `WARPSPH_DEFAULT_DDT=deltaSPH` for renormalized density diffusion.

### Sun 2017 cylinder wake

Select `--scheme sun2017DeltaSPH` on the registered `cylinderWake` in
warpSPH. The case selects Wendland C2 and `H=4Δx`, with RK4 by default.
The scheme uses linear pressure, the pressure sum, renormalized δ-SPH
density diffusion with `h=H/2`, and the query density denominator in the
projected viscosity.
The diffusion and viscosity are evaluated at the start of the step and
held across its RK stages. Continuity uses the rigid wall velocities.
Viscosity uses the antisymmetric mirror of the sampled fluid velocity
relative to the wall. The disc uses the existing concentric ring sampler
and fixed reflected interpolation nodes. The existing MLS pressure clone
provides the mirrored pressure on the stationary, gravity-free disc.

The uniform-resolution shift uses the printed Eq. (7), with `R=0.2`,
`W(Δx)`, and the actual step in `CFL·Ma = Δt Umax/h`. The paper's printed
pair weight and the surrounding prose differ by a factor of two. The
implementation uses the printed pair weight `mⱼ/(ρᵢ+ρⱼ)`. The subsequent
Sun 2019 shift cap and the no-penetration impulse are disabled in this
configuration. The default timestep applies the viscous, acceleration
and acoustic bounds. The replay pins `Δt=0.00025` and `c₀=26` so the
startup peak speed of `2.584` gives `Ma≈0.0994`.
[Case entry point](../../warpSPH/src/warpSPH/cases/wallBounded/cylinderWake.py)
· [Published equations](https://doi.org/10.1016/j.cma.2016.10.028)

To reproduce the freely decaying test, use `--cylinder-wake --sun2017
--freely-decaying --mode off --steps 8000 --target-dt 0.00025
--sound-speed 26 --trace-density --video --closeup` in the existing probe.

The FP32 replay completed all 8,000 steps through `t=1.99990` with finite
velocities. No accepted step had a fluid centre inside the cylinder.
Minimum signed clearance was `+0.14631 Δx`, and peak logged fluid
density was `1.002 ρ₀`. The impulse count was zero. Wall time was
`539.9 s` (`67.5 ms/step`), including the viewer and video. The earlier
generic run to the same horizon took `428.9 s` (`53.6 ms/step`) with
video and used midpoint RK2 at `c₀=17.27`.
[Sun run](../results/step13-decaying-wake/sun2017/long/impulse-band-cylinder-wake-decay-sun2017-off-8000-dt0.00025-float32.json)
· [Sun close-up video](../results/step13-decaying-wake/sun2017/long/float32/cylinderWake_2026-12-05_10-39-23/output.mp4)

The generic setup at the same `c₀=26` and `Δt=0.00025` first crossed at
step 786 (`t=0.19650`). Its deepest entry through `t=0.425` was
`1.708 Δx`, with up to 10 fluid centres inside at once. It completed
1,700 steps with finite velocities in `112.5 s` (`66.2 ms/step`, with
crossing-stage tracing and video). This control holds the sound speed
fixed while comparing the two numerical configurations.
[Generic control trace](../results/step13-decaying-wake/sun2017/generic-c0-26/impulse-band-cylinder-wake-decay-off-1700-dt0.00025-float32.json)
· [Matched close-ups](../results/step13-decaying-wake/sun2017/sun-vs-generic-c0-26.png)

At the registered resolution, a separate 16-step FP32 run captured one
whole-step graph and replayed 15 steps with synchronous output. Its final
positions, velocities and densities matched the eager run bitwise. The
default adaptive setup also completed a three-step CUDA FP64 smoke run
with `c₀=25.84156`, starting with its normal startup step. The timed
smoke runs include setup, compilation and video export.
[FP32 graph comparison](../results/step13-decaying-wake/sun2017/graph-smoke/comparison.json)
· [FP64 adaptive smoke](../results/step13-decaying-wake/sun2017/adaptive-fp64/impulse-band-cylinder-wake-decay-sun2017-off-3-float64.json)

### Sun wall operators with symplectic Euler

Select `--scheme sun2017DeltaSPH --integrationScheme symplecticEuler` on
`cylinderWake`, or add `--symplectic` to the freely decaying replay above.
This uses the existing kick–drift–kick integrator and reevaluates viscosity
and density diffusion at each RHS stage. The integrator time-centres the
kinematic part of continuity using the rigid wall velocities, consistent
with the Sun RHS. Viscosity uses the antisymmetric wall velocity mirror.

The matched freely decaying CUDA FP32 run used `Δt=0.00025` and `c₀=26`.
It completed 8,000 steps through `t=1.99990` with finite velocities. No
accepted step had a fluid centre inside the disc, and no impulse was
applied. The closest clearance was `+0.14631 Δx` at step 1, and the
peak logged fluid density was `1.002 ρ₀`. Both values match the RK4 run
at the displayed precision. Wall time with the viewer and close-up
export was `466.4 s` (`58.3 ms/step`), versus `539.9 s` (`67.5 ms/step`)
for the frozen-dissipation RK4 run.
[Symplectic trace](../results/step13-decaying-wake/sun2017/symplectic/impulse-band-cylinder-wake-decay-sun2017-symplectic-off-8000-dt0.00025-float32.json)
· [Symplectic close-up video](../results/step13-decaying-wake/sun2017/symplectic/float32/cylinderWake_2026-12-05_10-57-46/output.mp4)

A separate 16-step check used the same setup with synchronous output
and `cudaGraph` off and on. One whole-step capture and 15 replays produced
bitwise-identical final positions, velocities, and densities. Including
setup and video export, the eager and graph runs took `4.0 s` and `2.5 s`.
[Symplectic graph comparison](../results/step13-decaying-wake/sun2017/graph-symplectic-smoke/comparison.json)

### What breaks containment in the generic wake

The generic wake was rerun with the same `symplecticEuler`, unfrozen
dissipation, `Δt=0.00025`, and `c₀=26` as the Sun wake. Both use the same
freely decaying startup and disable the no-penetration impulse. The
generic run crossed at step 160 (`t=0.04000`), at two points on the
downstream shoulders. Both centres were inside before shifting. The
shift raised their signed gaps by about `0.00075 Δx`. The generic run
reached a depth of `15.828 Δx`, with up to 280 fluid centres inside at
once, and stopped at `t=0.21625` with non-finite velocities. It took
`63.4 s` (`73.3 ms/attempted step`, including the video and diagnostics).
[Generic symplectic trace](../results/step13-decaying-wake/sun2017/causes/generic-symplectic/comparison.json)
· [Generic symplectic close-up](../results/step13-decaying-wake/sun2017/causes/generic-symplectic/float32/cylinderWake_2026-12-05_12-21-05/output.mp4)

On the original generic RK2 trajectory at the same sound speed, the
midpoint pressure acceleration at the first crossing included `−4.75`
from the wall and `+3.77` from the fluid, for a net `−0.98` along the
outward normal. At the first crossing in the generic symplectic run the
midpoint contributions were `+6.54` from the wall and `−9.47` from the
fluid, for a net `−2.94`. Both pressure balances accelerated the entering
centres toward the disc. The reconstructed wall densities in the RK2
stencil agreed with `ρ₀+p/c₀²` within `2.9×10⁻⁸` at that stage.
[Generic RK2 crossing budget](../results/step13-decaying-wake/sun2017/generic-c0-26/impulse-band-cylinder-wake-decay-off-1700-dt0.00025-float32.json)

Reinstating the generic tangential wall velocity in Sun's continuity
alone, at both RHS stages and in the time-centred drift, left all fluid
centres outside through step 1,100 (`t=0.27500`). Minimum clearance was
`+0.14631 Δx`, peak logged fluid density was `1.002 ρ₀`, and wall time
was `87.1 s` (`79.2 ms/step`, including the video and diagnostics).
This velocity change alone did not reproduce the early failure.
[Continuity substitution trace](../results/step13-decaying-wake/sun2017/causes/sun-generic-continuity/comparison.json)

Using the generic wall particle layout and ghost placement with the Sun
operators also contained the flow through `t=0.27500`. Minimum clearance
fell to `+0.09148 Δx` and peak logged fluid density was `1.001 ρ₀`. Wall
time was `80.1 s` (`72.8 ms/step`, with the same diagnostics).
[Wall sampling substitution trace](../results/step13-decaying-wake/sun2017/causes/sun-generic-sampling/comparison.json)

The generic shifting rule on the Sun setup contained the flow through the
same window. Minimum clearance fell to `+0.09199 Δx` and the closest
approach occurred at step 1,080. Peak logged density was `1.001 ρ₀`.
Wall time was `80.1 s` (`72.9 ms/step`). The outward shift at the first
crossing in the original wake identifies the sign of that single shift,
while the substitution measures the accumulated effect of the rule.
[Shifting substitution trace](../results/step13-decaying-wake/sun2017/causes/sun-generic-shift/comparison.json)

Switching the Sun run to Antuono pressure and Wendland C4 together
also contained the flow through `t=0.27500`. Minimum clearance was
`+0.15181 Δx`, peak logged fluid density was `1.001 ρ₀`, and wall time
was `79.9 s` (`72.6 ms/step`). Wendland C4 enters the other particle
operators as well as the pressure force.
[Pressure and kernel substitution trace](../results/step13-decaying-wake/sun2017/causes/sun-generic-pressure-kernel/comparison.json)

Using generic wall sampling and generic shifting together reduced the
minimum clearance to `+0.01682 Δx` at step 1,065. The flow stayed
contained through `t=0.27500`, with peak logged density `1.002 ρ₀`.
Wall time was `80.2 s` (`72.9 ms/step`).
[Joint sampling and shifting substitution trace](../results/step13-decaying-wake/sun2017/causes/sun-generic-sampling-shift/comparison.json)

Combining the generic wall sampling, continuity wall velocity, shifting,
pressure and kernel while keeping Sun viscosity and density diffusion
reintroduced penetration at step 800 (`t=0.20000`). By `t=0.27500` the
deepest entry was `0.14941 Δx`, with at most four centres inside and
peak logged fluid density `1.004 ρ₀`. Velocities stayed finite. The full
generic run on the same integrator crossed earlier and was already
non-finite by this horizon. The viscosity and density-diffusion changes
were evaluated together. Wall time was `87.9 s` (`79.9 ms/step`).
[Sun viscosity and diffusion trace](../results/step13-decaying-wake/sun2017/causes/sun-viscosity-and-diffusion/comparison.json)

The inverse sampling control uses the generic δ-SPH scheme with the Sun
case's concentric rings and reflected ghost placement. Startup creates
849 solid particles and 849 ghosts, with zero ghosts coincident with the
solid rows. The exported solver and physical settings match the generic
symplectic control, including Wendland C4, Antuono pressure, Fourtakas
density diffusion, generic shifting, `c₀=26`, and `Δt=0.00025`.
The recorded frame at step 501 (`t≈0.1252`) has zero fluid centres inside.
Step 521 (`t≈0.1302`) is the first saved frame showing entry, with two
centres inside. The last logged diagnostics before the manual stop were at
step 5,422 (`t≈1.3554`), after about `381 s` of the progress timer
(`70 ms/step`). Peak logged density reached `133.5 ρ₀` and peak speed
reached `126.3`. The wall sampling delays the onset relative to the full
generic setup and still permits the containment failure. The interrupt
preserved the log and rendered frames. The per-step crossing summary and
video export did not run.
[Live-run log](../results/step13-decaying-wake/sun2017/causes/generic-sun-sampling.log)
· [First saved crossing frame](../results/step13-decaying-wake/sun2017/causes/generic-sun-sampling/float32/cylinderWake_2026-12-05_13-08-49/images/frame_0000520.png)

The generic viscosity and density diffusion were then substituted into
Sun separately and together. Each run kept the Sun wall layout, continuity
wall velocity, pressure, kernel, and shifting. The viscosity substitution
uses the generic tangential velocity mirror and the generic projected
viscosity prefactors. The density substitution uses Fourtakas diffusion,
fluid-only pairs, and the generic kernel length. Both terms were evaluated
at each RHS stage. All three runs completed 1,100 steps through `t=0.27500`
with zero crossings, peak logged density `1.001 ρ₀`, and a minimum
clearance of `+0.14631 Δx` at step 1.

| Substitution into Sun | Wall time | ms/step |
| --- | ---: | ---: |
| [Viscosity](../results/step13-decaying-wake/sun2017/causes/sun-generic-viscosity/comparison.json) | 79.9 s | 72.7 |
| [Density diffusion](../results/step13-decaying-wake/sun2017/causes/sun-generic-density-diffusion/comparison.json) | 74.6 s | 67.8 |
| [Both dissipative operators](../results/step13-decaying-wake/sun2017/causes/sun-generic-dissipation/comparison.json) | 75.0 s | 68.2 |

The forward substitutions start with generic δ-SPH on the Sun wall layout.
They stop at the first accepted step with a fluid centre inside the disc,
or after 850 steps (`t≈0.21250`). The matched baseline crossed at step 519.
The continuity control uses the stationary rigid wall velocity at both RHS
stages and in the time-centred drift. It retains the generic viscosity mirror
and prefactors, Fourtakas diffusion, Antuono pressure, Wendland C4, and
generic shifting. For the shifting control, the generic step uses Sun's
Eq. (7) displacement and its corresponding cap policy.

| Change from generic operators on the Sun wall | First crossing time | Minimum gap (`Δx`) | Wall time | ms/step |
| --- | ---: | ---: | ---: | ---: |
| [Sun wall sampling only](../results/step13-decaying-wake/sun2017/causes/operator-isolation/generic-sun-sampling/comparison.json) | 0.12975 | −0.00159 | 38.3 s | 73.8 |
| [Rigid-wall continuity](../results/step13-decaying-wake/sun2017/causes/operator-isolation/generic-sun-continuity/comparison.json) | None through 0.21250 | +0.14186 | 58.9 s | 69.3 |
| [Sun shifting](../results/step13-decaying-wake/sun2017/causes/operator-isolation/generic-sun-shift/comparison.json) | None through 0.21250 | +0.15181 | 60.9 s | 71.6 |
| [Sun viscosity and density diffusion](../results/step13-decaying-wake/sun2017/causes/operator-isolation/generic-sun-dissipation/comparison.json) | None through 0.21250 | +0.14186 | 68.7 s | 80.8 |
| [Pressure sum](../results/step13-decaying-wake/sun2017/causes/operator-isolation/generic-sun-pressure/comparison.json) | 0.07500 | −0.00128 | 23.2 s | 77.2 |
| [Wendland C2](../results/step13-decaying-wake/sun2017/causes/operator-isolation/generic-sun-kernel/comparison.json) | 0.11875 | −0.00152 | 35.0 s | 73.7 |
| [Pressure sum and Wendland C2](../results/step13-decaying-wake/sun2017/causes/operator-isolation/generic-sun-pressure-kernel/comparison.json) | 0.07325 | −0.00122 | 22.6 s | 77.0 |

Keeping the Sun wall layout, any one of rigid-wall continuity, Sun shifting,
or the Sun viscosity and density-diffusion pair contained the flow through
this window. The pressure sum advanced the failure substantially on this
background. Substituting Wendland C2 alongside it changed the onset by
another `0.00175`. The small negative gaps in the table are the gaps at
the stop step.

Rigid-wall continuity also contained the flow on the original Cartesian
wall with the generic kernel, pressure, viscosity, density diffusion, and
shifting. It reached `t=0.21250` with a minimum clearance of `+0.09080 Δx`
in `58.9 s` (`69.3 ms/step`). The original generic wake on that layout
first crossed at `t=0.04000`. On the frozen first-crossing state of the
generic run with Sun rings, the rigid wall velocity increased the entering
particle's continuity rate from `+4.21` to `+6.60`. On that same state,
changing the pressure form to the sum increased the inward normal pressure
acceleration from `3.57` to `9.02`.
[Cartesian rigid-wall continuity trace](../results/step13-decaying-wake/sun2017/causes/operator-isolation/generic-wall-sun-continuity/comparison.json)
· [Synchronized Cartesian close-up](../results/step13-decaying-wake/sun2017/causes/operator-isolation/cartesian-continuity-comparison.mp4)
· [First crossing comparison](../results/step13-decaying-wake/sun2017/causes/operator-isolation/first-wall-crossing.png)

The close-up compares matching saved steps on the original Cartesian wall,
using the same camera crop for both runs. Red markers identify fluid centres
inside the black disc contour. Regenerate it with
`scripts/compare_wake_closeups.py` and the two runs' frame directories.

The Cartesian rigid-wall continuity control was also given a target of
`t=2`, with the other operators still generic and the impulse off. It
stopped at the first accepted wall crossing, step 3,710 (`t≈0.92748`).
One fluid centre entered on the upper downstream shoulder. Its gap was
`−0.00272 Δx` before shifting and `−0.00154 Δx` at acceptance. Velocities
stayed finite through the stop and peak logged density was `1.007 ρ₀`.
The run took `249.9 s` (`67.3 ms/step`, including diagnostics and video).
This extends the startup result from step 850 to its actual containment
limit on this trajectory. Repeat with `generic-wall-sun-continuity
--steps 8000 --stop-at-crossing`. The close-up below plays the recorded
frames at 0.4× their original speed and holds the crossing frame.
[Longer Cartesian continuity trace](../results/step13-decaying-wake/sun2017/causes/continuity-to-t2/generic-wall-sun-continuity/comparison.json)
· [Close-up through first entry](../results/step13-decaying-wake/sun2017/causes/continuity-to-t2/cartesian-rigid-continuity-first-crossing.mp4)

### Cartesian wake continued after the first entry

The Cartesian wake with the English 2025 wall velocity split used the
generic pressure, viscosity, density diffusion, and shifting operators.
It kept `c₀=26`, `Δt=0.00025`, symplectic Euler with unfrozen dissipation,
the freely decaying initial flow, and the impulse off. The original
continuation received `SIGTERM` after the step 7,944 progress sample.
The repeat used the same exported solver settings, omitted the stage
profiler and neighbour-distribution diagnostics, and kept the signed-gap
check at every accepted step. The command for the trajectory is
`python scripts/compare_wake_operators.py generic-wall-sun-continuity
--steps 8000`.

The repeat completed 8,000 steps through `t=1.99990` with finite velocities.
The first entry repeated at step 3,710 (`t≈0.92748`). At most one centre
was inside at once, on 269 steps in total. The deepest entry was
`0.09127 Δx` at step 3,787. The first saved clear frame after the entry
episode was at step 3,981 (`t≈0.9952`). The remaining saved frames, including
step 8,000, show a clear disc. Peak logged fluid density was `1.007 ρ₀`.
The repeat took `199.3 s` (`24.9 ms/step` including the lighter diagnostics,
viewer and video export). The close-up slows the entry interval from
`t≈0.91` to `t≈1.01` and holds the final frame.
[Complete Cartesian continuity trace](../results/step13-decaying-wake/sun2017/causes/english-wall-velocity-to-t2-repeat/generic-wall-sun-continuity/comparison.json)
· [Close-up through t=2](../results/step13-decaying-wake/sun2017/causes/english-wall-velocity-to-t2-repeat/cartesian-english-wall-velocity-through-t2.mp4)

The direct recheck (`generic-rigid-continuity --steps 8000`) ran with the
original generic `deltaSPH` configuration. The diagnostic supplied zero
velocity on copies of the stationary wall rows passed to continuity at
both RHS stages and in the time-centred drift. The exported configuration
matched the original failing generic replay. All 8,000 steps completed.
The first crossing step, depth and penetration counts, final fluid volume
and kinetic energy ratios, and all 401 saved frames matched the earlier
Cartesian continuity control exactly. The recheck took `203.8 s`
(`25.5 ms/step`, including the lighter diagnostics, viewer and video).
[Direct generic recheck](../results/step13-decaying-wake/sun2017/causes/direct-generic-continuity-check/generic-rigid-continuity/comparison.json)

### Generic δ-SPH solver correction

The generic solver uses the physical sampled no-slip wall velocity in both
RHS continuity and the time-centred drift. Its existing mDBC reconstruction
supplies the separate viscous reference velocity. The standard Dirichlet
interface also applies prescribed wall velocities to that viscous reference
where the Dirichlet condition applies. The Sun preset keeps its own viscosity
reconstruction.

With the impulse off, the production wake completed 8,000 steps
(`t=1.9999007`, `c₀=26`, `Δt=0.00025`) with finite velocities.
The first entry was at step 3,710, at most one centre was inside at a time,
and the minimum signed gap was `−0.09127 Δx` at step 3,787.
There were 269 steps with a centre inside. The containment measurements,
final kinetic energy and fluid volume ratios, and all 401 frame files
matched the direct generic recheck exactly. With diagnostics and video,
the run took `200.4 s` (`25.1 ms/step`), compared with `203.8 s`
for the direct recheck.
[Production wake trace](../results/step13-decaying-wake/sun2017/causes/production-rigid-continuity-final/generic-symplectic/comparison.json)
· [Production wake video](../results/step13-decaying-wake/sun2017/causes/production-rigid-continuity-final/generic-symplectic/float32/cylinderWake_2026-12-05_14-51-20/output.mp4)

The 16-step CUDA comparison produced identical particle positions, velocities
and densities in eager execution and across one whole-step graph capture and
15 replays. In the 12-step registered cavity run (`3.24 s` including setup
and video), all 690 lid rows held the prescribed speed, the stationary walls
stayed at zero, and the initially stationary fluid reached a maximum speed
of `0.006988` with a lid speed of 1.
[CUDA graph comparison](../results/step13-decaying-wake/sun2017/causes/production-rigid-continuity/graph-smoke-prescribed-velocity/comparison.json)
· [Moving-lid check](../results/step13-decaying-wake/sun2017/causes/production-rigid-continuity/ldc-prescribed-velocity/comparison.json)

Run the corrected Cartesian case with
`python scripts/compare_wake_operators.py generic-symplectic --steps 8000`.
Historical controls that used the pre-correction generic baseline require
the solver revision on which they were measured. At that revision, use
`--steps 850 --stop-at-crossing` for the forward substitutions. The
driver uses the registered wake resolution and saves close-up video and
first-crossing budgets.
