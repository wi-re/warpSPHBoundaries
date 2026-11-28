# ACSPH external Michel shifting

Package 2 is closed in the domain below. The [continuation plan](../parked/plan-fluxbridge-acsph.md) retains packages
3–12. This contract covers fixed, nonperiodic C2 rectangles, ordinary FP32/FP64,
the existing nearest-feature free/no-slip reflection, and external shifting.
Moving-wall inputs, general polygons and other kernels retain their named later
packages. There are no sampled wall particles or numerical integration fallbacks.

## Terms and units

Let `G_b = integral_solid partial_b W`,
`M_ab = integral_solid z_a partial_b W`, and
`Q_b = integral_solid partial_b(W^5)`, with `z = y - x_i`.
The wall's volume-weighted tensile gradient is

`S_wall = mu * rho0/rhoi * (G + R Q/(5 W0^4))`.

The factor five follows from `grad(W^5) = 5 W^4 grad(W)`. `W0` uses the fluid
operator's reference spacing `sqrt(m/rho0)/1.897367`, not the nominal spacing.
`S` has units of inverse length. The interior coefficient is
`beta = (h/sqrt(m/rho0))^3`; its free-surface decay precedes the norm clamp.
Michel's result is a velocity, so the returned displacement multiplies it by the
real step's `dt`. The outer velocity-fraction cap uses the relative `U_char`,
including its wall part, rather than absolute fluid speed. The spacing clamp
also stays in the selected precision.

The raw fluid operator declares and binds its scalar controls as Core's
`scalar_t`. Plain Python floats otherwise infer an FP32 argument in Warp's
generic launch ABI, even with FP64 particle arrays. The independent raw-gradient
regression checks this before the norm clamp can normalize away the error.

## Characteristic velocity is a maximum

The ghost velocity is constant over the wall continuum for each query, following
the existing MG law: choose the nearest directed rectangle feature, with the
lowest edge index on exact ties. Free slip gives
`r = ughost - ui = -2 (ui.n) n`; no slip gives `r = -2 ui`. These are wall-rest
frame velocities. This shares MG's feature convention; it does not reuse the
retired provider's averaged integral normal.

For each inward-facing wall plane, let `d` be its signed distance and let
`a = d/h`. Its solid cap admits directions `n.e <= -a`. For `0 < a < 1`, define
`c = abs(r.n)/|r|` and `t = abs(r cross n)/|r|`. The maximum projected speed is

- `|r|` if `c >= a`;
- `|r| * (a*c + sqrt((1-a)*(1+a))*t)` otherwise.

It is zero for `d >= h` or zero relative velocity, and `|r|` for `d <= 0`.
The exterior rectangle is the union of its four solid half-planes; take their
maximum. Tangency alone contributes no positive solid support. This is a finite
four-cap calculation, with no direction samples, angle schedule or stored
per-edge results. Ordinary moments cannot replace it.

## Remap and history

The shared fluid difference-gradient operator supplies the particle terms. At
the same **unshifted accepted state**, the wall adds

`delta_p_wall = mu*rho0/rhoi * (M^T (rho0*g)).delta_x`,

`delta_v_wall = mu*rho0/rhoi * r * (G.delta_x)`.

Velocity uses the full component-by-coordinate gradient, including mixed
components. These corrections have pressure/velocity units. Constant fields
compatible with the boundary continuation are preserved; a constant pressure
with nonzero imposed hydrostatic gradient is not that boundary condition.
Density stays at the ACSPH model's prescribed value. Finalization remaps pressure
and velocity before moving coordinates, then applies the existing BDF shift
correction and rolls history. Multiple shift iterations refresh the remap's
neighbor list at the original accepted coordinates.

## Requested storage and execution

- The existing 9-component AC momentum bundle gains two W^5 gradients: 11
  components, or 14 with active surface detection. Unshifted requests stay at
  9/12. Analytic workspace remains zero.
- The raw wall gradient reuses the acceleration output after the accepted
  pseudo-time solve; wall `U_char` reuses the dead pressure-rate output. The live
  scalar smoothing output remains separate. No additional wall output pack is
  allocated for shifting.
- External shifting rebuilds its physical particle neighbor list from the same
  typed Core hash used by the wall search. Core's existing count/collect support
  predicate and integer scan are reused. The list stores J indices, row counts
  and offsets; it omits unused COO row indices. Its first capacity comes from
  the supplied solver list; subsequent actions reuse the buffers. It does not
  overwrite the solver's frozen adjacency. Capacity overflow, stale positions
  or supports, and changed domain controls fail closed through device status
  and poisoned operator outputs. `residentOwner.check()` is explicit readback.
- The new typed Core list currently requires self queries and int32 particle
  IDs. It is a Warp primal path. This does not qualify native or AD execution.
- Wall analytic actions and changed-query updates pass the allocation-free
  resident guard. The complete application shift still creates ordinary Torch
  proposal/transport tensors. Reusable whole-iteration allocation and graph
  execution remain package 12; no whole-solver F6 acceptance is claimed here.

## Qualification status

Independent checks cover cap extrema, tensile gradients, pressure/vector remap,
surface projection, dt scaling, compatible constants, changed inputs and BDF
ordering on CPU/CUDA in both types. Core neighbor-list checks independently
cover sets, periodic seams, stale inputs/domain, overflow and empty input.
The raw FP64 fluid-gradient repair reduces scaled error from `2.01e-9` to
`1.36e-16`, against the unchanged `1e-10` budget.

All eight real simulations pass: CPU FP32/FP64 run 600 steps (0.3 s), CUDA
FP32/FP64 run 2,000 steps (1 s), each for dam break and hydrostatic full-width
column. Every solve meets `epsilon_v <= -6` with the explicit 400 cap. Startup
maxima are 276 iterations for the CUDA dam and 320 for the column. Recorded
continuous crossing is zero in these runs; that does not qualify the separate
bounce/cavitation policies or guarantee containment for every flow.
The input-lifetime cleanup preserves x/v/p/rho/m bitwise in paired 100-step
runs in both types. Source manifests distinguish each measured implementation.

### Complete proposals and wall actions

All rates are **million unique interactions/s**. CPU uses N=32,768; CUDA uses
N=1,048,576 after a 65,536/262,144/1,048,576 scaling sweep. The fluid workload is
a growing regular full tank, h=0.5, dx=0.125, rho=2, with linear pressure/velocity.
It counts strict in-support nonself fluid pairs plus live wall candidates once
across all passes (46,006,380 at the largest size). The wall workload repeats 32
independent near-wall queries and counts four visited wall features/query; it
has no particle-particle search. Compare each workload across precision/device,
not against the other workload's different operator count.

| Device/type | Proposal ms | Proposal M/s | Max scaled error across sweep | Retained MiB | Complete wall action M/s |
|---|---:|---:|---:|---:|---:|
| cpu/float32 | 597.380 | 2.373 | 6.207e-07 | 33.028 | 1.018 |
| cpu/float64 | 520.255 | 2.724 | 1.107e-15 | 49.530 | 0.745 |
| cuda/float32 | 19.528 | 2355.973 | 1.189e-06 | 1055.443 | 489.529 |
| cuda/float64 | 127.621 | 360.492 | 5.225e-15 | 1583.445 | 23.593 |

The proposal includes a complete query/hash/CSR/moment refresh, surface
classification/projection, Michel displacement and full Taylor transport. It
excludes physical time integration and BDF-history roll. The wall action includes
the 14-component analytic producer and tensile/max/remap contractions. Oracle
work, explicit readback and event synchronization are outside measured actions.

| Wall operator, M interactions/s | CPU FP32 | CPU FP64 | CUDA FP32 | CUDA FP64 |
|---|---:|---:|---:|---:|
| Moments + fused translation | 0.417 | 0.316 | 206.449 | 9.703 |
| Tensile contraction | 235.471 | 185.331 | 35736.911 | 13083.047 |
| Characteristic maximum | 84.913 | 75.908 | 63534.655 | 5074.409 |
| Taylor correction kernel | 123.390 | 106.552 | 57512.947 | 11678.874 |

Moment and tensile rates count live moment interactions; maximum/Taylor count
four visited features/query. Submillion CPU moment/FP64-wall rates are flagged
as slow: scalar Warp analytic production dominates. CPU tuning stays deferred
to native multicore. CUDA's complete FP64/FP32 ratio is about 6.54, and dense
wall production is about 20.8; this mixed pipeline is not a pure scalar-compute
benchmark. Retain the GPU's stated 1/64 scalar FP64 peak reference.

At one million fluid queries, the physical CSR plus integer scan retains
348.063 MiB in either type. Pair moment results retain 224/448 MiB and query
moments 56/112 MiB in FP32/FP64. No analytic workspace or extra wall output pack
is added. Total retained 1,055.443/1,583.445 MiB includes hash/search, physical
inputs/results and the CSR. Native/Warp warmed allocations are zero; ordinary
Torch proposal/transport temporaries remain visible in the archive's allocator
peak table and belong to package 12.

The actual producer uses 212/214 registers/thread and 1 KiB shared memory;
CUPTI's launch occupancy estimate is 17% in both types. The audit build reports
zero stack/spills. Maximum/Taylor/tensile kernels use 44/48/38 FP32 and 78/54/50
FP64 registers. Estimated occupancy is not executed occupancy; executed local
traffic/hardware occupancy counters remain unavailable. Full launch counts,
component storage, preparation, refresh, reductions and scaling are in the
[readable measurement archive](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-ac-michel-20261120/README.md).

The precision audit follows every function reachable from forward entries,
including derivative helpers used as primals. It retains unreachable backward
casts as unqualified AD evidence. Double `exp` also inspects its high word using
bit moves and predicate-only FP32 instructions; it does not round the physical
double value. Exact instruction provenance and negative audit tests are retained;
see [NVIDIA's bit-move semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-mov).
No arithmetic budget or runtime precision rule is relaxed.
