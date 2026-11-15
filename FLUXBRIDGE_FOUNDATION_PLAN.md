# FluxBridge foundation repair and acceptance plan

The shared supporting implementation is not accepted. Repair it before adding
or porting more geometry operations. This priority supersedes the immediate
geometry continuation in `docs/plan-fluxbridge-analytic.md`; it does not authorize
native implementation, AD, old dispatch restoration or a second frontend.
The user explicitly requested this root-level plan. Raw measurements and
chronological development history remain in the external development archive.
Complete each step's original exit gate before advancing. Restricted consumer
slices do not accept their dependencies. This task closes F1 only; retain existing F4 consumers as regression tests.
Do not implement another foundation level as part of the F1 closeout.

## Binding execution rules

These rules cover construction/preparation that processes physical data, search,
updates, evaluation, field/material products, transposes, assembly and reductions.
They are not restricted to warmed kernels.

1. Never change floating precision implicitly. FP32 inputs, geometry, search,
   intermediates and outputs remain FP32; FP64 remains FP64. Reject mismatched
   inputs instead of casting. No paired floats, protected two-word arithmetic,
   `longdouble`, hidden FP64 accumulators or narrowed BVH proxies.
2. Never transfer material data from GPU to CPU in the canonical execution
   path. Forces, coefficient loads, reactions, per-query power, total energy,
   gradient loads and reconstruction-transpose results stay on the device.
3. Never use NumPy for numerical execution. Small shape/index metadata
   operations are acceptable; keep them on `.shape` and Python integers where
   possible. This exception covers no physical data arithmetic. Do not
   substitute SciPy, CPU Torch, array-compatibility shims, indirect host helpers
   or another CPU numerical library.
4. Never assemble numerical geometry, physical fields/material products, terms,
   derivative outputs or reductions on the CPU. Moving this work into a
   constructor, preparation helper or imported module does not exempt it.
5. Avoid device synchronization. No implicit `.numpy()`, `.cpu()`, `.item()`,
   scalar extraction, host validation/readback or device-wide synchronization
   inside the resident path. Required stream dependencies and device-local
   barriers are distinct from host/device synchronization and must be preserved.
   Status inspection is explicit and outside the action; it does not read back
   material data or make invalid device results usable.
6. Production integration and profile preparation are analytic. No quadrature,
   sampled integration, fitted profiles, numerical fallback, or brute-force
   special-function iteration. A catastrophic result is a rejected algorithm,
   not implemented coverage waiting for a tolerance change.
7. Preserve physical laws, units, PSD/domain/conditioning guards, periodic and
   frame semantics, discontinuous element fields and deterministic physical
   transposes. Missing laws must remain explicit; Hessians/Laplacians do not
   replace Morris/alpha no-slip closure or other distinct profiles.
8. Use the canonical FluxBridge geometry/request/field/material interface.
   Shape specialization is internal. No new facade, forwarding aliases,
   Scene bridge, old method selectors, native default/dispatch or AD work.
9. Reuse bounded buffers. Changed inputs must recompute current moments and
   weights; pointer reuse is not cache validity. Warmed actions allocate nothing,
   perform no host numerical work/readback and preserve buffer addresses.
10. Report millions of actual query–element interactions/s, FP32/FP64 and
    CPU/CUDA separately. Flag every rate below one million/s as suspicious.
    Small GPU batches establish latency, not throughput. Do not count scalar
    outputs, recurrence iterations or integration samples as interactions.
11. Minimize intermediate lifetimes; never retain hundreds of scalars per
    interaction in global scratch just in case or for a generic buffer layout.
    Compile only requested components and remove unused buffers/reductions.
    Prefer interaction-local state/registers or bounded tile workspace. Global
    retention requires an explicit consumer/lifetime and measured benefit;
    reusable allocation alone is not justification. Compare retention, registers
    and bounded recomputation at matched accuracy on FP32/FP64 CPU/CUDA. Measure
    complete action throughput, bytes per interaction, register use, occupancy,
    spills/local-memory traffic and launch cost where applicable. Local arrays
    do not guarantee register residency. Preserve guards/budgets; no long
    iterative evaluator may substitute for storage. Do not default to gigabytes
    of dedicated scratch; prefer lower storage at comparable or better measured
    performance. Small slowdowns are tradeoffs, not proof of a storage requirement.
12. Ground acceptance workloads and design changes in intended library use,
    existing contracts and measured requirements. Trace existing implementations
    before replacing their machinery. Invented extreme-scale stress cases do not
    establish new support requirements or justify precision changes, alternate
    coordinate systems or new infrastructure.

Static compiler generation of exact symbolic formulas and integer layouts is
separate from numerical assembly using geometry/query/material values. It must
not become a loophole for NumPy, host physical products or widened arithmetic.
A host loader may explicitly upload already typed input data without numerical
processing or dtype changes. CPU qualification means Warp CPU execution of the
same typed operations, not a NumPy substitute. Independent validation oracles
may use high precision/quadrature in separate tools; they are never runtime
imports, guards, profile builders or fallbacks.

## Observed canonical limitations

The executable [execution audit](scripts/bench/fluxbridge_execution_audit.py)
records source locations and exits nonzero. It is a list of verified source
findings, not proof that all dependency internals have been audited. Its current
scope is the canonical frontend and its reachable supporting implementations.

| Area | Actual current behavior | Required repair |
|---|---|---|
| Device selection | Geometry follows its typed input's device; fields/materials/search/evaluators require the same placement. Wrong device rejects before work. | F1 closed; never substitute CPU for a CUDA request. |
| Geometry | Host NumPy construction/tree removed. Typed triangle snapshots and guards prepare on device; other geometry constructors reject. | F1 closed; additional geometry preparation remains explicitly unsupported. |
| Query/support preparation | Host conversion/fingerprinting removed. `prepare_device` owns exact-type query/support snapshots. | F1 closed; moving-frame transforms remain F2. |
| Default search | Host adjacency removed; prepared typed particle search is required before a batch can be built. | No fallback; missing moving/periodic/3D search remains F2. |
| Device search | Host-prepared BVH removed. Typed triangles borrow the particle hash and consume sparse CSR. Typed Core producer is explicit; old host-input production is unaccepted. | Preserve device CSR; qualify additional F2 algorithms separately. |
| Moving adjacency | Promoting adjacency removed. Ordinary FP32/FP64 sparse snapshots and metadata validation are mandatory. | F1 closed; moving geometry is unsupported F2 work. |
| `prepare_device` | Requires matching typed sparse search and explicit capacities; dense host-geometry batch construction removed. | Existing fixed nonperiodic 2D only; no dense substitute. |
| Reverse adjacency | Existing typed sparse preparation generates stable reverse CSR on device; host sorting route removed. | Periodic candidates remain F2. |
| Field/material assembly | Host-input branches use CPU FP64; typed triangles now prepare P0–P3 bases/controls, degree-nine products, PSD checks and packing in selected-type Warp. | Finish F3 accuracy/cost qualification; remove remaining host execution from accepted consumers. |
| Material snapshots | Host dictionaries/compilation removed. Typed materials own independent device controls/products; explicit updates invalidate saved actions. | F1 closed; F3 numerical and F4 consumer gates remain separate. |
| Intermediate storage | Canonical affine P3 still reserves 472 scratch scalars/pair and computes unused 175-channel query reductions. The [measured prototypes](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-scratch-20261114/scratch-comparison.md) show no tested path requires full-batch primitive scratch; local storage loses 8.3%/5.8%/5.3% for CUDA FP32 degree-nine field/point P3/affine P3, while all other CUDA FP32 and all CUDA FP64 paths improve. | Prefer lower storage under rule 11; bounded workspace provides additional high-degree gains, not a correctness requirement. Remove dead reductions and measure remaining consumers. 440 study cells pass; differential jets now use measured bounded workspace. Existing material storage adoption/acceptance remains open; bare kernel Evaluator also still builds unused reverse CSR. |
| Physical input guards | Point/affine material and coefficient-transpose actions now check finite inputs and nonnegative finite mass/volume on device, with separate recoverable action status. | CPU/CUDA invalid/disjoint/empty/recovery/graph tests pass; extend guards with remaining F4 consumers. |
| Evaluation wrappers | Host `evaluate` preparation rejects. Material `apply` and field `transpose` still convert/upload/read back and remain unaccepted. | Reject/replace the five named F4 wrappers; host references outside runtime. |
| Total dissipation | Point/affine actions now reduce per-query power to a selected-type device scalar with a deterministic retained hierarchy (4113 scalars at one million queries). Host `apply` reads the scalar, without a CPU sum. | Independent integral/fsum, empty/invalid, retained-buffer and CPU/CUDA graph checks pass; host wrappers remain unaccepted. |
| Derivative assembly | Typed 2D triangles share a union of analytic moments, bounded workspace and device jet assembly. The old host branch cannot obtain a valid host field or prepare a batch. | Finish differential physical transposes under F4; preserve primal units. |
| Reconstruction transpose | Typed affine batches now compose a caller-supplied resident G^T with guarded device force addition, caller-owned output/status and no extra scratch. Older host-result overload remains NumPy. | Preserve the same G/G^T contract; reject/replace the host overload and qualify additional lifetimes. |
| Local response | Typed 2D branch has selected-type guards/scaled algebra, caller-owned outputs/status and strided material-integral views. Extra numerical branches target invented dt*D up to 1e60; no application requirement justifies them. Older host branch still converts/reads back. | Review unnecessary solver complexity when F4 resumes; reject/replace host branch. 3D remains unsupported. |
| Streaming | Old host chunks cannot pass removed host preparation; resident bounded streaming is unsupported. | Implement F4 device batches/reductions; no CPU aggregation fallback. |
| Metadata | Small shape/index calculations are allowed by the user's relaxation. Resident shape checks now use `.shape`/Python integers. | Keep numerical physical data out of metadata helpers. |
| Reductions | Reaction kernels loop serially over every query attached to one element/output; high-degree translation/contraction remains costly. Synthetic 65,536-repeat-query concentration gives FP32 P1 reaction errors 8.02e-5 (point), 7.97e-5 (affine), budget 1e-5, in both checkpoint and repair. | Preserve failed diagnostic; establish realistic occupancy before using it to dictate a replacement. Measure required deterministic reductions on representative distributed workloads. |
| Lifetimes | F1 defines immutable geometry, owned field/material snapshots, exact borrowed hash bindings, explicit updates, saved errors and device generations. | F1 closed; moving/periodic algorithms remain F2, without an implied update fallback. |
| Qualification | Kernel-only allocation/PTX checks did not inspect all preparation/wrapper/assembly paths. | Whole-path device/dtype/dependency/transfer checks, independently of kernel accuracy and timing. |

Explicit readback helpers currently exist. Their visibility is not permission to
invoke them inside an accepted consumer path. Zero counted allocations/readbacks
in a prepared action did not establish the no-NumPy or no-CPU-assembly contract.

## Measured cost and accuracy context

Pinned measured runtime SHA256:
`6ca9fc271fd716b0e467fe140438a8c5de8c4b64ef1d08e9ecd41d393314414c`.
That historical baseline used `8e03502` plus the preserved frontend cleanup;
current checkpoint/status is in HANDOFF.
See the actual [operator baseline table](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/operator-baseline-20261114/operator-baseline.md)
for errors, matched generic-control costs, wall/device timing, scaling, stages,
storage, source hashes and raw repetitions. These are component measurements;
no row establishes acceptance of the complete canonical backend.

| Prepared operator | CPU FP32 / FP64 M interactions/s | CUDA FP32 / FP64 M interactions/s | Limitation |
|---|---:|---:|---|
| Density | 2.559 / 2.294 | 2307.443 / 358.724 | Search/preparation excluded. |
| 17-output kernel bundle | 0.471 / 0.451 | 528.491 / 168.491 | CPU rate suspicious; not all consumer profiles. |
| P3 field, 10 outputs | 0.364 / 0.361 | 362.851 / 105.762 | CPU rate suspicious; host field preparation excluded. |
| Degree-nine field, 55 outputs | 0.023 / 0.023 | 20.824 / 5.543 | CPU rate suspicious; device moments/translation still dominate. |
| P3 point material | 0.021 / 0.022 | 18.959 / 5.255 | CPU rate suspicious; FP32 conditioning fails; no device total-energy assembly. |
| P3 affine material | 0.018 / 0.018 | 16.109 / 4.140 | Same issues; supplied reconstruction transpose not included. |
| Cone gradient | 4.180 / 3.839 | 5915.869 / 485.265 | Not Morris/alpha closure. |
| Support area | 3.278 / 3.011 | 2580.564 / 455.320 | Does not supply angular-wedge area. |

CPU: 2,048 interactions (cone/support: 32,768), wall medians. CUDA: 1,048,576
interactions for low-degree cases; 524,288 over 256 elements for degree-nine and
material actions, device-event medians. Hardware is Intel Core Ultra 9 285K /
RTX PRO 6000 Blackwell, Warp 1.17.0; shared desktop/LLM GPU, not exclusive timing.
Rates still increase at some largest measured sizes; no peak/plateau is claimed.
One-element concentration at 131,072 pairs falls to 1.214/0.817 M/s for point and
0.631/0.427 M/s for affine FP32/FP64; all sub-million rates remain suspicious.
Host search alone costs about 6.8–7.0 seconds for a million queries against one
triangle. Preparation-plus-action throughput is therefore nowhere near the
prepared CUDA rates. Full timing boundaries must remain visible.

- Independent frozen triangle moments/kernel gradients/Hessians pass finite
  C2/C4/C6/cubic fixtures through degree nine, budgets 1e-5 FP32 / 1e-10 FP64.
  This does not establish whole-pipeline FP32 compliance.
- Independent thin P3 point/affine cases have FP32 errors 1.606e-3 / 1.603e-3;
  rotated CUDA cases reach 1.463e-4 / 1.579e-4. They fail the unchanged budget.
  Measured FP64 stress errors reach 3.231e-12 and pass those finite references.
- Generic FP32 material controls also fail. Large distributed timed FP32
  current/control discrepancies reach 1.77e-2; agreement is not an oracle and
  those speed comparisons are not accuracy-qualified support.
- The rejected W^5 experiment took 6.092 seconds per interaction: 0.164/s,
  or 0.000000164 M/s, 6.092 million times slower than even 1 M/s. Expanded
  endpoints also produced catastrophic errors. It is removed; W^5 is missing.
- Earlier 28-output W6 tetrahedron prototypes reached 4862/2375 M/s in raw
  FP32 (canonical/mixed), but failed accuracy. Matched FP64 reached 122.7/64.6
  M/s. They excluded search/material assembly and used generated shared local
  recurrences. They are performance/design evidence, not accepted current paths.
- Small-batch endpoint sharing reduced many FP64 latencies but had credible
  CUDA device regressions: degree-nine FP32 +5.88%, density FP64 about +9.2%
  in the focused interleaved check. Do not claim uniform acceleration.

## What the retained native implementation actually does

This is source inspection, not new native execution/qualification. Native remains
outside the canonical frontend. No native port or AD work was performed.

| Native path | Real device work | Host processing / numerical-policy limitations |
|---|---|---|
| Generic analytic `native/general.py` | Generated C++/CUDA integration, field contractions and query reductions; CUDA input dispatch is explicit. | CPU NumPy geometry/query/plan preparation and readback wrappers. Generic analytic batches accept FP64 or paired FP32, not ordinary FP32. |
| Persistent `native/search.py` | Compiled CUDA count/filter/fill plus device scans; updates can stay resident when explicit checks are excluded. | CPU NumPy tree preparation; all positions/supports/search predicates are FP64. FP32 inputs copy into FP64 buffers. CUDA broadphase also uses FP32 proxy boxes. |
| Frozen `native/device_search.py` | Compiled device traversal/count/fill. | `prepare` reads CSR to CPU NumPy and performs synchronizing status/count checks. |
| Recent compact polygon | Selected-type C++/CUDA search/classification/integration/reduction; persistent update uses same-type device buffers. | Constructor is NumPy; shared `_loop` converts FP32→FP64 and computes orientation in `longdouble`. No whole-path compliance. |
| Fixed solid simplex | Compiled C++/CUDA moments and persistent device actions. | NumPy FP64 geometry preparation. FP32 defaults to `conditioning="protected"`, transformed into paired arithmetic with high/low geometry buffers. Eager pair validation uses device booleans on host. |
| Polynomial field | Compiled field evaluation/physical transpose. | Shared NumPy field/product packing; lazy transpose setup uses CPU reverse-CSR sorting. `differential` assembles returned derivatives with NumPy. |
| Point/affine material | Actual `material.cu` / `affine.cu` kernels compute force, gradient loads, reactions and per-query power. | Same shared CPU material model and CPU reverse adjacency; `apply` reads outputs back and sums energy on host. Reaction reductions have the same serial per-output loop. |
| Local response | `torch.linalg.inv`/matmul execute on the tensor device. CUDA Torch is real GPU work, not intrinsically a CPU fallback. | NumPy PSD/input preprocessing and final `.cpu().numpy()` return; not a resident consumer action. |
| Historical tet preparation | Some profile/field contraction kernels execute on CUDA. | Numerical quadrature, host sample preparation/convergence decisions/readbacks; even `preparation="device"` uses FP64 panel data and scalar readbacks. Forbidden; some selectors refer to intentionally removed modules. |
| Rigid-frame primal | Native C++/CUDA or explicitly selected device Torch tensor operations. | This narrow resident action does not qualify search, physical assembly or the wider backend. Existing AD is deferred evidence, not authorization to extend it. |

Concrete sources:
[native search buffers/update](src/warpSPHBoundaries/native/search.py:58),
[compiled search](src/warpSPHBoundaries/native/csrc/search.cu:7),
[native material action](src/warpSPHBoundaries/native/material.py:66),
[compiled material](src/warpSPHBoundaries/native/csrc/material.cu:6),
[material host return](src/warpSPHBoundaries/native/material.py:179),
[polygon preparation](src/warpSPHBoundaries/native/polygon.py:19),
[wider polygon construction](src/warpSPHBoundaries/fluxbridge/polygon_plan.py:4),
[paired default](src/warpSPHBoundaries/native/solid.py:17),
[paired transformation](src/warpSPHBoundaries/fluxbridge/solid_plan.py:24),
[historical quadrature preparation](src/warpSPHBoundaries/native/tet_preparation.py:57).
Do not repair/import missing historical routes, copy numerical policies, or switch
canonical dispatch to native to bypass these failures.

## Repair sequence and gates

| Step | Concrete implementation | Exit gate | Current status |
|---|---|---|---|
| F0 — expose failures | Preserve source/receipts, record every execution limitation and rule, retract whole-path qualification and publish actual operator tables. | Reproducible failing audit and directly readable baseline; no missing/failed cell reported as support. | Exposure delivered; re-audit after F1 retains five named F4 host wrappers, and reports unsupported execution separately. |
| F1 — typed ownership | Extend canonical shared data structures to own selected-type device geometry, queries, supports, material fields and status. Validate dtype/device/shape without copies or scalar extraction. Define explicit same-type upload/snapshot/update lifetimes. | Wrong dtype/device rejects before work; no hidden cast; no host numerical package in construction or resident preparation. | Closed: 139 CPU/CUDA FP32/FP64 ownership/type/lifetime tests pass, including Torch borrowing, graph replay and explicit cross-stream events; 63 constructor/update source checks pass. Host constructors/BVH/promotion are removed; unsupported geometry rejects. See docs/fluxbridge-ownership.md for exact input, snapshot and update contracts. |
| F2 — device preparation/search | Build geometry predicates/bounds/conditioning and selected-type search/count/scan/fill, periodic candidates and reverse CSR on device. Accept explicit capacity, gate overflow, reuse arrays and keep live counts on device. Replace host all-pair candidate construction. | Changing queries/supports/poses rebuilds correct candidates without host data, promotions or stale outputs; FP32/FP64 geometry/search instruction audits pass. | Typed Core producer + sparse forward/reverse CSR tested on CPU/CUDA; nonperiodic fixed 2D only. Moving geometry/frames, periodic images and typed 3D remain open. |
| F3 — device fields/materials | Generate physical basis transforms, coefficient products, PSD validation, packing and material snapshots/updates on device; host compiler emits only exact symbolic formulas/index schedules. | P0–P3 controls/products through degree nine, discontinuous fields and selected-type guards work without NumPy/CPU assembly or dtype conversion. | Implemented through degree nine with retained updates; strict P3 FP32 pointwise products fail 1.31e-5 against 1e-5 on CPU/CUDA. |
| F4 — complete device consumers | Assemble differential outputs, physical transposes, local response, element/body reactions, total energy and supplied reconstruction-transpose loads on device. Rework canonical host wrappers to device contracts or reject unsupported execution. Replace host streaming aggregation with bounded reusable device assembly. | Full consumer returns device outputs with correct units/force/work/torque, no material readback, host numerical operations, per-query host dispatch or implicit synchronization. | Device dissipation/guards, bounded differential outputs, 2D response, supplied reconstruction transpose and bounded body force/torque reduction implemented. P0 torque unsupported; synthetic origin-centred torque diagnostics fail ~2e-5 against 1e-5, without defining a general workload gate. Differential-bundle transpose, streaming and host-wrapper replacement remain. |
| F5 — cost and stability | Share finite primitive/weight work; remove unused buffers/reductions, shorten lifetimes and compare register-local state, bounded tiles and bounded recomputation before retaining global intermediates. Remove translation/reduction hotspots. | Matched accuracy/workload CPU/CUDA FP32/FP64 scaling and stage/launch/storage/preparation costs, including register/occupancy/spill evidence where applicable; every sub-million rate investigated. No long iterative evaluator accepted. | Scratch comparison complete; bounded/coalesced differential workspace adopted (8 MiB CPU / 128 MiB CUDA ceilings), material storage adoption pending. Unused affine reduction, CPU/high-degree cost and FP32 conditioning/reaction failures remain. |
| F6 — whole-path acceptance | Exercise constructor/preparation/update/action/assembly with numerical host libraries and data readback/casting blocked. Audit generated kernels and call paths; validate changed inputs and failure status. | Both dtypes and CPU/CUDA pass independent numerical/physical/lifecycle tests and complete execution rules. Missing hardware/cells remain explicit, not substituted. | Tested resident slices only; full consumer/streaming/moving/periodic and allocator-peak gates remain open. CUDA is available outside the sandbox. |

Checkpoint `7e34e3c` preserves the complete pre-repair state, including the
frontend cleanup and intentional legacy moves.

F1 is closed; F2 remains partial. Uncommitted F2 extensions include typed 3D and
periodic search. The artificial period-1e6/support-.225 probe is withdrawn as an
acceptance blocker: no intended workload justified that requirement or the
proposed redesign. The additional design audit in HANDOFF identifies extreme
local-response/PSD ranges, oversized periodic support and synthetic body/reaction
fixtures that must not create new requirements. Recorded failures stay visible.
The thin 33:1, approximately 169-degree triangle is a mesh-conditioning diagnostic,
not a demand for unconditional accuracy on anisotropic meshes. Scope qualification
to a justified mesh-quality domain; do not invent a new aspect-ratio cutoff or
mark the failed diagnostic as accepted support. Small/rotated shape-regular
elements and ordinary P3 failures remain separate from this issue.
The per-element rigid updater is not acceptance
of Scene's body-local frame architecture. Reuse Core's existing periodic math
and Scene's pose/geometry ownership before accepting these extensions; the
unused alternative periodic helper has been removed from runtime.
Typed triangle geometry prepares owned selected-type
vertices, orientation, facets, bounds, basis origins and guards on the device.
Packed polynomial snapshots, basis/control transforms, degree-nine products,
PSD validation and point/affine material packing now use selected-type device
buffers. Compiled control updates rebuild retained products without allocation
or readback. F3 is unqualified: direct P3 FP32 pointwise product error is 1.31e-5
against 1e-5, and expensive CPU/high-degree execution remains F5 work.

Search now **reuses the existing Core compact particle hash**, not a new BVH.
Borrowed device views plus whole-element support-expanded cell tasks feed
preallocated forward/stable reverse CSR. Current-query/grid consistency, overflow
and domain status gate all results. Warmed consumer updates/actions perform no
physical host work, readback or allocation. Nonperiodic fixed-frame/fixed-geometry
reuse is tested; periodic images and moving geometry are still missing.
Core's fixed-slot factory now specializes typed Warp parameters: device grid
preparation, stable particle/cell sorting and hash publication use retained
scratch and no host numerical processing. Producer failure status gates consumer
outputs. The old host/Torch-input producer remains unaccepted; typed periodic/3D
production and moving frames are unsupported. Material failures gate outputs
separately from search; valid controls recover without rebuilding adjacency.

The [typed-producer table](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-typed-producer-20261114/typed-producer.md)
and earlier [particle-hash table](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-particle-hash-20261114/particle-hash.md)
and `scripts/bench/fluxbridge_particle_hash.py` separate actual Core producer,
resident search, action, stage, launch and storage costs, with independent area
checks and CPU/CUDA FP32/FP64 scaling. Tests live in
`tests/fluxbridge/test_resident_search.py`; FP32 emitted-code coverage includes
typed geometry, hash traversal and integer scan/reverse sorting.

The earlier [dense-buffer comparison](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-buffers-20261114/foundation-comparison.md)
remains a separately pinned baseline. Its large FP32 material reaction failures
are unchanged. F4 guards, device dissipation, differential and local response exist;
F4 continuation is suspended; this closeout makes no F2–F6 implementation change;
preserve older host-branch violations in the audit until repaired.
No geometry-term port, native implementation or AD work was started.

The [typed-material baseline](../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-a01-20261114-01a1da4e/foundation-material-20261114/typed-material.md)
records full point/affine outputs, independent control/area checks, CPU/CUDA
scaling and source-pinned stages/updates/storage. Strict tests retain two failing
P3 FP32 pointwise cells; 303 tests pass. F3 coverage does not close its gate.

F0 evidence is present and F1 is closed. F2–F6 remain open. The failing source
audit is an initial inventory, not a passing runtime enforcement test. Fixing
only its listed text anchors or moving calls into helpers does not pass F6.
Implement these steps in supporting code before continuing geometry operations;
do not replace one hidden CPU dependency with another.

Required F6 evidence (in addition to the binding rules):

- Block host numerical packages, GPU extraction, casts and implicit sync across
  complete call paths; inspect generated FP32/FP64 geometry/search/assembly code.
- Check changed inputs, poisoned buffers, empty rows, graph replay, stream order,
  stale state, invalid data, capacity overflow, periodic and moving geometry.
- Bound preparation/storage and measure allocator peak; warmed actions allocate
  nothing. Current receipts do not establish full peak memory or streaming.
- For intermediate-storage choices, compare retention/registers/recomputation;
  report bytes per interaction and register/occupancy/spill evidence as well as
  complete throughput. The present full-batch primitive scratch fails rule 11.
- Preserve independent 1e-5/1e-10 budgets, oracle refinement, units and existing
  domains. Thin/rotated material failures stay failures, never expected support.
- Benchmark low/high degrees, all material outputs, distributed/concentrated
  elements, varying supports/empty rows, complete assembly and large GPU scaling.
  Report stages, full costs, unresolved non-plateaus and hardware contention.

## Deferred coverage, explicitly still missing

W^5 tensile integrals; angular-wedge support area; Morris/alpha no-slip moments
and moving-frame contractions; canonical contact/body/load/state; broad moving
and periodic geometry/body state; P0 torque moments and representative body-load
qualification; stable FP32 P3 applications; full all-kernel performance and conditioning
surveys; accepted analytic implicit discs/cylinders; qualification of the other
geometries. Older 3D expected failures and native receipts remain deferred failures,
not support. No complete downstream scheme comparison or solver parity is claimed.

After F6, resume the Warp primal coverage sweep and compare required complete
scheme bundles before isolated term tuning. Geometry order remains triangle
areas → polygon boundaries → discs → tetrahedra → triangle skins → cylinders.
Advance to polygons only after the triangle milestone's gates pass. Requested
kernel gradients/Hessians and physical field/material transposes remain primals.
The later native primal sweep, then VJP, then JVP remain separate and deferred.
