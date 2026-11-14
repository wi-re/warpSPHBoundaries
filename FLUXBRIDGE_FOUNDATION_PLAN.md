# FluxBridge foundation repair and acceptance plan

The shared supporting implementation is not accepted. Repair it before adding
or porting more geometry operations. This priority supersedes the immediate
geometry continuation in `docs/plan-fluxbridge-analytic.md`; it does not authorize
native implementation, AD, old dispatch restoration or a second frontend.
The user explicitly requested this root-level plan. Raw measurements and
chronological development history remain in the external development archive.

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
3. Never use NumPy in the accepted implementation, including ostensibly harmless
   shape helpers. Do not substitute SciPy, CPU Torch, array-compatibility shims,
   indirect host helpers or another CPU numerical library.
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
| Device selection | Constructors default to `device="cpu"`; Warp does not imply CUDA. | Require/validate execution placement and report it. Never route a CUDA request to CPU. |
| Geometry | `geometry.py` constructs FP64 NumPy vertices/facets/bounds, orientation, condition estimates and a Python tree. | Typed device geometry preparation and status guards; preserve exact topology semantics. |
| Query/support preparation | `queries_and_supports` converts inputs to NumPy FP64. Local frames, fingerprints and domain checks operate on host arrays. | Accept selected-type device inputs; validate and transform on device without staging through CPU. |
| Default search | `adjacency` loops over queries in Python, traverses host bounds, enumerates periodic images and builds/sorts host CSR. | Reusable device search/count/scan/fill with typed predicates and bounded storage. |
| Device search | `DeviceSearch.prepare` uses FP64 geometric filtering and reads offsets, pairs and shifts back into host `Adjacency`. | Consume device CSR directly; no host roundtrip or narrower proxy type. |
| Moving adjacency | `DeviceAdjacency(precision="float32")` copies FP32 inputs into FP64 positions/supports and searches in FP64. | True selected-type storage/arithmetic; mismatches reject before work. |
| `prepare_device` | Builds exhaustive query × element candidates using NumPy/host adjacency; does not read live inputs back, but preparation is not device-only. | Device preparation; do not use all-pairs storage as the production substitute for search. |
| Reverse adjacency | `FieldBatch.__init__` sorts/scans element indices with NumPy before upload. | Device deterministic reverse CSR and reusable capacity. |
| Field/material assembly | `PolynomialField`, material products, basis expansion, PSD checks and packing run on CPU, generally in FP64; coefficients are then cast/uploaded. | Device basis transforms, products, validation and packing in the selected type. |
| Material snapshots | Compilation copies host polynomial/coefficient dictionaries and control arrays. | Explicit owned device snapshots and same-layout updates; no CPU material staging. |
| Evaluation wrappers | `evaluate`, material `apply` and field `transpose` prepare/convert/upload inputs and read results back. | Canonical device inputs/outputs or explicit unsupported errors; host references outside runtime. |
| Total dissipation | Device action produces per-query power; `apply` reads it back and sums on CPU. | Selected-type deterministic device total-energy reduction. |
| Derivative assembly | `differential` runs separate batches, reads each back, and uses NumPy to assemble gradients/Hessians/divergence/curl/Laplacian. | Union of analytic requests; shared device moments/weights and device assembly. These remain primal quantities. |
| Reconstruction transpose | `pullback_gradient` expects NumPy callback output and combines host force arrays. | Device callable/buffer contract and device physical load accumulation. |
| Local response | CPU FP64 PSD/eigenvalue validation and input conversion, allocation/upload, device inverse, then readback. | Device guards, reused typed inputs/outputs and device local response. |
| Streaming | Default chunks of 32 repeatedly prepare/allocate/read back; material reactions and energy aggregate on CPU in FP64, including FP32 runs. | Resident bounded device batches and device reductions; no precision substitution or CPU chunk assembly. |
| Warmed metadata | Material `apply_device` and `transpose_device` still call `np.prod` for shapes. | Remove NumPy from the complete invocation graph, including metadata. |
| Reductions | Reaction kernels loop serially over every query attached to one element/output; high-degree translation/contraction remains costly. | Deterministic bounded device reductions; measure both concentrated and distributed interactions. |
| Lifetimes | Selected-type updates only cover fixed complete nonperiodic triangle candidates; sparse moving search, periodic candidates and geometry/material changes do not have a complete resident lifetime. | Explicit device rebuild/update/invalidation contracts, overflow status, stale-state rejection and graph replay. |
| Qualification | Kernel-only allocation/PTX checks did not inspect all preparation/wrapper/assembly paths. | Whole-path device/dtype/dependency/transfer checks, independently of kernel accuracy and timing. |

Explicit readback helpers currently exist. Their visibility is not permission to
invoke them inside an accepted consumer path. Zero counted allocations/readbacks
in a prepared action did not establish the no-NumPy or no-CPU-assembly contract.

## Measured cost and accuracy context

Pinned measured runtime SHA256:
`6ca9fc271fd716b0e467fe140438a8c5de8c4b64ef1d08e9ecd41d393314414c`.
HEAD is `8e03502` plus the preserved dirty frontend cleanup and recorded edits.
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

| Step | Concrete implementation | Exit gate |
|---|---|---|
| F0 — expose failures | Preserve source/receipts, record every execution limitation and rule, retract whole-path qualification and publish actual operator tables. | Reproducible failing audit and directly readable baseline; no missing/failed cell reported as support. |
| F1 — typed ownership | Extend canonical shared data structures to own selected-type device geometry, queries, supports, material fields and status. Validate dtype/device/shape without copies or scalar extraction. Define explicit same-type upload/snapshot/update lifetimes. | Wrong dtype/device rejects before work; no hidden cast; no host numerical package in construction or resident preparation. |
| F2 — device preparation/search | Build geometry predicates/bounds/conditioning and selected-type search/count/scan/fill, periodic candidates and reverse CSR on device. Accept explicit capacity, gate overflow, reuse arrays and keep live counts on device. Replace host all-pair candidate construction. | Changing queries/supports/poses rebuilds correct candidates without host data, promotions or stale outputs; FP32/FP64 geometry/search instruction audits pass. |
| F3 — device fields/materials | Generate physical basis transforms, coefficient products, PSD validation, packing and material snapshots/updates on device; host compiler emits only exact symbolic formulas/index schedules. | P0–P3 controls/products through degree nine, discontinuous fields and selected-type guards work without NumPy/CPU assembly or dtype conversion. |
| F4 — complete device consumers | Assemble differential outputs, physical transposes, local response, element/body reactions, total energy and supplied reconstruction-transpose loads on device. Rework canonical host wrappers to device contracts or reject unsupported execution. Replace host streaming aggregation with bounded reusable device assembly. | Full consumer returns device outputs with correct units/force/work/torque, no material readback, host numerical operations, per-query host dispatch or implicit synchronization. |
| F5 — cost and stability | Preserve once-per-interaction primitives/weights; share finite endpoint work, remove repeated per-output translation and serial reduction hotspots, bound high-degree storage. | Matched accuracy/workload large-batch scaling, separate stage/launch/storage/preparation costs; every sub-million rate investigated, regressions visible. No long iterative integral evaluator accepted. |
| F6 — whole-path acceptance | Exercise constructor/preparation/update/action/assembly with numerical host libraries and data readback/casting blocked. Audit generated kernels and call paths; validate changed inputs and failure status. | Both dtypes and CPU/CUDA pass independent numerical/physical/lifecycle tests and complete execution rules. Missing hardware/cells remain explicit, not substituted. |

F0 documentation/evidence is present. F1–F6 are unresolved. The failing source
audit is an initial inventory, not a passing runtime enforcement test. Fixing
only its listed text anchors or moving calls into helpers does not pass F6.
Implement these steps in supporting code before continuing geometry operations;
do not replace one hidden CPU dependency with another.

Required F6 evidence:

- Run with NumPy/SciPy/CPU numerical shims blocked across the entire consumer
  call path. Inspect indirect helpers, not just the top-level module.
- Fail on GPU data extraction and floating dtype conversion; inspect FP32
  geometry, search, preparation, integration, contraction, assembly and reduction
  code for FP64/paired instructions. Check FP64 for narrower numerical proxies.
- Block implicit synchronizations and exercise CUDA graph replay, correct stream
  ordering, changed queries/supports/coefficients, poisoned buffers, empty rows,
  periodic images, stale snapshots, invalid inputs and capacity overflow.
- Verify device allocations in preparation are bounded; warmed updates/actions
  allocate nothing and reuse addresses. Report owned arrays, scratch, static
  storage and measured allocator peak separately. Current receipts do not
  establish peak memory or complete resident streaming.
- Preserve independent 1e-5/1e-10 budgets, oracle refinement evidence and physical
  units. Thin/rotated P3 failures remain failures. No expected-failure acceptance,
  silent promotion, domain shrinkage or fallback introduced to obtain a pass.
- Benchmark low/high-degree fields, all material outputs, concentrated/distributed
  elements, changing inputs, varied density/empty rows and support/element
  ratios. Use large enough GPU batches to establish throughput scaling; report
  unresolved non-plateaus and hardware contention. Include preparation/search,
  update+action and full assembly as well as prepared-action timings.

## Deferred coverage, explicitly still missing

W^5 tensile integrals; angular-wedge support area; Morris/alpha no-slip moments
and moving-frame contractions; canonical contact/body/load/state; broad moving
and periodic geometry lifetimes; complete device energy/reconstruction-transpose
assembly; stable FP32 P3 applications; full all-kernel performance and conditioning
surveys; accepted analytic implicit discs/cylinders; qualification of the other
geometries. Older 3D expected failures and native receipts remain deferred failures,
not support. No complete downstream scheme comparison or solver parity is claimed.

After F6, resume the Warp primal coverage sweep and compare required complete
scheme bundles before isolated term tuning. Geometry order remains triangle
areas → polygon boundaries → discs → tetrahedra → triangle skins → cylinders.
Advance to polygons only after the triangle milestone's gates pass. Requested
kernel gradients/Hessians and physical field/material transposes remain primals.
The later native primal sweep, then VJP, then JVP remain separate and deferred.
