# FluxBridge foundation repair and acceptance plan

Repair shared execution before adding geometry operations. F1–F4 are closed in
their published input domains; F5 and F6 are closed for current 2D triangle
consumers. Warp primals only: no native port, AD, old bridge,
competing facade or geometry continuation is authorized by these repairs.

This file contains rules, acceptance gates and current scope. The readable
[current operator baseline](../docs/fluxbridge-cost-stability.md) contains costs,
errors and storage choices. Exact sources, rejected experiments and detailed
measurements belong in the
[external F5 archive](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-f5-acceptance-20261118/README.md).
Earlier plan/history is preserved there and in Git, rather than appended here.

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

## F5 completion order and finite inventory

1. Preserve the passing FP32 material matrix, finite residual/truncation
   certificate and physical guards. A truncation bound is not a total
   floating-point error proof.
2. Check current raw moments, polynomial values/cached transposes,
   differential forward/standalone/joint actions, all four material profiles
   and outputs, compact A/b/local response, supplied reconstruction/body loads,
   streams and the practical eight-triangle wall distribution. Fix actual
   failures before timing; do not add invented scale/extreme-range requirements.
3. Compare retained and bounded storage on identical inputs/accuracy. Keep
   requested outputs distinct from analytic workspace and optional caches.
4. Make one consolidated FP64 numerical/cost pass after FP32 repairs. Interpret
   arithmetic-bound cost against this GPU's 1/64 FP64/FP32 scalar peak. Report
   CPU separately; the user defers Warp CPU optimization to native multicore.
5. Reconcile each cell into the baseline, report missing hardware evidence,
   then close F5 only if no required cell remains failed or unmeasured. Hardware
   counter denial is an explicit measurement limit; allocator peak belongs to F6.

Small-batch launch/ownership tuning is deferred by user direction. Cached
contraction rates exclude integration and must not be represented as complete
throughput. Saturated CUDA references require the large-batch scaling sweep.
The particle hash's fixture domain must contain its queries: growing the
geometry while retaining a fixed benchmark domain is invalid scaling evidence.

## Repair sequence and gates

| Step | Concrete implementation | Exit gate | Current status |
|---|---|---|---|
| F0 — expose failures | Preserve source/receipts, record every execution limitation and rule, retract whole-path qualification and publish actual operator tables. | Reproducible failing audit and directly readable baseline; no missing/failed cell reported as support. | Delivered. Source-pinned failures are archived; current source checks pass. The directly readable operator baseline is in docs/fluxbridge-cost-stability.md; missing geometry/terms remain explicit. |
| F1 — typed ownership | Extend canonical shared data structures to own selected-type device geometry, queries, supports, material fields and status. Validate dtype/device/shape without copies or scalar extraction. Define explicit same-type upload/snapshot/update lifetimes. | Wrong dtype/device rejects before work; no hidden cast; no host numerical package in construction or resident preparation. | Closed in the typed ownership domain. Same-type snapshots/updates, rejected host inputs, graphs and stream ordering are documented in docs/fluxbridge-ownership.md. |
| F2 — device preparation/search | Build geometry predicates/bounds/conditioning and selected-type search/count/scan/fill, periodic candidates and reverse CSR on device. Accept explicit capacity, gate overflow, reuse arrays and keep live counts on device. Replace host all-pair candidate construction. | Changing queries/supports/poses rebuilds correct candidates without host data, promotions or stale outputs; FP32/FP64 geometry/search instruction audits pass. | Closed for typed 2D triangles, 3D tetrahedra and surface triangles, including body frames and spanning periodic source tiles. Reuses the Core particle hash and minimum-image expressions. CPU tuning is deferred to native. See docs/fluxbridge-search.md and docs/fluxbridge-frames.md. |
| F3 — device fields/materials | Generate physical basis transforms, coefficient products, PSD validation, packing and material snapshots/updates on device; host compiler emits only exact symbolic formulas/index schedules. | P0–P3 controls/products through degree nine, discontinuous fields and selected-type guards work without NumPy/CPU assembly or dtype conversion. | Closed for current 2D triangles: P0–P3 controls/products through nine, discontinuities, selected-type guards and retained updates. Physical origins are element centroids; material preparation retains optional Du only. See docs/fluxbridge-fields.md. |
| F4 — complete device consumers | Assemble differential outputs, physical transposes, local response, element/body reactions, total energy and supplied reconstruction-transpose loads on device. Rework canonical host wrappers to device contracts or reject unsupported execution. Replace host streaming aggregation with bounded reusable device assembly. | Full consumer returns device outputs with correct units/force/work/torque, no material readback, host numerical operations, per-query host dispatch or implicit synchronization. | Closed for the published current 2D triangle consumers, device reductions, supplied reconstruction transpose, body loads and bounded resident streams. Host wrappers reject or require typed contracts. Later A1 work adds constant P0/P0 point-material torque for C2/C4/C6/cubic. C2 also covers linear resistance with a constant skeleton. Higher resistance degrees with a constant skeleton, P0 affine reconstruction and 3D analytic consumers remain open. See docs/fluxbridge-device-consumers.md. |
| F5 — cost and stability | Share finite primitive/weight work; remove unused buffers/reductions, shorten lifetimes and compare register-local state, bounded tiles and bounded recomputation before retaining global intermediates. Remove translation/reduction hotspots. | Matched accuracy/workload CPU/CUDA FP32/FP64 scaling and stage/launch/storage/preparation costs, including register/occupancy/spill evidence where applicable; every sub-million rate investigated. No long iterative evaluator accepted. | Closed in the published current 2D triangle domain. FP32 repairs and consolidated FP64 CPU/CUDA numerical/cost cells pass unchanged budgets. Raw/value scratch is bounded; weights require explicit retention. Current operator tables, static registers/spills, stage/search/preparation costs and sub-million explanations are in docs/fluxbridge-cost-stability.md. Hardware counters remain denied; F6 separately closes allocator and complete-call-path enforcement. |
| F6 — whole-path acceptance | Exercise constructor/preparation/update/action/assembly with numerical host libraries and data readback/casting blocked. Audit generated kernels and call paths; validate changed inputs and failure status. | Both dtypes and CPU/CUDA pass independent numerical/physical/lifecycle tests and complete execution rules. Missing hardware/cells remain explicit, not substituted. | Closed for the published current triangle domain: whole-path dependency guards, NumPy-free constant serialization, actual typed Core production and native CPU/CUDA pool peaks. Independent numerical/physical/lifecycle checks pass both types/devices; unsupported P0 affine combinations stay explicit. See docs/fluxbridge-execution.md and the external F6 archive. |


## What the retained native implementation actually does

This is source inspection, not new native execution/qualification. Native remains
outside the installed package, archived under `legacy/retired-runtime/native/`.
No native port or AD work was performed.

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
native search buffers/update (`legacy/retired-runtime/native/search.py:58` at tag `pre-cleanup-20261128`),
compiled search (`legacy/retired-runtime/native/csrc/search.cu:7` at tag `pre-cleanup-20261128`),
native material action (`legacy/retired-runtime/native/material.py:66` at tag `pre-cleanup-20261128`),
compiled material (`legacy/retired-runtime/native/csrc/material.cu:6` at tag `pre-cleanup-20261128`),
material host return (`legacy/retired-runtime/native/material.py:179` at tag `pre-cleanup-20261128`),
polygon preparation (`legacy/retired-runtime/native/polygon.py:19` at tag `pre-cleanup-20261128`),
wider polygon construction (`legacy/retired-runtime/fluxbridge/polygon_plan.py:4` at tag `pre-cleanup-20261128`),
paired default (`legacy/retired-runtime/native/solid.py:17` at tag `pre-cleanup-20261128`),
paired transformation (`legacy/retired-runtime/fluxbridge/solid_plan.py:24` at tag `pre-cleanup-20261128`),
historical quadrature preparation (`legacy/retired-runtime/native/tet_preparation.py:57` at tag `pre-cleanup-20261128`).
Do not repair/import missing historical routes, copy numerical policies, or switch
canonical dispatch to native to bypass these failures.

## F6 acceptance evidence — closed in the published domain

The [execution contract and peak tables](../docs/fluxbridge-execution.md) summarize
the passing finite gate. Exact commands, source snapshots, all memory cells and
reconciled test receipts are in the [external F6 archive](../../warpSPHDevelopment/curvatureBoundaries/results/fluxbridge-f6-acceptance-20261119/README.md).

- Block host numerical packages, GPU extraction, casts and implicit sync across
  complete call paths; inspect generated FP32/FP64 geometry/search/assembly code.
- Check changed inputs, poisoned buffers, empty rows, graph replay, stream order,
  stale state, invalid data, capacity overflow, periodic and moving geometry.
- Bound preparation/storage and measure allocator peak; warmed actions allocate
  nothing. Native tracker and CUDA pool high-water counters cover preparation and complete repeats; explicit streaming choices are measured.
- For intermediate-storage choices, compare retention/registers/recomputation;
  report bytes per interaction and register/occupancy/spill evidence as well as
  complete throughput. Current material/jet workspaces are bounded tiles, not full-batch primitive scratch; retain that constraint.
- Preserve independent 1e-5/1e-10 budgets, oracle refinement, units and existing
  domains. Thin/rotated material failures stay failures, never expected support.
- Benchmark low/high degrees, all material outputs, distributed/concentrated
  elements, varying supports/empty rows, complete assembly and large GPU scaling.
  Report stages, full costs, unresolved non-plateaus and hardware contention.

## Deferred coverage, explicitly still missing

The [ordered triangle completion plan](plan-fluxbridge-analytic.md#triangle-term-completion-no-additional-intermediate-storage)
covers W^5 tensile, Morris/alpha no-slip moments, angular-wedge area, P0 torque
and contact/hit/state integration, with no additional intermediate storage.
The triangle W^5 P0 extension provides scalars, gradients and Hessians for four
kernels in both precisions. C2, C4 and C6 also support the x and y linear scalar weights.
Higher weights, weighted derivatives and full-family cost/allocator qualification
remain open. The [published first moments](../docs/derivations/fluxbridge-power5-first-moments.md)
and [operator matrix](../docs/fluxbridge-cost-stability.md#fifth-power-term-extension) specify the tested domains.
These A1 limits do not reopen the previous published F1–F6 domain.
See docs/derivations/fluxbridge-power5-terms.md and the current operator inventory.
Constant P0/P0 point materials integrate force and world torque for all four
kernels on fixed, moving and spanning periodic triangles. C2 also integrates torque for linearly varying resistance with a constant skeleton. Higher degrees, the other kernels with varying resistance, and P0 affine reconstruction remain open. Broader conditioning
and complete scheme comparisons are qualification work, not new foundation gates.
Fixed polygon fields expose P0–P3 ordinary values and differential bundles,
alongside higher value products and prepared value coefficient loads. Fixed
nonperiodic polygons also support constant point resistance and skeleton
velocity, including distributed body torque in rigid frames and query
windows. Framed triangle areas and
directed polygons select world contact across compact periodic images and
paired one-axis spanning tiles. Moving solver assembly and wider polygon
material modes remain open.
Disc C2 mass is public in the nonperiodic additive occupancy domain. Its geometry, Core search and typed batch follow the same update lifecycle. Other disc consumers and 3D geometry qualification remain open.
[Polygon contract](../docs/derivations/fluxbridge-polygon-domain.md) · [Contact](../docs/fluxbridge-frames.md#rigid-contact-in-world-coordinates) · [Disc bounds](../docs/derivations/fluxbridge-disc-scalar.md)

After F6, resume the Warp primal coverage sweep and compare required complete
scheme bundles before isolated term tuning. Geometry order remains triangle
areas → polygon boundaries → discs → tetrahedra → triangle skins → cylinders.
The authorized polygon domain and solver comparison proceeds alongside A1. Requested
kernel gradients/Hessians and physical field/material transposes remain primals.
The later native primal sweep, then VJP, then JVP remain separate and deferred.
Required Warp primals must first be complete and qualified across every 2D
geometry: triangles, polygons and discs. Retained native primals/VJP/JVP are
semi-legacy reference code; their former temporary storage and preparation are
not the future port design. See parked/NATIVE_PORT_PLAN.md; later phase gates remain.
