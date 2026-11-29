# FluxBridge construction and ownership

F1's contract is selected-type Warp storage, validated before numerical work.
There is no list/NumPy/dictionary geometry, field or material preparation route.
The same contract applies on Warp CPU and CUDA, in ordinary FP32 and FP64.

## Inputs and rejected construction

| Construction | Required input | Rejection before allocation/copy/kernel work |
|---|---|---|
| `Geometry(vertices, 2)` | Contiguous scalar Warp `(E,3,2)` FP32/FP64 | Host inputs, other scalar types/layouts; unimplemented geometry/measure |
| `PolynomialField(g, coefficients, degree=p)` | Same device/dtype as `g`; full monomial layout `(E,A,components...)` | Host dictionaries, wrong dtype/device/shape/degree/layout |
| `constant`, `from_controls`, `basis`, `product` | Typed fields/values; static degree/basis/product names | Host values, arbitrary numerical callbacks, incompatible geometry/shapes |
| Point/affine material | Same-type Warp resistance and skeleton controls | Wrong type/device/shape; no host PSD/product preparation |
| Evaluator/material compilation | Matching geometry, precision, device and prepared `DeviceSearch` | Mismatch or missing search before coefficient snapshots are built; removed selectors |
| `DeviceSearch` | Current compact particle grid and typed width/support bound | Wrong grid layouts/dtypes/devices/status; no host BVH fallback |
| `DeviceAdjacency` / `prepare_device` | Matching prepared search; typed query/support arrays; explicit capacity | Wrong type/device/layout/count; unsupported periodic arguments |

Requests, powers, axes, flags and capacities are static Python metadata. Shape
arithmetic uses `.shape`, Python integers and exact schedules. Device tensors
cannot be silently read back to supply constructor metadata. Exact symbolic
profile/basis coefficients are compiled separately from physical data.

F2 extends preparation/search to moving 2D triangles, 3D tetrahedra and 3D surface
triangles, including periodic images; see [the search contract](fluxbridge-search.md).
Analytic evaluation still implements only 2D triangle areas. F1 acceptance does
not qualify missing integration terms. Current F3/F5 qualification is documented
separately in the field and cost/stability contracts.

## Who owns what, and what an update changes

| Data | Storage owner | Update and invalidation |
|---|---|---|
| Geometry vertices/facets/bounds/origins/status | `Geometry` owns same-type device snapshots | Source writes do not propagate. F2 adds explicit same-layout vertex/pose updates with device generations; rebuild search and refresh dependent coefficients. Topology/layout changes require new dependent objects. |
| Packed field coefficients | `PolynomialField` owns a copy | Source writes do not propagate. A control-field update changes that field only; separately created products/evaluators retain their completed snapshots. |
| Compiled coefficients/material controls | Compiled evaluator owns independent copies | Explicit same-layout updates rebuild retained coefficients/products in place. Changing the source material alone does not update a compiled evaluator. |
| Particle hash arrays and producer status | Producer owns them; search retains its owner and exact views | Rebuild producer before query updates. Rebound address/layout/status rejects; exact aliases are allowed. F2 domain changes require explicit retained producer and search rebuilds. |
| Query/support snapshots and forward/reverse adjacency | `DeviceAdjacency` owns them; batches retain it | `update`/`update_device` rebuilds the same buffers. Every sharing batch's saved query-dependent results become stale. |
| Prepared stream inputs | Stream borrows the full typed query/support bindings and retains their owners | Each action snapshots only its current window and rebuilds adjacency. Source changes require an up-to-date producer hash. Rebinding requires a new stream and graphs; there is no full-query snapshot. |
| Stream query outputs / aggregate reactions and dissipation | Stream owns full requested device outputs and bounded window batches | Every action overwrites all results, including failure/empty cases. No host aggregation. Late-window failure gates the entire action; valid subsequent calls recover. |
| Moments, weights, field results, physical material results | Prepared batch owns requested outputs/workspace | Explicit device generations and saved error status distinguish fresh, stale and failed results. No pointer-based validity inference. |

Raw moments and ordinary physical field values default to bounded analytic
workspace rather than complete-pair scratch. Ordinary values retain no weight
table. Explicit `prepare_device(..., transpose=True)` caches weights for repeated
coefficient operations, with moments/weights sharing one array and device
generations preventing repeated translation. Default `transpose_device()`
recomputes. Staged field methods require the explicit cache. See
[field storage and stage semantics](fluxbridge-fields.md#ordinary-field-execution-and-optional-weight-retention).

Material compilation owns original controls and, with `precompute=True`, one
centred D*us cache at its actual degree. It does not own full product fields or
query polynomial tables. `prepare_fields_device()` explicitly creates the wide
field export on the source material; attribute inspection/compilation/action
never creates it. Updates refresh only retained requested data in place. See
[material ownership and storage](fluxbridge-direct-material.md).

Coefficient-only updates leave valid coefficient-transpose weights reusable,
but invalidate completed field values and material actions. Query updates
invalidate moments, weights and their consumers. Stale consumers receive status
7 and NaN outputs; rerunning their producing stages recovers. A valid owner update
alone cannot resurrect a buffer produced during failed preparation.

Owned arrays are exposed for device consumption, not unmanaged writes. Use the
explicit update methods; writing into owned buffers directly bypasses this
contract. Updates do not rewrite every previously returned array: submit a fresh
action before consuming changed results, or use explicit `check()` diagnostics.
Runtime snapshots/workspaces do not allocate AD companions, even if the source
buffer has gradient storage. Native and AD implementation remain deferred.

## Asynchronous execution

Construction and updates enqueue same-device copies/kernels on the current Warp
stream. They do not extract data or synchronize the device. Callers order
producers and consumers with explicit stream/events; concurrent mutation of one
workspace is unsupported. Separate workspaces are needed for independent actions.
CUDA graph replay advances/checks device generations. Python buffer rebinding
cannot retarget a captured graph: recreate search, dependent batches and graphs
together. `.check()` and `.numpy()` are explicit synchronizing diagnostics and
must remain outside resident actions.

Optional Torch particle-grid views borrow exact buffers through `wp.from_torch`
with gradients disabled. This introduces no Torch numerical operation, precision
conversion, upload or extraction. FluxBridge does not invoke/import a Core grid
builder automatically; the producer remains an explicit caller dependency.

Prepared streams are ordered complete actions, not concurrent windows. Their
fixed query/pair capacities bound adjacency, pair intermediates and analytic
workspace. Full output arrays and element reactions necessarily scale with their
requested output sizes. `transpose=True` is explicit opt-in; it adds only
coefficient-output-sized assembly storage. `transpose_device` on a stream
recomputes current window moments/weights and refreshes forward results too;
it never retains complete-query weights. See [device consumers](fluxbridge-device-consumers.md).
Physical input/output/workspace overlap rejects before action mutation. Pointer,
shape and stride checks are metadata, not physical host arithmetic.

Borrowed stream inputs follow the material-input convention: results describe
the last action, not arbitrary subsequent caller writes. `check()` cannot watch
those writes. Rebuild the producer as needed and submit a fresh action.
