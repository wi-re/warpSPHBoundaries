# Historical snapshot — superseded

The active contract is [FluxBridge](../docs/fluxbridge-frontend.md).
This snapshot describes removed entry points and must not guide new consumers.

# FluxBridge — start here

FluxBridge is the canonical frontend. Read
[the consumer guide](docs/fluxbridge-frontend.md) before changing APIs.
Old consumer entry points are [deprecated compatibility](legacy/README.md).
The [native plan](parked/NATIVE_PORT_PLAN.md) describes implementation qualification,
not an alternative consumer API.

## Current implementation

- Package-level FluxBridge evaluators select `backend="native"` by default or
  explicit `backend="warp"`. Factories return backend objects directly.
- Geometry, requests, polynomial fields and resistance models are shared.
  A material can compile either backend; numerical policy remains explicit.
- Scene/Body, poses, representations and rigid/periodic geometry remain maintained,
  reusable and independent of solver schemes.
- `fluxbridge.SceneBoundary` is the transition provider, backed by existing Scene
  evaluation machinery. Preserve its exact type allowlists, shallow copies,
  backend configuration and explicit polygon/table box policy.
- Native compact `PolygonEvaluator(..., precision="float32")` or `"float64"`
  now uses that single precision throughout device geometry, search,
  classification, profiles, reductions, activity, contractions and products.
  No high/low geometry, paired FP32 arithmetic or FP64 evaluation buffers/reductions
  remain in its FP32 path. The temporary mixed `topology_precision` option from
  `3cf32b9` is removed. Use `precision` alone.
- Both precisions use analytic power/log edge antiderivatives. FP32 collects
  exact coefficients and evaluates factored endpoint/logarithm-remainder forms
  with ordinary FMA. FP64 retains its ordinary analytic recurrence. There are
  no quadrature samples or implicit method changes. Kernels, normalization,
  units and boundary identities remain the same.
- Workspaces supply first-order W, physical-Laplacian and first-moment/cover
  Jacobian/VJP/JVP products. Geometry/topology stay fixed. Raw pre-scaling
  activity uses the selected dtype and preserves the physical-underflow guard.
  Owned density reverse AD retains its first-order snapshot/lifetime contract.
- `simulation_bytes(N,K)` preflights the base workspace; lazy products and owned
  snapshots remain separate. `check_status()` avoids a successful pair-count
  readback; collected capture status retains its ownership/checkpoint contract.
- Selective Scene profiles retain contact geometry and stable W^5 evaluation.
  Stable W^5 means Chebyshev-profile Gaussian quadrature, not a closed-form
  integral. Scene FP32 edges also default to quadrature, and conditioned small/
  thin triangles can switch to FP64 area quadrature. Circle/cylinder and weighted
  disk/sphere families have their own quadrature defaults. Read the
  [integration and precision inventory](docs/fluxbridge-frontend.md#integration-methods-and-porting)
  before porting: these mechanisms preserve the frontend contract but do not
  imply end-to-end uniform precision. No numerical behavior changed in this
  documentation clarification.
  Independent references and shared implementation dependencies remain required.
  Other evaluator families retain their own documented methods/precision guards.

Read the [polygon precision/operator contract](docs/fluxbridge-operators.md#compact-polygon-precision-contract)
for the numerical method, guards, products and qualification limits. Host static
geometry/node preparation may use wider construction arithmetic; updates do not.
Adversarial cancellation/overflow documents limits of both floating-point types.
It does not establish a need for mixed or paired arithmetic. Any exception needs
representative application error and measured physical/AD accuracy and cost.

## Next migration work

The [frontend kickoff](parked/handoffs/fluxbridge-warpsph-port.md) starts with the
current uniform-precision continuation. Construction/type-guard migration and
bounded FP64 convex surfaces already exist in the sibling frontend. Read its
current handoff/plan and actual revision before continuing.

1. Refresh CUDA execution/replay qualification, then explicitly adopt uniform
   FP32 for the bounded convex-surface scope through the frontend five-entry
   matrix. Legacy FP64 frame/output storage must not select execution implicitly.
   **FP32 surfaces remain Scene-backed until those gates pass.** Preserve all
   conditioning guards, stable W^5, closures, unsupported scopes and box policy.
2. Replace remaining provider internals only when all consumed channels, scaling,
   loads/contact/motion/periodic semantics and buffer lifetimes are represented.
3. Connect resistance materials to explicit solver pressure/porosity and supplied
   gradient/transpose contracts. Provider migration does not provide that coupling.
4. Qualify other evaluator/geometry/derivative families independently; this change
   does not claim uniform precision throughout every retained implementation.
5. Remove legacy entry points only after downstream source/installed checks
   confirm migration. Extract shared compilers/references before deleting modules.

## Verification

Use `/home/lu26029/miniconda3/envs/warp/bin/python`, CPU build selection and
writable temporary Torch/Warp caches. Ninja is in `/tmp/warpsph-build-tools/bin`.
GPU measurements require their existing serialized/quiet-window workflow.

The final analytic source suite passes **211 cases / 20 skips** at the existing
numerical tolerances: W/Laplacian/extra products, statuses, all polygon bundles,
independent Warp/simplex controls, holes/complements, physical scaling, owned AD,
shared solid VJPs/density AD, frontend and package layering. Shared channels retain
bitwise bundle consistency by using one common logarithm-remainder evaluation.
Log: `/tmp/codex-polygon-ordinary-analytic-final-tests.log`.
Eight FP32 primal/product bodies also pass compiled x86 instruction inspection.

Offline CUDA compilation/precision inspection passes all 16 C2/C4 FP32/FP64
primal/product variants, including topology, density VJP and contractions. The
FP32 PTX contains zero FP64 instructions/conversions. Receipt:
`/tmp/codex-polygon-ordinary-analytic-cuda-final-20261113/receipt.json`.
Reproduce with `scripts/validation/polygon_precision_codegen.py --output PATH`.
The driver remains unavailable, so actual GPU execution/replay and downstream
solver acceptance are still pending. Keep FP32 surfaces Scene-backed meanwhile.

Four C2/C4 FP32/FP64 installed cases pass without Warp/Core installed or import
hooks, including independent volume controls, products and owned density AD.
Reproduce with
`scripts/validation/native_install_no_warp.py --suite polygon_precision --device cpu`.
Receipt: `/tmp/codex-polygon-ordinary-analytic-installed-20261113/receipt.json`.
The rejected Gaussian candidate's accuracy/performance/installed receipts do not
qualify this analytic implementation. No quadrature candidate was committed.

A warm single-thread CPU component ABBA screen (2,000 rectangular queries,
update alone / update plus all three product groups) compares against the prior
protected installed wheel, with package origins recorded. C2/C4 FP32 primal
medians improve 2.15–2.23x and primal/products 2.74–2.86x. Base workspace bytes
fall 904,012 to 816,012. FP64 is 8–22% slower in this small component screen with
fully FP64 topology/bounds. These are CPU component measurements, not GPU or
solver throughput claims. Timings:
`/tmp/codex-polygon-ordinary-analytic-bench-{new-a,old-a,old-b,new-b}.json`;
fixture: `/tmp/polygon_uniform_bench.py`.

The raw expanded-polynomial screen preceding the factored implementation had
14 failures/96 passes/8 skips: ordinary C4 rectangles, holes and product/scaling
checks missed existing tolerances. This motivated a better ordinary-scalar
formulation, not a precision exception. Historical protected/mixed-source and
GPU receipts describe their earlier implementations only.

Earlier physical/performance work remains in the
[previous handoff](legacy/native-integration-handoff.md) and native plan, within
its recorded implementation and scope.
