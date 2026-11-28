# Native boundary work — semi-legacy, deferred

The retained native boundary implementation is **semi-legacy reference code**.
It is outside installed discovery under
legacy/retired-runtime/native (`legacy/retired-runtime/native/README.md` at tag `pre-cleanup-20261128`).
It is not a current backend, fallback, maintained implementation target or source
of current qualification. Historical native VJP/JVP have the same status.

## Gate before native or AD work

First finish and qualify the required Warp primal operations across **all three
2D geometries: triangle area meshes, polygon domains and discs**. This means the
required profiles, fields/materials where applicable, physical assembly and
consumers, unchanged FP32/FP64 accuracy budgets, CPU/CUDA checks and complete-action
performance/storage evidence. Preparation/search scaffolding, a fixed-tank slice
or the old native tests do not close that gate. Discs and the remaining triangle,
polygon and consumer cells are still open; no native/VJP/JVP work starts now.

The [analytic plan](plan-fluxbridge-analytic.md) remains authoritative for
later phase ordering: Warp primals first, then native primals, then separate
VJP and JVP sweeps. Its existing all-Warp-geometry prerequisite is not relaxed
by making the full-2D gate explicit. Current work remains Warp primals.

## Future port requirements

Port the settled analytic expressions and current execution/storage design.
Do not revive old interfaces, retained per-interaction packs, numerical
preparation, precision conversions or AD buffers merely because native code
already exists. Audit each retained array's consumer/lifetime; compare local
state and bounded recomputation before accepting global intermediates. Requalify
complete paths against current Warp results and independent references.
Historical timings/tests do not qualify the future port.

Shared native particle search and unrelated fluid operators in Core/warpSPH are
outside this boundary-backend retirement.

## Historical material

- Native storage/reference inventory (`legacy/retired-runtime/native/README.md` at tag `pre-cleanup-20261128`)
- Earlier native port plan (`legacy/pre-analytic-native-port-plan.md` at tag `pre-cleanup-20261128`)
- Earlier native APIs and receipts (`legacy/pre-analytic-native-primal.md` at tag `pre-cleanup-20261128`)
- Deferred source tests (`legacy/deferred-native-tests/README.md` at tag `pre-cleanup-20261128`)
