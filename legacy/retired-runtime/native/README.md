# Native boundary operations — semi-legacy reference only

This tree preserves the pre-cleanup C++/CUDA boundary implementation and its
Python preparation/AD adapters. It is outside installed package discovery.
Do not import, build, repair or register it as a backend/fallback to fill current
missing cells. Historical VJP/JVP share this status. No maintained native
boundary support is claimed; shared native particle/fluid code elsewhere is
unaffected.

## Confirmed historical storage and preparation

These are source observations, not new performance measurements or an assertion
that every native operator has the same behavior.

| Source | Historical behavior that must not prescribe a future port |
|---|---|
| [general.py](general.py), `Batch` | Retained `work` sized by interaction count and primitive width, plus per-interaction results; FP32 work has an extra two-lane dimension. |
| [fields.py](fields.py), `FieldBatch` | Inherits those batches and their stored work; some routes retain translated field weights and separate error arrays. |
| [tet_preparation.py](tet_preparation.py), `build` / `bind` / `setup_field` | Retains quadrature samples, radii, profile tables, tile partials and per-pair field weights/errors; permits up to a 1 GiB profile/tile rule budget; uses NumPy and CPU readback for preparation/convergence. This is rejected production architecture, not analytic runtime support. |
| [material.py](material.py), `MaterialBatch` | Wraps stored field batches; builds reverse adjacency with host NumPy and has opt-in derivative buffers. Physical force/reaction outputs themselves are legitimate outputs, not automatically removable scratch. |

Do not infer current support or an acceptable memory bound from these examples.
Reuse mathematical identities only after checking their physical/numerical scope.
Future native execution must port the settled current analytic design, with
requested/live outputs, bounded intermediates and measured local recomputation;
it must pass fresh same-precision correctness, ownership and cost gates.

## Sequencing

Required Warp primals must work and be qualified across **2D triangles,
polygons and discs** before native or VJP/JVP development. Current missing
terms and consumer combinations keep that gate open. See the
[current phase plan](../../../parked/plan-fluxbridge-analytic.md) and
[deferred native policy](../../../parked/NATIVE_PORT_PLAN.md); existing later all-Warp
phase prerequisites are retained. Old native receipts do not accept this gate.
