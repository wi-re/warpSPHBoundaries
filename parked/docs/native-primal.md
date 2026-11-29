# Native boundary operations — semi-legacy reference

There is no supported native boundary backend in the current frontend.
The native primal and VJP/JVP sources are retained outside installed discovery
for mathematical provenance, under
legacy/retired-runtime/native (`legacy/retired-runtime/native/README.md` at tag `pre-cleanup-20261128`).
Their historical APIs, tests, storage choices and performance claims do not
qualify current execution or prescribe the future implementation.

Finish and qualify all required Warp primals in **2D triangles, polygons and
discs** before any native or AD work. The current missing cells stay visible in
the [frontend contract](fluxbridge-frontend.md) and
[analytic plan](../parked/plan-fluxbridge-analytic.md). Requested kernel derivatives and
physical field/material transposes remain primal quantities.

The [deferred native plan](../parked/NATIVE_PORT_PLAN.md) defines status and port rules.
The historical API document (`legacy/pre-analytic-native-primal.md` at tag `pre-cleanup-20261128`) preserves
the earlier descriptions and receipts; it is not an implementation checklist.
