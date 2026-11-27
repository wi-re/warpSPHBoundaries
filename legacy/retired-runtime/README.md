# Retired boundary execution implementations

These sources were moved out of the installed package when the old boundary
backend was dropped. They preserve mathematical provenance and historical native
code for the later port; they are not a separately importable supported backend.
There are no aliases, compatibility loaders or fallback selectors into this tree.

Native primals and their VJP/JVP have semi-legacy reference status; see the
[native storage inventory and phase gate](native/README.md). Future ports must
use the settled analytic/storage design, not restore these historical buffers.

The current implementation is `src/warpSPHBoundaries/fluxbridge/`. It uses Warp
and the shared typed Core search. Missing geometry/term combinations reject.
Scene/Body geometry, poses, kinematics and explicit geometry queries remain in
`src/warpSPHBoundaries/scene/`, without moment or provider evaluation. Exact kernel
definitions and independent references remain; reference curvature/table tools
are explicitly under `warpSPHBoundaries.reference`, never runtime dependencies
of canonical integration. Shipped data and regression fixtures are preserved.

The sibling warpSPH repository archives its retired provider hooks and boundary
native kernels under `legacy/retired-analytic-boundary/`. Current solver hooks
accept canonical FluxBridge walls or explicitly reject unsupported requests.
The unrelated native particle/fluid backends in Core and warpSPH remain intact.
