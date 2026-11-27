# Boundary library — current roadmap

Start with [HANDOFF.md](HANDOFF.md), the
[FluxBridge frontend](docs/fluxbridge-frontend.md) and the
[analytic implementation plan](docs/plan-fluxbridge-analytic.md). Resume current
2D implementation from the [five-stream closeout queue](docs/plan-fluxbridge-2d-closeout.md).

The active boundary implementation is Warp. Complete and qualify the required
2D triangle, polygon and disc primals before native or AD work. The remaining
triangle terms, general polygon consumer integration and disc implementation
are not accepted through foundation closure or a fixed rectangular simulation.
The analytic plan retains the full geometry order and separate later native,
VJP and JVP sweeps. Requested kernel gradients/Hessians and physical transposes
are primal outputs.

Native boundary operations and their derivatives are
[semi-legacy reference code](NATIVE_PORT_PLAN.md), outside installed discovery.
Their older storage/preparation design is not the target for the future port.
There is no SceneBoundary migration phase, old provider bridge or fallback.
Scene/Body geometry, poses and kinematics remain reusable data abstractions.

Current solver scope and unfinished ACSPH work are in the
[frontend](docs/fluxbridge-frontend.md),
[incompressible contract](docs/fluxbridge-incompressible.md) and
[ACSPH continuation](docs/plan-fluxbridge-acsph.md).
Detailed evidence stays outside this checkout; see [validation](docs/validation.md).
The [earlier roadmap](legacy/pre-analytic-roadmap.md) is historical only.
