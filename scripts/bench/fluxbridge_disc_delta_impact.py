"""Run warpSPH's delta impact case against one fixed C2 disc or its inscribed polygon.

The only wall in this nonperiodic free-surface case is the obstacle. Use the same
nx, steps and precision across runs. Diagnostic transfers occur outside assembly.
"""
import argparse
from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path


def regular_polygon_clearance(positions, edges):
    """Signed distance to the fixture's CCW regular polygon, vertex zero on +x."""
    import torch

    # For a centred regular polygon the angular sector selects a closest edge.
    # Clamping its projection also covers points whose nearest feature is a vertex.
    angle = torch.atan2(positions[:, 1], positions[:, 0])
    index = torch.floor(angle * (edges.shape[0] / math.tau)).long() % edges.shape[0]
    start = edges[index, 0]
    side = edges[index, 1] - start
    offset = positions - start
    fraction = ((offset * side).sum(1) / side.square().sum(1)).clamp(0, 1)
    distance = torch.linalg.vector_norm(offset - fraction[:, None] * side, dim=1)
    inside = side[:, 0] * offset[:, 1] > side[:, 1] * offset[:, 0]
    return torch.where(inside, -distance, distance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sides", type=int, default=0, help="0 for the implicit disc")
    parser.add_argument("--nx", type=int, default=128)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32")
    parser.add_argument("--morris-nu", type=float, help="use physical Morris viscosity with this kinematic viscosity")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.sides and args.sides < 3:
        parser.error("a polygon requires at least three sides")
    if not 32 <= args.nx <= 512 or args.steps < 1:
        parser.error("use 32 <= nx <= 512 and positive steps")
    if args.morris_nu is not None and not (math.isfinite(args.morris_nu) and args.morris_nu > 0):
        parser.error("Morris kinematic viscosity must be finite and positive")

    os.environ.update(warpSPHCore_PRECISION=args.precision, WARPSPH_FRONTEND_OPERATORS="warp",
                      WARPSPHCORE_OPERATORS="warp", WARPSPHCORE_BACKEND="warp")
    import torch
    import warp as wp
    from warpSPH.runner import run
    from warpSPH.runner.caseSpec import CaseSpec
    from warpSPH.cases.freeSurface.impact import impactCase
    from warpSPHBoundaries.fluxbridge import Geometry
    from warpSPH.configurations.moduleConfigurations.shifting import ShiftingScheme

    torch.set_num_threads(1)
    radius, length = .25, 2.
    dx = length / args.nx
    real = getattr(wp, args.precision)
    history = []

    @wp.kernel(enable_backward=False)
    def regular_polygon(edges: wp.array3d(dtype=real), r: real):
        i = wp.tid()
        for end in range(2):
            j = (i + end) % edges.shape[0]
            angle = real(2.0 * math.pi) * real(j) / real(edges.shape[0])
            edges[i, end, 0] = r * wp.cos(angle)
            edges[i, end, 1] = r * wp.sin(angle)

    def configure(ctx):
        impactCase.configureScheme(ctx)
        if not args.sides:
            return
        scheme = ctx.schemeConfig
        scheme.gravityConfig.magnitude = 0.
        scheme.fluxbridgeWallBC = "freeSlip"
        scheme.wallViscosityClosure = "mirror"
        if args.morris_nu is not None:
            from warpSPH.enumTypes import ViscosityTerm
            scheme.diffusionParams.viscousTerm = ViscosityTerm.morris1997
        scheme.shiftProperties.scheme = ShiftingScheme.deltaSPH
        scheme.shiftProperties.active = True
        ctx.config._hasBoundaryParticles = False
        device = str(ctx.device)
        stream = wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(ctx.device))) if ctx.device.type == "cuda" else nullcontext()
        with stream:
            edges = wp.empty((args.sides, 2, 2), dtype=real, device=device)
            wp.launch(regular_polygon, args.sides, [edges, real(radius)], device=device)
            geometry = Geometry.polygon(edges)
            ctx.scratch["diagnostic_polygon_edges"] = wp.to_torch(edges)
        scheme.fluxbridgeDomain = geometry
        # Core cells are at least one support wide here. Add two cells for
        # support dilation and two for the inclusive, padded grid endpoints.
        h = ctx.spec.n_h * dx
        extent = 2 * radius * math.sin(math.pi / args.sides)
        cells_per_axis = math.ceil(extent / h) + 4
        scheme.fluxbridgeCellCapacity = geometry.element_count * cells_per_axis ** 2

    def initial(ctx, system):
        impactCase.initialConditions(ctx, system)
        state = system.state
        # Full adjacency bound for one disc. Any intersected edge has a point
        # at radius >= the apothem. The cosine rule bounds its angular offset
        # from the query ray by asin(h/apothem) when h < the apothem.
        # Use the full count otherwise. Kernel support is fixed by this case.
        if args.sides:
            apothem = radius * math.cos(math.pi / args.sides)
            support = ctx.spec.n_h * dx
            cap = args.sides if support >= apothem else min(args.sides, 2 + math.ceil(args.sides * math.asin(support / apothem) / math.pi))
            ctx.schemeConfig.fluxbridgePairCapacity = cap * state.positions.shape[0]
        ctx.scratch["initial_support_range"] = [float(state.supports.min()), float(state.supports.max())]
        h = hashlib.sha256()
        for value in (state.positions, state.velocities, state.densities, state.supports, state.masses):
            h.update(bytes(value.detach().cpu().contiguous().clone().untyped_storage()))
        ctx.scratch["matched_initial_state"] = h.hexdigest()

    def diagnostics(ctx, state):
        state = state.state
        x, v, mass, rho = state.positions, state.velocities, state.masses, state.densities
        clearance = torch.linalg.vector_norm(x, dim=1) - radius
        wall_clearance = (regular_polygon_clearance(x, ctx.scratch["diagnostic_polygon_edges"])
                          if args.sides else clearance)
        # The original three circle measurements remain common refinement diagnostics.
        record = dict(clearance_dx=float(clearance.min()) / dx,
                      vmax=float(torch.linalg.vector_norm(v, dim=1).max()),
                      inside_circle=int((clearance < 0).sum()),
                      near_circle=int((clearance < state.supports).sum()),
                      wall_clearance_dx=float(wall_clearance.min()) / dx,
                      inside_wall=int((wall_clearance < 0).sum()),
                      near_wall=int((wall_clearance < state.supports).sum()),
                      momentum_x=float((mass * v[:, 0]).sum()),
                      energy=float((.5 * mass * v.square().sum(1)).sum()),
                      density_min=float(rho.min()), density_max=float(rho.max()))
        history.append(record)
        return record

    case = replace(impactCase, configureScheme=configure, initialConditions=initial, diagnostics=diagnostics)
    # A drop moving at unit speed starts one spacing clear of the fixed disc.
    params = dict(case.params, bodies=[dict(shape="circle", size=.125, offset=[-(radius+.125+dx), 0.],
                                            velocity=[1., 0.])], touching=False, separation=0.,
                  targetDt=.0005, soundSpeed=10., freeSurface=True,
                  fixedDiscRadius=0. if args.sides else radius)
    if args.morris_nu is not None:
        params.update(inviscid=False, nu=args.morris_nu)
    spec = CaseSpec(caseName=case.name, scheme="deltaSPH", params=params).merged(**case.defaults).merged(
        device=args.device, precision=args.precision, kernel="Wendland2", nx=args.nx, L=length,
        nSteps=args.steps, dt=.0005, adaptiveDt=False, periodic=False, cudaGraph=False,
        execution="eager", plot=False, store=False, progress=False, video=False, show=False, quiet=True)
    result = run(case, spec)
    wall = result.ctx.schemeConfig._fluxbridgeWall
    wall.batch.check()
    if wall.geometry is not result.ctx.schemeConfig.fluxbridgeDomain:
        raise RuntimeError("solver did not consume the supplied geometry")
    if wall.morris != (args.morris_nu is not None):
        raise RuntimeError("solver did not use the requested wall viscosity")
    report = dict(scheme="deltaSPH", sides=args.sides, radius=radius, dx=dx, dt=float(result.ctx.config.dt),
                  precision=args.precision, device=args.device, steps=result.nSteps, diverged=result.diverged,
                  stop_reason=result.stopReason, particles=wall.n, pair_capacity=result.ctx.schemeConfig.fluxbridgePairCapacity,
                  cell_capacity=result.ctx.schemeConfig.fluxbridgeCellCapacity,
                  morris_nu=args.morris_nu,
                  initial_support_range=result.ctx.scratch["initial_support_range"],
                  initial_sha256=result.ctx.scratch["matched_initial_state"], measurements=history)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if result.diverged or result.nSteps != args.steps or not history or not any(row["near_wall"] for row in history):
        raise RuntimeError("trajectory did not complete with a resolved wall interaction")


if __name__ == "__main__":
    main()
