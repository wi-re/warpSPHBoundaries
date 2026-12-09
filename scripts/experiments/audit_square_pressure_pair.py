"""Frozen pressure reproduction, wetted-face reactions and pressure work in the aligned box."""
import argparse
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import sys

import torch
import warp as wp
from warpSPH.modules.momentum import computeMomentum
from warpSPH.modules.momentum.elementWall import continuityWallRate
from warpSPH.modules.pressure import computePressureForceSurfaceAware
from warpSPH.modules.pressure.elementWall import pressureWallAcceleration
from warpSPH.runner import CaseSpec, run
from warpSPHCore import GradientScheme, OperationDirection, OperationProperties, SupportScheme, WarpOperation, warpOperation
from warpSPHCore.linalg.pinv import applyPinv
from warpSPHCore.wp_type_config import scalar_t
from warpSPHBoundaries.fluxbridge.polygons.terms import edge_affine_trace, edge_kernel_gradient
from warpSPHBoundaries.fluxbridge.types.geometry import mat22, vec2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_continuity_wall import _occupancy
from check_periodic_hydrostatic_tank import _product_acceleration
from check_square_box_pressure import build, tank_case


@wp.kernel
def face_terms(x: wp.array(dtype=vec2), h: wp.array(dtype=scalar_t), edges: wp.array2d(dtype=vec2),
               kernel: wp.int32, gradients: wp.array2d(dtype=vec2), traces: wp.array2d(dtype=mat22)):
    i, f = wp.tid()
    gradients[i, f] = edge_kernel_gradient(x[i], h[i], edges, f, kernel)
    traces[i, f] = edge_affine_trace(x[i], h[i], edges, f, kernel)


def wet_edges(ctx):
    # Solid lies to the left. The outer loop is clockwise and the obstacle counterclockwise.
    edges = []
    for (lo, hi), outer in [(ctx.scratch['squareBounds'], False),
                            ((ctx.scratch['interiorDomain'].min, ctx.scratch['interiorDomain'].max), True)]:
        br = torch.stack((hi[0], lo[1]))
        tl = torch.stack((lo[0], hi[1]))
        corners = torch.stack((lo, br, hi, tl))
        pairs = torch.stack((corners, corners.roll(-1, 0)), dim=1)
        edges.append(pairs.flip(1) if outer else pairs)
    return torch.cat(edges)


def operations(s, cfg, scheme, adj, wall):
    props = OperationProperties(kernel=cfg.kernel, supportMode=SupportScheme.SuperSymmetric,
                                operationMode=OperationDirection.FluidToFluid)

    def op(kind, field=None, gradient=GradientScheme.Naive):
        return warpOperation(s, replace(props, operation=kind, gradientMode=gradient), cfg.domain,
                             queryValues=field, adjacency=adj)

    def fluid_force(p):
        return computePressureForceSurfaceAware(replace(s, pressures=p), cfg, scheme, adj)

    def fluid_rate(v):
        return computeMomentum(replace(s, velocities=v), cfg, scheme, adj)

    def mirror_rate(v):
        return continuityWallRate(wall, replace(s, velocities=v), cfg.domain, cfg.kernel, mirrored=True)

    return op, fluid_force, fluid_rate, mirror_rate


def product_weights(s, cfg, op, scheme, wall):
    rho = s.densities
    one = torch.ones_like(rho)
    x = s.positions
    occupancy = torch.empty_like(rho)
    wall.evaluate({'triangles': _occupancy}, x, s.supports, cfg.domain, inputs=(int(cfg.kernel.value),),
                  outputs=(wp.from_torch(occupancy),))
    unit_wall = pressureWallAcceleration(wall, replace(s, pressures=one), cfg, scheme, None)
    gw = -.5 * rho[:, None] * unit_wall
    S = op(WarpOperation.Interpolate, one)
    gs = op(WarpOperation.Gradient, one)
    beta = (1 - occupancy) / S
    grad_beta, _ = _product_acceleration(beta, S, gw, gs, one, rho)
    return beta, grad_beta, S, gs, unit_wall


def product_force(rho, p, af, aw, beta, grad_beta, S, op):
    pair_moment = S * p + op(WarpOperation.Interpolate, p)
    return beta[:, None] * af - (pair_moment / rho)[:, None] * grad_beta + aw


def product_rate(v, rho, beta, grad_beta, S, op, fluid_rate, mirror_rate):
    b = (v * grad_beta).sum(1)
    return fluid_rate(beta[:, None] * v) + mirror_rate(v) + rho * (S*b + op(WarpOperation.Interpolate, b))


def fit_rate(v, rho, moment, gs, fluid_rate):
    z = applyPinv(v.unsqueeze(1), moment).squeeze(1)
    return fluid_rate(z) - 2*rho*(gs*z).sum(1)


def audit(ctx, result):
    update, adj, s, wall, _, wall_accel, *_ = result
    cfg, scheme = ctx.config, ctx.schemeConfig
    x, rho = s.positions, s.densities
    vol = s.masses / rho
    one = torch.ones_like(rho)
    assert (s.kinds == 0).all() and s.velocities.count_nonzero() == 0
    assert (rho == rho[0]).all() and (vol == vol[0]).all()
    op, fluid_force, fluid_rate, mirror_rate = operations(s, cfg, scheme, adj, wall)
    beta, grad_beta, S, gs, unit_wall = product_weights(s, cfg, op, scheme, wall)
    edges = wet_edges(ctx)
    nfaces = len(edges)
    gface = x.new_empty((len(x), nfaces, 2))
    trace = x.new_empty((len(x), nfaces, 2, 2))
    wp.launch(face_terms, dim=gface.shape[:2], inputs=[wp.from_torch(x, dtype=vec2),
              wp.from_torch(s.supports), wp.from_torch(edges, dtype=vec2), int(cfg.kernel.value)],
              outputs=[wp.from_torch(gface, dtype=vec2), wp.from_torch(trace, dtype=mat22)],
              device=str(x.device))
    gw = -.5 * rho[:, None] * unit_wall
    # Independently decompose the triangle solid force over its eight wetted faces.
    tol = 1.e-8 if x.dtype == torch.float64 else .004
    torch.testing.assert_close(gface.sum(1), gw, atol=tol, rtol=tol)
    moment = op(WarpOperation.Covariance)
    combined = moment + trace.sum(1)
    tangent = edges[:, 1] - edges[:, 0]
    oriented_area = torch.stack((-tangent[:, 1], tangent[:, 0]), dim=1)
    mid = edges.mean(dim=1)
    face_names = [f'{body}_{face}' for body in ('obstacle', 'box') for face in ('bottom', 'right', 'top', 'left')]
    out = {}
    # Choose a virtual velocity that resolves the first-force imbalance; translation probes net momentum.
    defect = fluid_force(one) + unit_wall
    virtual = {'kick': .1 * defect / defect.norm(dim=1).max(), 'translation': x.new_tensor([.08, -.06]).expand_as(x).contiguous()}
    virtual['smooth'] = .1 * torch.stack((torch.sin(3*x[:, 0] + x[:, 1]),
                                          torch.cos(x[:, 0] - 2*x[:, 1])), dim=1)
    for label, slope in [('constant', (0., 0.)), ('x', (1., 0.)), ('y', (0., 1.)), ('oblique', (1., -.5))]:
        g = x.new_tensor(slope)
        p = 5 + x @ g
        ref_a = -g / rho[:, None]
        ref_face = (5 + mid @ g)[:, None] * oriented_area
        af = fluid_force(p)
        aw = pressureWallAcceleration(wall, replace(s, pressures=p), cfg, scheme, None)
        if label == 'constant':
            torch.testing.assert_close(update.dvdt, (af + aw) * (s.pressures[0] / 5), atol=tol, rtol=tol)
        mirror_faces = (2 * p * vol)[:, None, None] * gface
        product = product_force(rho, p, af, aw, beta, grad_beta, S, op)
        rhs = op(WarpOperation.Gradient, p, GradientScheme.Difference).unsqueeze(1)
        fit = applyPinv(rhs, moment)
        # Reuse the fitted contact slope in the analytic face trace, as in the PCBI tank audit.
        face_rhs = fit @ trace.transpose(0, 1)
        grad = applyPinv(rhs + face_rhs.sum(0), combined).squeeze(1)
        implicit_faces = torch.stack([vol[:, None] * applyPinv(r, combined).squeeze(1) for r in face_rhs], 1)
        modes = {'mirror': (af + aw, mirror_faces), 'product': (product, mirror_faces),
                 'affine_fit': (-grad / rho[:, None], implicit_faces)}
        out[label] = {}
        for mode, (a, face) in modes.items():
            loads = face.sum(0)
            forces = s.masses[:, None] * a
            record = dict(acceleration_error_max=float((a-ref_a).norm(dim=1).max()),
                          face_force=loads.tolist(), exact_face_force=ref_face.tolist(),
                          momentum_residual=(forces.sum(0) + loads.sum(0)).tolist(),
                          net_with_original_loads=(forces.sum(0) + mirror_faces.sum((0, 1))).tolist(),
                          work={})
            for name, v in virtual.items():
                original = fluid_rate(v) + mirror_rate(v)
                if mode == 'mirror':
                    paired = original
                elif mode == 'product':
                    # Transpose of the normalized pressure rows, for equal cell volumes.
                    paired = product_rate(v, rho, beta, grad_beta, S, op, fluid_rate, mirror_rate)
                else:
                    # The contact continuation uses the same fitted gradient, so the full
                    # row reduces to M^-1 times the fluid difference-gradient row.
                    torch.testing.assert_close(grad, fit.squeeze(1), atol=tol, rtol=tol)
                    paired = fit_rate(v, rho, moment, gs, fluid_rate)
                kinetic = (forces * v).sum(1)
                def power(rate):
                    internal = vol * p / rho * rate
                    return dict(residual=float((kinetic + internal).double().sum()),
                                scale=float((kinetic.abs() + internal.abs()).double().sum()))
                record['work'][name] = dict(mirror_continuity=power(original), matched_continuity=power(paired))
            out[label][mode] = record
    return dict(face_order=face_names, rho=float(rho[0]), results=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec', type=Path, help='Exported analytic square-box caseSpec.json')
    parser.add_argument('output', type=Path)
    parser.add_argument('--precision', default='float64', choices=('float32','float64'))
    args = parser.parse_args()
    case, _ = tank_case(args.output.parent, shifting=True)
    spec = CaseSpec.load(args.spec).merged(precision=args.precision, plot=False, video=False, progress=False,
                                          nSteps=1, tLimit=None, exportRoot=str(args.output.parent))
    rows = {}

    def initialize(ctx, system):
        case.initialConditions(ctx, system)
        system.state.densities.fill_(1.05 * ctx.schemeConfig.fluid.restDensity)
        system.state.masses.mul_(1.05)
        original = ctx.stepFunction
        def observed(system, dt, config, schemeConfig, verbose=False, stageIndex=None):
            result = original(system, dt, config, schemeConfig, verbose, stageIndex)
            if not rows:
                rows.update(audit(ctx, result))
            return result
        ctx.bundle = replace(ctx.bundle, stepFunction=observed)

    result = run(replace(case, buildSystem=partial(build, analytic=True), initialConditions=initialize), spec)
    assert result.nSteps == 1 and not result.diverged and rows
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
