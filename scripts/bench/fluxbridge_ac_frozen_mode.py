"""Independent frozen-geometry ACSPH mode analysis of an actual captured step.

Validation only: CPU float64 matrices and angular-quadrature wall oracles never
enter production. This is the current unshifted fixed-C2 rectangle, equal-volume
unit-density fluid, nonConservative pressure, wall-only cavitation model. Pressure-zero rows
stick in the tangent. Position feedback and viscosity are omitted explicitly;
this diagnostic predicts a local convergence tail, not complete-solver stability.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from warpSPHBoundaries.validation.acsph import (
    area_moments, positive_pressure_moments, pressure_chord_curvature,
)


def frozen_operators(saved, state, order, signed=False):
    """Independent physical Jacobians; all widening is oracle arithmetic."""
    x, v, p = (state[k].double() for k in ('x', 'v', 'p'))
    h, rho = (saved[k].double() for k in ('h', 'rho'))
    volume = saved['m'].double() / rho
    a = saved['body'][0].double()
    for name, value in (('support', h), ('density', rho), ('volume', volume)):
        if not torch.equal(value, value[0].expand_as(value)):
            raise ValueError(f'This reference requires constant {name}')
    if float(rho[0]) != 1:
        raise ValueError('This captured-case reference requires rho=rho0=1 and wall packing=1')
    if not torch.equal(saved['body'], saved['body'][0].expand_as(saved['body'])):
        raise ValueError('This reference requires uniform body acceleration')
    n = len(x)
    index = torch.arange(n)
    lo, hi = (q.tolist() for q in saved['domain'])
    moments = torch.tensor([
        area_moments(q.tolist(), float(radius), lo, hi, order=order)
        for q, radius in zip(x, h)
    ], dtype=torch.float64)
    displacement = x[:, None, :] - x[None, :, :]
    radius = displacement.norm(dim=-1)
    z = radius / h[:, None]
    pair = (-140 / (math.pi * h[:, None, None]**4)
            * (1-z).clamp_min(0)[:, :, None]**3
            * displacement * volume[None, :, None])
    pair[z >= 1] = 0
    geometry = pair.sum(1)
    covariance = (-torch.einsum('ijk,ijl->ikl', pair, displacement)
                  + moments[:, 2:6].reshape(n, 2, 2).transpose(1, 2))
    rhs = pair.transpose(1, 2).clone()
    rhs[index, :, index] -= geometry
    gradient = torch.linalg.solve(covariance, rhs)
    diffusion = (-torch.einsum('ikn,ijk->in', gradient, pair)
                 - torch.einsum('jkn,ijk->in', gradient, pair))
    ratio = (displacement * pair).sum(-1) / radius.square().clamp_min(1e-30)
    diffusion -= 2 * ratio
    diffusion[index, index] += 2 * ratio.sum(1)
    diffusion -= torch.einsum('ik,ikn->in', moments[:, :2], gradient)
    positive = torch.tensor([
        positive_pressure_moments(q.tolist(), float(radius), float(pressure),
                                  a.tolist(), lo, hi, order=order)[2:]
        for q, radius, pressure in zip(x, h, p)
    ], dtype=torch.float64)
    chord = torch.tensor([
        pressure_chord_curvature(q.tolist(), float(radius), float(pressure),
                                 a.tolist(), lo, hi, order=order)
        for q, radius, pressure in zip(x, h, p)
    ], dtype=torch.float64)
    coupling = positive + (p > 0)[:, None] * moments[:, :2]
    if signed:
        coupling = 2 * moments[:, :2]
    k1 = saved['k1'].double()
    k2 = saved['k2'].double()
    if saved['taper'] is not None:
        k2 = k2 * saved['taper'].double()
    force = -pair.transpose(1, 2).clone() / rho[:, None, None]
    force[index, :, index] -= (geometry + coupling) / rho[:, None]
    rate = -k1[:, None, None] * rho[:, None, None] * pair
    rate[index, index, :] += k1[:, None] * rho[:, None] * (geometry + coupling)
    return dict(force=force.reshape(2*n, n), rate=rate.reshape(n, 2*n),
                diffusion=k2[:, None]*diffusion,
                source=torch.zeros_like(p) if signed else k1*rho*(v*chord).sum(1),
                keep=torch.ones_like(p, dtype=torch.bool) if signed else p != 0,
                covariance=covariance, raw_diffusion=diffusion,
                geometry=geometry, wall=moments[:, :2], coupling=coupling)


def tangent(operators, alpha, dtau):
    """Exact current midpoint tangent with frozen diffusion/BDF and source diagonal."""
    keep = operators['keep']
    force = operators['force'][:, keep]
    rate = operators['rate'][keep]
    diffusion = operators['diffusion'][keep][:, keep]
    source = operators['source'][keep]
    np, nv = force.shape[1], force.shape[0]
    ip, iv = torch.eye(np, dtype=torch.float64), torch.eye(nv, dtype=torch.float64)
    pressure = torch.cat((ip, torch.zeros((np, nv), dtype=torch.float64)), 1)
    velocity = torch.cat((torch.zeros((nv, np), dtype=torch.float64), iv), 1)
    continuous = torch.cat((torch.cat((diffusion+torch.diag(source), rate), 1),
                            torch.cat((force, -alpha*iv), 1)), 0)
    a1, a2 = 1 + .5*dtau*alpha, 1 + dtau*alpha
    negative = source.clamp_max(0)
    kp1 = ((torch.diag(source)@pressure + rate@velocity + diffusion@pressure)
           / (a1-.5*dtau*negative)[:, None])
    kv1 = (force@pressure-alpha*velocity) / a1
    kp2 = ((torch.diag(source)@pressure + rate@velocity + diffusion@pressure
            + .5*dtau*rate@kv1 + .5*dtau*torch.diag(source-negative)@kp1)
           / (a2-dtau*negative)[:, None])
    kv2 = (force@pressure+.5*dtau*force@kp1-alpha*velocity) / a2
    midpoint = torch.cat((pressure+dtau*kp2, velocity+dtau*kv2), 0)
    return continuous, midpoint


def modes(matrix, keep, discrete):
    values, vectors = torch.linalg.eig(matrix)
    ordering = torch.argsort(values.abs() if discrete else values.real, descending=True)
    result = []
    for i in ordering[:5]:
        pressure = torch.zeros(len(keep), dtype=torch.float64)
        pressure[keep] = vectors[:int(keep.sum()), i].abs()
        nodes = torch.topk(pressure, 5).indices
        result.append(dict(real=float(values[i].real), imag=float(values[i].imag),
                           magnitude=float(values[i].abs()), pressure_nodes=nodes.tolist(),
                           relative_pressure=(pressure[nodes]/pressure.max()).tolist()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Complete .cap.pt')
    parser.add_argument('--state', type=Path, required=True, help='Replay result .pt')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--order', type=int, default=192)
    parser.add_argument('--trace', type=Path, help='Optional long replay JSON')
    parser.add_argument('--signed-control', action='store_true',
                        help='Different wall model at the same geometry; not a clipped solve')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a fresh evidence path')
    torch.set_num_threads(1)
    saved = torch.load(args.input, map_location='cpu', weights_only=True)
    state = torch.load(args.state, map_location='cpu', weights_only=True)
    operators = frozen_operators(saved, state, args.order, args.signed_control)
    continuous, midpoint = tangent(operators, saved['bdf'][0], saved['dtau'])
    focus = int(state['p'].argmin())
    report = dict(kind='independent-frozen-geometry-ac-wall-mode',
                  reference_arithmetic='CPU float64; validation only',
                  omissions=['position feedback', 'viscosity', 'active-set changes'],
                  angular_order=args.order, zero_pressure_rows=int((~operators['keep']).sum()),
                  wall_model='signed control' if args.signed_control else 'wall-only cavitation',
                  diffusion_constant_error=float(operators['raw_diffusion'].sum(1).abs().max()),
                  max_covariance_condition=float(torch.linalg.cond(operators['covariance']).max()),
                  leading_continuous=modes(continuous, operators['keep'], False),
                  leading_midpoint=modes(midpoint, operators['keep'], True),
                  focus=dict(row=focus, pressure=float(state['p'][focus]),
                             fluid_gradient_sum=operators['geometry'][focus].tolist(),
                             wall_gradient=operators['wall'][focus].tolist(),
                             active_wall_coupling=operators['coupling'][focus].tolist(),
                             force_column_norm=float(operators['force'][:, focus].norm()),
                             diffusion_diagonal=float(operators['raw_diffusion'][focus, focus])),
                  provenance={})
    paths = [args.input, args.state, Path(__file__),
             Path(__import__('warpSPHBoundaries.validation.acsph', fromlist=['x']).__file__)]
    if args.trace:
        rows = json.loads(args.trace.read_text())['rows']
        end, start = rows[-1], rows[-min(138, len(rows))]
        report['observed_tail'] = dict(start=start['iteration'], end=end['iteration'],
            contraction=10**((end['epsilon']-start['epsilon'])/(end['iteration']-start['iteration'])))
        paths.append(args.trace)
    report['provenance'] = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        json.dump(report, output, indent=2)
    print(json.dumps({k: report[k] for k in ('focus', 'leading_midpoint', 'observed_tail') if k in report}, indent=2))


if __name__ == '__main__':
    main()
