"""Independent area oracle for the actual foundation throughput fixtures.

Numerical quadrature lives only in this validation script. No production plan,
primitive, translated weight or material product is used to form references.
"""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import warp as wp
import warpSPHBoundaries
from warpSPHBoundaries.fluxbridge import (
    Geometry, Evaluator, Request, PolynomialField, FieldEvaluator,
    ResistanceMaterial, AffineResistanceMaterial,
)


def error(actual, expected):
    return float(np.max(abs(actual-expected)/(1+abs(expected))))


@lru_cache(None)
def references(precision, order):
    dtype = np.dtype(precision).type
    t, w = np.polynomial.legendre.leggauss(order)
    a, b = np.meshgrid((t+1)/2, (t+1)/2, indexing='ij')
    wa, wb = np.meshgrid(w/2, w/2, indexing='ij')
    s = np.column_stack((2*a.ravel(), (2*(1-a)*b).ravel()))
    measure = (4*(1-a)*wa*wb).ravel()
    N = np.column_stack((1-(s[:, 0]+s[:, 1])/2, s[:, 0]/2, s[:, 1]/2))
    skeleton = N @ np.array([[.1, .2], [.3, .4], [.2, .1]])
    mass, velocity, gradient = float(dtype(.7)), float(dtype(.4)), float(dtype(.1))
    result = {key: [] for key in ('occupancy', 'field', 'point', 'affine')}
    for k in range(17):
        q = np.array([.2+.02*k/17, .3], dtype=dtype).astype(float)
        r = s-q
        radius = np.linalg.norm(r, axis=1)
        weight = measure * (7/np.pi) * np.maximum(1-radius, 0)**4 * (1+4*radius)
        result['occupancy'].append([np.sum(weight)])
        result['field'].append(weight @ np.column_stack((1+.3*s[:, 0]**3, 2-.2*s[:, 0]**3)))
        for family in ('point', 'affine'):
            relative = velocity-skeleton
            if family == 'affine': relative = relative + gradient*np.sum(r, axis=1)[:, None]
            drag = relative*np.array([2., 3.])
            force = -mass*(weight @ drag)
            reaction = mass*np.einsum('n,na,nj->aj', weight, N, drag)
            power = mass*np.sum(weight*np.sum(relative*drag, axis=1))
            G = -mass*np.einsum('n,ni,nj->ij', weight, drag, r)
            result[family].append((force, reaction, power, G))
    return result


def main(args):
    package_root = Path(warpSPHBoundaries.__file__).resolve().parents[1]
    rows = []
    for precision, budget in (('float32', 1e-5), ('float64', 1e-10)):
        high, low = references(precision, 512), references(precision, 360)
        for family in ('occupancy', 'field', 'point', 'affine'):
            receipt = json.loads((args.receipts/f'{args.label}-{args.device.replace(":", "")}-{precision}-{family}.json').read_text())
            for name, sha in receipt['source_files'].items():
                if hashlib.sha256((package_root/name).read_bytes()).hexdigest() != sha:
                    raise ValueError('measured and validated source differ: '+name)
            measured = receipt['rows'][-1]; n, e = measured['queries'], measured['elements']
            geo = Geometry([[[0., 0.], [2., 0.], [0., 2.]]] * e, 2)
            opts = dict(precision=precision, device=args.device)
            if family == 'occupancy': owner = Evaluator(geo, [Request((0, 0))], **opts); ev = owner
            elif family == 'field':
                owner = FieldEvaluator(PolynomialField(geo, [{(0, 0): [1., 2.], (3, 0): [.3, -.2]}] * e), **opts)
                ev = owner.evaluator
            else:
                kind = AffineResistanceMaterial if family == 'affine' else ResistanceMaterial
                owner = kind(geo, [[np.diag([2., 3.])]]*e, np.tile([[[.1, .2], [.3, .4], [.2, .1]]], (e, 1, 1))).compile(**opts)
                ev = owner.evaluator.evaluator
            x = wp.array([[.2+.02*(i%17)/17, .3, 0.] for i in range(n)], dtype=ev.api.vec, device=ev.device)
            h = wp.full(n, 1., dtype=ev.api.real, device=ev.device)
            b = owner.prepare_device(x, h, pair_capacity=n*e)
            ids = np.arange(n)%17; counts = np.bincount(ids, minlength=17)
            def expected(ref):
                if family in ('occupancy', 'field'): return [e*np.asarray(ref[family])[ids]]
                f, react, power, G = map(np.asarray, zip(*ref[family]))
                react = np.broadcast_to(np.einsum('k,kaj->aj', counts, react), (e, 3, 2))
                return [e*f[ids], react, e*power[ids]] + ([e*G[ids]] if family == 'affine' else [])
            if family in ('occupancy', 'field'): observed = [b.launch()]
            else:
                u = wp.full((n, 2), .4, dtype=ev.api.real, device=ev.device)
                m = wp.full(n, .7, dtype=ev.api.real, device=ev.device)
                L = wp.full((n, 2, 2), .1, dtype=ev.api.real, device=ev.device)
                out = b.apply_device(u, m, L) if family == 'affine' else b.apply_device(u, m)
                observed = [out[0], out[2], out[3], out[1]] if family == 'affine' else list(out)
            targets, coarse = expected(high), expected(low)
            errors = [error(a.numpy(), v) for a, v in zip(observed, targets)]
            uncertainty = max(error(a, c) for a, c in zip(targets, coarse))
            rows.append(dict(family=family, precision=precision, queries=n, elements=e, budget=budget,
                             output_scaled_errors=errors, maximum_scaled_error=max(errors), oracle_refinement=uncertainty,
                             passed=max(errors)<=budget and uncertainty<=budget/10, source_sha256=receipt['source_sha256']))
    report = dict(label=args.label, device=args.device, rows=rows,
                  oracle='Independent explicit triangle P1 barycentric basis and PSD diagonal D; direct 360/512 Duffy area quadrature. Validates the exact throughput inputs/all material outputs, not only one interaction.')
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(rows, indent=2))
    if any(not row['passed'] for row in rows): raise SystemExit(1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--receipts', type=Path, required=True)
    p.add_argument('--label', required=True); p.add_argument('--device', required=True); p.add_argument('--output', type=Path, required=True)
    main(p.parse_args())
