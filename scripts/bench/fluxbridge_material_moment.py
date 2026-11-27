"""One query from the actual W6 witness; diagnose producer errors only."""
from pathlib import Path
from math import factorial,comb
import json
import argparse, hashlib, sys
import numpy as np
import warp as wp
from warpSPHBoundaries.fluxbridge import Geometry, ResistanceMaterial, monomials
from warpSPHBoundaries.curvbound.kernels import KERNELS
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tests/fluxbridge'))
from test_resident_search import search_for
from test_triangle_primals import material_area_nodes

def main(args):
    data = json.loads(args.fixture.read_text())
    v, D, c, q, u = [np.array(data[k], dtype=np.float32) for k in ('vertices', 'resistance', 'skeleton', 'queries', 'velocity')]
    q = q[args.query]
    u = u[args.query]
    alphas = monomials(2, 9)
    real = wp.float32
    vec = wp.vec3
    device = args.device
    g = Geometry(wp.array(v[None], dtype=real, device=device), 2)
    search, _ = search_for(g, [q], [1.0])
    qw = wp.array([[*q, 0]], dtype=vec, device=device)
    h = wp.ones(1, dtype=real, device=device)
    moments = {}
    coordinates = {}
    for mode in (False, True):
        o = ResistanceMaterial(g, wp.array(D[None], dtype=real, device=device), wp.array(c[None], dtype=real, device=device), resistance_degree=3, velocity_degree=3, precompute=mode).compile(kernel='w6', precision='float32', device=device, search=search)
        b = o.prepare_device(qw, h, pair_capacity=1).batch
        b.refresh_status()
        api = b.owner.api
        ev = b.evaluator
        wp.launch(api.integrate, 1, inputs=[b.q, b.h, ev.facets, ev.starts, b.pq, b.pe, b.shifts, ev.plan, ev.scales, b.work, b.moments, b.moment_values, g.elements, b.neighbors.live_count, b.status, 0], device=device, block_dim=api.integration_block_dim)
        for name, block in [('finite_integrate', api.finite_block_dim), ('reference_integrate', api.reference_block_dim), ('exterior_integrate', api.reference_block_dim)]:
            k = getattr(api, name)
            if k is not None:
                wp.launch(k, 1, inputs=[b.q, b.h, ev.facets, ev.starts, b.pq, b.pe, b.shifts, g.elements, b.work, b.moments, b.neighbors.live_count, b.status, 0], device=device, block_dim=block)
        values=b.moments.numpy()[0]
        key='prepared' if mode else 'controls'
        tag=int(values[55])
        if tag not in (1,5):raise ValueError(f'unsupported diagnostic moment frame {tag}')
        coordinates[key]='query' if tag==1 else 'bernstein'
        moments[key]=values[:55].astype(float)
    uv = np.linalg.solve((v.astype(float)[1:] - v.astype(float)[0]).T, q.astype(float) - v.astype(float)[0])
    lamq = np.array([1 - uv.sum(), *uv])
    shape = KERNELS['w6']

    def truths(order):
        bary, weight = material_area_nodes(order)
        points = bary @ v.astype(float)
        r = np.linalg.norm(points - q.astype(float), axis=1)
        t = np.maximum(1 - r, 0.0)
        W = float(shape.c2_pi) / np.pi * t ** shape.n * sum((float(a) * r ** n for n, a in shape.poly))
        w = weight * abs(np.linalg.det((v.astype(float)[1:] - v.astype(float)[0]).T)) * W
        query = np.array([w @ ((bary[:, 1] - uv[0]) ** a * (bary[:, 2] - uv[1]) ** b) for a, b in alphas])
        B = np.array([w @ (factorial(9) / factorial(9 - a - b) / factorial(a) / factorial(b) * bary[:, 0] ** (9 - a - b) * bary[:, 1] ** a * bary[:, 2] ** b) for a, b in alphas])
        return dict(query=query, bernstein=B)
    truth = truths(args.orders[1])
    coarse = truths(args.orders[0])

    def add(p, q):
        out = p.copy()
        for a, c in q.items():
            out[a] = out.get(a, 0.0) + c
        return out

    def scale(p, v):
        return {a: c * v for a, c in p.items()}

    def mul(p, q):
        out = {}
        for a, c in p.items():
            for b, v in q.items():
                key = (a[0] + b[0], a[1] + b[1])
                out[key] = out.get(key, 0.0) + c * v
        return out
    lam = [{(0, 0): lamq[0], (1, 0): -1.0, (0, 1): -1.0}, {(0, 0): lamq[1], (1, 0): 1.0}, {(0, 0): lamq[2], (0, 1): 1.0}]
    from test_device_materials import lattice
    basis = {}
    for kind in ('lagrange', 'bernstein'):
        rows = []
        for abc in lattice(3):
            p = {(0, 0): float(factorial(3)) if kind == 'bernstein' else 1.0}
            for j, n in enumerate(abc):
                for k in range(n):
                    p = mul(p, scale(lam[j], 1 / (k + 1)) if kind == 'bernstein' else scale(add(scale(lam[j], 3), {(0, 0): -float(k)}), 1 / (k + 1)))
            rows.append(p)
        basis[kind] = rows
    us = [{} for _ in range(2)]
    dp = [[{} for _ in range(2)] for _ in range(2)]
    for node in range(10):
        for i in range(2):
            us[i] = add(us[i], scale(basis['lagrange'][node], float(c[node, i])))
            for j in range(2):
                dp[i][j] = add(dp[i][j], scale(basis['bernstein'][node], float(D[node, i, j])))
    slip = [add({(0, 0): float(u[i])}, scale(us[i], -1.0)) for i in range(2)]
    power = {}
    for i in range(2):
        for j in range(2):
            power = add(power, mul(mul(slip[i], dp[i][j]), slip[j]))
    qc = np.array([power.get(a, 0.0) for a in alphas]) * data['mass']
    # Independent oracle conversion of the original physical polynomial, not
    # a material product export or an execution buffer readback.
    absolute={}
    for (a,b),value in zip(alphas,qc):
        for i in range(a+1):
            for j in range(b+1):
                absolute[i,j]=absolute.get((i,j),0.)+value*comb(a,i)*comb(b,j)*(-uv[0])**(a-i)*(-uv[1])**(b-j)
    bc=np.array([sum(value*comb(i,a)*comb(j,b)/(comb(9,a+b)*comb(a+b,a)) for (a,b),value in absolute.items() if a<=i and b<=j) for i,j in alphas])
    report = dict(query=q.tolist(), local_query=uv.tolist(), schemes={},scope='Producer-only projection onto an independent original-control polynomial; prepared-coefficient and contraction rounding are separate physical-action checks.')
    coefficient_map={'query':qc,'bernstein':bc}
    for key in moments:
        basis=coordinates[key];coefs=coefficient_map[basis]
        error = moments[key] - truth[basis]
        contrib = coefs * error
        indices = np.argsort(abs(contrib))[-6:][::-1]
        report['schemes'][key] = dict(coordinates=basis,oracle_refinement=float(abs(coarse[basis] - truth[basis]).max()), reference_power=float(coefs @ truth[basis]), reconstructed_power=float(coefs @ moments[key]), max_moment_error=float(abs(error).max()), projected_power_error=float(contrib.sum()), largest=[dict(alpha=alphas[j], coefficient=float(coefs[j]), moment_error=float(error[j]), power_contribution=float(contrib[j])) for j in indices])
    report['sources'] = {}
    for module in ('warpSPHBoundaries', 'warpSPHCore'):
        source = Path(__import__(module).__file__).resolve().parents[2]
        files = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((source / 'src').rglob('*.py'))}
        report['sources'][module] = dict(root=str(source), sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), files=files)
    index = alphas.index(tuple(args.alpha))
    for key in moments:
        basis=coordinates[key];coefs=coefficient_map[basis]
        item = report['schemes'][key]
        item['selected_moment'] = dict(alpha=args.alpha, actual=float(moments[key][index]), expected=float(truth[basis][index]), coefficient=float(coefs[index]), power_contribution=float(coefs[index] * (moments[key][index] - truth[basis][index])))
        item['normalized_projected_power_error'] = abs(item['projected_power_error']) / (1 + abs(item['reference_power']))
        assert item['oracle_refinement'] < 1e-11, 'oracle did not converge'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: dict(selected_moment=value['selected_moment'], projected_power_error=value['projected_power_error']) for key, value in report['schemes'].items()}, indent=2))
    if any((item['normalized_projected_power_error'] > 1e-05 for item in report['schemes'].values())):
        raise SystemExit('Moment witness fails the unchanged physical power budget')
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, default=Path(__file__).resolve().parents[2] / 'tests/fixtures/fluxbridge/w6_regular_p3.json')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--query', type=int, default=23)
    parser.add_argument('--alpha', type=int, nargs=2, default=[1, 3], help='Selected query exponent or Bernstein index (implicit lambda0 exponent is 9-a-b)')
    parser.add_argument('--orders', type=int, nargs=2, default=[360, 512])
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
