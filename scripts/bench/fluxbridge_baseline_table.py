"""Build the operator baseline directly from pinned performance/error receipts.

No numerical runtime dependency. Generated tables and raw evidence stay outside
this checkout. Small batches are latency data, never GPU throughput references.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

FAMILIES = {
    'occupancy': 'Density / occupancy (1 output)',
    'wall': 'Kernel bundle (17 outputs)',
    'field': 'P3 physical monomial field (10 outputs)',
    'degree9': 'Degree-nine field (55 outputs)',
    'point': 'P3 point material',
    'affine': 'P3 affine material',
    'cone': 'Cone gradient (2 outputs)',
    'support': 'Support area (1 output)',
}
HIGH = {'degree9', 'point', 'affine'}


def timing(row, scheme='current', device=False):
    samples = row.get('interleaved_' + scheme)
    if samples:
        return median(median(s['device_event_ms']) if device else s['median_ms'] for s in samples)
    if scheme != 'current':
        return None
    return median(row['warm']['device_event_ms']) if device else row['warm']['median_ms']


def rate(row, scheme='current', device=False):
    ms = timing(row, scheme, device)
    return None if ms is None else row['interactions'] / ms / 1000


def number(value):
    if value is None:
        return '—'
    formatted=f'{value:.6g}' if value<.01 else f'{value:,.3f}'
    return formatted + (' †' if value < 1 else '')


def table(lines, headers, rows):
    lines.extend(['', '| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|'])
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    lines.append('')


def main(args):
    inputs = {str(p): json.loads(p.read_text()) for p in args.performance + args.accuracy + args.conditioning + args.jets}
    runtimes = {d['source']['runtime_sha256'] for d in inputs.values()}
    if len(runtimes) != 1:
        raise ValueError('Do not combine different runtime sources in one baseline')
    performance = []
    for p in args.performance:
        d = inputs[str(p)]
        device = 'cuda' if d['hardware']['device'].startswith('cuda') else 'cpu'
        for r in d['rows']:
            if 'warm' in r:
                performance.append(dict(r, receipt=str(p), device_group=device))
    accuracy = [(inputs[str(p)]['device'], r) for p in args.accuracy for r in inputs[str(p)]['rows']]
    conditioning = [(inputs[str(p)]['device'], r) for p in args.conditioning for r in inputs[str(p)]['rows']]
    selected = {}
    for device in ['cpu', 'cuda']:
        for family in FAMILIES:
            for precision in ['float32', 'float64']:
                candidates = [r for r in performance if r['device_group'] == device and r['family'] == family and r['precision'] == precision]
                if device == 'cuda' and family in HIGH:
                    candidates = [r for r in candidates if r['elements'] == 256]
                else:
                    candidates = [r for r in candidates if r['elements'] == 1]
                if not candidates:
                    raise ValueError(f'Missing performance cell: {device}/{family}/{precision}')
                selected[device, family, precision] = max(candidates, key=lambda r: r['queries'])
    def error(family, precision, scheme='current', stress=True):
        values = [r['maximum_scaled_error'] for _, r in accuracy if r['family'] == family and r['precision'] == precision and r['scheme'] == scheme]
        if stress and scheme == 'current':
            values.extend(r['error'] for _, r in conditioning if r['family'] == family and r['precision'] == precision)
        return max(values) if values else None
    def error_text(family, precision, scheme='current', stress=True):
        value = error(family, precision, scheme, stress)
        if value is None:
            return '—'
        budget = 1e-5 if precision == 'float32' else 1e-10
        return f'{value:.3e}' + (' **FAIL**' if value > budget else '')
    lines = [
        '# FluxBridge operator baseline — 14 November 2026',
        '',
        '**This is a measured prepared-action baseline, not acceptance of the canonical execution path.**',
        'Host geometry/material assembly, host search, FP32 search promotion, host total-energy reduction and host wrappers violate the execution contract. W^5 and other missing consumers remain missing.',
        '',
        'One interaction means one query–triangle pair, regardless of output count. All rates below are **millions of interactions/s**. † marks every rate below one million/s as suspicious; it is not accepted performance.',
        'CPU rates use synchronized wall time. CUDA rates use device events around the full prepared action, including its launch gaps and deterministic reductions. Interleaved current/control medians are used where available; raw wall/event samples remain in the linked JSON.',
        'C2/W2, h=1; queries are 0.2 plus seeded jitter within ±0.015 in each coordinate. Triangles have vertices (0,0),(2,0),(0,2). Distributed runs translate 256 triangles by 3 units, assigning queries evenly among them. Empty fraction is zero.',
        'CPU references use 2,048 interactions (cone/support: 32,768). CUDA uses 1,048,576 for density/kernel/P3-field/cone/support and 524,288 interactions over 256 elements for degree-nine/material actions. These are largest measured batches, not a claim of asymptotic peak throughput.',
        'Material prepared actions include fluid force, element test reactions, affine gradient loads and **per-query power**. Total dissipation summation and supplied reconstruction-transpose assembly are not included; current convenience wrappers perform them on the host.',
        '',
        '## Current operator baseline',
        'Errors are max |value-reference|/(1+|reference|), including measured thin/rotated material stress. Budgets remain 1e-5 (FP32), 1e-10 (FP64). Accuracy fixtures and throughput input sets are distinct: finite fixture passes do not certify every timed input, translated distributed geometry or arbitrary conditioning.',
    ]
    table(lines, ['Operator', 'CPU FP32 M/s', 'CPU FP64 M/s', 'CUDA FP32 M/s', 'CUDA FP64 M/s', 'FP32 error', 'FP64 error'], [
        [name] + [number(rate(selected[d, f, p], device=d == 'cuda')) for d, p in [('cpu', 'float32'), ('cpu', 'float64'), ('cuda', 'float32'), ('cuda', 'float64')]] + [error_text(f, p) for p in ['float32', 'float64']]
        for f, name in FAMILIES.items()])
    lines.extend(['## Pinned generic analytic control versus current',
                  'Same dtype, output bundle, geometry, candidates and batch size within each comparison. Cells show **generic → current M/s**. The generic FP32 material control fails even the ordinary fixture; current FP32 material fails conditioning stress. Those cost comparisons are not accuracy-qualified speedups. The control has no valid cone/support normalization.'])
    table(lines, ['Operator', 'CPU FP32 generic → current', 'CPU FP64 generic → current', 'CUDA FP32 generic → current', 'CUDA FP64 generic → current'], [
        [name] + [' → '.join(number(rate(selected[d, f, p], scheme=s, device=d == 'cuda')) for s in ['control', 'current']) for d, p in [('cpu', 'float32'), ('cpu', 'float64'), ('cuda', 'float32'), ('cuda', 'float64')]] for f, name in FAMILIES.items()])
    lines.extend(['## Ordinary operator accuracy',
                  'Density/kernel: five independent 70-digit frozen query positions. Fields: 10/55 physical monomial outputs from independent frozen centered moments at (0.2,0.2). Cone/support: nine flat-cut heights with 70/90-digit elementary references. Materials: PSD P3 resistance and P3 skeleton, independent Duffy orders 360/512; includes force/reactions/power and nonzero supplied affine gradient. Material oracle refinement is recorded separately.'])
    table(lines, ['Operator', 'Current FP32 max CPU/CUDA', 'Current FP64 max CPU/CUDA', 'Generic FP32 max CPU/CUDA', 'Generic FP64 max CPU/CUDA'], [
        [name] + [error_text(f, p, scheme=s, stress=False) for s, p in [('current', 'float32'), ('current', 'float64'), ('generic', 'float32'), ('generic', 'float64')]] for f, name in FAMILIES.items()])
    lines.extend(['Current/control differences on the actual timed CUDA inputs are below. Agreement is not an independent oracle. In particular the distributed FP32 material discrepancy reaches 1.77e-2; those throughput cells cannot be treated as accuracy-qualified support.'])
    table(lines, ['Operator', 'Timed FP32 current/control difference', 'Timed FP64 current/control difference'], [
        [name]+[f"{selected['cuda',f,p]['control_current_scaled_difference']:.3e}" if 'control_current_scaled_difference' in selected['cuda',f,p] else '—' for p in ['float32','float64']]
        for f,name in FAMILIES.items()])
    lines.append('## Conditioning failures — remain unaccepted')
    stress_rows = []
    for f in ['point', 'affine']:
        for case in ['small', 'thin', 'rotated']:
            values = []
            for device, precision in [('cpu', 'float32'), ('cuda:0', 'float32'), ('cpu', 'float64'), ('cuda:0', 'float64')]:
                r = next(r for d, r in conditioning if d == device and r['family'] == f and r['case'] == case and r['precision'] == precision)
                values.append(f"{r['error']:.3e}" + (' **FAIL**' if not r['accepted'] else ''))
            uncertainty = max(r['oracle_refinement'] for _, r in conditioning if r['family'] == f and r['case'] == case)
            stress_rows.append([f, case, *values, f'{uncertainty:.3e}'])
    table(lines, ['Material', 'Case', 'CPU FP32', 'CUDA FP32', 'CPU FP64', 'CUDA FP64', 'Oracle 720/1024 difference'], stress_rows)
    lines.append('## Four-kernel raw-moment/gradient/Hessian fixture gate')
    jet_rows = []
    for kernel in ['w2', 'w4', 'w6', 'cubic']:
        values = []
        for device, precision in [('cpu', 'float32'), ('cuda:0', 'float32'), ('cpu', 'float64'), ('cuda:0', 'float64')]:
            values.append(max(r['maximum_scaled_error'] for p in args.jets if inputs[str(p)]['device'] == device for r in inputs[str(p)]['rows'] if r['precision'] == precision and r['kernel'] == kernel))
        jet_rows.append([kernel, *[f'{v:.3e}' for v in values]])
    table(lines, ['Kernel', 'CPU FP32', 'CUDA FP32', 'CPU FP64', 'CUDA FP64'], jet_rows)
    lines.extend(['415 independently frozen channels/kernel in both compact modes, through degree nine and derivative order two. This raw-moment pass does not override the physical-material failures.', '## CUDA scaling (FP32 / FP64 M/s)',
                  'A 128-pair measurement is retained only as latency evidence. In this sweep several rates still rise at the largest batch; do not label them plateau or peak measurements. One-element material reduction gets slower per interaction as that serial reduction grows.'])
    scale_rows = []
    for family, elements in [(f, 1) for f in FAMILIES] + [(f, 256) for f in ['degree9', 'point', 'affine']]:
        cells = []
        for count in [2048, 32768, 131072, 524288, 1048576]:
            pair = []
            for precision in ['float32', 'float64']:
                matches = [r for r in performance if r['device_group'] == 'cuda' and r['family'] == family and r['elements'] == elements and r['queries'] == count and r['precision'] == precision]
                pair.append(number(rate(matches[-1], device=True)) if matches else '—')
            cells.append(' / '.join(pair))
        scale_rows.append([family, elements, *cells])
    table(lines, ['Operator', 'Elements', '2,048', '32,768', '131,072', '524,288', '1,048,576'], scale_rows)
    lines.extend(['## Preparation, wall latency and storage — FP64 references',
                  'Static setup below may reuse the exact plan/JIT cache. Search is the Python/NumPy host builder, not device search. Preparation includes allocation/upload/host checks. These costs are not included in warmed action rates. Static/device-owned storage excludes allocator reservation/peak and caller-owned inputs.'])
    prep_rows = []
    for family in FAMILIES:
        r = selected['cuda', family, 'float64']
        wall = timing(r)
        e2e = r['search_ms'] + r['prepare_ms'] + wall
        prep_rows.append([family, r['queries'], r['elements'], f"{r['static_ms']:.3f}", f"{r['search_ms']:.3f}", f"{r['prepare_ms']:.3f}", f'{wall:.3f}', number(r['interactions'] / e2e / 1000), f"{r['static_storage_bytes']/2**20:.3f}", f"{r['storage_bytes']/2**20:.3f}", r['counters']['launches']])
    table(lines, ['Operator', 'Pairs', 'Elements', 'Static ms', 'Host search ms', 'Prepare ms', 'Warm wall ms', 'Search+prepare+action M/s', 'Static MiB', 'Batch MiB', 'Launches'], prep_rows)
    lines.append('## Separated CUDA kernel costs — FP64 references (device ms)')
    for family in ['field', 'degree9', 'point', 'affine']:
        r = selected['cuda', family, 'float64']
        lines.append(f"{family}: {r['queries']:,} pairs / {r['elements']} elements. Separate-stage samples do not sum exactly to the complete-action median.")
        table(lines, ['Kernel in action order', 'Device ms'], [[s['kernel'], f"{median(s['timing']['device_event_ms']):.6f}"] for s in r.get('kernel_stages', [])])
    bad = [(r['receipt'], r['family'], r['precision'], r['queries'], r['counters']) for r in performance if any(v for k, v in r['counters'].items() if k != 'launches')]
    if bad:
        raise ValueError(f'Allocation/copy/readback/synchronization in measured action: {bad}')
    lines.extend(['All audited warmed prepared actions had zero counted allocations, allocator calls, copies, host readbacks and device synchronizations. This does not cover preparation, convenience wrappers or process peak memory. Changed-input/reusable-buffer checks are separate executable tests.',
                  'The composed material/transpose Python actions still call NumPy for shape metadata; the execution audit rejects this under the literal no-NumPy rule. The counters above did not test that rule.',
                  '## Missing or rejected operators',
                  '| Operator/cell | Accuracy | Throughput |', '|---|---|---|',
                  '| W^5 tensile profile | No runtime implementation; prior formulas rejected | Not measurable; requests fail before compilation/allocation |',
                  '| Angular-wedge support area | Missing | Not measured |',
                  '| Morris/alpha no-slip closure moments/frame contractions | Missing | Not measured; Laplacian/Hessians are different physical laws |',
                  '| Canonical contact/body/moving periodic state | Missing/incomplete | Not measured |',
                  '| Uniform selected-dtype moving GPU search / complete consumer assembly | Fails execution contract | No qualified end-to-end rate |',
                  '| Polygons/discs/tetrahedra/triangle skins/cylinders | Not qualified by this triangle baseline | Deferred; no inferred rates |',
                  '', '## The rejected six-second path and earlier billion-pair results',
                  'Rejected C6 W^5: 6.092 seconds for one interaction = 0.164 interactions/s = 0.000000164 M/s. That is 6.092 million times slower than even 1 M/s. It was withdrawn; there is no same-operator replacement speedup to claim.',
                  'The 26 October shared-edge Warp prototype wrote all 28 W6 tetrahedron outputs at 1,048,576 pairs: raw FP32 canonical 4,862 M/s, mixed 2,375 M/s; matched FP64 122.7 / 64.6 M/s. Raw FP32 failed 799/3,248 scalar outputs, worst Hessian error 2.103e-3. FP64 passed its finite references, worst CPU/CUDA 6.624e-12 / 3.002e-12. Search, reduction and material assembly were absent. The earlier W6/P1 fused prototype reported 6,772 M/s in accuracy-failing raw FP32.',
                  'Those prototypes shared finite edge recurrences in generated local scalars, with no per-pair primitive scratch. The current triangle path still interprets metadata and stores per-pair scratch: it has not inherited that complete specialization. Geometry/kernel/output differences prevent a matched regression ratio. Historical results are architectural/performance evidence, not current qualification or a reason to restore removed dispatch.',
                  '', '## Source and reproduction',
                  f'Runtime source SHA256: `{next(iter(runtimes))}`. HEAD is `{inputs[str(args.performance[0])]["source"]["head"]}` plus the recorded dirty-source manifest. All primary performance/error receipts use that exact runtime hash; the separate endpoint-sharing comparison identifies its before source explicitly.',
                  'CPU: Intel Core Ultra 9 285K. CUDA: NVIDIA RTX PRO 6000 Blackwell Workstation Edition. Warp 1.17.0; CUDA toolkit 12.9 / driver 610.43.02. Shared desktop/LLM GPU, unlocked clocks, no exclusive-hardware qualification. Seven repetitions for large runs; eleven for small-batch latency. GPU benchmarks were serialized.',
                  'Rebuild this table with `scripts/bench/fluxbridge_baseline_table.py`; exact commands, environment, control hashes, fixture/source hashes and raw repetitions are in the receipts below. Accuracy and conditioning scripts exit nonzero when failed cells exist; these are not expected-failure acceptance.',
                  'See [execution-audit.md](execution-audit.md) for the explicit failing acceptance audit of the complete canonical call path.',
                  ])
    if args.cache_receipts:
        lines.extend(['## Endpoint-sharing change — measured before/after',
                      'These 128-pair measurements describe change latency only, not GPU throughput. Both sources already reject W^5. The before source repeats ordinary endpoint preparation; the after source shares it once per edge/radius. All numerical outputs in the focused interleaved checks were identical.',
                      'For degree-nine Wendland moments the structural log-helper call bound changes from 1,680 to 6 per interaction (cubic 3,360 to 12). This is a static call bound, not an instruction count or a 280× throughput claim. Existing ordinary FP32/FP64 log-tail helper lengths remain 192/384 coefficients; they are now shared rather than repeated per primitive.'])
        change_rows=[]
        for device in ['cpu','cuda']:
            paths=[args.cache_receipts/f'fluxbridge-withdraw-{which}-cache-{device}.json' for which in ['before','after']]
            before,after=[json.loads(p.read_text()) for p in paths]
            for p,d in zip(paths,[before,after]):inputs[str(p)]=d
            for precision in ['float32','float64']:
                for family in ['occupancy','wall','field','degree9']:
                    a=next(r for r in before['rows'] if r['family']==family and r['precision']==precision and r['queries']==128)
                    b=next(r for r in after['rows'] if r['family']==family and r['precision']==precision and r['queries']==128)
                    x,y=a['warm']['median_ms'],b['warm']['median_ms']
                    change_rows.append([device,precision,family,f'{x:.6f}',f'{y:.6f}',f'{100*(y/x-1):+.2f}%'])
        table(lines,['Device','Precision','Operator','Before wall ms','After wall ms','Change'],change_rows)
        path=args.cache_receipts/'fluxbridge-withdraw-cache-interleaved.json'
        d=json.loads(path.read_text());inputs[str(path)]=d
        focused=[]
        for r in d['rows']:
            x,y=[median(s['device_event_ms'][0] for s in r[which]) for which in ['before','after']]
            focused.append([r['family'],r['precision'],r['queries'],f'{x:.6f}',f'{y:.6f}',f'{100*(y/x-1):+.2f}%'])
        table(lines,['CUDA operator','Precision','Pairs','Before device ms','After device ms','Change (31 interleaved samples)'],focused)
        lines.append('The focused probe confirms small credible device regressions; sharing is not a uniform acceleration. Keep these alerts while completing analytic coverage. Before-cache runtime SHA256: `2da8c6a43993864629c3fe3b53f3dd163c02c69d732cb5d1e1433a5fd94d647b`; after-cache is the primary runtime above. W^5 is absent from both.')
    table(lines, ['Evidence receipt', 'SHA256'], [[f'[{Path(p).name}](raw/{Path(p).name})', hashlib.sha256(Path(p).read_bytes()).hexdigest()] for p in inputs])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('\n'.join(lines) + '\n')
    args.output.with_suffix('.json').write_text(json.dumps(dict(runtime_sha256=next(iter(runtimes)), units='million query-element interactions per second',
        selected=[dict(device=d, family=f, precision=p, receipt=r['receipt'], queries=r['queries'], elements=r['elements'],
                       rate_millions=rate(r, device=d == 'cuda'), suspiciously_slow=rate(r, device=d == 'cuda') < 1,
                       wall_ms=timing(r), error=error(f,p)) for (d,f,p),r in selected.items()]), indent=2) + '\n')
    print(args.output)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['performance', 'accuracy', 'conditioning', 'jets']:
        p.add_argument('--' + name, type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cache-receipts',type=Path)
    main(p.parse_args())
