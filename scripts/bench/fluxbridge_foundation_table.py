"""Render directly readable foundation evidence from pinned raw receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def milliseconds(timing, device):
    return statistics.median(timing['device_event_ms']) if device == 'cuda0' else timing['median_ms']


def main(args):
    root = args.receipts.resolve()
    records = {}
    for label in ('checkpoint', 'repair'):
        for device in ('cpu', 'cuda0'):
            for precision in ('float32', 'float64'):
                for family in ('occupancy', 'field', 'point', 'affine'):
                    path = root / f'{label}-{device}-{precision}-{family}.json'
                    records[label, device, precision, family] = json.loads(path.read_text())
    for label in ('checkpoint', 'repair'):
        hashes = {record['source_sha256'] for key, record in records.items() if key[0] == label}
        if len(hashes) != 1: raise ValueError(f'{label}: inconsistent measured source snapshots')
    workload = {}
    for label in ('checkpoint', 'repair'):
        for device in ('cpu', 'cuda0'):
            data=json.loads((root/f'{label}-{device}-workload-accuracy.json').read_text())
            for row in data['rows']:
                if row['source_sha256'] != records[label,device,row['precision'],row['family']]['source_sha256']:
                    raise ValueError('accuracy and throughput sources differ')
                workload[label,device,row['precision'],row['family']]=row
    def rate(row, stage):
        value = row[stage]['million_interactions_s']
        return f'{value:.3f}' + (' †' if value < 1 else '')
    lines = ['# Shared device-buffer foundation: checkpoint versus repair', '',
             'Checkpoint: `7e34e3c`. This is a partial F1/F2 implementation, not foundation acceptance. Geometry/material construction, selected-type sparse/periodic search, device material products and complete assembly remain unresolved. The dense path already existed; its host fabrication and reverse sorting were removed. It is not a production substitute for spatial search.', '',
             'Fixture: C2 kernel, identical overlapping triangles, all counted query–element candidates active. Density: one occupancy output. Field: degree-three, two components. Point/affine: P0 resistance and P1 skeleton/test controls; all force/reaction/per-query-power outputs, plus supplied affine gradient load. This concentrated fixture is different from the P3/distributed operator baseline. Do not replace that baseline with these rates.', '',
             'CPU: 1,024 queries × 8 elements = 8,192 interactions. CUDA: density scales through 262,144 queries × 16 elements = 4,194,304 interactions; field/material uses 65,536 queries × 8 elements = 524,288 interactions. Each timing uses 21 warmed samples. CPU rates use wall time; CUDA rates use device events. Submission and synchronized wall samples are also in the raw receipts. Preparation is one warmed complete allocation/preparation measurement, including its completion fence. No peak-memory or statistical-significance claim.', '',
             'Hardware: Intel Core Ultra 9 285K; NVIDIA RTX PRO 6000 Blackwell Workstation Edition, Warp 1.17.0. The desktop/LLM GPU is shared; measurements are serial but hardware is not exclusive. Largest measured batches do not establish an asymptotic plateau.', '',
             '## Preparation and complete warmed actions', '',
             'Rates are **million actual interactions/s**. Arrows mean checkpoint → repair. † marks suspicious sub-million rates; the CPU high-output field/material paths remain slow. These are not accepted support claims.', '',
             '| Device | Type | Operator | Preparation ms | Warm action M/s | Update + action M/s | Matched numerical fixture |',
             '|---|---|---|---:|---:|---:|---|']
    for device in ('cpu', 'cuda0'):
        for precision in ('float32', 'float64'):
            for family in ('occupancy', 'field', 'point', 'affine'):
                a = records['checkpoint', device, precision, family]['rows'][-1]
                b = records['repair', device, precision, family]['rows'][-1]
                assert (a['queries'], a['elements']) == (b['queries'], b['elements'])
                status=' → '.join('PASS' if workload[label,device,precision,family]['passed'] else '**FAIL**' for label in ('checkpoint','repair'))
                lines.append(f"| {device} | {precision} | {family} | {a['preparation_wall_ms']:.3f} → {b['preparation_wall_ms']:.3f} | {rate(a,'action')} → {rate(b,'action')} | {rate(a,'update_action')} → {rate(b,'update_action')} | {status} |")
    lines += ['', 'Preparation savings do not imply faster analytic kernels. Both improvements and regressions in warmed timings are shown above; this repair changes buffer setup, validation and update guards, without tuning moments/contractions. Concentrated material actions still have serial per-element reaction loops.', '',
              '## Density scaling and update guard cost', '',
              '| Type | Queries | Elements | Interactions | Prep ms before → after | Update µs before → after | Action M/s before → after |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for precision in ('float32', 'float64'):
        pairs = list(zip(records['checkpoint', 'cuda0', precision, 'occupancy']['rows'], records['repair', 'cuda0', precision, 'occupancy']['rows']))
        extra = []
        for label in ('checkpoint', 'repair'):
            record = json.loads((root / f'{label}-cuda0-{precision}-occupancy-e256.json').read_text())
            if record['source_sha256'] != records[label, 'cuda0', precision, 'occupancy']['source_sha256']:
                raise ValueError('element-count scaling source differs')
            extra.append(record['rows'][0])
        pairs.append(tuple(extra))
        for a, b in pairs:
            lines.append(f"| {precision} | {b['queries']:,} | {b['elements']} | {b['interactions']:,} | {a['preparation_wall_ms']:.3f} → {b['preparation_wall_ms']:.3f} | {1000*milliseconds(a['update'],'cuda0'):.3f} → {1000*milliseconds(b['update'],'cuda0'):.3f} | {rate(a,'action')} → {rate(b,'action')} |")
    lines += ['', 'The new guard precomputes minimum span once on device and checks each query in constant work with respect to element count. Conditioning uses the original vertex-zero basis, including clockwise input; it does not change basis simply because facets are reoriented.', '',
              '## Individual stages, launches and owned storage', '',
              'Stage times are separate replay measurements of the exact production launch arguments; they need not sum to the separately measured complete action. Point/affine moments have low degree here. A large reaction time is the existing serial reduction bottleneck, not integral evaluation.', '',
              '| Device/type/operator | Moments ms | Translation ms | Contraction ms | Query reduce ms | Fluid ms | Reaction ms | Launches | Static MiB | Batch MiB |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for device in ('cpu', 'cuda0'):
        for precision in ('float32', 'float64'):
            for family in ('occupancy', 'field', 'point', 'affine'):
                b = records['repair', device, precision, family]['rows'][-1]
                stages = [milliseconds(s['timing'], device) for s in b['kernel_stages']]
                stages = [stages[0], None, None, stages[1], None, None] if family == 'occupancy' else stages + [None] * (6-len(stages))
                values = ['—' if value is None else f'{value:.4f}' for value in stages]
                audit = b['action_audit']
                assert all(audit[key] == 0 for key in ('allocations', 'allocator_calls', 'readbacks', 'synchronizations'))
                assert b['update_audit']['allocator_calls'] == b['update_audit']['readbacks'] == b['update_audit']['synchronizations'] == 0
                lines.append(f"| {device}/{precision}/{family} | " + ' | '.join(values) + f" | {audit['launches']} | {b['static_bytes']/2**20:.3f} | {b['batch_bytes']/2**20:.3f} |")
    lines += ['', 'All measured warmed actions/updates recorded zero allocator calls, host readbacks and synchronizations. Actions use 2/4/6/6 launches for density/field/point/affine. Updates use one guard/snapshot launch plus a same-device integer status copy. Storage is owned array capacity, not allocator peak or total process/GPU memory.', '',
              '## Matched-workload accuracy', '',
              'Independent explicit P1 barycentric physics and 360/512 area quadrature validate the exact throughput inputs and every material output. This validator is outside production. Errors use `max(abs(actual-reference)/(1+abs(reference)))`; budgets remain 1e-5/1e-10. Numerical fixture PASS is narrower than whole-path acceptance.', '',
              '| Device | Type | Operator | Worst error before → after | Oracle refinement | Status after |',
              '|---|---|---|---:|---:|---|']
    for device in ('cpu','cuda0'):
        for precision in ('float32','float64'):
            for family in ('occupancy','field','point','affine'):
                a=workload['checkpoint',device,precision,family];b=workload['repair',device,precision,family]
                status='PASS' if b['passed'] else '**FAIL**'
                lines.append(f"| {device} | {precision} | {family} | {a['maximum_scaled_error']:.6g} → {b['maximum_scaled_error']:.6g} | {b['oracle_refinement']:.3g} | {status} |")
    lines += ['', 'CUDA FP32 point/affine reactions fail at about 8e-5 over 65,536 queries per element in both source versions. Force/power/gradient errors remain below 2e-7; reaction summation is the failing output. These rates are failed accuracy cells, not accepted FP32 material performance. Both CUDA validators exit 1; CPU validators exit 0. Raw per-output errors are preserved. The serial reaction loop is both a cost and accuracy blocker for F5; it requires deterministic parallel reduction, not promotion or relaxed tolerances.', '',
              '## Independent frozen jets, lifecycle and remaining failures', '',
              '| Kernel | FP32 worst scaled frozen error | FP64 worst scaled frozen error |', '|---|---:|---:|']
    accuracy = [json.loads((root / f'accuracy-{device}.json').read_text()) for device in ('cpu', 'cuda0')]
    for kernel in ('w2', 'w4', 'w6', 'cubic'):
        values = [max(row['maximum_scaled_error'] for report in accuracy for row in report['rows'] if row['kernel'] == kernel and row['precision'] == precision) for precision in ('float32', 'float64')]
        assert values[0] <= 1e-5 and values[1] <= 1e-10
        lines.append(f'| {kernel} | {values[0]:.6g} | {values[1]:.6g} |')
    lines += ['', 'Each kernel covers 415 independent frozen moment/derivative channels per compact setting, including degree nine, on both CPU and CUDA. These finite errors do not qualify thin/rotated P3 material conditioning. Tests additionally check independent profile/material oracles, work/torque, dtype/device/stride rejection before mutation, owned snapshots, stable reverse layout, invalid/empty rows, unchanged addresses, allocation-free changed-input actions and CUDA graph replay. See the archived test logs for exact counts.', '',
              'FP32 PTX auditing includes selected-type geometry guards, snapshots, integer dense/reverse layouts and existing analytic action modules; no FP64 instructions are accepted there. It excludes unresolved host construction and BVH/search. The source inventory still fails with 21 unresolved findings/limitations. F1–F6 remain open, as do sparse/periodic movement, device field/material construction, complete resident consumers, P3 stress failures and missing analytic terms. Native and AD were not changed.', '',
              '## Exact sources and reproduction', '']
    for label in ('checkpoint', 'repair'):
        record = records[label, 'cpu', 'float32', 'occupancy']
        lines.append(f"- {label}: `{record['source_sha256']}` (measured source-tree digest, including local packaging metadata; individual file hashes and actual import path are in every receipt).")
    lines += ['', 'Raw receipts and logs are beside this table. `manifest.json` pins their SHA256 hashes and archived source. `source/` plus `working-tree.patch` preserves the repaired implementation; checkpoint source is retrievable from commit `7e34e3c`. `reproduce-tables.sh` regenerates this table without rerunning measurements. Benchmark commands are recorded verbatim in every receipt. Explicit output readbacks and timing fences occur only in the independent harness.', '']
    args.output.write_text('\n'.join(lines))
    print(args.output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--receipts', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    main(p.parse_args())
