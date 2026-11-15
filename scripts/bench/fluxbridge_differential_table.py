"""Render differential/response receipts as directly readable operator tables."""
import argparse
import json
from pathlib import Path
from statistics import median


def render(directory):
    reports=[json.loads(p.read_text())|{'receipt':p.name} for p in sorted(directory.glob('*-union.json'))+sorted(directory.glob('*-separate.json'))]
    def ms(t):return median(t['device_event_ms']) if t['device_event_ms'] else t['median_ms']
    out=['# F4 bounded differential and local response','',
        'Typed 2D triangle Warp primals, C2 vector fields. CPU: Intel Core Ultra 9 285K; CUDA: RTX PRO 6000 Blackwell, shared desktop/LLM, Warp 1.17.0. No isolated peak claim. Small-batch launch tuning is deferred.',
        '', 'The union action shares analytic moments across all requested field jets and immediately translates/contracts them. Primitive/moment workspace is capped at 8 MiB CPU / 128 MiB CUDA. CUDA uses a coalesced column layout and at most two blocks per SM, so low degrees allocate less than the cap. It retains only requested per-pair field jets until stable query reduction, and omits unused reverse CSR and its sort. The six-action control executes the pinned preceding source, shares one full CSR and assembles outputs on device in this benchmark. Forward interaction rows and required outputs match. It is an explicit cost control, not an accepted runtime differential fallback.',
        '', 'Workload: 4096 separated triangles on a 64×64 lattice, side 2, spacing 4; unit supports, seven active queries out of eight. Active query offset (.25,.25), disjoint offset (2.875,2.875), exactly representable in both types at all world coordinates. Each active query has one interaction. Count interactions once per bundle, never once per derivative. Fields have two components, constant plus one x^degree term. Independent validation uses polar angular quadrature with analytic radial integration, separately refined 64→128; no runtime quadrature. Frozen-oracle cross-check covers 330 independent 70-digit moments.',
        '', '## Largest measured batches','',
        '| Device / precision | Operator | Queries / interactions | Separate action M/s | Union action M/s | Speed ratio | Separate / union batch MiB | Union producer+search+action M/s |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in reports:
        if r['mode']!='union':continue
        control=next(c for c in reports if c['mode']=='separate' and (c['device'],c['precision'])==(r['device'],r['precision']))
        for operator in dict.fromkeys(v['operator'] for v in r['rows']):
            row=max((v for v in r['rows'] if v['operator']==operator),key=lambda v:v['queries'])
            old=next((v for v in control['rows'] if (v['operator'],v['queries'])==(operator,row['queries'])),None)
            rate=row['action']['million_interactions_s'];oldrate=old['action']['million_interactions_s'] if old else None
            out.append(f"| {r['device']} {r['precision']} | {operator} | {row['queries']} / {row['interactions']} | {oldrate:.3f} | {rate:.3f} | {rate/oldrate:.2f}× | {old['storage']['batch']/2**20:.2f} / {row['storage']['batch']/2**20:.2f} | {row['complete']['million_interactions_s']:.3f} |" if old else f"| {r['device']} {r['precision']} | {operator} | {row['queries']} / {row['interactions']} | Unsupported | {rate:.3f} | — | — / {(row['storage']['batch']+row['storage']['response'])/2**20:.2f} | {row['complete']['million_interactions_s']:.3f} |")
    out+=['','## Scaling: actual complete scopes','',
        '| Device / precision / mode | Operator | Queries | Producer / search ms | Action M/s | Search+action M/s | Producer+search+action M/s | Captured complete M/s | Action wall / device ms |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in reports:
        for v in r['rows']:
            capture=f"{v['captured_complete']['million_interactions_s']:.3f}" if 'captured_complete' in v else '—'
            out.append(f"| {r['device']} {r['precision']} {r['mode']} | {v['operator']} | {v['queries']} | {ms(v['producer']):.3f} / {ms(v['search']):.3f} | {v['action']['million_interactions_s']:.3f} | {v['query_action']['million_interactions_s']:.3f} | {v['complete']['million_interactions_s']:.3f} | {capture} | {v['action']['median_ms']:.3f} / {ms(v['action']):.3f} |")
    out+=['','## Independent accuracy, every output','',
        'Per-output error is max |value-reference|/(1+|reference|). Force-balance defect is |sum(force)+sum(reaction)|/(1+sum(|reference force|)); work defect is |force work+reaction work+dissipation|/(1+|reference dissipation|). Force-balance normalization was corrected in validation-only postprocessing from a denominator with power units; original receipts and the exact postprocessor are retained in raw-before-metric-correction/ and force_metric.py. All original cells already passed. Timings, runtime outputs and budgets are unchanged.', '',
        '| Device / precision / mode | Operator | Queries | Output | Scaled error | Budget | Oracle refinement | Result |',
        '|---|---|---:|---|---:|---:|---:|---|']
    for r in reports:
        for v in r['rows']:
            a=v['accuracy']
            for key,error in a['errors'].items():
                out.append(f"| {r['device']} {r['precision']} {r['mode']} | {v['operator']} | {v['queries']} | {key} | {error:.3e} | {a['budget']:.0e} | {a.get('oracle_refinement',0):.2e} | {'PASS' if a['passed'] else 'FAIL'} |")
    out+=['','## Preparation, retained arrays and launch count','',
        '| Device / precision / mode | Operator | Queries | Geometry / producer / search / field / compiler / batch prep ms | Primitive / moments / weights / pair-output MiB | Full batch MiB | Action / complete launches |',
        '|---|---|---:|---|---|---:|---:|']
    for r in reports:
        for v in r['rows']:
            prep=' / '.join(f'{x:.3f}' for x in v.get('preparation_ms',{}).values()) or 'Not separately measured for response chain'
            storage=' / '.join(f"{v['storage'][k]/2**20:.3f}" for k in ('primitive_work','moments','weights','pair_outputs')) if 'primitive_work' in v['storage'] else 'See point P0 chain batch + response outputs'
            out.append(f"| {r['device']} {r['precision']} {r['mode']} | {v['operator']} | {v['queries']} | {prep} | {storage} | {v['storage']['batch']/2**20:.3f} | {v['action_audit']['launches']} / {v['complete_audit']['launches']} |")
    out+=['','## Workspace choice: matched 262144-query sweep','',
        'The initial 8 MiB row layout is rejected as the CUDA default: P9 FP32 was 6.1× slower than the six-action control at a million queries. Merely coalescing 8 MiB does not recover enough parallelism. The 128 MiB ceiling is the smallest tested ceiling delivering over 1 M/s for FP64 P9; low degrees stop at two blocks/SM instead of filling the allowance. At 64 MiB, P9 FP64 remains suspiciously below 1 M/s. This is a large-batch parallelism/storage choice; small-batch launch tuning is deferred. Identical low-degree allocations under different ceilings have ordinary shared-device timing variation; those differences do not demonstrate a ceiling effect.',
        '', '| Precision | Layout / cap MiB | Operator | Actual primitive+moment MiB | Action M/s | Accuracy |', '|---|---|---|---:|---:|---|']
    studies=[(p,json.loads(p.read_text())) for p in sorted(directory.glob('study-*.json'))]
    studies += [(p,json.loads(p.read_text())) for p in sorted((directory/'initial-row-layout').glob('cuda-*-union.json'))]
    for path,r in studies:
        s=r['source'].get('workspace_study',dict(layout='rows',cap_mib=8))
        for v in r['rows']:
            if v['queries']!=262144 or 'primitive_work' not in v['storage']:continue
            size=(v['storage']['primitive_work']+v['storage']['moments'])/2**20
            out.append(f"| {r['precision']} | {s['layout']} / {s['cap_mib']} | {v['operator']} | {size:.3f} | {v['action']['million_interactions_s']:.3f} | {'PASS' if v['accuracy']['passed'] else 'FAIL'} |")
    out+=['','## Local algebra: queries/s, not interactions/s','',
        '| Device / precision | Queries | Local response M queries/s | Local ms | Response output/status/dt MiB |',
        '|---|---:|---:|---:|---:|']
    for r in reports:
        for v in r['rows']:
            if 'response' in v:out.append(f"| {r['device']} {r['precision']} | {v['queries']} | {v['response']['million_queries_s']:.3f} | {ms(v['response']):.3f} | {v['storage']['response']/2**20:.3f} |")
    out+=['','## Added cost on the complete point-material action','',
        'Matched current-source control: force, element reaction, per-query power and device total dissipation, with and without the additional local velocity/mobility response. Includes all physical outputs in the independent accuracy table above. The separate integral+response row is a narrower scope, not the full material action.',
        '', '| Device / precision | Queries | Plain material M/s | Material+response M/s | Added action time % |', '|---|---:|---:|---:|---:|']
    for r in reports:
        for v in r['rows']:
            if 'plain_material_action' in v:
                plain=v['plain_material_action'];change=100*(ms(v['action'])/ms(plain)-1)
                out.append(f"| {r['device']} {r['precision']} | {v['queries']} | {plain['million_interactions_s']:.3f} | {v['action']['million_interactions_s']:.3f} | {change:+.1f}% |")
    out+=['','## Stages inside complete actions','',
        'Union moments/translation/contraction are fused and cannot honestly be assigned separate kernel times. The fused kernel and final assembly are reported below; the control retains its separate integration/translation/contraction/reduction kernels. CPU numbers are summed wall launch times; CUDA numbers are summed device-event times, instrumented inside state-correct complete calls. Instrumentation adds overhead; use the preceding whole-action table for rates.',
        '', '| Device / precision / mode | Operator, largest queries | Kernel | Launches | Total stage ms |', '|---|---|---|---:|---:|']
    for r in reports:
        for operator in dict.fromkeys(v['operator'] for v in r['rows']):
            v=max((v for v in r['rows'] if v['operator']==operator),key=lambda v:v['queries']);stages={}
            for s in v['action_stages']:
                name=s['kernel'];count,total=stages.get(name,(0,0));stages[name]=(count+1,total+ms(s['timing']))
            for name,(count,total) in stages.items():out.append(f"| {r['device']} {r['precision']} {r['mode']} | {operator}, {v['queries']} | `{name}` | {count} | {total:.3f} |")
    out+=['','## Warmed execution counters','', '| Device / precision / mode | Max allocations / allocator calls / copies / readbacks / synchronizations |','|---|---|']
    for r in reports:
        keys=('allocations','allocator_calls','copies','readbacks','synchronizations')
        counts=[max(v['action_audit'][k] for v in r['rows']) for k in keys]
        out.append(f"| {r['device']} {r['precision']} {r['mode']} | "+' / '.join(map(str,counts))+' |')
    profile=directory/'profiles.json'
    out+=['','## Hardware counters','']
    if profile.exists():
        out+=['Nsight Compute, 262144 queries, fused union kernel; independent profiled runs are not throughput receipts. Local sectors measure hardware local traffic, not a claim that local variables reside in registers. Warp transpose-view capacity metadata understates the physical span; all storage figures count the owned allocations instead.','',
              '| Precision / degree | Registers/thread | Achieved occupancy % | Blocks | Waves/SM | Local load / store sectors | Global load / store sectors |', '|---|---:|---:|---:|---:|---:|---:|']
        for v in json.loads(profile.read_text()):out.append(f"| {v['precision']} P{v['degree']} | {v['registers']} | {v['occupancy']:.2f} | {v['blocks']} | {v['waves']:.3f} | {v['local_load']} / {v['local_store']} | {v['global_load']} / {v['global_store']} |")
        out+=['','Degree-nine local load+store traffic is about 160 KiB/interaction in FP32 and 319 KiB/interaction in FP64 (32-byte sectors / 229376 actual interactions). These counters include stack and spills; they are not DRAM bytes or dedicated scratch allocations. No zero-spill or register-only claim is made. This remains a material F5 cost; the present slice fixes the large-batch default regression and bounds storage, without closing F5.']
    else:out+=['Not collected; no register/occupancy/spill qualification claimed.']
    out+=['','These are Python API counters, not an allocator-peak proof. Complete producer/search counts include explicit device copies/clears and remain in raw receipts. Strict tests additionally block NumPy/readback/allocator calls during warmed actions, check changed coefficients/queries, poison buffers, inspect invalid-input recovery and replay changed-input CUDA graphs.',
        '', '## Limits and status','',
        '- Every CPU differential action/complete rate below 1 M/s is suspicious: finite shared primitive evaluation and field translation dominate, especially at degree nine. CPU P0 integral+response complete rates also fall below 1 M/s once producer/search costs are included, although its prepared action exceeds 1 M/s. The old CUDA FP64 P9 six-action control is also suspiciously below 1 M/s: repeated integration/translation and large retained arrays dominate. Rejected smaller CUDA workspace cells are exposed above. These are measured F5 defects; stage tables expose their cost. No long special-function series was introduced.',
        '- Only the listed C2 sparse field workload is timed here. Frozen accuracy tests also cover C4/C6/cubic, dense random fields, scalar/vector/tensor shapes and degrees 0/1/3/9; these are not performance qualification for every profile/field. No concentrated reduction, moving/periodic geometry, 3D or body-load qualification is claimed.',
        '- Local response supports 2D only; differential-bundle physical coefficient transpose is explicitly unsupported. Existing ordinary field/material coefficient transposes remain separate supported slices. Older host wrappers still violate the execution contract.',
        '- Main strict run: 439 passed, two existing P3 FP32 pointwise material-product failures (1.31347e-5, budget 1e-5), CPU/CUDA. Includes contained-small-triangle checks against separately refined independent area quadrature. No weakened budget or expected-failure acceptance. FP32 emitted-code audit: 56 modules, zero FP64 instructions, including all new kernels and typed Core producer.',
        '- Full F4 remains open for reconstruction transpose/body loads, bounded resident streaming and host-wrapper replacement. F1/F2 broader lifetimes, F3 numerical failures, F5 cost/storage/stability and F6 whole-path acceptance remain open. No native/AD or new geometry port.',
        '', '## Exact source provenance','',
        'Each raw receipt contains the loaded runtime file hashes in addition to the working-tree provenance. The separate control loads the preceding immutable source snapshot (90d7f7a runtime); it does not use the current checkout through an alias. The archive contains both source snapshots and Core dependency, benchmark drivers, emitted code, strict logs and manifest. Consult loaded-runtime hashes when evaluating control receipts.',
        '', '| Receipt | Loaded Python source SHA256 |','|---|---|']
    for r in reports:out.append(f"| [{r['receipt']}]({r['receipt']}) | `{r['loaded_python_sha256']}` |")
    (directory/'differential-response.md').write_text('\n'.join(out)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);render(p.parse_args().directory)
