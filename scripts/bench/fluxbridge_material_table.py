"""Build a directly readable material baseline from pinned JSON receipts."""
import argparse
import json
from pathlib import Path
from statistics import median


def ms(t):return median(t['device_event_ms']) if t.get('device_event_ms') else t['median_ms']


def main(args):
    reports=[json.loads(p.read_text()) for p in args.receipts]
    out=['# Typed material foundation baseline','',
         'F3 implementation coverage is present for typed triangle P0–P3 controls/products. Acceptance remains open: the strict direct P3 FP32 pointwise product check fails at 1.31347e-5 against 1e-5 on CPU/CUDA. Integral fixtures below are a separate qualification cell. No tolerance change, expected failure, native port or AD implementation.',
         '', 'All rates count actual query–element interactions, **millions/s**. Complete = resident Core producer rebuild + query snapshot/search/forward and stable reverse CSR + moments/weights + full material action. Material controls remain fixed unless the column explicitly includes their update. CPU uses wall medians; CUDA uses device-event medians. Warmed complete calls are separate from instrumented per-kernel timings.',
         '', 'C2/W2 kernel. Fixed E=4096 triangles, side 2, spacing 4; each eighth query is disjoint. N=8192/32768 CPU, N=65536/262144/1048576 CUDA; I=7N/8. Point/affine P1 uses constant Bernstein resistance; P3 uses P3 resistance and velocity, including degree-nine energy. Velocities, masses, gradients and controls are identical across dtypes/devices. CPU and CUDA execute Warp; input generation/independent validation alone uses NumPy.',
         '', '## Largest measured workload by operator', '',
         '| Device/type | Operator | I | Action M/s | Search+action M/s | Producer+search+action M/s | +material update M/s | Complete ms | Material update ms |',
         '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    largest=[]
    for report in reports:
        n=max(row['queries'] for row in report['rows'])
        for row in report['rows']:
            if row['queries']==n:
                largest.append((report,row))
                out.append(f"| {report['device']} {report['precision']} | {row['operator']} | {row['interactions']} | {row['action']['million_interactions_s']:.3f} | {row['query_action']['million_interactions_s']:.3f} | {row['complete']['million_interactions_s']:.3f} | {row['material_update_complete']['million_interactions_s']:.3f} | {ms(row['complete']):.3f} | {ms(row['material_update']):.3f} |")
    out+=['','Every rate below 1 M/s is suspicious. All measured CPU complete paths are below that threshold; CPU P0 action alone exceeds it. The stage table identifies the finite moment/contraction cost and expensive coefficient products/packing; P0 also pays producer/search overhead. These costs are not accepted as a finished performance milestone. GPU P3 is also substantially slower than lower degree, with degree-nine moments and large prepared storage; billions/s from density or particle sorting do not apply to that workload.',
          '', '## Independent accuracy, every output', '',
          'Direct area integration uses separately evaluated barycentric Bernstein/Lagrange controls and a Duffy rule, refined 360→512. Production uses analytic moments only. Reactions include every particle attached to an element. Errors are max |observed-reference|/(1+|reference|), before **and after** profiling/timing.', '',
          '| Device/type | Operator | Force | Reaction | Power | Dissipation | Gradient load | Refinement | Budget | Integral cell |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for report,row in largest:
        errors={k:max(v,row['post_measurement_errors'][k]) for k,v in row['accuracy']['errors'].items()}
        gradient=f"{errors['gradient_load']:.3e}" if 'gradient_load' in errors else 'not requested'
        dissipation=f"{errors['dissipation']:.3e}" if 'dissipation' in errors else 'not implemented'
        out.append(f"| {report['device']} {report['precision']} | {row['operator']} | {errors['force']:.3e} | {errors['reaction']:.3e} | {errors['power']:.3e} | {dissipation} | {gradient} | {row['accuracy']['oracle_refinement']:.3e} | {row['accuracy']['budget']:.0e} | {'PASS' if row['accuracy']['passed'] else 'FAIL'} |")
    out+=['','## Scaling sweep','', '| Device/type | Operator | N | I | Complete M/s | Complete ms | Action M/s | Captured material-update complete M/s |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for report in reports:
        for row in report['rows']:
            captured=row.get('captured_material_update_complete',{}).get('million_interactions_s')
            cap=f'{captured:.3f}' if captured is not None else 'not CUDA'
            out.append(f"| {report['device']} {report['precision']} | {row['operator']} | {row['queries']} | {row['interactions']} | {row['complete']['million_interactions_s']:.3f} | {ms(row['complete']):.3f} | {row['action']['million_interactions_s']:.3f} | {cap} |")
    out+=['','GPU references include a million-query workload, not small-batch latency. Device shared with desktop/LLM workloads; medians are achieved rates, not isolated hardware peaks. Raw event/submission/wall samples are in each receipt. Unsettled scaling or timing noise is not a peak-throughput claim.',
          '', '## Stage costs at largest workload (ms)', '',
          'Per-kernel events run within complete calls, preserving clears/copies and ordering. Instrumentation overhead is present; summing these medians need not reproduce the independently timed action.', '',
          '| Device/type | Operator | Moments | Translation | Contraction | Query reduction | Fluid/work | Reaction | Physical guards | Dissipation sum | Other action | Material products | Material packing | Other material update |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for report,row in largest:
        totals={k:0. for k in ('moments','translation','contraction','reduction','fluid','reaction','guards','energy','other','products','packing','material_other')}
        for item in row['action_stages']:
            name=item['kernel'];key=('moments' if 'batch_resident' in name else 'translation' if 'weights_resident' in name else 'contraction' if 'contract_resident' in name else 'reduction' if 'reduce_sparse' in name else 'fluid' if name.endswith('fluid') else 'reaction' if name.endswith('reaction') else 'guards' if name.endswith(('point_inputs','affine_inputs')) else 'energy' if name.endswith('sum_blocks') else 'other')
            totals[key]+=ms(item['timing'])
        for item in row['material_stages']:
            name=item['kernel'];key='products' if 'binary' in name else 'packing' if name.endswith('pack') else 'material_other'
            totals[key]+=ms(item['timing'])
        out.append(f"| {report['device']} {report['precision']} | {row['operator']} | "+' | '.join(f'{totals[k]:.3f}' for k in totals)+' |')
    out+=['','## Preparation, retained storage and launch count','',
          'Construction and compilation are distinct owned snapshots; compiling a material prepares its own controls/products. Static symbolic compilation is warmed. Reusable prepared fields, update plans and integer schedules are included in material storage. Batch storage includes action outputs, moments/work, translated weights, pairs and CSR workspace; producer and geometry/search are separate. Allocator peak/native driver allocation is not established by API counters.', '',
          '| Device/type | Operator | Construct ms | Compile ms | Batch prep ms | Model MiB | Compiled model MiB | Batch MiB | Action launches | Material-update launches | Complete launches |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for report,row in largest:
        s=row['storage']
        out.append(f"| {report['device']} {report['precision']} | {row['operator']} | {row['constructor_ms']:.3f} | {row['compile_ms']:.3f} | {row['batch_preparation_ms']:.3f} | {s['material']/2**20:.3f} | {s['compiled_material']/2**20:.3f} | {s['batch']/2**20:.3f} | {row['action_audit']['launches']} | {row['material_update_audit']['launches']} | {row['complete_audit']['launches']} |")
    out+=['','Warmed action/material-update/complete API counters report allocations/readbacks/implicit synchronization below. Copy counts are device-to-device snapshot/status/contract updates. Blocked whole-path tests additionally reject numerical host aliases, readback and allocator calls during changed-input actions; CUDA graph replay and initially invalid material recovery are checked.', '',
          '| Device/type | Allocations | Allocator calls | Readbacks | Synchronizations |', '|---|---:|---:|---:|---:|']
    for report in reports:
        counts={k:max(r[s][k] for r in report['rows'] for s in ('action_audit','material_update_audit','complete_audit')) for k in ('allocations','allocator_calls','readbacks','synchronizations')}
        out.append(f"| {report['device']} {report['precision']} | "+' | '.join(str(v) for v in counts.values())+' |')
    out+=['','## Boundaries and comparison provenance','',
          '- Before F3, typed material construction raised an explicit unsupported error. It has no earlier whole-path performance rate. The older CPU assembly path remains unaccepted; no speedup is fabricated against it.',
          '- The prior typed producer/density/P3-field table remains [separate evidence](../foundation-typed-producer-20261114/typed-producer.md). Its ~2.26 billion FP32 density action interactions/s and ~1.84 billion particle rebuilds/s are different workloads. P3 here includes degree-nine energy and all physical material outputs, not just two cubic field outputs.',
          '- Earlier strict thin/rotated FP32 P3 and concentrated FP32 P1 reaction failures remain unresolved. This distributed fixture does not replace them. Affine P0 is unsupported because its test basis cannot reproduce position.',
          '- P2 basis/control/material cells have independent numerical tests; P2 throughput and other kernels are not measured in this receipt. See the separate operator baseline for retained profile/kernel measurements, without promoting them to whole-path qualification.',
          '- Device total dissipation is reported only when present in that receipt’s capabilities; it has power units, not time-integrated energy. New F4 actions reduce on device in the selected precision. Differential assembly, local response, reconstruction transpose and bounded streaming remain open.',
          '- Physical-input value guards are identified in each receipt’s capabilities. New F4 material/transpose guards reject finite-value/nonnegative-mass/volume violations through recoverable device status; older receipts do not qualify invalid inputs. Timings use finite inputs and positive masses.',
          '- Nonperiodic fixed geometry/frame only. Periodic/moving and other geometries, native, VJP and JVP remain unsupported/deferred. Ordinary selected-type FP32/FP64 only.',
          '', '## Exact receipts','']
    for path,report in zip(args.receipts,reports):
        out+= [f"- [{path.name}]({path.name}): Boundaries `{report['source']['runtime_sha256']}`, Core Python source `{report['core_runtime_sha256']}`; exact file inventories, command/environment, samples and statuses are embedded."]
    out+=['','Full source snapshots, strict test logs, emitted-code audit and failing canonical source audit accompany this table. Hardware: Intel Core Ultra 9 285K / NVIDIA RTX PRO 6000 Blackwell Workstation Edition, Warp 1.17.0. Source receipts pin the actual runtime; Git HEAD alone does not identify uncommitted work.']
    args.output.write_text('\n'.join(out)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipts',type=Path,nargs='+');p.add_argument('--output',type=Path,required=True);main(p.parse_args())
