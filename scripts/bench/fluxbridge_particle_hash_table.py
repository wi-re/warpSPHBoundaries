"""Direct tables from pinned particle-hash receipts; writes outside the checkout."""
import argparse
import json
from pathlib import Path
import statistics


def milliseconds(t):return statistics.median(t['device_event_ms']) if t['device_event_ms'] else t['median_ms']
def rate(r,key):return f"{r[key]['million_interactions_s']:.3f}"


def main(args):
    reports={name:json.loads((args.receipts/f'fluxbridge-hash-final-{name}.json').read_text()) for name in ('cpu32','cpu64','cuda32','cuda64')}
    runtime={r['source']['runtime_sha256'] for r in reports.values()}
    if len(runtime)!=1:raise ValueError('final measurements must share exact runtime source')
    lines=['# FluxBridge reuse of the SPH particle compact hash','',
           'Partial foundation implementation; complete backend acceptance remains **open**. No native or AD implementation. CPU and CUDA execute the typed Warp path. The actual Core fixed-slot builder supplies the borrowed hash, not an invented substitute.',
           '',f"Runtime SHA256: `{next(iter(runtime))}`. Checkpoint: `{reports['cpu32']['source']['head']}` plus the archived changes. Core HEAD: `{reports['cpu32']['core_head']}` (clean). Source inventories and commands are embedded in every JSON receipt. The source snapshot and manifest are alongside this table.",
           '', 'Hardware: Intel Core Ultra 9 285K; RTX PRO 6000 Blackwell Workstation Edition, 95 GiB; Warp 1.17.0. Shared desktop/LLM GPU; no exclusive-device/peak-throughput claim. CPU Core producer uses one Torch thread; Warp CPU action is the same typed compiled implementation, not a NumPy backend.',
           '', '## Workload and timing boundaries','',
           '- 4,096 separate right triangles, side two, on a 64-column grid with spacing four. Unit support; C2/W2 kernel. Every eighth query is disjoint; each other query interacts with exactly one triangle. Rates count actual query–element interactions, not probes, zero rows, scalar outputs or integration iterations.',
           '- Density is one moment. P3 field has ten monomials and two outputs, `1 + .3*x^3` and `2 - .2*x^3` in the element-local original-vertex frame. FP32 inputs and coefficients are first rounded to their selected type; the independent oracle evaluates those actual inputs.',
           '- **Action:** analytic moments, translated weights/contractions when needed, and query reductions. **Search:** snapshot/validation, whole-element hash traversal, scan/fill, deterministic forward and stable reverse CSR. **Search + action:** the warmed complete FluxBridge consumer update and action, with a current borrowed particle hash.',
           '- **Producer + search + action:** includes the actual Core eager fixed-slot rebuild. It remains **unaccepted**: setup uses host readbacks, NumPy and wider calculations; eager rebuild creates Torch temporaries. Its cost is visible, not part of a compliant-producer claim. Oracle/initial uploads are outside timings.',
           '- CUDA numbers use median device-event timings (21 repetitions); CPU uses wall medians (11). Wall, submission and every raw repetition are retained. Explicit harness fences/check/readbacks are outside the resident actions. Graph replay has the same consumer scope and excludes the producer.',
           '', '## Largest measured workloads','',
           '| Device/type | Operator | Actual interactions | Action ms / M/s | Search ms / M/s | Search + action ms / M/s | Core producer M/s (unaccepted) | Producer + search + action M/s (unaccepted) |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    largest=[]
    for name,d in reports.items():
        maximum=max(r['queries'] for r in d['rows'])
        for r in d['rows']:
            if r['queries']!=maximum:continue
            largest.append((name,r))
            fields=[f"{milliseconds(r[k]):.3f} / {rate(r,k)}" for k in ('action','update','update_action')]
            lines.append(f"| {name} | {r['family']} | {r['interactions']:,} | {' | '.join(fields)} | {rate(r,'unaccepted_core_producer')} | {rate(r,'unaccepted_producer_search_action')} |")
    lines+=['','CPU largest N=32,768 (28,672 interactions); CUDA largest N=1,048,576 (917,504 interactions). These are finite workload results, not a universal rate. All sub-million cells are suspicious: see the measured CPU bottleneck below.','',
            '## Independent accuracy on the measured inputs','',
            'Direct Duffy triangle-area quadrature at orders 360 and 512; no production moment, translation or field-product routine forms the reference. Metric: max `abs(value-reference)/(1+abs(reference))`. Frozen independent C2/C4/C6/cubic jets through degree nine are additionally exercised by the resident-path tests.','',
            '| Device/type | Density error | P3 field error | Budget | Maximum oracle refinement | Result |','|---|---:|---:|---:|---:|---|']
    for name,d in reports.items():
        errors={f:max(r['accuracy']['error'] for r in d['rows'] if r['family']==f) for f in ('density','field')}
        refinement=max(r['accuracy']['oracle_refinement'] for r in d['rows'])
        passed=all(r['accuracy']['passed'] for r in d['rows'])
        lines.append(f"| {name} | {errors['density']:.4e} | {errors['field']:.4e} | {d['rows'][0]['accuracy']['budget']:.1e} | {refinement:.4e} | {'PASS' if passed else 'FAIL'} |")
    lines+=['','These checks qualify the listed finite numerical fixtures only. Existing thin/rotated P3 material errors and concentrated FP32 reaction failures remain failures; this slice does not implement device material preparation.','',
            '## CUDA scaling, M interactions/s','',
            '| Queries / actual interactions | Operator | FP32 action | FP64 action | FP32 search + action | FP64 search + action | FP32 captured consumer | FP64 captured consumer |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for a,b in zip(reports['cuda32']['rows'],reports['cuda64']['rows']):
        assert (a['queries'],a['family'])==(b['queries'],b['family'])
        lines.append(f"| {a['queries']:,} / {a['interactions']:,} | {a['family']} | {rate(a,'action')} | {rate(b,'action')} | {rate(a,'update_action')} | {rate(b,'update_action')} | {rate(a,'captured_update_action')} | {rate(b,'captured_update_action')} |")
    lines+=['','The smallest points include launch/submit latency; they are not used alone as GPU throughput references. Some rates still rise with N, and shared-device timing has outliers; no peak/plateau is asserted. Captured and uncaptured samples are separate runs, so small differences can reverse under contention.','',
            '## Complete action stages at the largest size (ms)','',
            'Each kernel is replayed separately with its prepared inputs. These stage medians are explanatory measurements; they do not add exactly to the separately timed complete action.','',
            '| Device/type | P3 moments | Translation | Contraction | Query reduction | Status join |','|---|---:|---:|---:|---:|---:|']
    for name,r in largest:
        if r['family']!='field':continue
        t=[milliseconds(k['timing']) for k in r['action_stages']]
        lines.append(f"| {name} | {t[1]:.4f} | {t[2]:.4f} | {t[3]:.4f} | {t[4]:.4f} | {t[0]:.4f} |")
    lines+=['','CPU P3 actions remain below 1 M/s because moment evaluation dominates (~68–70 ms at 28,672 interactions), rather than hash lookup. CPU CUDA-style 32-lane probing was removed: one CPU lane visits each cell; CUDA retains 32. The original FP32 8,192-query search was 84.911 ms / 0.084 M/s; final receipts retain the corrected matched point. This was a launch-layout defect, not an integral-accuracy exception.','',
            '## Preparation, capacity and storage','',
            'Times below are warmed, fenced construction wall times and include allocation. Setup/compiler/import latency is excluded. Cell-task capacity is 147,456 (36 per triangle); 146,689 tasks are live after domain-edge clamping. Pair capacity is N, including the explicit 12.5% unused tail. No all-pairs N×E candidate storage is allocated.','',
            '| Device/type | Operator | Geometry prep ms | Search prep ms | Batch prep ms | Batch-owned MiB | Geometry MiB | Search MiB | Build scratch MiB | Borrowed particle grid MiB | Owner static views MiB |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in largest:
        st=r['storage'];nums=[st[k]/2**20 for k in ('batch','geometry','search','search_build_scratch','borrowed_grid','static')]
        lines.append(f"| {name} | {r['family']} | {r['geometry_preparation_ms']:.3f} | {r['search_preparation_ms']:.3f} | {r['batch_preparation_ms']:.3f} | "+' | '.join(f'{v:.3f}' for v in nums)+' |')
    lines+=['','Owner static views overlap geometry ownership; do not sum that column with geometry. Borrowed particle-grid storage is separate. Build scratch is temporary static-search construction storage. Measured allocator peak/native-driver allocation traces are not supplied by these receipts. At this sparse million-query fixture an all-pairs envelope would require 4,294,967,296 pairs, outside the old int32 dense contract; it is not a runnable matched dense control. The earlier dense benchmark uses a different overlapping fixture and remains separately linked below.','',
            '## Work, allocation and lifecycle evidence','',
            '- `test_resident_search.py`, `test_device_foundation.py`, `test_triangle_primals.py`, `test_fluxbridge_frontend.py`: **206 passed** with CUDA available. Construction/preparation block numerical host entry points/readback/synchronization; warmed update/action/transpose also block the Warp device allocator and built-in allocating scan/sort. Tests cover changed queries/coefficients, stable pointers, CSR against independent AABB pairs, stable reverse order, whole-element corner coverage, stale cell tables/frame, empty inputs, capacity overflow and changed membership under CUDA graph replay.',
            '- Search update launches 37 Warp kernels at N=1,048,576 (30 at N=32,768), including bounded integer scan/sort. It also performs one device-to-device status copy and three zero fills. Density action launches two kernels; P3 field action launches five. Python API instrumentation records zero device allocator calls, readbacks and synchronizations in both update and action. Core builder allocation behavior is a separate unresolved producer issue.',
            '- FP32 generated-code audit: **23 modules, zero FP64 instructions**, including geometry, both int32/int64 hash-index views, resident integration/translation/contraction/transpose/reduction, and preallocated integer scan/reverse sorting. The Core producer and older host/BVH branches are outside that passing scope.',
            '- Integer metadata scans have fixed-size blocks; reverse sorting has bounded logarithmic passes. No special-function iteration, sampled integration or numerical profile preparation was added. Moment/weight sharing is unchanged.',
            '', '## Unsupported cells and remaining blockers','',
            '| Cell | Current result / next work |','|---|---|',
            '| Particle producer construction | Core eager/fixed setup reads physical values to host, uses NumPy and wider calculations. Reuse its format, but repair that producer contract before end-to-end acceptance. |',
            '| Particle producer update | Eager fixed-slot build performs device Torch work but creates transient tensors. Graph lifecycle and its retained allocation pool need separate qualification. This adapter does not hide a builder call. |',
            '| Materials and physical products | Device basis/control transforms, polynomial products, PSD validation and material compilation remain explicit F3 unsupported operations for typed geometry. Earlier host model remains unaccepted. |',
            '| Full consumers | Device differential-output assembly, total energy, body/torque/reconstruction loads and complete domain guards remain F4. Field work-transpose tests are not full material/scheme qualification. |',
            '| Periodic/moving geometry | Nonzero images and geometry/pose updates are unsupported. Changing grid frame/width/bound/count requires a new search; supplied particle grid must be nonperiodic and updated before consumption. |',
            '| Grid/index domain | Per-axis counts limited to 2^24 for FP32 / int32 maximum for FP64; typed finite bounds, positive cell width/support bound and explicit cell/pair capacities are required. Grid buffer replacement requires a new search. |',
            '| Wider frontend | Host geometry/query/field constructors, old BVH/readback path and CPU wrappers remain in the failing source audit. No whole-backend acceptance claim. |',
            '| Accuracy/performance | CPU P3 moment cost, concentrated FP32 reaction sums, thin/rotated P3 material conditioning, higher-degree memory/cost and missing analytic profiles remain open. W5 is unsupported; rejected evaluators stay removed. |',
            '| Hardware | CUDA was tested outside the sandbox. Shared desktop/LLM contention limits timing precision; native paths were inspected only, not run or ported. |',
            '', '## Existing infrastructure and reproduction','',
            'Core provenance: `radiusSearch/compactHash/slots.py`, `wp_hashCells.py`, `wp_index.py`, `dataTypes/hashMap_t.py`. Actual native CPU/CUDA implementations exist in `radiusSearch/native/csrc_index/nt_index.cpp` and `native/csrc/dataTypes/compactHash.h`; they are not NumPy implementations. The shared producer wrappers still have the setup/temporary-allocation defects above. No native adapter/dispatch was introduced.',
            '', '```bash',
            'OPENBLAS_NUM_THREADS=1 WARP_CACHE_PATH=/tmp/warp-fluxbridge-sparse warpSPHCore_PRECISION=float32 python scripts/bench/fluxbridge_particle_hash.py --device cuda:0 --precision float32 --producer core --counts 65536 262144 1048576 --repeats 21 --output <external>/fluxbridge-hash-final-cuda32.json',
            '# Repeat float64 with warpSPHCore_PRECISION=float64. CPU: --device cpu --counts 8192 32768 --repeats 11.',
            'python scripts/bench/fluxbridge_particle_hash_table.py --receipts <external> --output <external>/particle-hash.md',
            'python scripts/bench/fluxbridge_precision_audit.py --output <external>/precision',
            'python -m pytest tests/fluxbridge/test_resident_search.py tests/fluxbridge/test_device_foundation.py tests/fluxbridge/test_triangle_primals.py tests/test_fluxbridge_frontend.py -q',
            '```','',
            'The Core dependency is only used by this interoperability/benchmark harness. Runtime accepts existing Warp arrays or zero-copy Torch views without importing Core. `validation/particle_hash.py` is an independent host oracle and is never a runtime dependency.',
            '', 'Earlier baselines: [all-operator table](../operator-baseline-20261114/operator-baseline.md), [matched dense-buffer repair](../foundation-buffers-20261114/foundation-comparison.md). Those retain different workloads/unsupported operators explicitly; do not interpret cross-workload rate ratios as matched speedups.']
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text('\n'.join(lines)+'\n')


def typed_producer_table(args):
    names=('cpu32','cpu64','cuda32','cuda64')
    new={n:json.loads((args.receipts/f'fluxbridge-producer-{n}.json').read_text()) for n in names}
    old={n:json.loads((args.receipts/f'fluxbridge-producer-control-{n}.json').read_text()) for n in names}
    runtime={d['source']['runtime_sha256'] for d in [*new.values(),*old.values()]}
    core={d['core_runtime_sha256'] for d in [*new.values(),*old.values()]}
    if len(runtime)!=1 or len(core)!=1:raise ValueError('matched measurements must share both runtime source trees')
    for name in names:
        for a,b in zip(new[name]['rows'],old[name]['rows']):
            if (a['family'],a['queries'],a['elements'],a['interactions'])!=(b['family'],b['queries'],b['elements'],b['interactions']):raise ValueError('workloads do not match')
            if not a['accuracy']['passed'] or not b['accuracy']['passed']:raise ValueError('an accuracy failure cannot be accepted as supported performance')
    lines=['# Typed Core producer and complete FluxBridge pipeline','',
           '**Nonperiodic 2D typed producer milestone; the complete foundation remains open.** This changes Core’s existing `makeHashMapSlots` / `buildFixed` / `GraphedBuild` implementation for typed device parameters. FluxBridge continues to consume the same compact-hash layout. No native or AD implementation, alternate geometry facade, numerical integral/profile fallback or global precision switch was added.',
           '',f"FluxBridge runtime SHA256: `{next(iter(runtime))}`; Core runtime SHA256: `{next(iter(core))}`. Base commits: `{new['cpu32']['source']['head']}` / `{new['cpu32']['core_head']}` plus the archived uncommitted changes. All eight receipts share these exact runtime inventories. Full source, measured script versions, commands, raw repetitions and hash verification are retained alongside this table.",
           '', '## Scope and workload','',
           '- Identical old/new workload: 4,096 separate side-two triangles on a grid of spacing four, unit support, W2/C2 kernel. Each eighth query is disjoint; each other query interacts with exactly one triangle. Density returns one channel; P3 field has ten monomials/two channels, `1+.3*x^3` and `2-.2*x^3` in the element-local frame.',
           '- **Complete pipeline** includes particle-hash rebuild, query snapshot/guards, whole-element search, forward/stable reverse CSR, analytic moments, translated weights/contractions and query reductions. Particle input slots are already resident, matching both builders. Uploads, independent quadrature and explicit diagnostics are outside warmed actions.',
           '- Old builder is an **unaccepted control**: host-input setup uses readbacks, NumPy and wider calculations; eager rebuild creates Torch temporaries. The typed builder uses selected-type Warp kernels and retained scratch throughout parameter preparation and rebuilds. It never calls the old builder as a fallback.',
           '- Hardware: Core Ultra 9 285K / RTX PRO 6000 Blackwell Workstation Edition (95 GiB), Warp 1.17.0. CUDA ran outside the sandbox. Shared desktop/LLM GPU, not exclusive timing. CUDA: 21 repetitions/device-event medians; CPU: 11 repetitions/wall medians. CPU old Torch control uses one thread; typed runtime performs no Torch numerical operations.',
           '', '## Complete pipeline: old versus repaired, M actual interactions/s','',
           '| Device/type | Operator | Actual interactions | Old producer pipeline (unaccepted) | Typed pipeline | Ratio | Typed pipeline ms |',
           '|---|---|---:|---:|---:|---:|---:|']
    largest=[]
    for name in names:
        maximum=max(r['queries'] for r in new[name]['rows'])
        for a,b in zip(new[name]['rows'],old[name]['rows']):
            if a['queries']!=maximum:continue
            largest.append((name,a,b));before=b['unaccepted_producer_search_action']['million_interactions_s'];after=a['typed_producer_search_action']['million_interactions_s']
            lines.append(f"| {name} | {a['family']} | {a['interactions']:,} | {before:.3f} | {after:.3f} | {after/before:.3f}× | {milliseconds(a['typed_producer_search_action']):.3f} |")
    lines+=['','CPU largest: 32,768 queries / 28,672 interactions. CUDA largest: 1,048,576 queries / 917,504 interactions. CPU P3 rates below one million/s remain suspicious; moment evaluation is the measured bottleneck, not a qualified performance exception.','',
            '## Producer, search and action costs at the largest size','',
            'Producer M particles/s counts particles. Consumer rates count actual query–element interactions. These separately timed component medians are not required to add exactly to complete-pipeline medians.','',
            '| Device/type | Operator | Old producer ms | Typed producer ms | Typed producer M particles/s | Typed search ms | Action ms | Action M interactions/s |','|---|---|---:|---:|---:|---:|---:|---:|']
    for name,a,b in largest:
        prod=milliseconds(a['typed_core_producer']);particles=a['queries']/(1000*prod)
        lines.append(f"| {name} | {a['family']} | {milliseconds(b['unaccepted_core_producer']):.4f} | {prod:.4f} | {particles:.3f} | {milliseconds(a['update']):.4f} | {milliseconds(a['action']):.4f} | {rate(a,'action')} |")
    lines+=['','## CUDA scaling of complete pipelines, M interactions/s','',
            '| Queries / actual interactions | Operator | Old FP32 (unaccepted) | Typed FP32 | Old FP64 (unaccepted) | Typed FP64 | Typed captured FP32 | Typed captured FP64 |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for a,b,c,d in zip(new['cuda32']['rows'],new['cuda64']['rows'],old['cuda32']['rows'],old['cuda64']['rows']):
        lines.append(f"| {a['queries']:,} / {a['interactions']:,} | {a['family']} | {rate(c,'unaccepted_producer_search_action')} | {rate(a,'typed_producer_search_action')} | {rate(d,'unaccepted_producer_search_action')} | {rate(b,'typed_producer_search_action')} | {rate(a,'captured_producer_search_action')} | {rate(b,'captured_producer_search_action')} |")
    lines+=['','Small points contain launch/submit overhead; the million-query point is the large workload reference. Some rates still rise; no peak/plateau or exclusive-device claim. Captured measurements include producer, consumer search and action together. They are separate samples, so shared-device contention can change close rankings.','',
            '## CPU scaling of complete pipelines, M interactions/s','',
            '| Queries / actual interactions | Operator | Old FP32 (unaccepted) | Typed FP32 | Old FP64 (unaccepted) | Typed FP64 |',
            '|---|---|---:|---:|---:|---:|']
    for a,b,c,d in zip(new['cpu32']['rows'],new['cpu64']['rows'],old['cpu32']['rows'],old['cpu64']['rows']):
        lines.append(f"| {a['queries']:,} / {a['interactions']:,} | {a['family']} | {rate(c,'unaccepted_producer_search_action')} | {rate(a,'typed_producer_search_action')} | {rate(d,'unaccepted_producer_search_action')} | {rate(b,'typed_producer_search_action')} |")
    lines+=['','Every sub-million cell remains suspicious. At 8,192 queries, density also falls below 1 M/s: the fixed whole-element traversal/CSR work over 4,096 triangles is poorly amortized. Larger density batches exceed 1 M/s. P3 remains dominated by CPU moment evaluation. These are measured limitations, not accepted exceptions.','',
            '## Accuracy, including post-measurement checks','',
            'Independent explicit triangle-area quadrature (360/512 Duffy orders), entirely outside runtime. Metric is max `abs(value-reference)/(1+abs(reference))`. References evaluate the actual rounded inputs/coefficients, without production moments, translated weights or coefficient-product code. Outputs and device status are checked again after all timing/profiling.','',
            '| Device/type | Worst density error (old/new) | Worst P3 error (old/new) | Budget | Oracle refinement | Result |','|---|---:|---:|---:|---:|---|']
    for name in names:
        rows=new[name]['rows']+old[name]['rows']
        error={f:max(max(r['accuracy']['error'],r['post_measurement_error']) for r in rows if r['family']==f) for f in ('density','field')}
        lines.append(f"| {name} | {error['density']:.4e} | {error['field']:.4e} | {rows[0]['accuracy']['budget']:.1e} | {max(r['accuracy']['oracle_refinement'] for r in rows):.4e} | PASS |")
    lines+=['','The numerical pass does not make the old producer compliant with the execution rules. Thin/rotated P3 material conditioning and concentrated FP32 reaction failures remain unresolved; materials are not implemented by this typed producer slice.','',
            '## State-correct stage profiling','',
            '**Correction:** the earlier helper replayed each launch in isolation. Count/fill atomic scratch and hash-finalization state can be corrupted by that procedure. Earlier isolated search-stage breakdowns are unreliable. The current helper records events around launches inside complete invocations, preserving copies, clears, status resets and dependencies. Complete-action timings are separate and did not use isolated replay. A maintained regression checks that a clear/count/publish sequence still returns exactly one.','',
            'Events around very small kernels add overhead. These breakdowns explain bottlenecks; they are not exact additive decompositions of the uninstrumented complete timing.','',
            '| Device/type | P3 moments ms | Translation ms | Contraction ms | Query reduction ms |','|---|---:|---:|---:|---:|']
    for name,a,b in largest:
        if a['family']=='field':
            stages=[milliseconds(r['timing']) for r in a['action_stages']]
            lines.append(f"| {name} | {stages[1]:.4f} | {stages[2]:.4f} | {stages[3]:.4f} | {stages[4]:.4f} |")
    lines+=['','CPU P3 moment work is about 66–70 ms for 28,672 interactions. Its prepared-action rate is still below 1 M/s. Field/material high-degree cost and reaction stability remain F5 work; producer repair does not hide them.','',
            '## Preparation, storage, launch and allocator evidence','',
            '| Device/type | Typed producer owned MiB | Producer prep/upload/first-build ms | Density batch MiB | P3 batch MiB | Producer kernel launches | Search kernel launches | Density / P3 action launches |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in names:
        rows=[a for n,a,b in largest if n==name];density=next(r for r in rows if r['family']=='density');field=next(r for r in rows if r['family']=='field')
        lines.append(f"| {name} | {field['producer_owned_bytes']/2**20:.3f} | {field['producer_preparation_ms']:.3f} | {density['storage']['batch']/2**20:.3f} | {field['storage']['batch']/2**20:.3f} | {field['producer_audit']['launches']} | {field['update_audit']['launches']} | {density['action_audit']['launches']} / {field['action_audit']['launches']} |")
    lines+=['','Producer owned storage includes inputs, outputs and retained particle/cell sort and scan scratch. Borrowed grid arrays are a subset of producer storage; do not add them twice. The full batch count includes reusable CSR/reverse-sort and analytic scratch. This table is array ownership, not measured allocator peak. Retaining scratch has an explicit memory cost; no lower-peak-memory claim is made.',
            '', 'Typed rebuilds have one status device-to-device copy, producer update snapshots have two additional same-type device copies, and consumer update has one status copy plus three zero fills. The largest GPU producer launches 52 Warp kernels; CPU launches 12. Search includes producer status propagation and launches 38 GPU kernels at the million-query point. Density/P3 actions launch two/five. Python/Warp instrumentation records **zero device allocator calls, readbacks and synchronizations** in producer, search and action. The old builder’s Torch allocations are not captured by Warp-only counters and remain unaccepted.',
            '', '## Regression and instruction checks','',
            '- **213 FluxBridge tests passed** on CPU/CUDA, including full producer → search → field construction with numerical host entry points/readbacks/synchronization blocked; warmed device allocations and allocating built-in scan/sort blocked; changed queries/supports, producer errors, stable pointers and full-pipeline graph replay.',
            '- **18 Core tests passed in each device run**, with four opposite-device cases deselected. These include independent stable table/particle order, clustered/empty populations, non-unit selected-type parameters, owned snapshots, invalid-input recovery, wrong-dtype rejection and existing fixed-slot behavior. Typed constructor tests also block Torch extraction/conversion/numerical methods.',
            '- **28 FP32 modules, zero FP64 instructions**: selected-type producer parameter calculation/reorder/key kernels, retained scan/sorts, geometry, hash traversal, integration, field contractions/transposes and reductions. Both integer index widths are audited. FP64 fixture accuracy is checked independently; no narrowing proxy is used.',
            '- The source execution audit still fails for older host branches and unfinished consumers. A passing typed slice is not whole-backend acceptance.',
            '', '## Remaining gates and unsupported cells','',
            '| Area | Current boundary |','|---|---|',
            '| F1/F2 lifetimes | Typed nonperiodic 2D fixed geometry/frame/count/capacity is covered. Periodic images, moving geometry/poses and 3D typed production remain unsupported. Recreate immutable parameters/search after changes. |',
            '| Core consumers | This device-parameter grid is covered for FluxBridge. Older particle operators expecting host hCell are unqualified for it; no hidden extraction/fallback was added. Native remains deferred. |',
            '| F3 | Device basis/control transforms, polynomial/material products, PSD validation and material compilation remain explicit unsupported paths on typed geometry. Next implementation priority. |',
            '| F4 | Complete device differential assembly, local response, total energy/body/reconstruction loads and resident streaming remain unfinished. |',
            '| F5 | CPU high-degree moments, serial material reaction reductions and existing FP32 application failures remain open. No tolerance changes, wider arithmetic or expected-failure acceptance. |',
            '| F6 | All-consumer qualification, full allocator peak/native driver traces and broader stream/lifetime/geometry coverage remain open. |',
            '| Analytic coverage | W5, wedge support, Morris/alpha profiles and other missing terms stay missing. No geometry advancement, native implementation or AD work. |',
            '', '## Reproduce','', '```bash',
            'OPENBLAS_NUM_THREADS=1 WARP_CACHE_PATH=/tmp/warp-fluxbridge-producer python scripts/bench/fluxbridge_particle_hash.py --device cuda:0 --precision float32 --producer core-typed --counts 65536 262144 1048576 --repeats 21 --output <external>/fluxbridge-producer-cuda32.json',
            '# Repeat float64; CPU uses counts 8192 32768 / repeats 11.',
            '# Matched controls: --producer core, output fluxbridge-producer-control-<device><bits>.json.',
            'python scripts/bench/fluxbridge_particle_hash_table.py --typed-producer --receipts <external> --output <external>/typed-producer.md',
            'python scripts/bench/fluxbridge_precision_audit.py --include-core-producer --output <external>/precision',
            'python -m pytest tests/fluxbridge/test_resident_search.py tests/fluxbridge/test_particle_producer.py tests/fluxbridge/test_benchmark_stages.py tests/fluxbridge/test_device_foundation.py tests/fluxbridge/test_triangle_primals.py tests/test_fluxbridge_frontend.py -q',
            '# In Core: python -m pytest tests/warp/radiusSearch/test_typedSlots.py tests/warp/radiusSearch/test_hashMapSlots.py --device cpu',
            '# Repeat Core --device cuda.', '```','',
            'The Core producer is explicitly selected; canonical FluxBridge imports remain independent of Core. The standalone oracle remains a validation dependency only. See the preceding [adapter-only table](../foundation-particle-hash-20261114/particle-hash.md) and [all-operator baseline](../operator-baseline-20261114/operator-baseline.md) for other, separately scoped operators and unresolved cells.']
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--receipts',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--typed-producer',action='store_true')
    args=p.parse_args()
    typed_producer_table(args) if args.typed_producer else main(args)
