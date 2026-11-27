"""Source execution audit for canonical FluxBridge execution boundaries.

This source audit records known violations, with executable evidence anchors.
It is not a claim to have proven third-party internals free of host operations.
A changed anchor requires re-audit; missing text never silently passes a finding.
No NumPy/SciPy/Torch dependency is needed to run this audit.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
from importlib.util import find_spec

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'src/warpSPHBoundaries/fluxbridge'
# File, symbol, phase, evidence, consequence. These describe actual current code,
# not future allowances or an alternative execution facade.
FINDINGS = []

F4_DEFINITIONS = [
    ('fields.py','inplace_weights'),('fields.py','FieldBatch.integrate'),
    ('fields.py','FieldBatch.translate'),('fields.py','FieldBatch.contract'),
    ('evaluate.py','Batch.integrate_into'),('triangle_func.py','functions'),
    ('_device_material_integration.py','kernels'),('_triangle_interval_collection.py','functions'),
    ('_triangle_interval_collection.py','radial_source'),('_triangle_material_reference.py','functions'),
    ('_device_material_integrals.py','kernels'),('_device_material_integrals.py','MaterialIntegrals.launch'),
    ('_device_material_integrals.py','MaterialIntegrals.update_device'),
    ('material.py','MaterialEvaluator.prepare_integrals_device'),('material.py','MaterialBatch.prepare_integrals_device'),
    ('_device_triangle_channels.py','kernels'),
    ('_device_results.py','kernels'),('_device_results.py','DeviceResults.__init__'),('_device_results.py','DeviceResults.run'),('material.py','MaterialBatch.configure_outputs'),
    ('material.py','MaterialBatch.apply'),('affine.py','AffineMaterialBatch.apply'),
    ('fields.py','FieldBatch.transpose'),('material.py','local_response'),
    ('material_plan.py','pullback_gradient'),('_device_pullback.py','pullback_into'),
    ('_device_differential.py','transpose_kernels'),('_device_differential.py','transpose_into'),
    *[('_device_differential.py',name) for name in ('initialize','translation_function','joint_interaction_function','combined_kernels','grouped_kernels','transpose_inputs','launch_combined')],
    ('fields.py','FieldBatch.launch'),
    ('streaming.py','kernels'),('streaming.py','_slice'),('streaming.py','_flat'),
    *[('streaming.py','ResidentStream.'+name) for name in ('__init__','_validate_bindings','_begin','_record','_end','launch','apply_device','transpose_device','refresh_geometry_status','refresh_action_status')],
    ('streaming.py','iter_evaluate'),('streaming.py','evaluate_streamed'),('streaming.py','apply_material_streamed'),
    ('evaluate.py','Evaluator.prepare_streamed_device'),('fields.py','FieldEvaluator.prepare_streamed_device'),('material.py','MaterialEvaluator.prepare_streamed_device'),
    ('_device_response.py','kernels'),('_device_response.py','local_response_into'),
    ('material.py','MaterialBatch.apply_device'),('affine.py','AffineMaterialBatch.apply_device'),
    ('_device_material_direct.py','DirectMaterialBatch.apply_device'),('fields.py','FieldBatch.transpose_device'),
    ('_device_actions.py','DeviceSum.run'),('_device_actions.py','validate_aliases'),
    ('device_buffers.py','reject_output_overlap'),
]


def f4_checks():
    rows=[]
    for filename,symbol in F4_DEFINITIONS:
        path=BASE/filename;node=dict(symbols(ast.parse(path.read_text())))[symbol]
        for call in (n for n in ast.walk(node) if isinstance(n,ast.Call)):
            name=ast.unparse(call.func)
            if name.startswith(('np.','numpy.','scipy.','torch.')) or name.rsplit('.',1)[-1] in ('numpy','cpu','item','tolist','astype','from_numpy','to_torch','to','synchronize','synchronize_device'):
                raise RuntimeError(f'F4 host processing: {filename}:{call.lineno}: {name}')
        rows.append(dict(file=str(path),symbol=symbol,line=node.lineno,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return rows


# F1 checks the actual constructor/update definitions, including their numerical
# preparation helpers. Runtime blocks and independent tests are separate proof;
# this source audit cannot qualify vendor internals or all F2-F6 execution.
CONSTRUCTION = [
    ('_static_array.py','static_array'),
    ('_device_material_integrals.py','MaterialIntegrals.__init__'),
    ('geometry.py','Geometry.__init__'),('geometry.py','Geometry.closed_surface'),
    ('geometry.py','Adjacency.__init__'),('geometry.py','adjacency'),('geometry.py','queries_and_supports'),
    ('_device_geometry.py','initialize'),('field_plan.py','PolynomialField.__init__'),
    ('field_plan.py','PolynomialField.constant'),('field_plan.py','PolynomialField.basis'),
    ('field_plan.py','PolynomialField.from_controls'),('field_plan.py','PolynomialField.product'),
    ('field_plan.py','PolynomialField.update_controls_device'),('material_plan.py','_pack'),
    ('material_plan.py','MaterialData.__init__'),('material_plan.py','MaterialData._initialize_device'),
    ('material_plan.py','MaterialData.update_device'),('material_plan.py','AffineMaterialData.__init__'),
    ('material_plan.py','MaterialData._pack_fields'),('material_plan.py','AffineMaterialData._pack_fields'),
    ('device_search.py','DeviceSearch.__new__'),('device_adjacency.py','DeviceAdjacency.__new__'),
    ('_resident_search.py','_view'),('_resident_search.py','PreparedSearch.__init__'),
    ('_resident_search.py','PreparedSearch.validate_bindings'),('_resident_search.py','PreparedSearch.workspace'),
    ('_resident_search.py','ResidentAdjacency.__init__'),('_resident_search.py','ResidentAdjacency.update'),
    ('evaluate.py','validate_construction'),('evaluate.py','Evaluator.__init__'),
    ('evaluate.py','Evaluator.prepare'),('evaluate.py','Evaluator._device_inputs'),
    ('evaluate.py','Evaluator.prepare_device'),('evaluate.py','Batch.__init__'),('evaluate.py','Batch.update_device'),
    ('fields.py','FieldEvaluator.__init__'),('fields.py','FieldEvaluator.prepare'),
    ('fields.py','FieldEvaluator.prepare_device'),('fields.py','FieldEvaluator.update_coefficients_device'),
    ('fields.py','FieldBatch.__init__'),('material.py','MaterialEvaluator.__init__'),
    ('material.py','MaterialEvaluator.update_device'),('material.py','MaterialEvaluator.prepare_device'),
    ('frontend.py','_MaterialFrontend.prepare'),('material.py','ResistanceMaterial.prepare'),
    ('affine.py','AffineResistanceMaterial.prepare'),
    ('_device_fields.py','field'),('_device_fields.py','Plan.__init__'),
    ('_device_fields.py','Basis.__init__'),('_device_fields.py','Controls.__init__'),
    ('_device_fields.py','Product.__init__'),('_device_fields.py','Pack.__init__'),
    ('_device_fields.py','Plan.begin'),('_device_fields.py','Plan.finish'),
    ('_device_fields.py','Basis.run'),('_device_fields.py','Controls.validate'),
    ('_device_fields.py','Controls.run'),('_device_fields.py','Product.run'),('_device_fields.py','Pack.run'),
    ('_device_fields.py','basis_schedule'),('_device_fields.py','channel_schedule'),('_device_fields.py','position'),
    ('_resident_search.py','_layout'),('_resident_search.py','_size'),
    ('_integer_ops.py','Scan64.__init__'),('_integer_ops.py','MergePairs.__init__'),
]
REMOVED = [
    ('geometry.py','Geometry._finish'),('geometry.py','Geometry._tree'),
    ('geometry.py','Geometry.nearby'),('field_plan.py','FieldPlan'),
    ('device_search.py','DeviceSearch.prepare'),('device_adjacency.py','_snapshot'),
]
UNSUPPORTED = [
    'Typed preparation/search handles 2D triangles, 3D tetrahedra and 3D surface triangles. Other geometry representations remain subsequent geometry work; analytic evaluation still rejects 3D before allocation.',
    'Geometry/frame updates and periodic search are explicit retained device operations. Geometry-dependent coefficient snapshots require explicit refresh; no automatic physical material rotation or host fallback exists.',
    'Host prepare/evaluate/adjacency and host chunk iteration reject. prepare_streamed_device reuses bounded windows of the existing particle hash with device aggregation; full outputs remain device resident.',
    'F3 preparation qualification is separate from F5/F6 integration cost and whole-path acceptance; see docs/fluxbridge-fields.md.',
]

F2_DEFINITIONS = [
    ('geometry.py','Geometry.update_device'),
    ('_device_geometry.py','kernels'),('_device_geometry.py','update'),
    ('evaluate.py','geometry_guard_function'),('_integer_ops.py','Scan64.run'),('_integer_ops.py','MergePairs.run'),
    ('_resident_search.py','kernels'),('_resident_search.py','PreparedSearch.rebuild_device'),
    ('_resident_search.py','frame_kernels'),('_resident_search.py','PreparedSearch._frame_inputs'),
    ('_resident_search.py','PreparedSearch.update_frame_device'),('_resident_search.py','PreparedSearch._frame_output'),
    ('_resident_search.py','PreparedSearch.local_queries_device'),('_resident_search.py','PreparedSearch._vectors_device'),
    ('_resident_search.py','PreparedSearch._tensors_device'),
    ('_resident_search.py','ResidentAdjacency.update'),('_resident_search.py','_image_capacity'),
    ('evaluate.py','Batch.refresh_geometry_status'),('_device_lifetime.py','environment_status'),
    ('_device_body_loads.py','kernels'),('_device_body_loads.py','BodyLoads.__init__'),
    ('_device_body_loads.py','BodyLoads.update_device'),('_device_body_loads.py','BodyLoads.apply_device'),
]


F3_DEFINITIONS = [
    ('material_plan.py','MaterialData.prepare_fields_device'),
    ('material_plan.py','MaterialData.prepare_forcing_device'),('material_plan.py','MaterialData._refresh_forcing'),
    ('_device_material_direct.py','initialize_controls'),('_device_material_direct.py','validate_controls'),
    ('_device_material_direct.py','update_controls'),('_device_material_direct.py','prepare_forcing'),
    ('_device_material_direct.py','translate_moments'),('_device_material_direct.py','kernels'),
    ('_device_material_direct.py','DirectEvaluator.__init__'),('_device_material_direct.py','DirectIntegrationBatch.__init__'),
    ('_device_material_direct.py','DirectMaterialBatch.apply_device'),
    ('_device_material_integrals.py','kernels'),('_device_material_integrals.py','MaterialIntegrals.__init__'),
    ('_device_material_integrals.py','MaterialIntegrals.launch'),
    ('_device_fields.py','kernels'),('_device_fields.py','basis_schedule'),
    ('_device_fields.py','channel_schedule'),('_device_fields.py','field'),
    ('_device_fields.py','Plan.begin'),('_device_fields.py','Plan.finish'),
    ('_device_fields.py','Basis.__init__'),('_device_fields.py','Basis.run'),
    ('_device_fields.py','Controls.__init__'),('_device_fields.py','Controls.validate'),
    ('_device_fields.py','Controls.run'),('_device_fields.py','Product.__init__'),
    ('_device_fields.py','Product.run'),('_device_fields.py','Pack.__init__'),
    ('_device_fields.py','Pack.run'),('_device_fields.py','position'),
    ('field_plan.py','PolynomialField.__init__'),('field_plan.py','PolynomialField.update_controls_device'),
    ('material_plan.py','MaterialData._initialize_device'),('material_plan.py','MaterialData.update_device'),
    ('material_plan.py','AffineMaterialData.__init__'),('material_plan.py','MaterialData._pack_fields'),
    ('material_plan.py','AffineMaterialData._pack_fields'),('material.py','MaterialEvaluator.__init__'),
    ('material.py','MaterialEvaluator.update_device'),
]


def f3_checks():
    rows=[]
    for filename,symbol in F3_DEFINITIONS:
        path=BASE/filename;node=dict(symbols(ast.parse(path.read_text())))[symbol]
        for call in (n for n in ast.walk(node) if isinstance(n,ast.Call)):
            name=ast.unparse(call.func)
            if name.startswith(('np.','numpy.','scipy.','torch.')) or name.rsplit('.',1)[-1] in ('numpy','cpu','item','tolist','astype','from_numpy','to_torch','to','synchronize','synchronize_device'):
                raise RuntimeError(f'F3 numerical host/conversion call: {path}:{symbol}:{call.lineno}: {name}')
        rows.append(dict(file=str(path),symbol=symbol,line=node.lineno,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return rows


def f2_checks():
    paths=[(BASE/f,symbol) for f,symbol in F2_DEFINITIONS]
    spec=find_spec('warpSPHCore')
    if spec is None or not spec.origin:raise RuntimeError('F2 requires the actual Core typed particle-hash producer')
    core=Path(spec.origin).parent/'radiusSearch/compactHash'
    paths.extend((core/'_warp_slots.py',symbol) for symbol in ('_view','_require','_hash','kernels','WarpHashMapSlots.__init__','WarpHashMapSlots.build','WarpHashMapSlots.update_device','WarpHashMapSlots.update_domain_device'))
    paths.extend((core.parents[1]/'math/wp_distance.py',symbol) for symbol in ('project_mod','_mod_warp_value','_modulo_distance_value'))
    paths.extend((BASE.parent/'scene/_device_pose.py',symbol) for symbol in ('_view','_require','pack_kernel','copy_frame'))
    rows=[]
    for path,symbol in paths:
        node=dict(symbols(ast.parse(path.read_text())))[symbol]
        for call in (n for n in ast.walk(node) if isinstance(n,ast.Call)):
            name=ast.unparse(call.func)
            if name.startswith(('np.','numpy.','scipy.','torch.')) or name.rsplit('.',1)[-1] in ('numpy','cpu','item','tolist','astype','from_numpy','to_torch','to','synchronize','synchronize_device'):
                raise RuntimeError(f'F2 numerical host/conversion call: {path}:{symbol}:{call.lineno}: {name}')
        rows.append(dict(file=str(path),symbol=symbol,line=node.lineno,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return rows



# Source evidence accompanies strict CPU/CUDA invalid-input/recovery tests;
# neither this list nor matching an anchor is a whole-path compliance proof.
REPAIRED = [
    ('material.py','MaterialBatch.apply','raise ValueError','Host material wrapper rejects before numerical work; use apply_device.'),
    ('affine.py','AffineMaterialBatch.apply','raise ValueError','Host affine wrapper rejects before numerical work; use apply_device.'),
    ('fields.py','FieldBatch.transpose','raise ValueError','Host field transpose rejects; typed coefficient loads remain device outputs.'),
    ('_device_differential.py','transpose_into','transpose_api','Differential physical transpose shares moments and translated weights, with deterministic element ownership.'),
    ('streaming.py','ResidentStream.apply_device','self._end()','Bounded hash windows, selected-type device reaction/energy aggregation and transactional final gating.'),
    ('material.py','MaterialBatch.apply_device','self.input_guards.point','Finite velocity and finite nonnegative mass guard, separate recoverable device action status.'),
    ('affine.py','AffineMaterialBatch.apply_device','self.input_guards.affine','Finite velocity/gradient and finite nonnegative mass guard.'),
    ('fields.py','FieldBatch.transpose_device','self.transpose_guard','Finite loads and finite nonnegative volume guard, separate recoverable transpose status.'),
    ('material.py','MaterialBatch.apply_device','self.energy_reduction.run','Selected-type deterministic device total dissipation, retained bounded hierarchy.'),
    ('affine.py','AffineMaterialBatch.apply_device','self.energy_reduction.run','Affine action shares the same device dissipation reduction.'),
    ('fields.py','differential',"if getattr(field.geometry,'device_resident',False)",'Typed device differential dispatch: shared union of analytic kernel jets, retained bounded workspace, device gradient/Hessian/Laplacian/divergence/curl assembly.'),
    ('material.py','local_response','return local_response_into','Typed device local response: selected-type PSD/value guards and scaled solve into caller-owned outputs/status; strided material-integral views accepted without extraction.'),
    ('material_plan.py','pullback_gradient','return pullback_into','Typed affine batch: caller-owned force/status, supplied resident physical reconstruction transpose, selected-type guards and final force assembly. No added per-interaction storage.'),
    ('material.py','MaterialBatch.prepare_body_loads','return BodyLoads','Typed material reactions: device integer body grouping, bounded deterministic force/torque hierarchy with two reused partial-load buffers. P0 torque explicitly unsupported; no Scene bridge or host packing.'),
]


def symbols(tree, prefix=''):
    for node in tree.body:
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
            name=prefix+node.name
            yield name,node
            yield from symbols(node,name+'.')


def constructor_checks():
    rows=[]
    for filename,symbol in CONSTRUCTION:
        path=BASE/filename;tree=ast.parse(path.read_text());node=dict(symbols(tree))[symbol]
        failures=[]
        for call in (n for n in ast.walk(node) if isinstance(n,ast.Call)):
            name=ast.unparse(call.func)
            # wp.from_torch is the explicitly borrowed exact-type ABI. No other
            # tensor/host conversion, extraction or synchronization is allowed.
            if name.startswith(('np.','numpy.','scipy.','torch.')) or name.rsplit('.',1)[-1] in (
                'numpy','cpu','item','tolist','astype','from_numpy','to_torch','synchronize','synchronize_device'):
                failures.append(dict(line=call.lineno,call=name))
        if failures:raise RuntimeError(f'F1 constructor violations: {filename}:{symbol}: {failures}')
        rows.append(dict(file=str(path),symbol=symbol,line=node.lineno,forbidden_calls=[],source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    for filename,symbol in REMOVED:
        if symbol in dict(symbols(ast.parse((BASE/filename).read_text()))):
            raise RuntimeError(f'retired host preparation returned: {filename}:{symbol}')
    for filename in ('geometry.py','field_plan.py','device_search.py','device_adjacency.py'):
        tree=ast.parse((BASE/filename).read_text())
        for node in ast.walk(tree):
            modules=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module or ''] if isinstance(node,ast.ImportFrom) else []
            if any(m.split('.')[0] in ('numpy','scipy','torch') for m in modules):raise RuntimeError(f'host numerical dependency returned to {filename}')
    return rows


def main(args):
    constructors=constructor_checks()
    preparation=f2_checks() if args.phase!='F1' else []
    fields=f3_checks() if args.phase in ('all','F3','F4') else []
    consumers=f4_checks() if args.phase in ('all','F4') else []
    findings=[]
    for filename,symbol,phase,anchor,consequence in FINDINGS:
        path=BASE/filename;source=path.read_text();node=dict(symbols(ast.parse(source)))[symbol]
        text=ast.get_source_segment(source,node)
        matches=[i for i,line in enumerate(text.splitlines(),node.lineno) if anchor in line]
        if not matches:
            raise RuntimeError(f'{filename}:{symbol} changed; re-audit before accepting execution')
        findings.append(dict(file=str(path),symbol=symbol,line=matches[0],phase=phase,evidence=anchor,
                             consequence=consequence,accepted=False,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    repaired=[]
    for filename,symbol,anchor,description in REPAIRED:
        path=BASE/filename;source=path.read_text();node=dict(symbols(ast.parse(source)))[symbol]
        matches=[i for i,line in enumerate(ast.get_source_segment(source,node).splitlines(),node.lineno) if anchor in line]
        if not matches:raise RuntimeError(f'{filename}:{symbol} changed; re-audit repaired scope')
        repaired.append(dict(file=str(path),symbol=symbol,line=matches[0],description=description,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    paths=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z','src'],cwd=ROOT).decode().split('\0')
    hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(set(paths)) if p and (ROOT/p).is_file()}
    runtime_sha=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    report=dict(runtime_sha256=runtime_sha,accepted=False,source_execution_passed=not findings,f4_source_passed=True if consumers else None,consumers=consumers,f1_source_passed=True,f2_source_passed=True if preparation else None,construction=constructors,preparation=preparation,f3_source_passed=True if fields else None,fields=fields,unsupported=UNSUPPORTED,findings=findings,repaired=repaired,
                scope='Known canonical execution violations. Source review, not a whole-vendor-library proof. No numerical/quadrature fallback was found in current triangle kernel execution. Explicit numpy()/check() diagnostics are separate from hidden host processing.',
                repaired_slice='F1 host geometry/dictionary-field/material preparation, wider host-prepared BVH and promoting adjacency are removed. Constructors require selected-type Warp ownership/explicit borrowing; exact metadata rejects before work. Device generations and saved status prevent stale/failed buffer reuse. Typed Core production and canonical resident actions remain selected-type; F3/F4/F5/F6 qualification remains separate.',
                rules=['No precision conversions','No GPU-to-CPU material transfer','No CPU term/physical assembly','No NumPy or substitute CPU numerical library for numerical execution; small shape/index metadata allowed','Avoid synchronization; explicit diagnostics outside actions'])
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'execution-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['# Canonical FluxBridge execution audit','',f'F1 source checks: **PASS**, {len(constructors)} constructor/update definitions; F2 source checks: **PASS**, {len(preparation)} preparation/update definitions including the actual Core producer; F3 source checks: **PASS**, {len(fields)} field/material definitions when requested. Runtime ownership/type/lifetime/accuracy tests are required separately.','',f'**Source execution checks: {"FAIL" if findings else "PASS"}; {len(findings)} known host-processing violations. F4 checks cover {len(consumers)} consumer definitions. Cost qualification is reported separately; F6 whole-path enforcement and allocator peak remain open.**',
           '',f'Runtime source SHA256: `{runtime_sha}`. This audit distinguishes CPU preprocessing, on-device FP64 promotion, host wrappers and incomplete producer/search lifetimes. Small shape/index metadata is allowed. Prepared analytic kernels alone do not qualify the call path.',
           '', '| Phase / entry point | Actual operation and consequence | Source |','|---|---|---|']
    for r in findings:
        lines.append(f"| {r['phase']}: `{r['symbol']}` | {r['consequence']} | [{Path(r['file']).name}:{r['line']}]({r['file']}:{r['line']}) |")
    lines.extend(['','Unsupported construction/execution:',*[f'- {item}' for item in UNSUPPORTED],'','The current triangle integration, translated weights, field/material contractions and kernel reductions execute on the selected Warp device. Generated-code instruction audits have separate source-pinned receipts; this source check does not prove vendor internals or complete call-path enforcement. Per-query power and deterministic total dissipation are on the device, with physical-input value guards. The five old host-processing wrappers now reject or accept only typed device inputs. Resident streaming reuses the existing particle hash; no host reaction/energy aggregation remains.',
                  '', 'Static exact symbolic formula compilation is distinct from numerical geometry/material assembly. Its existence does not excuse CPU physical products, FP64 query/geometry processing, dtype changes, or host assembly in an accepted execution path.',
                  '', 'Explicit `.numpy()` output requests and `.check()` status diagnostics synchronize by design. They are not allowed inside a measured resident action. No NumPy-to-SciPy/Torch/shim substitution is permitted.',
                  '', 'Reproduce: `python scripts/bench/fluxbridge_execution_audit.py --output <external-directory>`. The command exits nonzero while any recorded violation remains. If a source anchor changes, it requires re-audit instead of silently passing.'])
    (args.output/'execution-audit.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    if args.phase=='all' and findings:raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--phase',choices=['all','F1','F2','F3','F4'],default='all')
    main(p.parse_args())
