"""Failing acceptance audit for canonical FluxBridge execution boundaries.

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

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'src/warpSPHBoundaries/fluxbridge'
# File, symbol, phase, evidence, consequence. These describe actual current code,
# not future allowances or an alternative execution facade.
FINDINGS = [
    ('geometry.py','Geometry.__init__','geometry preparation','dtype=np.float64','Host-input geometry uses CPU FP64; typed triangle Geometry now prepares on device without this branch.'),
    ('geometry.py','Geometry._finish','geometry preparation','np.linalg.cond','Bounds/orientation/condition estimates and the host tree require NumPy.'),
    ('geometry.py','queries_and_supports','query preparation','dtype=np.float64','Queries/supports are converted to CPU FP64.'),
    ('geometry.py','adjacency','search','for qi,','Per-query Python/NumPy search, periodic-image enumeration, sorting and CSR construction.'),
    ('domain.py','DomainPolicy._check_domain','validation','spans/h','Geometry/support domain checks execute on CPU; they must be preserved in a device implementation.'),
    ('device_search.py','DeviceSearch.prepare','device search preparation','offsets.numpy()','The older host-geometry BVH uses FP64/readbacks. Typed triangles now consume borrowed Core compact-hash views and resident CSR instead; typed Core fixed-slot production is now resident; older host-input production remains unaccepted.'),
    ('device_adjacency.py','_snapshot','moving device search','wp.float64(positions','FP32 inputs are promoted to FP64 on device; selected input dtype is not selected search arithmetic.'),
    ('evaluate.py','Evaluator._device_inputs','dense candidate lifetime','dense_capacity','The host-geometry dense branch reserves query × element candidates. Typed geometry uses sparse particle-hash CSR; this finding still applies to the older branch.'),
    ('fields.py','FieldBatch.__init__','host-prepared reverse assembly','np.argsort','Host-prepared batches still sort/scan reverse adjacency with NumPy; dense and typed sparse preparation build stable reverse indices on device.'),
    ('field_plan.py','PolynomialField.__init__','field preparation','dtype=np.float64','Host-dictionary fields use CPU FP64; typed packed coefficients and basis/control/product preparation bypass this branch.'),
    ('material_plan.py','MaterialData.__init__','material assembly','np.matmul','Host-input resistance/skeleton/energy/test products are assembled on CPU. Typed triangle material construction and same-layout updates now run in selected-type Warp; F3 accuracy/cost qualification remains open.'),
    ('fields.py','FieldEvaluator.__init__','coefficient preparation','coeff.astype(np.float32)','Host-field coefficients are converted before upload; typed packed fields own same-type device snapshots instead.'),
    ('evaluate.py','Evaluator.evaluate','convenience evaluation','batch.numpy()','Evaluation prepares on host and returns a synchronizing host readback.'),
    ('material.py','MaterialBatch.apply','material wrapper','self.dissipation.numpy()[0]','Material wrapper uploads CPU-converted inputs and reads material outputs back. Total dissipation is now reduced on device.'),
    ('affine.py','AffineMaterialBatch.apply','affine wrapper','self.dissipation.numpy()[0]','Affine wrapper converts inputs through CPU FP64 and reads material outputs/device-reduced dissipation to host.'),
    ('fields.py','FieldBatch.transpose','physical transpose wrapper','dtype=np.float64','Transpose wrapper converts loads/volumes on CPU, allocates/uploads, then reads coefficient loads back.'),
    ('fields.py','differential','host derivative assembly','gradient=np.stack','Host-input branch still reads separate derivative batches back and assembles with NumPy. Typed device branch now uses one bounded union plan and device assembly; no host fallback.'),
    ('material.py','local_response','host local-response wrapper','D=check_psd','Host-input branch still uses CPU FP64 PSD validation/upload/readback. Typed device branch now validates and solves into caller-owned outputs without this branch.'),
    ('material_plan.py','pullback_gradient','reconstruction transpose','np.asarray','Older host-result branch still uses NumPy. Typed affine batches now compose a caller-supplied device transpose with device guards/final force assembly; no fallback.'),
    ('streaming.py','_evaluation_chunks','streaming','np.array(batch.numpy()','Each chunk prepares, allocates, evaluates and reads back; this is not a GPU-resident streaming pipeline.'),
    ('streaming.py','apply_material_streamed','material streaming','reaction+=result.reaction.astype(np.float64)','Reactions and total energy aggregate on CPU in FP64, including FP32 runs; default chunks are only 32 queries.'),
]


# Source evidence accompanies strict CPU/CUDA invalid-input/recovery tests;
# neither this list nor matching an anchor is a whole-path compliance proof.
REPAIRED = [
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


def main(args):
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
    report=dict(runtime_sha256=runtime_sha,accepted=False,findings=findings,repaired=repaired,
                scope='Known canonical execution violations. Source review, not a whole-vendor-library proof. No numerical/quadrature fallback was found in current triangle kernel execution. Explicit numpy()/check() diagnostics are separate from hidden host processing.',
                repaired_slice='Typed triangle geometry, P0–P3 basis/control transforms, degree-nine products, PSD checks/material packing and borrowed Core particle-hash traversal now prepare resident shared actions without physical host arithmetic/readback or warmed allocation. Typed Core production and material updates use retained buffers. F4 material/transpose physical-input guards, deterministic device dissipation, bounded differential jet assembly and caller-owned local response are implemented. F3 retains failing P3 FP32 cells; host branches, reconstruction/body loads, streaming, periodic/moving geometry remain unresolved. The earlier explicitly dense lifetime remains separate.',
                rules=['No precision conversions','No GPU-to-CPU material transfer','No CPU term/physical assembly','No NumPy or substitute CPU numerical library for numerical execution; small shape/index metadata allowed','Avoid synchronization; explicit diagnostics outside actions'])
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'execution-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['# Canonical FluxBridge execution audit','',f'**FAIL: {len(findings)} unresolved findings/limitations; canonical GPU/FP32 acceptance is open.**',
           '',f'Runtime source SHA256: `{runtime_sha}`. This audit distinguishes CPU preprocessing, on-device FP64 promotion, host wrappers and incomplete producer/search lifetimes. Small shape/index metadata is allowed. Prepared analytic kernels alone do not qualify the call path.',
           '', '| Phase / entry point | Actual operation and consequence | Source |','|---|---|---|']
    for r in findings:
        lines.append(f"| {r['phase']}: `{r['symbol']}` | {r['consequence']} | [{Path(r['file']).name}:{r['line']}]({r['file']}:{r['line']}) |")
    lines.extend(['','The current triangle integration, translated weights, field/material contractions and deterministic kernel reductions execute on the selected Warp device. FP32 generated-code auditing covered those kernels, not the wider BVH/search or host wrappers. Per-query power and deterministic total dissipation are on the device, with physical-input value guards. Convenience wrappers still process/read material data on the host; they remain unaccepted.',
                  '', 'Static exact symbolic formula compilation is distinct from numerical geometry/material assembly. Its existence does not excuse CPU physical products, FP64 query/geometry processing, dtype changes, or host assembly in an accepted execution path.',
                  '', 'Explicit `.numpy()` output requests and `.check()` status diagnostics synchronize by design. They are not allowed inside a measured resident action. No NumPy-to-SciPy/Torch/shim substitution is permitted.',
                  '', 'Reproduce: `python scripts/bench/fluxbridge_execution_audit.py --output <external-directory>`. The command exits nonzero while any recorded violation remains. If a source anchor changes, it requires re-audit instead of silently passing.'])
    (args.output/'execution-audit.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))
    raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
