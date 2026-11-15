"""Compile the current FP32 Warp primal modules and audit emitted PTX.

This is a compiler check, separate from actual CPU/CUDA execution receipts.
Warp's internal code-generation API is pinned by the receipt's version.
"""
import argparse
import hashlib
import json
import subprocess
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import warp as wp
import warp._src.build as build
from warpSPHBoundaries.fluxbridge import (
    Geometry, baseline, Evaluator, AffineResistanceMaterial, DeviceSearch, Request,
)
from warpSPHBoundaries.fluxbridge.evaluate import geometry_guard_function
from warpSPHBoundaries.fluxbridge.material import material_functions
from fluxbridge_primal import provenance
from warpSPHBoundaries.fluxbridge._device_geometry import kernels as geometry_kernels, coefficient_guard
from warpSPHBoundaries.fluxbridge._resident_search import kernels as search_kernels, frame_kernels, _capacity, _image_capacity, _reverse_keys, _reverse_offsets
from warpSPHBoundaries.scene._device_pose import pack_kernel
from warpSPHBoundaries.fluxbridge._integer_ops import _scan_blocks, _add_prefix, _merge
from warpSPHBoundaries.fluxbridge._device_fields import kernels as material_preparation_kernels
from warpSPHBoundaries.fluxbridge._device_actions import kernels as action_kernels
from warpSPHBoundaries.fluxbridge._device_response import kernels as response_kernels
from warpSPHBoundaries.fluxbridge._device_pullback import kernels as pullback_kernels
from warpSPHBoundaries.validation.affine_loads import reconstruction
from warpSPHBoundaries.fluxbridge import _device_body_loads as body_loads
from warpSPHBoundaries.fluxbridge._device_lifetime import advance,validate,stage_status,result_status,environment_status
from warpSPHBoundaries.fluxbridge._device_differential import kernels as differential_kernels


def main(args):
    wp.init()
    precision=args.precision;real=wp.float32 if precision=='float32' else wp.float64;vec=wp.vec3 if precision=='float32' else wp.vec3d
    from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
    geo=Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device='cpu'),2)
    fixture=ParticleHashFixture([[.2,.2]],[1.],precision=precision,device='cpu')
    prepared=DeviceSearch(geo,particle_grid=fixture,cell_width=fixture.width,support_bound=fixture.bound,cell_capacity=64)
    ev=Evaluator(geo,baseline(2),precision=precision,search=prepared)
    model=AffineResistanceMaterial(geo,wp.array([[[[1.,0.],[0.,1.]]]],dtype=real,device='cpu'),wp.zeros((1,3,2),dtype=real,device='cpu'))
    compiled=model.compile(precision=precision,search=prepared)
    action=compiled.prepare_device(wp.array([[.2,.2,0.]],dtype=vec,device='cpu'),wp.ones(1,dtype=real,device='cpu'),pair_capacity=1)
    batch=action.batch;owner=batch.owner
    kernels=[ev.api.batch_resident,owner.resident_weight_kernel,owner.resident_contract_kernel,owner.resident_transpose_kernel,
             batch.reduce_sparse,action.fluid_kernel,action.reaction_kernel]
    kernels.extend(material_functions(precision))
    kernels.extend((advance,validate,stage_status,result_status,environment_status))
    kernels.extend(vars(action_kernels(precision)).values())
    kernels.extend(vars(response_kernels(precision)).values())
    kernels.extend(vars(pullback_kernels(precision)).values())
    kernels.extend(vars(reconstruction(precision)).values())
    kernels.extend((body_loads.ownership,body_loads.tile_counts,body_loads.join_status))
    for degree,torque in ((0,False),(1,False),(2,False),(3,False),(1,True),(2,True),(3,True)):
        for first in (True,False):
            for framed in (False,True):kernels.extend(vars(body_loads.kernels(precision,degree,torque,first,framed)).values())
    for components,vector in ((1,False),(2,True),(4,False)):
        for jets in (3,6):kernels.extend(vars(differential_kernels(precision,components,jets,vector)).values())
    kernels.extend(k for k in vars(material_preparation_kernels(precision)).values() if isinstance(k,wp._src.context.Kernel))
    from warpSPHBoundaries.fluxbridge._device_material_direct import kernels as direct_material_kernels
    for rd in range(4):
        for degree,affine in [(p,False) for p in range(4)]+[(p,True) for p in range(1,4)]:
            # CPU/register and CUDA/shared material specializations are distinct
            # programs; audit both, even though this driver builds on the CPU.
            for shared in ((False,True) if degree>=2 else (False,)):
                kernels.extend(k for k in vars(direct_material_kernels(precision,rd,degree,affine,shared)).values()
                               if isinstance(k,wp._src.context.Kernel))
    kernels.append(geometry_guard_function(precision))
    kernels.extend([ev.api.batch_resident,owner.resident_weight_kernel,owner.resident_contract_kernel,owner.resident_transpose_kernel,
                    geometry_kernels(precision).prepare,coefficient_guard(precision),_capacity,_image_capacity,_reverse_keys,_reverse_offsets,_scan_blocks,_add_prefix,_merge])
    for index_type in (wp.int32,wp.int64):
        for dimension in (2,3):
            for images in (False,True):
                for framed in (False,True):
                    search=search_kernels(precision,index_type,dimension,images,framed)
                    kernels.extend(k for k in vars(search).values() if isinstance(k,wp._src.context.Kernel))
    for dimension in (2,3):
        for images in (False,True):
            kernels.extend(k for k in vars(frame_kernels(precision,dimension,images)).values() if isinstance(k,wp._src.context.Kernel))
    kernels.append(pack_kernel(precision))
    for dimension,measure in ((3,'surface'),(3,'volume')):
        kernels.append(geometry_kernels(precision,dimension,measure).prepare3)
    typed=Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device='cpu'),2)
    grid=SimpleNamespace(D=2,sortedPositions=wp.array([[.2,.2]],dtype=real,device='cpu'),
                         sortedSupports=wp.ones(1,dtype=real,device='cpu'),sortIndex=wp.zeros(1,dtype=int,device='cpu'),
                         hashTable=wp.array([[0,1]],dtype=int,device='cpu'),sortedCellTable=wp.array([[0,0,1]],dtype=wp.int64,device='cpu'),
                         qMin=wp.zeros(2,dtype=real,device='cpu'),numCells=wp.ones(2,dtype=int,device='cpu'))
    search=DeviceSearch(typed,particle_grid=grid,cell_width=wp.ones(1,dtype=real,device='cpu'),support_bound=wp.ones(1,dtype=real,device='cpu'),cell_capacity=4)
    resident=Evaluator(typed,[Request((0,0))],precision=precision,search=search)
    batch=resident.prepare_device(wp.array([[.2,.2,0.]],dtype=resident.api.vec,device='cpu'),wp.ones(1,dtype=real,device='cpu'),pair_capacity=1)
    kernels.append(batch.reduce_sparse)
    core_source=None
    if args.include_core_producer:
        from warpSPHCore.radiusSearch.compactHash.slots import makeHashMapSlots,buildFixed
        from warpSPHCore.radiusSearch.compactHash import _warp_slots,_warp_integer
        domain=SimpleNamespace(dim=2,min=wp.array([-1.,-1.],dtype=real,device='cpu'),max=wp.array([3.,3.],dtype=real,device='cpu'),periodic=wp.zeros(2,dtype=bool,device='cpu'))
        slots=makeHashMapSlots(1,domain,wp.ones(1,dtype=real,device='cpu'),device='cpu')
        slots.update_device(wp.array([[.2,.2]],dtype=real,device='cpu'),wp.ones(1,dtype=real,device='cpu'))
        kernels.extend(k for k in vars(slots.kernels).values() if isinstance(k,wp._src.context.Kernel))
        kernels.extend(k for k in vars(_warp_slots.kernels(precision,3)).values() if isinstance(k,wp._src.context.Kernel))
        for module in (_warp_slots,_warp_integer):kernels.extend(k for k in vars(module).values() if isinstance(k,wp._src.context.Kernel))
        core_root=Path(_warp_slots.__file__).resolve().parents[4]
        if (core_root/'.git').exists():
            paths=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z','src'],cwd=core_root).decode().split('\0')
        else:
            # Immutable A/B snapshots need not contain Git metadata. Match the
            # loaded-Python inventory used by the complete-action benchmark.
            paths=[str(p.relative_to(core_root)) for p in sorted((core_root/'src').rglob('*.py'))
                   if '__pycache__' not in p.parts]
        files={p:hashlib.sha256((core_root/p).read_bytes()).hexdigest() for p in sorted(set(paths)) if p and (core_root/p).is_file()}
        core_source=dict(root=str(core_root),files=files,runtime_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
    modules={k.module.name:k.module for k in kernels}
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,module in modules.items():
        options=dict(module.options);options['block_dim']=256
        source,extension,_,ltoirs,fatbins=module._run_codegen(options,is_cpu=False)
        path=args.output/(name.rsplit('.',1)[-1]+'.'+extension)
        path.write_text(source)
        ptx=path.with_suffix('.ptx')
        build.build_cuda(str(path),args.arch,str(ptx),pch_dir=None,use_precompiled_headers=False,
                         fast_math=False,fuse_fp=False,ltoirs=ltoirs,fatbins=fatbins)
        assembly=ptx.read_text()
        instructions=[line.strip() for line in assembly.splitlines()
                      if ('.f64' if precision=='float32' else '.f32') in line and not line.strip().startswith(('.', '//'))]
        rows.append(dict(module=name,source=str(path),ptx=str(ptx),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                         unexpected_float_instructions=instructions,fp64_instructions=instructions if precision=='float32' else [],fp32_instructions=instructions if precision=='float64' else [],ptx_bytes=ptx.stat().st_size))
    report=dict(precision=precision,source=provenance(),core_source=core_source,warp=wp.__version__,arch=args.arch,modules=rows,
                scope=f'{precision} triangle integration, translation, contraction, transpose, reduction, affine action, selected-dtype geometry guards and resident integer reverse layout; retired host/dense constructors are excluded; typed triangle geometry, compact-particle-hash traversal, resident integration/fields and preallocated integer scan/reverse sorting included; older host-input Core builder, host branches and wider BVH search excluded')
    if core_source:report['scope']+='; selected-type Core producer parameter preparation and retained scan/sorts INCLUDED; older host-input Core builder remains excluded'
    report['scope']+='; selected-type physical basis/control transforms, polynomial products/packing and PSD guards INCLUDED'
    report['scope']+='; control-only P0-P3 point/P1-P3 affine actions for every P0-P3 resistance degree, local polynomial recurrence and finite-result gates INCLUDED'
    report['scope']+='; bounded union gradient/Hessian field integration/translation/contraction/assembly (scalar, vector, tensor), and guarded local response INCLUDING explicit same-type FMA INCLUDED'
    report['scope']+='; physical reconstruction transpose/final force assembly and validation fixture G/G^T kernels INCLUDED'
    report['scope']+='; integer body ownership preparation and bounded deterministic P0-force/P1-P3-force-torque reductions INCLUDED'
    (args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if any(row['unexpected_float_instructions'] for row in rows):raise RuntimeError('wrong floating precision instruction in selected-type primal path')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--include-core-producer',action='store_true')
    parser.add_argument('--precision',choices=['float32','float64'],default='float32')
    parser.add_argument('--arch',type=int,default=120)
    main(parser.parse_args())
