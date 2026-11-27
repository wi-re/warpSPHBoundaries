"""Compile selected-precision Warp modules and audit forward-reachable PTX.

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
from warpSPHBoundaries.fluxbridge._device_differential import kernels as differential_kernels,transpose_kernels,combined_kernels,grouped_kernels
from warpSPHBoundaries.fluxbridge.streaming import kernels as stream_kernels
from warpSPHBoundaries.fluxbridge._device_results import kernels as result_kernels
from fluxbridge_ptx_audit import inspect_float_instructions


def compile_rows(args,precision,modules,grouped_block_dims):
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,module in modules.items():
        options=dict(module.options);options['block_dim']=grouped_block_dims.get(name,256)
        source,extension,_,ltoirs,fatbins=module._run_codegen(options,is_cpu=False)
        path=args.output/(name.rsplit('.',1)[-1]+'.'+extension)
        path.write_text(source)
        ptx=path.with_suffix('.ptx')
        build.build_cuda(str(path),args.arch,str(ptx),pch_dir=None,use_precompiled_headers=False,
                         fast_math=False,fuse_fp=False,ltoirs=ltoirs,fatbins=fatbins)
        assembly=ptx.read_text()
        inspected=inspect_float_instructions(assembly,precision)
        instructions=inspected['raw_opposite_precision_instructions']
        rows.append(dict(module=name,block_dim=options['block_dim'],source=str(path),ptx=str(ptx),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                         **inspected,fp64_instructions=instructions if precision=='float32' else [],fp32_instructions=instructions if precision=='float64' else [],ptx_bytes=ptx.stat().st_size))
    return rows


def main(args):
    source_provenance=provenance()
    wp.init()
    if args.w2_profiles_only:
        from warpSPHBoundaries.fluxbridge._device_material_integration import kernels as integration_kernels
        modules={};blocks={}
        for degree in range(10):
            ns=integration_kernels(args.precision,degree,'w2')
            for name,block_name in (('integrate','block_dim'),('finite_integrate','finite_block_dim'),
                                    ('reference_integrate','reference_block_dim'),('exterior_integrate','reference_block_dim')):
                kernel=getattr(ns,name,None)
                if kernel is not None:
                    modules[kernel.module.name]=kernel.module
                    blocks[kernel.module.name]=getattr(ns,block_name)
        rows=compile_rows(args,args.precision,modules,blocks)
        report=dict(precision=args.precision,source=source_provenance,warp=wp.__version__,arch=args.arch,modules=rows,
                    scope='Wendland C2 analytic material producers through degree nine, including degree 0/1/2 response/reconstruction profiles and all selected finite/reference/exterior charts.')
        (args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
        unexpected=sum(len(r['unexpected_float_instructions']) for r in rows)
        print(json.dumps(dict(precision=args.precision,modules=len(rows),unexpected=unexpected)))
        if unexpected:raise RuntimeError('opposite precision in W2 analytic profiles')
        return
    if args.values_only:
        from warpSPHBoundaries.fluxbridge.fields import inplace_weights,field_functions
        from warpSPHBoundaries.fluxbridge._device_differential import kernels as value_kernels
        from warpSPHBoundaries.fluxbridge.triangle_func import functions as raw_functions
        modules={}
        def add(k):modules[k.module.name]=k.module
        add(raw_functions(args.precision).batch_resident)
        for components in (1,2,4):
            add(value_kernels(args.precision,components,1,False).contract)
            for degree in (0,3,9):
                for local in (False,True):
                    ns=transpose_kernels(args.precision,components,1,False,degree,local_reduction=local)
                    for k in vars(ns).values():
                        if isinstance(k,wp._src.context.Kernel):add(k)
        for degree in (0,3,9):add(inplace_weights(args.precision,degree))
        for k in field_functions(args.precision):add(k)
        rows=compile_rows(args,args.precision,modules,{})
        report=dict(precision=args.precision,source=source_provenance,warp=wp.__version__,arch=args.arch,modules=rows,
                    scope='Bounded raw/value actions, recomputed CPU/CUDA physical value transposes, explicit in-place cached weights and cached contractions/transposes. CPU-local reduction branches exported for type inspection, not CUDA performance.')
        (args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
        if any(r['unexpected_float_instructions'] for r in rows):raise RuntimeError('opposite precision in raw/value kernels')
        print(json.dumps(dict(precision=args.precision,modules=len(rows),unexpected=0)))
        return
    if args.cpu_reductions_only:
        # Emit the actual CPU-selected formulas as PTX for a scalar-type audit;
        # these are not CUDA execution/performance candidates.
        modules={}
        for degree in (0,3,9):
            for components in (1,2,4):
                for ns in (transpose_kernels(args.precision,components,6,components==2,degree,local_reduction=True),
                           combined_kernels(args.precision,components,6,components==2,degree,local_reduction=True)):
                    for k in vars(ns).values():
                        if isinstance(k,wp._src.context.Kernel):modules[k.module.name]=k.module
        rows=compile_rows(args,args.precision,modules,{})
        report=dict(precision=args.precision,source=source_provenance,warp=wp.__version__,arch=args.arch,modules=rows,
                    scope='CPU-selected local coefficient-reduction formulas exported as PTX for type inspection only; not CUDA execution or resource qualification.')
        (args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
        if any(r['unexpected_float_instructions'] for r in rows):raise RuntimeError('opposite precision in CPU reduction formulas')
        print(json.dumps(dict(precision=args.precision,modules=len(rows),unexpected=0)))
        return
    if args.expanded_materials_only:
        from warpSPHBoundaries.fluxbridge._device_material_direct import kernels as material_kernels,prepare_forcing
        from warpSPHBoundaries.fluxbridge._device_material_integrals import kernels as integral_kernels
        modules={};blocks={}
        def add(k,block=256):modules[k.module.name]=k.module;blocks[k.module.name]=block
        for rd in range(4):
            for p in range(4):
                add(prepare_forcing(args.precision,rd,p))
                # All four supported profiles take the same static material
                # action branches; their unchanged analytic producers were
                # audited separately. Cover every degree/model here.
                for affine in ((False,True) if p else (False,)):
                    api=material_kernels(args.precision,rd,p,affine,p>=2,kernel='w6',prepared=True)
                    add(api.action,128)
                    for name in ('finite','query','reaction'):add(getattr(api,name))
                for k in vars(integral_kernels(args.precision,rd,p,True)).values():add(k)
        # Shared translation helper also participates in original-control
        # execution; cover its degree/affine/shared-memory variants too.
        for p in range(4):
            for affine in ((False,True) if p else (False,)):
                add(material_kernels(args.precision,3,p,affine,p>=2,kernel='w6').action,128)
        rows=compile_rows(args,args.precision,modules,blocks)
        report=dict(precision=args.precision,source=source_provenance,warp=wp.__version__,arch=args.arch,modules=rows,
                    scope='Current precompute=True P0-P3 materials: centred-reference D*us preparation, point/affine contractions and reductions, compact A/b including shared moment translation; original-control action variants using that shared helper. All four supported profiles take identical static action branches; unchanged analytic producers/search retain preceding audits. Optional wide polynomial-field export is outside this physical-action audit.')
        (args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
        unexpected=sum(len(r['unexpected_float_instructions']) for r in rows)
        print(json.dumps(dict(precision=args.precision,modules=len(rows),unexpected=unexpected)))
        if unexpected:raise RuntimeError('opposite precision in expanded material kernels')
        return
    if args.materials_only:
        from warpSPHBoundaries.fluxbridge._device_material_direct import kernels as material_kernels
        modules={};blocks={}
        for kernel in ('w2','w4','w6','cubic'):
            for p in range(4):
                for affine in ((False,) if p==0 else (False,True)):
                    ns=material_kernels(args.precision,3,p,affine,p>=2,kernel=kernel)
                    for item in vars(ns).values():
                        if isinstance(item,wp._src.context.Kernel):modules[item.module.name]=item.module
                    blocks[ns.action.module.name]=128
                    blocks[ns.integrate.module.name]=ns.integration_block_dim
                    if ns.finite_integrate is not None:blocks[ns.finite_integrate.module.name]=ns.finite_block_dim
                    if ns.reference_integrate is not None:blocks[ns.reference_integrate.module.name]=ns.reference_block_dim
                    if ns.exterior_integrate is not None:blocks[ns.exterior_integrate.module.name]=ns.reference_block_dim
        from warpSPHBoundaries.fluxbridge._device_material_integration import kernels as integration_kernels
        from warpSPHBoundaries.fluxbridge._device_material_integrals import kernels as integral_kernels
        for kernel in ('w2','w4','w6','cubic'):
            for p in range(4):
                namespaces=(integration_kernels(args.precision,3+p,kernel,(kernel,p)==('w2',0)),integral_kernels(args.precision,3,p))
                blocks[namespaces[0].integrate.module.name]=namespaces[0].block_dim
                if namespaces[0].finite_integrate is not None:blocks[namespaces[0].finite_integrate.module.name]=namespaces[0].finite_block_dim
                if namespaces[0].reference_integrate is not None:blocks[namespaces[0].reference_integrate.module.name]=namespaces[0].reference_block_dim
                if namespaces[0].exterior_integrate is not None:blocks[namespaces[0].exterior_integrate.module.name]=namespaces[0].reference_block_dim
                for ns in namespaces:
                    for item in vars(ns).values():
                        if isinstance(item,wp._src.context.Kernel):modules[item.module.name]=item.module
        rows=compile_rows(args,args.precision,modules,blocks)
        report=dict(precision=args.precision,source=source_provenance,warp=wp.__version__,arch=args.arch,modules=rows,
                    scope='Default control-only P0-P3 point/affine actions, full degree-nine collections, all four profiles and both analytic charts; compact A/b exports through degree six.')
        (args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
        unexpected=sum(len(r['unexpected_float_instructions']) for r in rows)
        print(json.dumps(dict(precision=args.precision,modules=len(rows),unexpected=unexpected)))
        if unexpected:raise RuntimeError('opposite precision in material kernels')
        return
    if args.channels_only:
        from warpSPHBoundaries.fluxbridge._device_triangle_channels import kernels as channel_kernels
        modules={};blocks={}
        for degree in (0,3,9):
            block=32 if degree==9 else 256
            ns=channel_kernels(args.precision,degree,block)
            for k in vars(ns).values():
                if isinstance(k,wp._src.context.Kernel):modules[k.module.name]=k.module
            blocks[ns.combined.module.name]=block
        rows=compile_rows(args,args.precision,modules,blocks)
        report=dict(precision=args.precision,source=source_provenance,warp=wp.__version__,arch=args.arch,modules=rows,
                    scope='Selected reduced-storage degree 0/3/9 vector/all-six-jet CUDA forward, joint, standalone transpose, assembly and guards; ordinary selected precision only.')
        (args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(precision=args.precision,modules=len(rows),unexpected=sum(len(r['unexpected_float_instructions']) for r in rows))))
        if any(r['unexpected_float_instructions'] for r in rows):raise RuntimeError('opposite precision in reduced-storage kernels')
        return
    precision=args.precision;real=wp.float32 if precision=='float32' else wp.float64;vec=wp.vec3 if precision=='float32' else wp.vec3d
    from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
    geo=Geometry(wp.array([[[0.,0.],[2.,0.],[0.,2.]]],dtype=real,device='cpu'),2)
    fixture=ParticleHashFixture([[.2,.2]],[1.],precision=precision,device='cpu')
    prepared=DeviceSearch(geo,particle_grid=fixture,cell_width=fixture.width,support_bound=fixture.bound,cell_capacity=64)
    ev=Evaluator(geo,baseline(2),precision=precision,search=prepared)
    model=AffineResistanceMaterial(geo,wp.array([[[[1.,0.],[0.,1.]]]],dtype=real,device='cpu'),wp.zeros((1,3,2),dtype=real,device='cpu'),precompute=True)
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
    kernels.extend(vars(stream_kernels(precision)).values())
    kernels.extend(k for k in vars(result_kernels(precision)).values() if isinstance(k,wp._src.context.Kernel))
    kernels.extend(vars(reconstruction(precision)).values())
    kernels.extend((body_loads.ownership,body_loads.tile_counts,body_loads.join_status))
    for degree,torque in ((0,False),(1,False),(2,False),(3,False),(1,True),(2,True),(3,True)):
        for first in (True,False):
            for framed in (False,True):kernels.extend(vars(body_loads.kernels(precision,degree,torque,first,framed)).values())
    for components,vector in ((1,False),(2,True),(4,False)):
        for jets in (3,6):
            kernels.extend(vars(differential_kernels(precision,components,jets,vector)).values())
            kernels.extend(k for k in vars(transpose_kernels(precision,components,jets,vector,degree=9)).values() if isinstance(k,wp._src.context.Kernel))
            for folded in (False,True):
                for atomic in (False,True):kernels.extend(k for k in vars(combined_kernels(precision,components,jets,vector,9,folded,atomic=atomic)).values() if isinstance(k,wp._src.context.Kernel))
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
    kernels.extend(k for degree in (0,3,9) for block in (32,128,256) for k in vars(grouped_kernels(precision,2,6,True,block,degree)).values() if isinstance(k,wp._src.context.Kernel))
    grouped_block_dims={}
    for degree in (0,3,9):
        for block in (32,128,256):
            grouped=grouped_kernels(precision,2,6,True,block,degree)
            grouped_block_dims[grouped.combined.module.name]=block
    modules={k.module.name:k.module for k in kernels}
    if args.differential_transpose_only:
        selected=[]
        for degree in (0,3,9):
            for components,vector in ((1,False),(2,True),(4,False)):
                for jets in (3,6):
                    selected.extend(k for k in vars(transpose_kernels(precision,components,jets,vector,degree=degree)).values() if isinstance(k,wp._src.context.Kernel))
                    for folded in (False,True):
                        for atomic in (False,True):selected.extend(k for k in vars(combined_kernels(precision,components,jets,vector,degree,folded,atomic=atomic)).values() if isinstance(k,wp._src.context.Kernel))
        modules={k.module.name:k.module for k in selected}
    if args.grouped_only:
        modules={k.module.name:k.module for degree in (0,3,9) for block in (32,128,256) for k in vars(grouped_kernels(precision,2,6,True,block,degree)).values() if isinstance(k,wp._src.context.Kernel)}
    if args.coo_only:
        modules={k.module.name:k.module for degree in (0,9) for k in vars(combined_kernels(precision,2,6,True,degree,True,atomic=True)).values() if isinstance(k,wp._src.context.Kernel)}
    if args.result_guards_only:
        modules={k.module.name:k.module for k in vars(result_kernels(precision)).values() if isinstance(k,wp._src.context.Kernel)}
    rows=compile_rows(args,precision,modules,grouped_block_dims)
    report=dict(precision=precision,source=source_provenance,core_source=core_source,warp=wp.__version__,arch=args.arch,modules=rows,
                scope=f'{precision} triangle integration, translation, contraction, transpose, reduction, affine action, selected-dtype geometry guards and resident integer reverse layout; retired host/dense constructors are excluded; typed triangle geometry, compact-particle-hash traversal, resident integration/fields and preallocated integer scan/reverse sorting included; older host-input Core builder, host branches and wider BVH search excluded')
    if core_source:report['scope']+='; selected-type Core producer parameter preparation and retained scan/sorts INCLUDED; older host-input Core builder remains excluded'
    report['scope']+='; selected-type physical basis/control transforms, polynomial products/packing and PSD guards INCLUDED'
    report['scope']+='; control-only P0-P3 point/P1-P3 affine actions for every P0-P3 resistance degree, local polynomial recurrence and finite-result gates INCLUDED'
    report['scope']+='; bounded union gradient/Hessian field integration/translation/contraction/assembly (scalar, vector, tensor), and guarded local response INCLUDING explicit same-type FMA INCLUDED'
    report['scope']+='; physical reconstruction transpose/final force assembly and validation fixture G/G^T kernels INCLUDED'
    report['scope']+='; differential physical transpose for scalar/vector/tensor fields and bounded streaming add/finish/gate kernels INCLUDED'
    report['scope']+='; integer body ownership preparation and bounded deterministic P0-force/P1-P3-force-torque reductions INCLUDED'
    if args.differential_transpose_only:report['scope']='Degree 0/3/9 scalar/vector/tensor, gradient/Hessian physical transposes: current load-first/in-place standalone and joint forward/transpose (both workspace orderings) and guards only; other numerical kernels unchanged and separately pinned.'
    if args.grouped_only:report['scope']='Grouped degree 0/3/9 vector COO joint kernels, blocks 32/128/256, all six derivative jets and finite guard; focused CUDA trial only.'
    if args.coo_only:report['scope']='COO atomic joint vector/all-six-jet degree 0/9 trial and its assembled coefficient finite guard only; not whole-path qualification.'
    if args.result_guards_only:report['scope']='Current selected-type assembled-output finite check and transactional gating only. Other unchanged numerical kernels are covered by the separately pinned full audit.'
    if args.channels_only:report['scope']='Selected reduced-storage degree 0/3/9 vector/all-six-jet CUDA forward, joint, standalone transpose, assembly and guards; ordinary selected precision only.'
    (args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if any(row['unexpected_float_instructions'] for row in rows):raise RuntimeError('wrong floating precision instruction in selected-type primal path')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--include-core-producer',action='store_true')
    parser.add_argument('--grouped-only',action='store_true')
    parser.add_argument('--channels-only',action='store_true')
    parser.add_argument('--cpu-reductions-only',action='store_true')
    parser.add_argument('--values-only',action='store_true')
    parser.add_argument('--w2-profiles-only',action='store_true')
    parser.add_argument('--materials-only',action='store_true')
    parser.add_argument('--expanded-materials-only',action='store_true')
    parser.add_argument('--coo-only',action='store_true')
    parser.add_argument('--differential-transpose-only',action='store_true')
    parser.add_argument('--result-guards-only',action='store_true')
    parser.add_argument('--precision',choices=['float32','float64'],default='float32')
    parser.add_argument('--arch',type=int,default=120)
    main(parser.parse_args())
