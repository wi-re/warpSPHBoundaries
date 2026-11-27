"""Ablations of the exact differential transpose source, for timing only.

Remove suffixes of the fused interaction body, retaining its element ownership,
workspace, zeroing and guards. Differences are incremental costs, not additive
stage timings: compiler scheduling/register allocation may change. Controls never
qualify numerical outputs and are not imported by runtime execution.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path
from fluxbridge_f4 import measure


def measure_controls(batch,loads,volumes,out,repeats,directory):
    from warpSPHBoundaries.fluxbridge import _device_differential as current
    directory.mkdir(parents=True,exist_ok=True)
    source=Path(current.__file__).read_text()
    first=source.index('                    delta=queries[qi]',source.index('    def transpose('))
    fold_end=source.index('                    for j in range(wp.static(channels)):',first)
    translate_end=source.index('                    for a in range(count):',fold_end)
    last=source.index('            for a in range(out.shape[1]):',translate_end)
    cuts={'moments':first,'moments_loads':fold_end,'moments_loads_translation':translate_end}
    old=batch.transpose_api;results={}
    try:
        for mode,cut in cuts.items():
            control_source=source[:cut]+source[last:]
            path=directory/('_device_differential_'+mode+'.py');path.write_text(control_source)
            name='warpSPHBoundaries.fluxbridge._timing_'+mode
            spec=importlib.util.spec_from_file_location(name,path)
            module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
            o=batch.owner
            batch.transpose_api=module.transpose_kernels(batch.evaluator.precision,o.components,len(o.derivatives),o.field.shape==(2,),degree=o.field.degree)
            results[mode]=measure(lambda:batch.transpose_device(loads,volumes,out),batch.evaluator.device,repeats,batch.count,False)
            results[mode]['control_source']=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        batch.transpose_api=old
        results['complete']=measure(lambda:batch.transpose_device(loads,volumes,out),batch.evaluator.device,repeats,batch.count,False)
        results['required_forward']=measure(batch.launch,batch.evaluator.device,repeats,batch.count,False)
    finally:
        batch.transpose_api=old
        batch.transpose_device(loads,volumes,out)
    return results


def measure_joint_controls(batch,loads,volumes,out,repeats,directory):
    """Exact joint-kernel suffix ablations; diagnostic outputs are not operators."""
    from warpSPHBoundaries.fluxbridge import _device_differential as current
    directory.mkdir(parents=True,exist_ok=True);source=Path(current.__file__).read_text()
    helper=source.index('def joint_interaction_function(')
    first=source.index('        delta=queries[qi]',helper)
    fold_end=source.index('            for c in range(wp.static(components)):translate(work',first)
    contract=source.index('\n        for a in range(count):',source.index('for j in range(wp.static(jets)):translate(moments',first))+1
    last=source.index('    return prepare',contract)
    old=batch.transpose_api;old_combined=batch.combined_api;results={}
    try:
        for mode,cut in {'moments':first,'moments_loads':fold_end,'moments_loads_translations':contract}.items():
            # Retain the selected COO/element ownership and assembly. Finite
            # zero outputs prevent stale/uninitialized data from tripping the
            # guards. These writes are diagnostic overhead, not an operator.
            zeros=''
            if mode=='moments':
                zeros+='        for a in range(count):\n            for c in range(wp.static(components)):work[worker,c*count+a]=real(0.0)\n'
            zeros+='        for j in range(wp.static(jets)):\n            for c in range(wp.static(components)):pairs[row,j*wp.static(components)+c]=real(0.0)\n'
            control_source=source[:cut]+zeros+source[last:]
            path=directory/('_device_differential_joint_'+mode+'.py');path.write_text(control_source)
            name='warpSPHBoundaries.fluxbridge._joint_timing_'+mode
            spec=importlib.util.spec_from_file_location(name,path)
            module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
            o=batch.owner;ev=batch.evaluator;args=(ev.precision,o.components,len(o.derivatives),o.field.shape==(2,),o.field.degree)
            batch.transpose_api=module.transpose_kernels(*args)
            folded=ev.width>=o.components*len(o.alphas) and o.components<=len(o.derivatives)
            if getattr(old_combined,'grouped',False):
                batch.combined_api=module.grouped_kernels(*args[:4],block=old_combined.block,degree=o.field.degree)
            else:batch.combined_api=module.combined_kernels(*args,folded,atomic=old_combined.atomic)
            results[mode]=measure(lambda:batch.launch(loads=loads,volumes=volumes,coefficient_loads=out),ev.device,repeats,batch.count,False)
            results[mode]['control_source']=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            results[mode]['diagnostic_note']='Suffix ablation retains actual assembly; omitted forward outputs are zeroed, moments-only also zeroes folded loads. Differences include compiler changes and finite-zero overhead, not additive isolated timings.'
        batch.transpose_api=old;batch.combined_api=old_combined
        results['complete']=measure(lambda:batch.launch(loads=loads,volumes=volumes,coefficient_loads=out),ev.device,repeats,batch.count,False)
    finally:
        batch.transpose_api=old;batch.combined_api=old_combined
        batch.launch(loads=loads,volumes=volumes,coefficient_loads=out)
    return results
