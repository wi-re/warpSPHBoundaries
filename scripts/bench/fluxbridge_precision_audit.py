"""Compile the current FP32 Warp primal modules and audit emitted PTX.

This is a compiler check, separate from actual CPU/CUDA execution receipts.
Warp's internal code-generation API is pinned by the receipt's version.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import warp as wp
import warp._src.build as build
from warpSPHBoundaries.fluxbridge import (
    Geometry, baseline, Evaluator, AffineResistanceMaterial,
)
from warpSPHBoundaries.fluxbridge.evaluate import update_function
from warpSPHBoundaries.fluxbridge.material import material_functions
from fluxbridge_primal import provenance


def main(args):
    wp.init()
    geo=Geometry([[[0,0],[2,0],[0,2]]],2)
    ev=Evaluator(geo,baseline(2),precision='float32')
    model=AffineResistanceMaterial(geo,[[np.eye(2)]],np.zeros((1,3,2)))
    compiled=model.compile(precision='float32')
    action=compiled.prepare([[.2,.2]],1,exhaustive=True)
    batch=action.batch;owner=batch.owner
    kernels=[ev.api.batch,owner.weight_kernel,owner.contract_kernel,owner.transpose_kernel,
             batch.reduce,action.fluid_kernel,action.reaction_kernel,update_function('float32')]
    kernels.extend(material_functions('float32'))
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
                      if '.f64' in line and not line.strip().startswith(('.', '//'))]
        rows.append(dict(module=name,source=str(path),ptx=str(ptx),source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                         fp64_instructions=instructions,ptx_bytes=ptx.stat().st_size))
    report=dict(source=provenance(),warp=wp.__version__,arch=args.arch,modules=rows,
                scope='FP32 triangle integration, translation, contraction, transpose, reduction, affine action and selected-dtype update; no claim for the existing BVH search')
    (args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if any(row['fp64_instructions'] for row in rows):raise RuntimeError('FP64 instruction in FP32 primal path')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--arch',type=int,default=120)
    main(parser.parse_args())
