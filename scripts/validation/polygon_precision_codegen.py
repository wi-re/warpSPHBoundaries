"""Offline CUDA compilation and precision audit; does not execute on a GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from warpSPHBoundaries.native._polygon_code import polygon_source
import warpSPHBoundaries.native.polygon as implementation

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--nvcc',default=shutil.which('nvcc') or str(Path(sys.prefix)/'bin'/'nvcc'))
p.add_argument('--arch',default='compute_80')
args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=False)
include=Path(implementation.__file__).parent/'csrc'
records=[]
for precision,base in (('float32','float'),('float64','double')):
    for kernel in ('w2','w4'):
        for derivative in (False,True,'laplacian','extras'):
            bundle='lean' if derivative is True else 'wcsph' if derivative=='laplacian' else 'wcsph_extended'
            activity=derivative is False
            code=polygon_source(kernel,bundle,precision,derivative,activity)
            assert 'Pair' not in code
            code=code.replace('#define LD(...) (*wp::address(__VA_ARGS__))','#define LD(...) native_at(__VA_ARGS__)')
            source='#include "polygon.h"\n#include "solid_step.h"\nnamespace boundary_polygon {\n'
            source+=f'B_SOLID_HD inline {base} element(Vector3<{base}> x,{base} h,int64_t tet,int side,int unsplit,Matrix<{base}> output,'+(f'Matrix<{base}> activity,' if activity else '')+f'int64_t row,Geometry<{base}> g){{\n'+code+'}\n}\n'
            source+=f'''extern "C" __global__ void probe(boundary_polygon::Args<{base}> a,int mode,{base} *raw){{
 int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=a.n)return;
 if(mode==0)a.count(i);else if(mode==1)a.fill(i);else if(mode==2)a.classify(i,false);else if(mode==3)a.assemble(i);
 else if(mode==4)boundary_polygon::element({{a.x[3*i],a.x[3*i+1],{base}(0)}},a.h[i],0,1,0,{{a.pairs,a.k}},'''+('{raw,a.k},' if activity else '')+f'''i,{{{{a.data,4}},{{a.low,4}},nullptr}});
 else if(mode==5){{boundary_native::DensityVJPArgs<{base},{base}> op{{a.aggregate,a.indicator,a.h,a.status,a.pairs,raw,a.n,2}};op(i);}}
 else if(mode==6){{boundary_native::ContractArgs<{base}> op{{a.aggregate,a.indicator,a.x,a.status,a.pairs,a.n,2,true}};op(i);}}
}}
'''
            stem=precision+'_'+kernel+'_'+str(derivative).lower()
            cpp,ptx=args.output/(stem+'.cu'),args.output/(stem+'.ptx')
            cpp.write_text(source)
            result=subprocess.run([args.nvcc,'-std=c++17','--ptx','-arch='+args.arch,'--fmad=false','-O2',
                                   '-I'+str(include),str(cpp),'-o',str(ptx)],capture_output=True,text=True)
            if result.returncode:raise RuntimeError(result.stdout+result.stderr)
            text=ptx.read_text()
            # Declarations of .b64 pointers/registers are addresses, not FP64 math.
            fp64=re.findall(r'^\s*(?:@\S+\s+)?[a-z][\w.]*\.f64(?:[.\s])[^\n;]*;',text,re.M)
            if precision=='float32' and fp64:raise AssertionError(stem+': FP64 arithmetic/conversions: '+repr(fp64[:5]))
            if precision=='float64' and not fp64:raise AssertionError(stem+': audit did not contain FP64 computation')
            records.append(dict(case=stem,fp64_instructions=len(fp64),ptx_sha256=hashlib.sha256(text.encode()).hexdigest()))
(args.output/'receipt.json').write_text(json.dumps(dict(arch=args.arch,executed_on_gpu=False,cases=records),indent=2)+'\n')
print(json.dumps(dict(output=str(args.output),cases=len(records),fp32_fp64_instructions=sum(r['fp64_instructions'] for r in records if r['case'].startswith('float32')),executed_on_gpu=False)))
