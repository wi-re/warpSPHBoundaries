"""Native descriptor byte offsets span more than32bits without truncation."""
import os
import pytest
import torch
from warpSPHBoundaries.fluxbridge import Geometry,Request
from warpSPHBoundaries.native import Evaluator
DEVICE=os.environ.get('BOUNDARIES_TEST_DEVICE','cpu')
@pytest.mark.parametrize('precision',['float64','float32_compensated'])
def test_generated_descriptor_preserves_large_byte_offsets(tmp_path,precision):
    import subprocess,sys
    from pathlib import Path
    if not sys.platform.startswith('linux'):pytest.skip('Linux sparse virtual mapping probe')
    g=Geometry([[[0,0],[1,0],[0,1]]],2);e=Evaluator(g,[Request((0,0))],precision=precision,device=DEVICE)
    key=e.api.__name__.rsplit('_',1)[1];head=Path(os.environ['TORCH_EXTENSIONS_DIR'])/'general_sources'/key/'general_generated.h'
    source=f'''#include "{head}"
#include <sys/mman.h>
#include <cstdint>
#include <cstdio>
int main(){{
 const size_t bytes=(size_t(1)<<32)+4096;void* raw=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0);if(raw==MAP_FAILED)return 77;
 boundary_general_{key}::Array<double,2> a;a.data=static_cast<double*>(raw);a.shape[0]=(1<<20)+1;a.shape[1]=512;a.stride[0]=4096;a.stride[1]=8;
 auto* p=boundary_general_{key}::address(a,1<<20,3);auto offset=reinterpret_cast<char*>(p)-reinterpret_cast<char*>(raw);printf("byte_offset=%lld expected=4294967320\\n",(long long)offset);bool ok=offset==4294967320LL;if(ok){{*p=1.25;ok=*reinterpret_cast<double*>(static_cast<char*>(raw)+4294967320LL)==1.25;}}munmap(raw,bytes);return ok?0:1;
}}
'''
    cpp=tmp_path/'offset.cpp';cpp.write_text(source);exe=tmp_path/'offset.bin'
    subprocess.run(['c++','-O2','-std=c++20',str(cpp),'-o',str(exe)],check=True)
    result=subprocess.run([str(exe)],capture_output=True,text=True)
    if result.returncode==77:pytest.skip('Sparse virtual mapping unavailable')
    assert result.returncode==0,result.stdout+result.stderr
