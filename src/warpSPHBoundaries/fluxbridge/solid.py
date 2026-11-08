"""Construction-stage solid triangle/tetrahedron kernels with explicit dtype.

No solver, porous field or general moment interpreter is involved. Outputs are
[channel,pair], in physical support units: lambda, G=int grad_x W, and symmetric
Cov=int (y-x) tensor grad_x W. ``wcsph`` appends the physical
int Laplacian(W), and ``wcsph_extended`` additionally appends m1=int (y-x)W
and cover=int unit(x-y) over the support. Tensile shifting is not included.
The default fp32 path uses protected two-float arithmetic, with no device fp64.
Explicit conditioning="raw" exposes native-fp32 diagnostics: both profiles fail
the broad 1e-5 gate on some inputs. Provider dispatch is unchanged.
"""
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
import warp as wp
from . import _solid_code as codegen

from .solid_plan import BUNDLES, LABELS, EDGES, solid_source, _condition_source, geometry_values

@lru_cache(None)
def _types(precision,conditioning='raw'):
    if precision not in ('float32','float64'):raise ValueError('precision must be float32 or float64')
    if conditioning not in ('raw','protected') or (conditioning=='protected' and precision!='float32'):raise ValueError('protected arithmetic requires float32')
    real=wp.float32 if precision=='float32' else wp.float64
    vec=wp.types.vector(length=3,dtype=real)
    @wp.struct
    class Geometry:
        data:wp.array2d(dtype=vec)
        edges:wp.array(dtype=wp.vec4i)
        dimension:int
    if conditioning=='protected':
        @wp.struct
        class ProtectedGeometry:
            data:wp.array2d(dtype=vec)
            data_low:wp.array2d(dtype=vec)
            edges:wp.array(dtype=wp.vec4i)
            dimension:int
        Geometry=ProtectedGeometry
    return real,vec,Geometry


@lru_cache(None)
def solid_functions(dimension,kernel='w2',precision='float64',bundle='lean',registers=None,conditioning=None):
    """Return reusable Warp device ``element`` and one-thread-per-pair ``kernel``.

    Inputs: vec3 positions (z=0 in 2D), positive supports, element indices,
    prepared geometry and caller-owned [channels,pairs] output. No allocations
    occur inside either device entry point. Register caps are explicit CUDA
    experiments, not implicit precision or dispatch changes. WCSPH lap is the
    physical integral (units length^-2), not the legacy provider's normalized
    auxiliary-kernel channel; do not apply lap_factor a second time. Cover has
    units length^dimension and has no wall particle number-density multiplier. Default conditioning
    is native fp64 or protected two-float fp32; conditioning="raw" is the
    explicit, currently unaccepted native-fp32 accuracy/performance probe.
    """
    if registers is not None and not 32<=registers<=255:raise ValueError('register cap must lie in [32,255]')
    conditioning=('protected' if precision=='float32' else 'raw') if conditioning is None else conditioning
    real,vec,Geometry=_types(precision,conditioning)
    source=solid_source(dimension,kernel,precision,bundle,conditioning)
    labels=LABELS[dimension][:(1 if bundle=='density' else dimension+1)] if bundle in ('density','pressure') else LABELS[dimension]
    if bundle in ('wcsph','wcsph_extended'):labels+=('lap',)
    if bundle=='wcsph_extended':labels+=tuple('m1'+a for a in 'xyz'[:dimension])+tuple('cover'+a for a in 'xyz'[:dimension])
    # Passing the 176-byte protected Geometry struct directly to the native
    # function triggers an invalid .param -> .local conversion in NVRTC 12.9
    # for some extended bodies. Separate array arguments avoid that lowering.
    native_source=source.replace('g.data_low','geometry_low').replace('g.data','geometry_data').replace('g.edges','geometry_edges')
    if conditioning=='protected':
        @wp.func_native(native_source)
        def native(x:vec,h:real,tet:int,output:wp.array2d(dtype=real),row:int,
                   geometry_data:wp.array2d(dtype=vec),geometry_low:wp.array2d(dtype=vec),geometry_edges:wp.array(dtype=wp.vec4i))->real: ...
        @wp.func
        def element(x:vec,h:real,tet:int,output:wp.array2d(dtype=real),row:int,g:Geometry)->real:
            return native(x,h,tet,output,row,g.data,g.data_low,g.edges)
    else:
        @wp.func_native(native_source)
        def native(x:vec,h:real,tet:int,output:wp.array2d(dtype=real),row:int,
                   geometry_data:wp.array2d(dtype=vec),geometry_edges:wp.array(dtype=wp.vec4i))->real: ...
        @wp.func
        def element(x:vec,h:real,tet:int,output:wp.array2d(dtype=real),row:int,g:Geometry)->real:
            return native(x,h,tet,output,row,g.data,g.edges)
    @wp.kernel(module='unique',cuda_max_registers=registers,module_options={'enable_backward':False,'fuse_fp':True,'max_unroll':1})
    def evaluate(positions:wp.array(dtype=vec),supports:wp.array(dtype=real),
                 indices:wp.array(dtype=int),geometry:Geometry,output:wp.array2d(dtype=real)):
        i=wp.tid();ignored=element(positions[i],supports[i],indices[i],output,i,geometry)
    return SimpleNamespace(real=real,vec=vec,Geometry=Geometry,element=element,kernel=evaluate,
        channels=len(labels),labels=labels,dimension=dimension,precision=precision,bundle=bundle,conditioning=conditioning)


def prepare_solid_geometry(vertices,device='cpu',precision='float64',conditioning=None):
    """Prepare static straight-simplex data once; rebuild when vertices change.

    Input is [element,3,2] or [element,4,3]. Geometry is computed in host fp64
    and stored in the requested dtype. No FEM gradients or per-pair data are
    prepared. Triangle winding and tet orientation do not change the solid.
    """
    conditioning=('protected' if precision=='float32' else 'raw') if conditioning is None else conditioning
    d,values=geometry_values(vertices,precision,conditioning)
    real,vec,Geometry=_types(precision,conditioning)
    g=Geometry();g.dimension=d
    hi=values.astype(np.float32) if precision=='float32' else values
    g.data=wp.array(hi,dtype=vec,device=device)
    if conditioning=='protected':g.data_low=wp.array(values-hi.astype(float),dtype=vec,device=device)
    g.edges=wp.array(np.array(EDGES if d==3 else [(0,1,0,0),(1,2,0,0),(2,0,0,0)],np.int32),dtype=wp.vec4i,device=device)
    return g
