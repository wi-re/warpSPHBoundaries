"""Contact-trace wall policies borrowing the current typed Core particle hash."""
from functools import lru_cache
from types import SimpleNamespace
from typing import Any
import warp as wp
from warpSPHCore.type_config import scalar_t
from warpSPHCore import getParticle,sphKernel_ij
from warpSPHCore.radiusSearch.grid_util import checkOffsetAtPosition

vec3l=wp.types.vector(length=3,dtype=wp.int64)

@wp.struct
class ContactGrid:
    numCells:wp.array(dtype=wp.int32)
    offsets:wp.array(dtype=wp.vec3i)
    hash:wp.array(dtype=wp.vec2i)
    cells:wp.array(dtype=vec3l)
    order:wp.array(dtype=wp.int32)
    minimum:wp.array(dtype=scalar_t)
    maximum:wp.array(dtype=scalar_t)
    periodic:wp.array(dtype=wp.bool)
    width:wp.array(dtype=scalar_t)
    status:wp.array(dtype=wp.int32)


def contact_grid(wall):
    """Only typed zero-copy descriptors; ownership remains in Core's slots."""
    cached=getattr(wall,'_contact_trace_grid',None)
    if cached is not None:return cached
    slots=wall.slots;grid=ContactGrid()
    def vector_view(array,dtype):
        return wp.array(ptr=array.ptr,shape=(array.shape[0],),dtype=dtype,device=array.device,copy=False)
    grid.numCells=slots.numCellsT;grid.offsets=vector_view(slots.cellOffsets,wp.vec3i)
    grid.hash=vector_view(slots.hashTableBuffer,wp.vec2i);grid.cells=vector_view(slots.sortedCellTable,vec3l)
    grid.order=slots.sortIndex;grid.minimum=slots.qMin;grid.maximum=slots.qMax
    grid.periodic=slots.periodicT;grid.width=slots.hCell;grid.status=slots.status
    wall._contact_trace_grid=grid
    return grid


@lru_cache(None)
def functions(precision):
    real=getattr(wp,precision);vec=wp.vec3 if precision=='float32' else wp.vec3d
    vec2=wp.vec2 if precision=='float32' else wp.vec2d

    @wp.func
    def closest_point(i:int,x:wp.array2d(dtype=real),edges:wp.array3d(dtype=real)):
        best=real(wp.inf);point=vec(real(0))
        for e in range(edges.shape[0]):
            a=vec(edges[e,0,0],edges[e,0,1],real(0));d=vec(edges[e,1,0],edges[e,1,1],real(0))-a
            offset=vec(x[i,0],x[i,1],real(0))-a
            t=wp.clamp(wp.dot(offset,d)/wp.dot(d,d),real(0),real(1))
            candidate=a+t*d;difference=vec(x[i,0],x[i,1],real(0))-candidate
            distance=wp.dot(difference,difference)
            if distance<best:best=distance;point=candidate
        return point

    @wp.func
    def edge_trace(i:int,positions:wp.array2d(dtype=real),reference:Any,
                   domain:Any,properties:Any,edges:wp.array3d(dtype=real),
                   grid:ContactGrid,raw:Any,lambdas:wp.array(dtype=real),mode:int):
        point=closest_point(i,positions,edges);contact=vec2(point[0],point[1])
        hi=reference.supports[i];den=real(0);num=real(0);near=bool(False)
        result=real(1)
        if grid.status[0]!=0:return real(wp.nan)
        for o in range(grid.offsets.shape[0]):
            begin,count=checkOffsetAtPosition(contact,grid.numCells,2,o,grid.offsets,grid.hash,
                grid.cells,grid.periodic,grid.minimum,grid.maximum,grid.width[0])
            if begin<0:continue
            for k in range(count):
                j=grid.order[begin+k]
                xj,hj,mj,rhoj,kind=getParticle(reference,j)
                if kind!=0:continue
                weight=mj/rhoj*sphKernel_ij(contact-xj,hi,hj,properties,domain)
                if weight>real(0):
                    near=near or raw[j]
                    den+=weight
                    num+=weight*wp.max(real(0),real(2)*lambdas[j]-real(1))
                    if not wp.isfinite(lambdas[j]):return real(wp.nan)
        if near:
            result=real(0)
            if mode==2:result=num/wp.max(den,real(1.e-12))
        return result

    return SimpleNamespace(edge_trace=edge_trace,closest_point=closest_point)
