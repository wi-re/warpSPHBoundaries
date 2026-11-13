"""Native static polygon compact-edge primal with persistent exact-segment CSR."""
from types import SimpleNamespace
import operator
import numpy as np
import torch
from ..fluxbridge.polygon_plan import _loop,classification_tables
from ..fluxbridge.geometry import Geometry,fingerprint
from .solid import labels
from .solid_step import SolidStep, DensityVJP, _reject_aliases
from .search import MAX_BYTES,size,array
from ._polygon_build import polygon_build

class PolygonEvaluator:
    def __init__(self,points,*,holes=(),solid='inside',device='cpu',kernel='w2',precision='float64',bundle='lean',cells=None):
        if solid not in ('inside','outside'):raise ValueError('solid must be inside or outside')
        if precision not in ('float32','float64') or kernel not in ('w2','w4'):raise ValueError('Expected w2/w4 and float32/float64')
        self.device=torch.device(device)
        if self.device.type not in ('cpu','cuda'):raise ValueError('Expected CPU/CUDA')
        if self.device.type=='cuda' and self.device.index is None:self.device=torch.device('cuda',torch.cuda.current_device())
        self.dimension=2;self.precision=precision;self.dtype=getattr(torch,precision);self.kernel=kernel;self.bundle=bundle;self.labels=labels(2,bundle);self.background=int(solid=='outside')
        self.loops=tuple([_loop(points,solid=='inside',precision)]+[_loop(h,solid!='inside',precision) for h in holes])
        endpoints=np.concatenate([np.stack([p,np.roll(p,-1,axis=0)],axis=1) for p in self.loops]);count=len(endpoints)
        self.cells=operator.index(cells) if cells is not None else min(128,max(4,int(np.ceil(np.sqrt(count)))))
        if not 1<=self.cells<=512:raise ValueError('classification cells must be in [1,512]')
        low,high,occupied,cached,starts,items=classification_tables(endpoints,self.background,self.cells)
        if count*232+occupied.nbytes+cached.nbytes+starts.nbytes+items.nbytes>MAX_BYTES:raise ValueError('polygon static arrays exceed 1 GiB budget')
        bounds=np.stack([endpoints.min(axis=1),endpoints.max(axis=1)],axis=1)
        self.geometry=SimpleNamespace(dimension=2,elements=endpoints,bounds=bounds,revision=fingerprint(endpoints))
        self.revision=self.geometry.revision
        tree=Geometry.__new__(Geometry);tree.bounds=bounds;tree.tree=tree._tree(np.arange(count))
        origin=np.pad(bounds[0,0],(0,1));node_bounds=[];meta=[];leaves=[]
        def visit(node):
            lo,hi,left,right,ids=node;i=len(meta);meta.append([0,0,0,0]);local=np.pad(np.array([lo,hi]),((0,0),(0,1)))-origin
            if not np.isfinite(local).all() or np.max(np.abs(local))>1e37:raise ValueError('polygon coordinates exceed finite local BVH range')
            proxy=local.astype(np.float32);proxy[0]=np.nextafter(proxy[0],np.float32(-np.inf));proxy[1]=np.nextafter(proxy[1],np.float32(np.inf));node_bounds.append(proxy)
            if ids is not None:meta[i]=[-1,-1,len(leaves),len(ids)];leaves.extend(ids)
            else:meta[i]=[visit(left),visit(right),0,0]
            return i
        visit(tree.tree)
        fractions=[]
        for p in self.loops:
            t=np.roll(p,-1,axis=0)-p;t/=np.linalg.norm(t,axis=1)[:,None];prev=np.roll(t,1,axis=0);angle=np.arctan2(prev[:,0]*t[:,1]-prev[:,1]*t[:,0],(prev*t).sum(axis=1));f=(np.pi-angle)/(2*np.pi);fractions.extend(np.stack([f,np.roll(f,-1)],axis=1))
        tangents=endpoints[:,1]-endpoints[:,0];tangents/=np.linalg.norm(tangents,axis=1)[:,None];normals=np.stack([tangents[:,1],-tangents[:,0]],axis=1)
        values=np.pad(np.concatenate([endpoints,normals[:,None],tangents[:,None]],axis=1),((0,0),(0,0),(0,1)));hi=values.astype(np.float32) if precision=='float32' else values
        def tensor(a,dtype):return torch.tensor(np.asarray(a),device=self.device,dtype=dtype)
        self.static=(tensor(node_bounds,torch.float32),tensor(meta,torch.int64),tensor(leaves,torch.int64),tensor(np.pad(endpoints.reshape(-1,2),((0,0),(0,1))),torch.float64),tensor(fractions,torch.float64),tensor(np.stack([origin,np.pad(low,(0,1)),np.pad(high,(0,1))]),torch.float64),tensor(occupied,torch.int32),tensor(cached,torch.float64),tensor(starts,torch.int32),tensor(items,torch.int32))
        self.data=tensor(hi,self.dtype);self.low=tensor(values-hi.astype(float),self.dtype) if precision=='float32' else torch.zeros_like(self.data)
        for a in (*self.loops,endpoints,bounds):a.flags.writeable=False
        if self.array_bytes>MAX_BYTES:raise ValueError('polygon static arrays exceed 1 GiB budget')
        self.ready=None
        if self.device.type=='cuda':self.ready=torch.cuda.Event(external=True);self.ready.record(torch.cuda.current_stream(self.device))
        self.api=polygon_build(kernel,precision,bundle)

    @property
    def array_bytes(self):return sum(t.numel()*t.element_size() for t in (*self.static,self.data,self.low))
    def wait(self):
        if self.ready is not None:
            s=torch.cuda.current_stream(self.device);s.wait_event(self.ready)
            for t in (*self.static,self.data,self.low):t.record_stream(s)
    @classmethod
    def box(cls,lo,hi,*,solid='inside',**options):
        lo,hi=np.asarray(lo,dtype=float),np.asarray(hi,dtype=float)
        if lo.shape!=(2,) or hi.shape!=(2,) or not np.all(hi>lo):raise ValueError('finite rectangle bounds lo < hi required')
        return cls([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]],solid=solid,**options)
    def adjacency(self,query_count,pair_capacity):return PolygonAdjacency(self,query_count,pair_capacity)
    def simulation(self,query_count,pair_capacity):return PolygonStep(self,query_count,pair_capacity)

class PolygonAdjacency:
    def __init__(self,evaluator,query_count,pair_capacity):
        self.evaluator=evaluator;self.device=evaluator.device;self.query_count=size(query_count,'query_count');self.pair_capacity=size(pair_capacity,'pair_capacity');n,k=self.query_count,self.pair_capacity
        scalar_bytes=4 if evaluator.dtype==torch.float32 else 8
        if (60+len(evaluator.labels)*scalar_bytes)*n+16*k+12>MAX_BYTES:raise ValueError('polygon adjacency storage exceeds 1 GiB budget')
        def zeros(shape,dtype):return torch.zeros(shape,device=self.device,dtype=dtype)
        self.positions=zeros((n,3),torch.float64);self.supports=zeros(n,torch.float64);self.counts=zeros(n,torch.int64);self.offsets=zeros(n+1,torch.int64);self.query=zeros(k,torch.int64);self.element=zeros(k,torch.int64);self.indicator=zeros(n,torch.float64);self.contained=zeros(n,torch.int32);self.status=zeros(1,torch.int32);self._built=False
        self._pairs=torch.empty((len(evaluator.labels),0),device=self.device,dtype=evaluator.dtype);self._aggregate=torch.empty((len(evaluator.labels),n),device=self.device,dtype=evaluator.dtype)
    @property
    def array_bytes(self):return sum(t.numel()*t.element_size() for t in (self.positions,self.supports,self.counts,self.offsets,self.query,self.element,self.indicator,self.contained,self.status,self._pairs,self._aggregate))
    def tensors(self,supplied=None,pairs=None,aggregate=None):
        e=self.evaluator
        # Adjacency-only operations do not consume pair storage; expose matching
        # bounded shapes without allocating flux storage for standalone search.
        return [self.positions,self.supports,*e.static,self.counts,self.offsets,self.query,self.element,self.indicator,self.contained,self.status,self.indicator if supplied is None else supplied,e.data,e.low,self._pairs if pairs is None else pairs,self._aggregate if aggregate is None else aggregate]
    def update(self,positions,supports,*,indicator=None):
        e=self.evaluator;n=self.query_count
        if e.geometry.revision!=e.revision:raise ValueError('stale polygon geometry; rebuild the evaluator')
        array(positions,e.dtype,(n,2),self.device,'positions');array(supports,e.dtype,(n,),self.device,'supports')
        if indicator is not None:array(indicator,torch.float64,(n,),self.device,'indicator')
        self.positions.zero_();self.positions[:,:2].copy_(positions);self.supports.copy_(supports);self.status.zero_();e.wait();t=self.tensors(indicator)
        e.api.run(t,0,e.cells,float(e.background),indicator is not None);self.offsets[:1].zero_();torch.cumsum(self.counts,0,out=self.offsets[1:]);e.api.run(t,1,e.cells,float(e.background),indicator is not None);e.api.run(t,2,e.cells,float(e.background),indicator is not None);self._built=True;return self
    def check(self):
        if not self._built:raise RuntimeError('Adjacency has not been updated')
        code=int(self.status.item())
        if code==3:raise OverflowError(f'adjacency needs {int(self.offsets[-1])} pairs; capacity is {self.pair_capacity}; recreate workspace')
        if code:raise ValueError('finite positions, positive supports and solid indicators in [0,1] required')
        return int(self.offsets[-1])

class PolygonStep(SolidStep):
    def __init__(self,evaluator,query_count,pair_capacity):
        self.evaluator=evaluator;self.device=evaluator.device;self.labels=evaluator.labels;self.adjacency=evaluator.adjacency(query_count,pair_capacity);self.query_count=self.adjacency.query_count;self.pair_capacity=self.adjacency.pair_capacity;n,k=self.query_count,self.pair_capacity
        if self.adjacency.array_bytes+(len(self.labels)*(n+k)+4*n)*torch.tensor([],dtype=evaluator.dtype).element_size()>MAX_BYTES:raise ValueError('polygon simulation workspace exceeds 1 GiB budget')
        self.pairs=torch.empty((len(self.labels),k),device=self.device,dtype=evaluator.dtype);self.aggregate=torch.zeros((len(self.labels),n),device=self.device,dtype=evaluator.dtype);self.contraction=torch.zeros((n,2),device=self.device,dtype=evaluator.dtype);self._zero_gradient=torch.zeros_like(self.contraction);self.status=self.adjacency.status;self._ready=False
    def update(self,positions,supports,*,indicator=None):
        self._moment_jacobian_ready=False
        a=self.adjacency;e=self.evaluator;a.update(positions,supports,indicator=indicator);t=a.tensors(pairs=self.pairs,aggregate=self.aggregate);e.api.run(t,3,e.cells,float(e.background),False);e.api.run(t,4,e.cells,float(e.background),False);self._ready=True;return self


    @property
    def array_bytes(self):
        return super().array_bytes+sum(t.numel()*t.element_size() for t in getattr(self,'_moment_buffers',()))

    def moment_jacobian(self):
        """Reusable [6,N,3] Jacobian of lean W channels in query x/y and h.

        Fixed geometry and selected topology, first order only. Geometry/period
        derivatives are not supplied. The public value order is lambda, Gx, Gy,
        Covxx, Covxy, Covyy. Warm before capture; outputs are overwritten after
        update. Status and failure zeroing match the primal workspace.
        """
        if not self._ready:raise RuntimeError('Call update before differentiating moments')
        e=self.evaluator;n=self.query_count;k=self.pair_capacity
        if e.bundle not in ('lean','wcsph','wcsph_extended'):raise ValueError('Moment products need G and Cov channels')
        if not hasattr(self,'_moment_buffers'):
            if self.device.type=='cuda' and torch.cuda.is_current_stream_capturing():raise RuntimeError('Warm polygon moment products before capture')
            if self.array_bytes+(18*k+48*n)*self.aggregate.element_size()>MAX_BYTES:raise ValueError('Polygon moment products exceed 1 GiB budget')
            # Prepare everything before publishing the cache, including the
            # product kernel. A failed preparation cannot leave a partial hit.
            api=polygon_build(e.kernel,e.precision,'lean',derivatives=True)
            shapes=((18,k),(18,n),(6,n,3),(n,3),(n,3),(6,n))
            buffers=tuple(torch.empty(shape,device=self.device,dtype=e.dtype) for shape in shapes)
            self._moment_buffers=buffers;self._moment_api=api
        pairs,out,*_=self._moment_buffers
        if not getattr(self,'_moment_jacobian_ready',False):
            e.wait();t=self.adjacency.tensors(pairs=pairs,aggregate=out)
            self._moment_api.run(t,3,e.cells,float(e.background),False)
            self._moment_api.run(t,4,e.cells,float(e.background),False)
            self._moment_jacobian_ready=True
        return out.reshape(6,3,n).permute(0,2,1)

    def moments_vjp(self,cotangent):
        """Lean-channel transpose in query/support; returned buffers are reused."""
        array(cotangent,self.evaluator.dtype,(6,self.query_count),self.device,'moment cotangent')
        jac=self.moment_jacobian();_,_,scratch,result,direction,tangent=self._moment_buffers
        _reject_aliases((cotangent,),self._moment_buffers)
        torch.mul(jac,cotangent[:,:,None],out=scratch)
        torch.sum(scratch,dim=0,out=result)
        return DensityVJP(result[:,:2],result[:,2])

    def moments_jvp(self,positions,supports):
        """Lean-channel direction in query/support; returned [6,N] is reused."""
        n=self.query_count;e=self.evaluator
        array(positions,e.dtype,(n,2),self.device,'position tangent')
        array(supports,e.dtype,(n,),self.device,'support tangent')
        jac=self.moment_jacobian();_,_,scratch,result,direction,tangent=self._moment_buffers
        _reject_aliases((positions,supports),self._moment_buffers)
        direction[:,:2].copy_(positions);direction[:,2].copy_(supports)
        torch.mul(jac,direction[None],out=scratch)
        torch.sum(scratch,dim=2,out=tangent)
        return tangent
