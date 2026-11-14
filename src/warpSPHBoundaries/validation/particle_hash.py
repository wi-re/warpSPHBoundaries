"""Independent compact-particle-hash fixture, never imported by runtime code.

Host construction is deliberately an oracle, not a compliant hash producer.
The layout/hash constants mirror warpSPHCore eea63bd compactHash. Production
consumers borrow an already built grid; tests can independently corrupt it.
"""
import numpy as np
import warp as wp


class ParticleHashFixture:
    D=2

    def __init__(self,q,h,*,precision,device,qmin=(-32.,-32.),cells=(64,64),width=1.,bound=None):
        self.precision=precision;self.device=wp.get_device(device)
        self.real=wp.float32 if precision=='float32' else wp.float64
        self._qmin=np.asarray(qmin,dtype=precision);self._cells=np.asarray(cells,dtype=np.int32)
        self._width=np.asarray(width,dtype=precision)
        q=np.asarray(q,dtype=precision).reshape(-1,2);h=np.asarray(h,dtype=precision).reshape(-1)
        self.n=len(q)
        self.qMin=wp.array(self._qmin,dtype=self.real,device=self.device)
        self.numCells=wp.array(self._cells,dtype=wp.int32,device=self.device)
        self.width=wp.array([width],dtype=self.real,device=self.device)
        self.bound=wp.array([max(1.,float(h.max())) if len(h) and bound is None else (1. if bound is None else bound)],dtype=self.real,device=self.device)
        arrays=self._arrays(q,h)
        for name,(data,dtype) in arrays.items():setattr(self,name,wp.array(data,dtype=dtype,device=self.device))

    def _arrays(self,q,h):
        cell=np.floor((q-self._qmin)/self._width).astype(np.int64)
        cell=np.minimum(np.maximum(cell,0),self._cells-1)
        linear=cell[:,0]+np.int64(self._cells[0])*cell[:,1]
        order=np.argsort(linear,kind='stable');ordered=linear[order]
        starts=np.flatnonzero(np.r_[True,ordered[1:]!=ordered[:-1]]) if self.n else np.empty(0,dtype=np.int64)
        count=np.diff(np.r_[starts,self.n])
        occupied=ordered[starts]
        hashes=np.asarray([(((int(c)%int(self._cells[0]))*73856093+(int(c)//int(self._cells[0]))*19349663)&0xffffffff)%(self.n+1) for c in occupied])
        cells=np.full((self.n,3),-1,dtype=np.int64);cells[:,1]=self.n;cells[:,2]=0
        sequence=np.argsort(hashes,kind='stable')
        cells[:len(starts)]=np.column_stack((occupied[sequence],starts[sequence],count[sequence]))
        table=np.zeros((self.n+1,2),dtype=np.int32);table[:,0]=-1
        for slot,c in enumerate(sequence):
            bucket=hashes[c]
            if table[bucket,0]<0:table[bucket,0]=slot
            table[bucket,1]+=1
        return dict(sortedPositions=(q[order],self.real),sortedSupports=(h[order],self.real),sortIndex=(order,wp.int64),
                    hashTable=(table,wp.int32),sortedCellTable=(cells,wp.int64))

    def update(self,q,h):
        q=np.asarray(q,dtype=self.precision).reshape(self.n,2);h=np.asarray(h,dtype=self.precision).reshape(self.n)
        for name,(data,dtype) in self._arrays(q,h).items():
            wp.copy(getattr(self,name),wp.array(data,dtype=dtype,device=self.device))

    @property
    def array_bytes(self):
        return sum(getattr(self,name).capacity for name in ('qMin','numCells','width','bound','sortedPositions','sortedSupports','sortIndex','hashTable','sortedCellTable'))
