"""Deterministic body loads from existing element reactions, without host data.

Internal prepared consumer of MaterialBatch. Ownership rows follow the caller's
body order; torque is about its world-space centre, as in SceneReaction/Body.
P0 test functions do not reproduce position and cannot supply body torque.
"""
from functools import lru_cache
import operator
from numbers import Integral
from types import SimpleNamespace
import warp as wp
from .device_buffers import require_array,array_span
from ._device_fields import lattice
from ._integer_ops import Scan64,MergePairs

BLOCK=128
wp.set_module_options({'enable_backward':False,'fuse_fp':False})


@wp.kernel(enable_backward=False)
def ownership(ids:wp.array(dtype=int),body_count:int,keys:wp.array(dtype=wp.int64),
              rows:wp.array(dtype=int),counts:wp.array(dtype=wp.int64),status:wp.array(dtype=int)):
    e=wp.tid();b=ids[e]
    if b<0 or b>=body_count:
        wp.atomic_max(status,0,5);b=body_count
    else:wp.atomic_add(counts,b,wp.int64(1))
    keys[e]=wp.int64(b)*wp.int64(ids.shape[0])+wp.int64(e);rows[e]=e


@wp.kernel(enable_backward=False)
def tile_counts(offsets:wp.array(dtype=wp.int64),counts:wp.array(dtype=wp.int64)):
    b=wp.tid();counts[b]=wp.int64(0)
    if b+1<offsets.shape[0]:counts[b]=(offsets[b+1]-offsets[b]+(wp.int64(BLOCK)-wp.int64(1)))//wp.int64(BLOCK)


@wp.kernel(enable_backward=False)
def join_status(source:wp.array(dtype=int),target:wp.array(dtype=int)):
    wp.atomic_max(target,0,source[0])


@lru_cache(None)
def kernels(precision,degree,torque,first,framed=False):
    real=getattr(wp,precision);channels=3 if torque else 2

    @wp.func
    def add(total:real,residual:real,value:real):
        new=total+value
        if wp.abs(total)>=wp.abs(value):residual=residual+((total-new)+value)
        else:residual=residual+((value-new)+total)
        return new,residual

    @wp.func
    def chunk(body:int,start:int,end:int,c:int,rows:wp.array(dtype=int),
              reaction:wp.array3d(dtype=real),vertices:wp.array3d(dtype=real),
              centers:wp.array2d(dtype=real),bary:wp.array2d(dtype=int),values:wp.array2d(dtype=real),
              frame_center:wp.array(dtype=real),rotation:wp.array2d(dtype=real)):
        total=real(0.0);residual=real(0.0);cx=real(0.0);cy=real(0.0)
        if wp.static(first and torque):
            if c==2:
                cx=centers[body,0];cy=centers[body,1]
                if wp.static(framed):
                    x=cx-frame_center[0];y=cy-frame_center[1]
                    cx=rotation[0,0]*x+rotation[1,0]*y
                    cy=rotation[0,1]*x+rotation[1,1]*y
        for row in range(start,end):
            if wp.static(first):
                e=rows[row]
                for a in range(reaction.shape[1]):
                    value=real(0.0)
                    if c<2:value=reaction[e,a,c]
                    elif wp.static(torque):
                        # Subtract the torque origin before interpolation. This
                        # avoids reconstructing a large absolute nodal position.
                        x=vertices[e,0,0]-cx;y=vertices[e,0,1]-cy
                        if wp.static(degree>0):
                            s=real(bary[a,0])/real(degree);t=real(bary[a,1])/real(degree)
                            x=x+s*(vertices[e,1,0]-vertices[e,0,0])+t*(vertices[e,2,0]-vertices[e,0,0])
                            y=y+s*(vertices[e,1,1]-vertices[e,0,1])+t*(vertices[e,2,1]-vertices[e,0,1])
                        value=x*reaction[e,a,1]-y*reaction[e,a,0]
                    total,residual=add(total,residual,value)
            else:total,residual=add(total,residual,values[row,c])
        return total+residual

    @wp.kernel(module='unique',enable_backward=False)
    def tiles(rows:wp.array(dtype=int),reaction:wp.array3d(dtype=real),vertices:wp.array3d(dtype=real),
              centers:wp.array2d(dtype=real),bary:wp.array2d(dtype=int),frame_center:wp.array(dtype=real),rotation:wp.array2d(dtype=real),values:wp.array2d(dtype=real),
              offsets:wp.array(dtype=wp.int64),next_offsets:wp.array(dtype=wp.int64),
              out:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        tile,c=wp.tid();value=real(0.0);bodies=next_offsets.shape[0]-1
        if status[0]==0 and wp.int64(tile)<next_offsets[bodies]:
            lo=int(0);hi=bodies
            while lo<hi:
                mid=(lo+hi)//2
                if next_offsets[mid+1]<=wp.int64(tile):lo=mid+1
                else:hi=mid
            start=offsets[lo]+(wp.int64(tile)-next_offsets[lo])*wp.int64(BLOCK)
            end=wp.min(start+wp.int64(BLOCK),offsets[lo+1])
            value=chunk(lo,int(start),int(end),c,rows,reaction,vertices,centers,bary,values,frame_center,rotation)
            if not wp.isfinite(value):wp.atomic_max(status,0,6)
        out[tile,c]=value

    @wp.kernel(module='unique',enable_backward=False)
    def finish(rows:wp.array(dtype=int),reaction:wp.array3d(dtype=real),vertices:wp.array3d(dtype=real),
               centers:wp.array2d(dtype=real),bary:wp.array2d(dtype=int),frame_center:wp.array(dtype=real),rotation:wp.array2d(dtype=real),values:wp.array2d(dtype=real),
               offsets:wp.array(dtype=wp.int64),force:wp.array2d(dtype=real),moment:wp.array(dtype=real),status:wp.array(dtype=int)):
        body,c=wp.tid();value=real(0.0)
        if status[0]==0:
            value=chunk(body,int(offsets[body]),int(offsets[body+1]),c,rows,reaction,vertices,centers,bary,values,frame_center,rotation)
            if wp.static(framed):
                if c<2:
                    # Only the final bounded chunk is reread for the other force
                    # component. No global transformed reaction/position buffer.
                    other=chunk(body,int(offsets[body]),int(offsets[body+1]),1-c,rows,reaction,vertices,centers,bary,values,frame_center,rotation)
                    value=rotation[c,c]*value+rotation[c,1-c]*other
            if not wp.isfinite(value):wp.atomic_max(status,0,6)
        if c<2:force[body,c]=value
        elif wp.static(torque):moment[body]=value

    @wp.kernel(module='unique',enable_backward=False)
    def guard_reactions(reaction:wp.array3d(dtype=real),status:wp.array(dtype=int)):
        e,a=wp.tid()
        if status[0]==0:
            if not wp.isfinite(reaction[e,a,0]) or not wp.isfinite(reaction[e,a,1]):wp.atomic_max(status,0,5)

    @wp.kernel(module='unique',enable_backward=False)
    def guard_centers(centers:wp.array2d(dtype=real),status:wp.array(dtype=int)):
        b=wp.tid()
        if status[0]==0:
            if not wp.isfinite(centers[b,0]) or not wp.isfinite(centers[b,1]):wp.atomic_max(status,0,5)

    @wp.kernel(module='unique',enable_backward=False)
    def gate(force:wp.array2d(dtype=real),moment:wp.array(dtype=real),status:wp.array(dtype=int)):
        b=wp.tid()
        if status[0]!=0:
            force[b,0]=real(wp.nan);force[b,1]=real(wp.nan)
            if wp.static(torque):moment[b]=real(wp.nan)

    return SimpleNamespace(tiles=tiles,finish=finish,reactions=guard_reactions,centers=guard_centers,gate=gate)


class BodyLoads:
    """Batch-bound preparation, not a geometry evaluator or a Scene adapter."""
    def __init__(self,batch,element_body,body_count,torque):
        geo=batch.material.geometry
        if not getattr(geo,'device_resident',False) or geo.dimension!=2:
            raise NotImplementedError('body loads require typed 2D triangle material batches')
        prepared=getattr(getattr(batch,'batch',None),'neighbors',None)
        self.search=getattr(prepared,'search',None)
        self.framed=getattr(self.search,'framed',False)
        if not isinstance(body_count,Integral):raise ValueError('body_count must be static nonnegative int32 integer metadata')
        body_count=operator.index(body_count)
        if body_count<0 or body_count>2**31-1:raise ValueError('body_count must be a nonnegative int32 integer')
        if type(torque) is not bool:raise ValueError('torque must be a boolean')
        degree=batch.material.provenance['velocity_degree']
        if torque and degree==0:raise NotImplementedError('P0 reactions retain force only; torque requires position-reproducing P1–P3 test functions')
        require_array(element_body,(geo.element_count,),int,geo.device,'element body rows')
        self.batch=batch;self.geo=geo;self.body_count=body_count;self.want_torque=torque;self.degree=degree
        self.device=geo.device;self.real=geo.elements.dtype;self.channels=3 if torque else 2
        self.frame_center=self.search.frame_center if self.framed else wp.empty(0,dtype=self.real,device=self.device)
        self.frame_rotation=self.search.frame_rotation if self.framed else wp.empty((0,0),dtype=self.real,device=self.device)
        self.frame_generation=wp.empty(1 if self.framed else 0,dtype=wp.int64,device=self.device)
        self.element_body=wp.empty_like(element_body)
        self.ownership_status=wp.empty(1,dtype=int,device=self.device);self.status=wp.empty_like(self.ownership_status)
        self.sort=MergePairs(geo.element_count,self.device)
        self.counts=wp.empty(body_count+1,dtype=wp.int64,device=self.device)
        self.scan=Scan64(body_count+1,self.device);self.offsets=self.scan.output
        self.schedules=[];maximum=geo.element_count;capacity=maximum
        while maximum>BLOCK:
            capacity=min(capacity,(capacity+(BLOCK-1)*min(body_count,capacity))//BLOCK)
            counts=wp.empty(body_count+1,dtype=wp.int64,device=self.device);scan=Scan64(body_count+1,self.device)
            self.schedules.append((counts,scan,capacity));maximum=(maximum+BLOCK-1)//BLOCK
        # Only two partial-load buffers are live at a time. Smaller later
        # schedules reuse bounded views; nothing scales with query-pair capacity.
        self.work=[wp.empty((s[2],self.channels),dtype=self.real,device=self.device) for s in self.schedules[:2]]
        self.views=[wp.array(ptr=self.work[i%2].ptr,shape=(s[2],self.channels),dtype=self.real,device=self.device,copy=False) for i,s in enumerate(self.schedules)]
        self.force=wp.empty((body_count,2),dtype=self.real,device=self.device)
        self.torque=wp.empty(body_count,dtype=self.real,device=self.device) if torque else None
        self._moment=self.torque if torque else self.force.flatten()
        self._no_centers=wp.empty((0,2),dtype=self.real,device=self.device)
        self.bary=(wp.array([(b[1],b[2]) for b in lattice(degree)],dtype=int,device=self.device)
                   if torque else wp.empty((0,2),dtype=int,device=self.device))
        self.first=kernels(geo.precision,degree,torque,True,self.framed);self.partial=kernels(geo.precision,degree,torque,False,self.framed)
        self.update_device(element_body);self.launched=False

    @property
    def workspace_bytes(self):return sum(a.capacity for a in self.work)

    @property
    def array_bytes(self):
        arrays=(self.element_body,self.ownership_status,self.status,self.counts,self.force,self.bary,self._no_centers,self.frame_generation)
        return sum(a.capacity for a in arrays)+(self.torque.capacity if self.torque is not None else 0)+self.workspace_bytes+self.sort.array_bytes+self.scan.array_bytes+sum(c.capacity+s.array_bytes for c,s,_ in self.schedules)

    def update_device(self,element_body):
        require_array(element_body,self.element_body.shape,int,self.device,'element body rows')
        wp.copy(self.element_body,element_body);self.ownership_status.zero_();self.counts.zero_()
        if self.geo.element_count:
            wp.launch(ownership,self.geo.element_count,inputs=[self.element_body,self.body_count,self.sort.keys[0],self.sort.values[0],self.counts,self.ownership_status],device=self.device)
            self.sort.run()
        self.scan.run(self.counts);previous=self.offsets
        for counts,scan,_ in self.schedules:
            wp.launch(tile_counts,counts.shape,inputs=[previous,counts],device=self.device)
            scan.run(counts);previous=scan.output
        self.launched=False
        return self

    def apply_device(self,centers=None):
        if not self.batch.action_launched:raise RuntimeError('apply the material batch before reducing body loads')
        if self.want_torque:
            require_array(centers,(self.body_count,2),self.real,self.device,'body centers',contiguous=False)
            cs=array_span(centers)
            protected=[self.force,self.status,self.ownership_status,*self.work,self.torque]
            if any(cs[0]<array_span(a)[1] and array_span(a)[0]<cs[1] for a in protected):
                raise ValueError('body centers must not overlap body outputs, status or workspace')
        elif centers is not None:raise ValueError('force-only body loads do not consume centers')
        else:centers=self._no_centers
        self.batch.refresh_action_status(self.status)
        if self.framed:wp.copy(self.frame_generation,self.search.generation)
        wp.launch(join_status,1,inputs=[self.ownership_status,self.status],device=self.device)
        if self.batch.reaction.size:
            wp.launch(self.first.reactions,self.batch.reaction.shape[:2],inputs=[self.batch.reaction,self.status],device=self.device)
        if self.want_torque and self.body_count:
            wp.launch(self.first.centers,self.body_count,inputs=[centers,self.status],device=self.device)
        args=[self.sort.sorted_values,self.batch.reaction,self.geo.elements,centers,self.bary,self.frame_center,self.frame_rotation]
        offsets=self.offsets;values=self.force;api=self.first
        for (_,scan,capacity),out in zip(self.schedules,self.views):
            if capacity:wp.launch(api.tiles,out.shape,inputs=[*args,values,offsets,scan.output,out,self.status],device=self.device)
            offsets=scan.output;values=out;api=self.partial
        if self.body_count:
            wp.launch(api.finish,(self.body_count,self.channels),inputs=[*args,values,offsets,self.force,self._moment,self.status],device=self.device)
            wp.launch(self.first.gate,self.body_count,inputs=[self.force,self._moment,self.status],device=self.device)
        self.launched=True
        return self.force,self.torque

    def check(self):
        """Explicit synchronizing diagnostic, never part of apply/update."""
        self.batch.check()
        if int(self.ownership_status.numpy()[0]):raise ValueError('element body rows must be in [0, body_count)')
        if self.launched:
            if self.framed:
                from ._device_lifetime import validate
                wp.launch(validate,1,inputs=[self.search.generation,self.frame_generation,self.search.status,self.status],device=self.device)
            code=int(self.status.numpy()[0])
            if code:raise ValueError(f'invalid/nonrepresentable body loads (status {code})')
        return self
