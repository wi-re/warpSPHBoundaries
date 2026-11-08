"""Native fixed-order row contraction for the established FusedWall primal."""
import torch
from ._build import build

KINDS={'lam':(0,1),'g0':(1,2),'cov':(2,4),'a1g1':(3,2),'lap':(4,1),'m1':(5,2),'m2':(6,4)}

def evaluate_wall(wall,outputs,a1=None):
    outputs=tuple(outputs);B,N=len(wall.scene.bodies),wall.N
    if any(o.kind not in KINDS for o in outputs):
        raise NotImplementedError('Unsupported native FusedWall output kind')
    if any(o.kind=='a1g1' for o in outputs) and a1 is None:raise ValueError('a1 [B,N,2] is required')
    if any(o.kind=='m2' for o in outputs):
        from ..scene.scene import SurfaceRep
        if any(not isinstance(rep,SurfaceRep) for body in wall.scene.bodies for rep in body.reps):
            raise NotImplementedError('m2 output currently requires explicit SurfaceRep geometry')
    from ..edge.precision import torch_real
    dtype=torch_real;device=wall.dev
    base=[];spec=[];total=0
    for o in outputs:
        if not 0<=o.group<len(wall.groups):raise ValueError('Output group out of range')
        kind,width=KINDS[o.kind];ch=wall.groups[o.group].channels
        ind=int(o.kind in ('lam','cov','a1g1') and (ch is None or bool(set(ch)&{0,5,6,7,8})))
        base.append(total);spec.append([o.group,kind,total,width,ind]);total+=B*N*width
    need_ind=any(row[4] for row in spec)
    pool=torch.zeros(max(total,1),device=device,dtype=dtype)
    spec=torch.tensor(spec,device=device,dtype=torch.int32).reshape(-1,5)
    av=torch.zeros(1,device=device,dtype=dtype) if a1 is None else a1.to(device=device,dtype=dtype).contiguous().reshape(-1)
    if any(o.kind=='a1g1' for o in outputs) and av.numel()!=B*N*2:raise ValueError('a1 [B,N,2] is required')
    if pool.requires_grad or av.requires_grad or torch.autograd.forward_ad.unpack_dual(av).tangent is not None:
        raise NotImplementedError('Native wall derivatives are not implemented')
    for it in wall.items:
        c,perm,start,cand,h=it['keep']
        if c is None:continue
        ind=torch.zeros(it['rows'],device=device,dtype=dtype)
        if need_ind:
            if not it['fixed_ind']:
                ind=it['topo'].indicator(it['rep'],it['ba'].lpos,it['ba'].lsup).to(dtype).contiguous()
        build('wall').wall_contract(start,perm,c,cand,h,ind,it['R'][0],it['quad'],it['qstatus'],spec,av,it['bi'],N,pool,ind,ind,False)
        if any(o.kind=='m2' for o in outputs):
            wall._ensure_second(it)
            if it['topo'] is not None:
                ind=it['topo'].indicator(it['rep'],it['ba'].lpos,it['ba'].lsup).to(dtype).contiguous()
            build('wall').wall_contract(start,perm,c,cand,h,ind,it['R'][0],it['quad'],it['qstatus'],spec,av,it['bi'],N,pool,it['second'][0],it['second'][1],True)
    shape={'lam':(),'lap':(),'g0':(2,),'m1':(2,),'a1g1':(2,),'cov':(2,2),'m2':(2,2)}
    return {o.name:pool[b:b+B*N*KINDS[o.kind][1]].to(torch.float64).reshape(B,N,*shape[o.kind]) for o,b in zip(outputs,base)}
