"""Native fixed-order row contraction for the established FusedWall primal."""
import torch
from ._build import build

KINDS={'lam':(0,1),'g0':(1,2),'cov':(2,4),'a1g1':(3,2),'lap':(4,1),'m1':(5,2),'m2':(6,4)}

_SPEC_CACHE={}

def _specification(rows,device,dtype):
    key=(tuple(tuple(row) for row in rows),str(device),dtype)
    if key not in _SPEC_CACHE:
        if torch.device(device).type=='cuda' and torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Warm native wall output specification before CUDA graph capture')
        tensor=torch.tensor(rows,device=device,dtype=torch.int32).reshape(-1,5)
        ready=None
        if tensor.is_cuda:
            ready=torch.cuda.Event(external=True)
            ready.record(torch.cuda.current_stream(tensor.device))
        _SPEC_CACHE[key]=(tensor,ready)
    tensor,ready=_SPEC_CACHE[key]
    if ready is not None:
        stream=torch.cuda.current_stream(tensor.device)
        stream.wait_event(ready);tensor.record_stream(stream)
    return tensor


def evaluate_wall(wall,outputs,a1=None):
    outputs=tuple(outputs);B,N=len(wall.scene.bodies),wall.N
    if any(o.kind not in KINDS for o in outputs):
        raise NotImplementedError('Unsupported native FusedWall output kind')
    if any(o.kind=='a1g1' for o in outputs) and a1 is None:raise ValueError('a1 [B,N,2] is required')
    if any(o.kind=='m2' for o in outputs):
        from ..scene.scene import SurfaceRep
        if any(not isinstance(rep,SurfaceRep) for body in wall.scene.bodies for rep in body.reps):
            raise NotImplementedError('m2 output currently requires explicit SurfaceRep geometry')
    from .edge import _precision
    torch_real = _precision(None)
    dtype=torch_real;device=wall.dev
    base=[];spec=[];total=0
    for o in outputs:
        if not 0<=o.group<len(wall.groups):raise ValueError('Output group out of range')
        kind,width=KINDS[o.kind];ch=wall.groups[o.group].channels
        ind=int(o.kind in ('lam','cov','a1g1') and (ch is None or bool(set(ch)&{0,5,6,7,8})))
        base.append(total);spec.append([o.group,kind,total,width,ind]);total+=B*N*width
    need_ind=any(row[4] for row in spec)
    pool=torch.zeros(max(total,1),device=device,dtype=dtype)
    specifications=spec
    spec=_specification(spec,device,dtype)
    av=torch.zeros(1,device=device,dtype=dtype) if a1 is None else a1.to(device=device,dtype=dtype).contiguous().reshape(-1)
    if any(o.kind=='a1g1' for o in outputs) and av.numel()!=B*N*2:raise ValueError('a1 [B,N,2] is required')
    for it in wall.items:
        c,perm,start,cand,h=it['keep']
        if c is None:continue
        from ._edge_autograd import live

        ind=torch.zeros(it['rows'],device=device,dtype=dtype)
        if need_ind:
            if not it['fixed_ind']:
                ind=it['topo'].indicator(it['rep'],it['ba'].lpos,it['ba'].lsup).to(dtype).contiguous()
        if live(c,h,it['R'][0],it['quad'],av):
            from ..scene.fixedadj import FixedTopology
            if it['topo'] is not None and not isinstance(it['topo'],FixedTopology):
                raise NotImplementedError('Native wall products require fixed-capacity polygon rows')
            from ._wall_autograd import contract
            use_second=any(o.kind=='m2' for o in outputs)
            if use_second:
                wall._ensure_second(it)
                ind=it['topo'].indicator(it['rep'],it['ba'].lpos,it['ba'].lsup).to(dtype).contiguous()
            pool=pool+contract(wall,it,ind,spec,specifications,av,use_second)
            continue
        build('wall').wall_contract(start,perm,c,cand,h,ind,it['R'][0],it['quad'],it['qstatus'],spec,av,it['bi'],N,pool,ind,ind,False)
        if any(o.kind=='m2' for o in outputs):
            wall._ensure_second(it)
            if it['topo'] is not None:
                ind=it['topo'].indicator(it['rep'],it['ba'].lpos,it['ba'].lsup).to(dtype).contiguous()
            build('wall').wall_contract(start,perm,c,cand,h,ind,it['R'][0],it['quad'],it['qstatus'],spec,av,it['bi'],N,pool,it['second'][0],it['second'][1],True)
    shape={'lam':(),'lap':(),'g0':(2,),'m1':(2,),'a1g1':(2,),'cov':(2,2),'m2':(2,2)}
    return {o.name:pool[b:b+B*N*KINDS[o.kind][1]].to(getattr(wall, 'output_dtype', torch.float64)).reshape(B,N,*shape[o.kind]) for o,b in zip(outputs,base)}
