"""Native polygon cone area and directional extreme; Torch Scene orchestration."""
import math
import torch
from ._build import build


def evaluate(wall,vectors,half_angle=None):
    from ..scene.scene import DiskArrayRep
    if any(isinstance(it['rep'],DiskArrayRep) for it in wall.items):
        raise NotImplementedError('Native disk-array contact is not implemented')
    B,N=len(wall.scene.bodies),wall.N;direction=half_angle is None;dev=wall.dev
    if vectors.shape!=((B,N,2) if direction else (N,2)):raise ValueError('Invalid native contact vector shape')
    if vectors.requires_grad or torch.autograd.forward_ad.unpack_dual(vectors).tangent is not None:
        raise NotImplementedError('Native contact derivatives are not implemented')
    vector=vectors.to(device=dev,dtype=torch.float64).contiguous().reshape(-1)
    out=torch.zeros(B*N if direction else 2*N,device=dev,dtype=torch.float64)
    al=math.pi if direction else float(half_angle)
    for it in wall.items:
        if it['topo'] is None:continue
        _,perm,start,cand,_=it['keep'];ba,rep=it['ba'],it['rep']
        lp,ls,ind,verts,edges,pe=wall._poly_cache(it)[:6]
        if any(t.requires_grad or torch.autograd.forward_ad.unpack_dual(t).tangent is not None for t in (lp,ls,verts,it['R'][1])):
            raise NotImplementedError('Native contact derivatives are not implemented')
        build('contact').polygon_contact([start,perm,pe,cand,lp,ls,ind,verts,edges,vector,it['R'][1].contiguous(),out],N,it['bi'],al,direction)
        if rep.background:
            if ba.valid is None:
                outside=torch.ones(N,device=dev,dtype=torch.bool);outside[ba.cand.long()]=False
            else:outside=~ba.valid
            if direction:
                segment=out[it['bi']*N:(it['bi']+1)*N]
                segment[outside & (vectors[it['bi']].to(torch.float64).norm(dim=1)>0)]=1.
            else:
                h=wall.adj.queryParticles.supports.to(device=dev,dtype=torch.float64)
                weight=outside.to(torch.float64)
                width=2.*al if al<math.pi else 2.*math.pi
                out[:N]+=weight*.5*h*h*width;out[N:]+=weight*math.pi*h*h
    return out.reshape(B,N) if direction else out.reshape(2,N)
