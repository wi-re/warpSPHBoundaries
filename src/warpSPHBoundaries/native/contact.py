"""Native polygon cone area and directional extreme; Torch Scene orchestration."""
import math
import torch
from ._build import build


def evaluate(wall,vectors,half_angle=None):
    from ..scene.scene import DiskArrayRep
    B,N=len(wall.scene.bodies),wall.N;direction=half_angle is None;dev=wall.dev
    if vectors.shape!=((B,N,2) if direction else (N,2)):raise ValueError('Invalid native contact vector shape')
    vector=vectors.to(device=dev,dtype=torch.float64).contiguous().reshape(-1)
    out=torch.zeros(B*N if direction else 2*N,device=dev,dtype=torch.float64)
    al=math.pi if direction else float(half_angle)
    for it in wall.items:
        if it['topo'] is None:continue
        _,perm,start,cand,_=it['keep'];ba,rep=it['ba'],it['rep']
        # Contact keeps its explicit FP64 contract while typed body frames
        # enter through an attached small rotation conversion.
        rotation=it['R'][1].to(torch.float64).contiguous()
        if isinstance(rep,DiskArrayRep):
            from .disk import _no_derivatives
            lp=ba.lpos.to(torch.float64).contiguous().reshape(-1);ls=ba.lsup.to(torch.float64).contiguous()
            centres=rep.centres.to(torch.float64).contiguous().reshape(-1);radii=rep.radii.to(torch.float64).contiguous()
            slots=it['topo'].e.to(torch.int32).contiguous();K=it['topo'].K
            _no_derivatives((lp,ls,centres,radii,rotation,vector,out))
            tmp=torch.zeros(len(slots) if direction else (len(slots),3),device=dev,dtype=torch.float64)
            build('disk_contact').disk_contact([slots,cand,lp,ls,centres,radii,vector,rotation,tmp],K,it['bi']*N*2 if direction else 0,al,direction)
            if direction:
                rowmax=tmp.reshape(it['rows'],K).amax(1);idx=it['bi']*N+ba.cand.long()
                out[idx]=torch.maximum(out[idx],rowmax)
            else:
                full=tmp[:,0];wedge=tmp[:,1]-tmp[:,2] if al<math.pi else full
                sums=torch.stack([wedge,full],1).reshape(it['rows'],K,2).sum(1)
                out[ba.cand.long()]+=sums[:,0];out[N+ba.cand.long()]+=sums[:,1]
            continue
        lp,ls,ind,verts,edges,pe=wall._poly_cache(it)[:6]
        from ._edge_autograd import live
        if live(lp,ls,verts,rotation,vector,out):
            from ._contact_autograd import _Contact
            out=_Contact.apply(out,lp,ls,verts,vector,rotation,start,perm,pe,cand,ind,edges,N,it['bi'],al,direction)
        else:
            build('contact').polygon_contact([start,perm,pe,cand,lp,ls,ind,verts,edges,vector,rotation,out],N,it['bi'],al,direction)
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
