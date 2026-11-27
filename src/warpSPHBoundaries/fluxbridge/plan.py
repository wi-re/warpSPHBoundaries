"""Exact rational preparation of a finite analytic reduction DAG.

All recurrences are algebraic. No quadrature nodes enter a native plan.
"""
from fractions import Fraction as F
from math import pi
import numpy as np
from ..edge.kernels import KERNELS as BLOCKS
from ..curvbound.kernels import KERNELS as SHAPES
from .contract import Request, KERNELS
from ..edge.kernels import pmul


def lower(a, i):
    return tuple(t-int(k==i) for k,t in enumerate(a))


def higher(a, i):
    return tuple(t+int(k==i) for k,t in enumerate(a))


class AnalyticPlan:
    def __init__(self, dimension, requests, kernel="w2", measure="volume", compact=False):
        if dimension not in (2,3) or kernel not in KERNELS or measure not in ("volume","surface"):
            raise ValueError("unsupported dimension, kernel or measure")
        if dimension == 2 and measure == "surface":
            raise ValueError("embedded surface contract requires 3D")
        self.compact=bool(compact)
        self.dimension, self.kernel, self.measure = dimension, kernel, measure
        self.requests = tuple(requests)
        if any(not isinstance(r,Request) or len(r.alpha)!=dimension for r in self.requests):
            raise ValueError("request dimension mismatch")
        self.zero=(0,)*dimension
        self.face_nodes=[]; self.face_ids={}
        self.boundaries=[]; self.boundary_ids={}
        self.volumes=[]; self.volume_ids={}
        self.outputs=[]
        self.normalizers=[]
        ratio=F(1) if dimension==2 else SHAPES[kernel].c3_pi/SHAPES[kernel].c2_pi
        self.profile=tuple((n,b.R,c*ratio) for b in BLOCKS[kernel].blocks for n,c in enumerate(b.coeffs) if c)
        for req in self.requests:
            profile=self.profile
            norm=1
            extras=[]
            if req.profile=="cone":
                profile=tuple((n,b.R,c) for b in BLOCKS["cone"].blocks for n,c in enumerate(b.coeffs) if c)
            elif req.profile=="support":
                if req.derivative:
                    raise ValueError("support indicator derivatives require distributional boundary terms")
                profile=((0,F(1),F(1)),)
                norm=pi
            elif req.profile=="viscosity_alpha":
                # y^alpha W'(r)/r^3. The tensor itself requests alpha=(2,0),
                # (1,1), (0,2); supplied wall-distance powers need degree <=4.
                profile=tuple((n-4,b.R,n*c) for b in BLOCKS[kernel].blocks
                              for n,c in enumerate(b.coeffs) if n and c)
            elif req.profile=="viscosity_morris":
                from ._triangle_morris import decomposition
                profile=tuple((n,R,c) for R,poly,a,b in decomposition(kernel) for n,c in poly)
                if req.alpha in ((2,0),(0,2)):
                    extras=[(n,R,c/F(2)) for R,poly,a,b in decomposition(kernel) for n,c in ((0,a),(1,b)) if c]
            elif req.profile=="kernel_power5":
                # Exact polynomial powers on each piece, then exact truncation
                # differences. pi^-4 is applied only at final scalar storage.
                pieces=[]
                for lo,hi,c in BLOCKS[kernel].pieces:
                    powered=[F(1)]
                    for _ in range(5):powered=pmul(powered,c)
                    pieces.append((lo,hi,powered))
                from ..edge.kernels import _blocks_from_pieces
                profile=tuple((n,b.R,c*ratio**5) for b in _blocks_from_pieces(pieces) for n,c in enumerate(b.coeffs) if c)
                norm=pi**-4
            terms={}
            for n,R,c in profile:
                for key,value in self.operator(req.alpha,req.derivative,n,R).items():
                    terms[key]=terms.get(key,F(0))+c*value
            for n,R,c in extras:
                self.add(terms,self.moment(self.zero,n,R),c)
            self.outputs.append({k:v for k,v in terms.items() if v})
            self.normalizers.append(norm)

    def face(self,a,n,R):
        key=(a,n,R)
        if key not in self.face_ids:
            deps=[]; beta=a; i=-1; base=-1
            if any(a) and self.dimension==3:
                i=next(j for j,t in enumerate(a) if t)
                beta=lower(a,i)
                base=self.face(beta,n,R)
                for j,t in enumerate(beta):
                    if t:
                        b=lower(beta,j)
                        deps.append((j,t,self.face(b,n+2,R),self.face(b,0,R)))
            idx=len(self.face_nodes)
            self.face_ids[key]=idx
            self.face_nodes.append((a,n,R,i,beta,base,deps))
        return self.face_ids[key]

    def boundary(self,a,n,R,axis):
        # axis=-1 denotes complete regular radial flux, retaining exterior tail.
        key=(a,n,R,axis)
        if key not in self.boundary_ids:
            s=self.face(a,n,R)
            ext=clip=-1
            if axis==-1:
                if not self.compact:
                    ext=self.face(self.zero,-self.dimension,F(-1))
                clip=self.face(self.zero,-self.dimension,R)
            self.boundary_ids[key]=len(self.boundaries)
            self.boundaries.append((axis,n,R,s,ext,clip))
        return self.boundary_ids[key]

    def volume(self,a,n,R):
        key=(a,n,R)
        if key not in self.volume_ids:
            if not any(a):
                row=(-1,self.boundary(a,n,R,-1),-1,-1,-1,0,n,R)
            else:
                i=next(j for j,t in enumerate(a) if t)
                beta=lower(a,i)
                b1=self.boundary(beta,n+2,R,i)
                b0=self.boundary(beta,0,R,i)
                v1=v0=-1
                if beta[i]:
                    v1=self.volume(lower(beta,i),n+2,R)
                    v0=self.volume(lower(beta,i),0,R)
                row=(i,b1,b0,v1,v0,beta[i],n,R)
            self.volume_ids[key]=len(self.volumes)
            self.volumes.append(row)
        return self.volume_ids[key]

    def moment(self,a,n,R):
        if self.dimension==2 and self.measure=='volume' and n==-2 and any(a):
            # Angular integration avoids the singular radial n+2 recurrence.
            # div(A*(-y,x)/r^2)=(y^a-mean*r^degree)/r^2.
            # Its flux on the support circle is identically zero.
            from ._triangle_power5_terms import angular
            mean,polynomial=angular(a)
            result={}
            if mean:self.add(result,self.moment(self.zero,sum(a)-2,R),mean)
            for x,y,c in polynomial:
                self.add(result,{(2,self.boundary((x,y+1),-2,R,0)):F(1)},-c)
                self.add(result,{(2,self.boundary((x+1,y),-2,R,1)):F(1)},c)
            return result
        return {(0 if self.measure=="surface" else 1,
                 self.face(a,n,R) if self.measure=="surface" else self.volume(a,n,R)): F(1)}

    @staticmethod
    def add(out, src, factor):
        for k,c in src.items():
            out[k]=out.get(k,F(0))+factor*c

    def operator(self,a,ds,n,R):
        if not ds:
            return self.moment(a,n,R)
        out={}
        if self.measure=="surface":
            if len(ds)==1:
                if n:
                    self.add(out,self.moment(higher(a,ds[0]),n-2,R),-n)
            else:
                i,j=ds
                if n and i==j:
                    self.add(out,self.moment(a,n-2,R),n)
                if n and n!=2:
                    self.add(out,self.moment(higher(higher(a,i),j),n-4,R),n*(n-2))
            return out
        if len(ds)==1:
            j=ds[0]
            out[(2,self.boundary(a,n,R,j))]=F(-1)
            if a[j]:
                self.add(out,self.moment(lower(a,j),n,R),a[j])
        else:
            i,j=ds
            if n:
                out[(2,self.boundary(higher(a,j),n-2,R,i))]=F(n)
            if a[i]:
                self.add(out,self.operator(lower(a,i),(j,),n,R),a[i])
        return out

    def arrays(self):
        """Dimension-padded integer metadata; constants remain rational until here."""
        f=[]; dep=[]
        for a,n,R,i,beta,base,deps in self.face_nodes:
            f.append([n,i,base]+list(a)+(3-self.dimension)*[0]+list(beta)+(3-self.dimension)*[0])
            dep.append([x for j in range(3) for x in next(((t,s1,s0) for jj,t,s1,s0 in deps if jj==j),(0,0,0))])
        b=[[axis,n,s,ext,clip] for axis,n,R,s,ext,clip in self.boundaries]
        v=[list(row[:7]) for row in self.volumes]
        terms=[]; offsets=[0]
        for out,norm in zip(self.outputs,self.normalizers):
            terms.extend((kind,index,float(c)*norm/pi) for (kind,index),c in out.items())
            offsets.append(len(terms))
        return dict(f=np.array(f,dtype=np.int32).reshape(-1,9),dep=np.array(dep,dtype=np.int32).reshape(-1,9),
                    fr=np.array([float(r[2]) for r in self.face_nodes]),
                    b=np.array(b,dtype=np.int32).reshape(-1,5),br=np.array([float(r[2]) for r in self.boundaries]),
                    v=np.array(v,dtype=np.int32).reshape(-1,7),vr=np.array([float(r[7]) for r in self.volumes]),
                    terms=np.array(terms).reshape(-1,3),offsets=np.array(offsets,dtype=np.int32))
