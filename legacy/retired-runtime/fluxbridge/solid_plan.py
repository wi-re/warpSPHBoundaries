"""Backend-independent solid code generation and static geometry preparation."""
import numpy as np
from . import _solid_code as codegen

BUNDLES=('density','pressure','lean','wcsph','wcsph_extended')
LABELS={2:('lambda','Gx','Gy','Covxx','Covxy','Covyy'),
        3:('lambda','Gx','Gy','Gz','Covxx','Covxy','Covxz','Covyy','Covyz','Covzz')}
EDGES=tuple((i,j,*[k for k in range(4) if k not in (i,j)]) for i in range(4) for j in range(i+1,4))


def validate(precision,conditioning):
    if precision not in ('float32','float64'):raise ValueError('precision must be float32 or float64')
    if conditioning not in ('raw','protected') or (conditioning=='protected' and precision!='float32'):raise ValueError('protected arithmetic requires float32')

def solid_source(dimension,kernel='w2',precision='float64',bundle='lean',conditioning=None):
    """Generated native body; useful for inspection and independent cost audits."""
    if dimension not in (2,3) or bundle not in BUNDLES:raise ValueError('invalid dimension or bundle')
    conditioning=('protected' if precision=='float32' else 'raw') if conditioning is None else conditioning
    validate(precision,conditioning)
    code=(codegen.triangle if dimension==2 else codegen.tetrahedron)(kernel,bundle,precision)
    return _condition_source(code,conditioning)


def _condition_source(code,conditioning):
    if conditioning=='protected':
        import re
        from . import _solid_pair as pair
        code=pair.transform(code,accurate_math=True,fast=True,force_inline=True)
        # Pass geometry loads by value rather than capturing the struct.
        loader='''auto cvpair=[](auto hi,auto lo){
 return V{T(hi[0],lo[0]),T(hi[1],lo[1]),T(hi[2],lo[2])};};
'''
        code=code.replace('T h_pair=T(h);',loader+'T h_pair=T(h);')
        code=re.sub(r'cv\(LD\(g.data,tet,([^\n]+?)\)\)',r'cvpair(LD(g.data,tet,\1),LD(g.data_low,tet,\1))',code)
    return code


def geometry_values(vertices,precision="float64",conditioning=None):
    v=np.asarray(vertices,dtype=np.float64)
    if v.ndim!=3 or v.shape[1:] not in ((3,2),(4,3)) or not np.isfinite(v).all():raise ValueError('finite [E,3,2] triangles or [E,4,3] tetrahedra required')
    conditioning=('protected' if precision=='float32' else 'raw') if conditioning is None else conditioning
    d=v.shape[2];validate(precision,conditioning);rows=[]
    if precision=='float32':
        with np.errstate(over='ignore'):v=v.astype(np.float32).astype(np.float64)
        if not np.isfinite(v).all():raise ValueError('coordinates are not representable in float32')
    for simplex in v:
        if d==2:
            simplex=simplex.copy();e0,e1=simplex[1]-simplex[0],simplex[2]-simplex[0];det=e0[0]*e1[1]-e0[1]*e1[0]
            if det==0:raise ValueError('degenerate triangle')
            if det<0:simplex[[1,2]]=simplex[[2,1]]
            tangents=np.roll(simplex,-1,axis=0)-simplex;tangents/=np.linalg.norm(tangents,axis=1)[:,None]
            normals=np.stack([tangents[:,1],-tangents[:,0]],axis=1)
            rows.append(np.pad(np.concatenate([simplex,normals,tangents]),((0,0),(0,1))))
        else:
            if np.linalg.det((simplex[1:]-simplex[0]).T)==0:raise ValueError('degenerate tetrahedron')
            normals=[]
            for opposite in range(4):
                ids=[j for j in range(4) if j!=opposite];a,b,c=simplex[ids];n=np.cross(b-a,c-a)
                if np.dot(n,simplex[opposite]-a)>0:n=-n
                normals.append(n/np.linalg.norm(n))
            tangents=[];outward=[]
            for i,j,fa,fb in EDGES:
                t=simplex[j]-simplex[i];t/=np.linalg.norm(t);tangents.append(t)
                for face in (fa,fb):
                    mu=np.cross(t,normals[face]);third=next(k for k in range(4) if k not in (i,j,face))
                    if np.dot(mu,simplex[third]-simplex[i])>0:mu=-mu
                    outward.append(mu)
            rows.append(np.concatenate([simplex,np.array(normals),np.array(tangents),np.array(outward)]))
    count=9 if d==2 else 26
    values=np.array(rows).reshape(-1,count,3)
    return d,values
