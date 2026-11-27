"""Exact collection of the 2D Green reduction into elementary line profiles.

The volume DAG is eliminated over rational coefficients, before rounding.
Each line primitive is s*Q(r,c²)+C(c²)*asinh(s/c) (even tangential
degree), or Q(r,c²) (odd degree). Shifted endpoint polynomials and an
analytical logarithm remainder avoid expanded-profile cancellation. No nodes,
profile fitting, numerical integration or extra precision enter this plan.
"""
from fractions import Fraction as F
from math import comb, pi
from functools import lru_cache
from .plan import AnalyticPlan
from ..edge.kernels import KERNELS as BLOCKS


@lru_cache(maxsize=32)
def compile_plan(requests, kernel, compact, boundary_edges=False, local_ordinary=False):
    plan = TrianglePlan(requests, kernel, compact, boundary_edges, local_ordinary)
    arrays = plan.arrays()
    return plan, arrays


def add(out, key, value):
    out[key] = out.get(key, F(0)) + value
    if not out[key]:
        del out[key]


def primitive(profile, j):
    """Exact endpoint polynomials for integral s^j profile(sqrt(s²+c²)) ds."""
    Q = {-1: {}, 0: {(0, 0): F(1)}}
    C = {-1: {0: F(1)}, 0: {}}
    for n in range(1, max(profile) + j + 1):
        Q[n] = {(n, 0): F(1, n+1)}
        C[n] = {}
        for (r, k), v in Q[n-2].items():
            add(Q[n], (r, k+1), F(n, n+1)*v)
        for k, v in C[n-2].items():
            C[n][k+1] = F(n, n+1)*v
    q = {}; c = {}
    for n, value in profile.items():
        for k in range(j//2+1):
            coefficient = value*comb(j//2, k)*(-1)**(j//2-k)
            shift = j//2-k
            m = n+2*k
            if j % 2:
                add(q, (m+2, shift), coefficient/F(m+2))
            else:
                for (r, power), v in Q[m].items():
                    add(q, (r, power+shift), coefficient*v)
                for power, v in C[m].items():
                    add(c, power+shift, coefficient*v)
    return q, c


def shift(poly, axis):
    out = {}
    for powers, value in poly.items():
        for k in range(powers[axis]+1):
            new = list(powers); new[axis] = k
            add(out, tuple(new), value*comb(powers[axis], k)*(-1)**k)
    return out



class TrianglePlan:
    def __init__(self, requests, kernel, compact=False,boundary_edges=False,local_ordinary=False):
        requests=tuple(requests)
        all_requests=requests
        ordinary=tuple(r for r in requests if r.profile!='kernel_power5')
        self.local_only=bool(requests) and (not ordinary or local_ordinary)
        if self.local_only:
            self.requests=requests;self.kernel=kernel;self.dimension=2
            self.measure='volume';self.compact=bool(compact);self.width=0
            return
        control = AnalyticPlan(2, ordinary, kernel, compact=False)
        self.ordinary_count=len(ordinary)
        self.requests = control.requests
        self.kernel = kernel
        self.dimension = 2
        self.measure = 'volume'
        self.compact = bool(compact)
        volumes = []
        for axis, b1, b0, v1, v0, coefficient, n, R in control.volumes:
            result = {}
            if axis < 0:
                result[b1] = F(1)
            else:
                add(result, b1, F(1, n+2))
                add(result, b0, -R**(n+2)/F(n+2))
                if coefficient:
                    for key, v in volumes[v1].items():
                        add(result, key, -F(coefficient, n+2)*v)
                    for key, v in volumes[v0].items():
                        add(result, key, F(coefficient, n+2)*R**(n+2)*v)
            volumes.append(result)
        self.groups = []; self.outputs = []
        ids = {}
        for request,output,norm in zip(self.requests,control.outputs,control.normalizers):
            boundaries = {}
            for (kind, index), value in output.items():
                if kind == 1:
                    for key, v in volumes[index].items():
                        add(boundaries, key, value*v)
                else:
                    assert kind == 2
                    add(boundaries, index, value)
            profiles = {}
            for index, value in boundaries.items():
                axis, n, R, face, _, _ = control.boundaries[index]
                alpha = control.face_nodes[face][0]
                if axis < 0:
                    add(profiles.setdefault((2, (0, 0), R), {}), n, value/F(n+2))
                    add(profiles.setdefault((2, (0, 0), R), {}), -2, -value*R**(n+2)/F(n+2))
                    add(profiles.setdefault((2, (0, 0), F(-1)), {}), -2, value*R**(n+2)/F(n+2))
                else:
                    add(profiles.setdefault((axis, alpha, R), {}), n, value)
            terms = []
            for (axis, alpha, R), profile in profiles.items():
                if boundary_edges and R<0:continue
                if not profile:
                    continue
                # Separate the elementary angular contribution from radial ones.
                for negative in (False, True):
                    p = {n: v for n, v in profile.items() if (n == -2) == negative}
                    if not p:
                        continue
                    if R > 0:
                        p = {n: v*R**n for n,v in p.items()}
                    factor = p[min(p)]
                    normalized = tuple(sorted((n, v/factor) for n, v in p.items()))
                    key = (alpha, R, normalized)
                    if key not in ids:
                        ids[key] = len(self.groups)
                        self.groups.append(key)
                    scale=R**(sum(alpha)+1) if R > 0 else F(1)
                    terms.append((ids[key], axis, float(factor*scale)*norm/pi))
            self.outputs.append(terms)
        self.width = len(self.groups)
        self.interior_start=len(self.groups)
        self.interior_limit=0.
        if not boundary_edges and (all(not r.derivative and r.profile=='kernel' for r in self.requests)
                                   or any(r.profile=='viscosity_alpha' for r in self.requests)):
            _,limit,coefficients=BLOCKS[kernel].pieces[0]
            self.interior_limit=float(limit)
            for col,request in enumerate(self.requests):
                if request.profile not in ('kernel','viscosity_alpha'):
                    self.outputs.append(self.outputs[col])
                    continue
                profiles={}
                def term(alpha,n,c):
                    if c:add(profiles.setdefault(alpha,{}),n,c/F(n+2+sum(alpha)))
                for n,c in enumerate(coefficients):
                    if not c:continue
                    if request.profile=='viscosity_alpha':
                        if n:term(request.alpha,n-4,n*c)
                    elif not request.derivative:term(request.alpha,n,c)
                    elif len(request.derivative)==1:
                        a=list(request.alpha);a[request.derivative[0]]+=1
                        term(tuple(a),n-2,-n*c)
                    else:
                        i,j=request.derivative
                        if i==j:term(request.alpha,n-2,n*c)
                        a=list(request.alpha);a[i]+=1;a[j]+=1
                        term(tuple(a),n-4,n*(n-2)*c)
                terms=[]
                # Homogeneous Euler flux has no subtraction of support tails.
                # Separate r^-2 from the ordinary finite endpoint family.
                for alpha,profile in profiles.items():
                    for negative in (False,True):
                        part={n:c for n,c in profile.items() if (n==-2)==negative}
                        if not part:continue
                        factor=part[min(part)]
                        normalized=tuple(sorted((n,v/factor) for n,v in part.items()))
                        key=(alpha,F(-1),normalized)
                        if key not in ids:
                            ids[key]=len(self.groups);self.groups.append(key)
                        terms.append((ids[key],2,float(factor)/pi))
                self.outputs.append(terms)
        self.width=len(self.groups)
        self.requests=all_requests

    def arrays(self):
        if self.local_only:
            # Same Plan layout, with no profile/moment/translation tables.
            return dict(meta=(),data=(),rows=(),groups=(),radii=(),families=(),
                        family_groups=(),family_offsets=(),unique_radii=(),radius_groups=(),
                        radius_offsets=(),radius_modes=(),interior_start=(),interior_limit=(),
                        primitives=(),terms=(),factors=(),offsets=())
        # Retain conditioned coordinate forms only where endpoints consume them.
        # Share equal coefficient rows and omit leading/trailing zero padding;
        # the selected-type Horner/FMA sequence over live coefficients is unchanged.
        data = []; meta = []; blocks = {}; bundles = {}; rows = []; row_values = {}
        all_coordinates=((False, False), (False, True), (True, False), (True, True))
        def polynomial(poly, coordinates=all_coordinates):
            result=[]
            for sr,sc in coordinates:
                p=shift(poly,0) if sr else poly
                p=shift(p,1) if sc else p
                nr=max((a for a,b in p),default=0)
                nc=max((b for a,b in p),default=0)
                result.append((nr,nc,tuple(float(p.get((a,b),0)) for a in range(nr+1) for b in range(nc+1))))
            key=tuple(result)
            if key in bundles:return bundles[key]
            first=len(meta);bundles[key]=first
            for nr,nc,values in result:
                block=(nr,nc,values)
                if block not in blocks:
                    blocks[block]=len(rows)
                    for r in range(nr+1):
                        row=values[r*(nc+1):(r+1)*(nc+1)]
                        indices=[c for c,v in enumerate(row) if v]
                        if not indices:
                            rows.append(0)
                            continue
                        lo,hi=indices[0],indices[-1]
                        live=row[lo:hi+1]
                        if live not in row_values:
                            row_values[live]=len(data);data.extend(live)
                        offset=row_values[live]
                        # One exact integer per radial row: 20-bit coefficient
                        # offset, 5-bit lowest power, 5-bit span length. Empty
                        # rows use descriptor zero; no numerical data is encoded.
                        if offset>=1<<20 or lo>=32 or len(live)>=32:
                            raise NotImplementedError("triangle polynomial row exceeds packed analytic layout")
                        rows.append(offset | lo<<20 | len(live)<<25)
                meta.append((blocks[block],nr,nc))
            return first
        profile_degrees={}
        for alpha,R,items in self.groups:
            if min(dict(items))>=-1:
                profile_degrees[items]=max(profile_degrees.get(items,0),sum(alpha))
        primitive_bases={};profile_logs={}
        group_meta = []; radii = []; prims = []; group_logs=[]
        for group,(alpha, R, items) in enumerate(self.groups):
            profile = dict(items)
            first=0;needs_log=False
            if min(profile)>=-1:
                if items not in primitive_bases:
                    primitive_bases[items]=len(prims)
                    for j in range(profile_degrees[items]+1):
                        q, c = primitive(profile, j)
                        needs_log=needs_log or bool(c)
                        cpoly = {(0, k): v for k, v in c.items()}
                        K = max((n for n, k in q), default=0)//2+2
                        h = {}
                        if not j % 2:
                            # s Q + C atanh(t) = t H(r,t²)+C R_K(t), t=s/r.
                            for (n, k), a in q.items():
                                for i in range(k+1):
                                    add(h, (n+2*k+1, i), a*comb(k, i)*(-1)**i)
                            for k, a in c.items():
                                for i in range(k+1):
                                    for l in range(K):
                                        add(h, (2*k, i+l), a*comb(k, i)*(-1)**i/F(2*l+1))
                            h = shift(h, 0)
                        # c² <= r² excludes (r,1-c²) for r<1/2. Even
                        # primitives use H whenever c²>=1/2 and r>=1/2.
                        qcoords=((False,False),(True,False))
                        if j%2:qcoords=qcoords+((True,True),)
                        prims.append((polynomial(q,qcoords),
                                      polynomial(cpoly,((False,False),(False,True))) if not j%2 else 0,
                                      polynomial(h,((False,False),)) if not j%2 else 0,K))
                    profile_logs[items]=needs_log
                first=primitive_bases[items];needs_log=profile_logs[items]
            group_meta.append((*alpha, first, (2 if any(alpha) else 1) if min(profile)<-1 else 0))
            radii.append(float(R))
            group_logs.append(needs_log)
        terms = []; offsets = [0]
        factors = []
        for row in self.outputs:
            for group, axis, factor in row:
                terms.append((group, axis)); factors.append(factor)
            offsets.append(len(terms))
        if any(p[3]>16 for p in prims):
            raise NotImplementedError("triangle endpoint remainder order exceeds the degree-nine contract")
        unique_radii=sorted(set(radii))
        # Endpoint differences depend on the radial profile and tangential
        # order, not on the Cartesian monomial consuming them. A family keeps
        # only a degree-bounded local vector, consumed before the next family.
        family_ids={};families=[];members=[]
        normal_groups={g for row in self.outputs[:self.ordinary_count] for g,axis,value in row}
        interior_groups={g for row in self.outputs[self.ordinary_count:] for g,axis,value in row}
        phases=tuple(2 if g in normal_groups and g in interior_groups else 1 if g in interior_groups else 0 for g in range(len(self.groups)))
        for group,(alpha,R,items) in enumerate(self.groups):
            key=(R,items,phases[group])
            if key not in family_ids:
                family_ids[key]=len(families)
                families.append([group_meta[group][2],sum(alpha),group_meta[group][3],int(key[2])])
                members.append([])
            f=family_ids[key];families[f][1]=max(families[f][1],sum(alpha))
            families[f][2]=max(families[f][2],group_meta[group][3]);members[f].append(group)
        family_groups=[];family_offsets=[0]
        for indices in members:
            family_groups.extend(indices);family_offsets.append(len(family_groups))
        radius_groups=[];radius_offsets=[0];radius_modes=[]
        for radius in unique_radii:
            indices=[i for i,r in enumerate(radii) if r==radius]
            radius_groups.extend(i for key,i in family_ids.items() if float(key[0])==radius)
            radius_offsets.append(len(radius_groups))
            radius_modes.append([max((2 if group_logs[i] else 1 for i in indices
                                      if phases[i] in (phase,2) and group_meta[i][3]!=1),default=0)
                                 for phase in range(2)])
        return dict(meta=tuple(meta), data=tuple(data), rows=tuple(rows), groups=tuple(group_meta), radii=tuple(radii),
                    families=tuple(tuple(f) for f in families),family_groups=tuple(family_groups),family_offsets=tuple(family_offsets),
                    unique_radii=tuple(unique_radii), radius_groups=tuple(radius_groups),
                    radius_offsets=tuple(radius_offsets), radius_modes=tuple(tuple(r) for r in radius_modes),
                    interior_start=(self.interior_start,), interior_limit=(self.interior_limit,),
                    primitives=tuple(prims), terms=tuple(terms), factors=tuple(factors), offsets=tuple(offsets))
