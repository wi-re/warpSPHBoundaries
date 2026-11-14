"""Exact collection of the 2D Green reduction into elementary line profiles.

The volume DAG is eliminated over rational coefficients, before rounding.
Each line primitive is s*Q(r,c²)+C(c²)*asinh(s/c) (even tangential
degree), or Q(r,c²) (odd degree). Shifted endpoint polynomials and an
analytical logarithm remainder avoid expanded-profile cancellation. No nodes,
profile fitting, numerical integration or extra precision enter this plan.
"""
from fractions import Fraction as F
from math import comb
from functools import lru_cache
import numpy as np
from .plan import AnalyticPlan
from ..edge.kernels import KERNELS as BLOCKS


@lru_cache(maxsize=32)
def compile_plan(requests, kernel, compact):
    plan = TrianglePlan(requests, kernel, compact)
    arrays = plan.arrays()
    for value in arrays.values():
        value.flags.writeable = False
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
    def __init__(self, requests, kernel, compact=False):
        requests=tuple(requests)
        if any(r.profile=="kernel_power5" for r in requests):
            raise NotImplementedError("kernel_power5 runtime withdrawn; no acceptable analytic evaluator implemented")
        control = AnalyticPlan(2, requests, kernel, compact=False)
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
                    terms.append((ids[key], axis, float(factor*scale)*norm/np.pi))
            self.outputs.append(terms)
        self.width = len(self.groups)
        self.interior_start=len(self.groups)
        self.interior_limit=0.
        if all(not r.derivative and r.profile=="kernel" for r in self.requests):
            _,limit,coefficients=BLOCKS[kernel].pieces[0]
            self.interior_limit=float(limit)
            for request in self.requests:
                profile={n:c/F(n+2+sum(request.alpha)) for n,c in enumerate(coefficients) if c}
                factor=profile[min(profile)]
                normalized=tuple(sorted((n,v/factor) for n,v in profile.items()))
                key=(request.alpha,F(-1),normalized)
                if key not in ids:
                    ids[key]=len(self.groups);self.groups.append(key)
                self.outputs.append([(ids[key],2,float(factor)/np.pi)])
        self.width=len(self.groups)

    def arrays(self):
        # Dense bivariate Horner blocks. Exact shifts happen before scalar casts.
        data = []; meta = []
        def polynomial(poly):
            first = len(meta)
            for sr, sc in ((False, False), (False, True), (True, False), (True, True)):
                p = shift(poly, 0) if sr else poly
                p = shift(p, 1) if sc else p
                nr = max((a for a, b in p), default=0)
                nc = max((b for a, b in p), default=0)
                meta.append((len(data), nr, nc))
                data.extend(float(p.get((a, b), 0)) for a in range(nr+1) for b in range(nc+1))
            return first
        group_meta = []; radii = []; prims = []; group_logs=[]
        for group,(alpha, R, items) in enumerate(self.groups):
            profile = dict(items)
            first = len(prims)
            needs_log=False
            for j in range(sum(alpha)+1) if min(profile) >= -1 else ():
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
                prims.append((polynomial(q), polynomial(cpoly), polynomial(h), K))
            group_meta.append((*alpha, first, int(min(profile) < -1)))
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
        radius_groups=[];radius_offsets=[0];radius_modes=[]
        for radius in unique_radii:
            indices=[i for i,r in enumerate(radii) if r==radius]
            radius_groups.extend(indices)
            radius_offsets.append(len(radius_groups))
            radius_modes.append([max((2 if group_logs[i] else 1 for i in indices
                                      if (i>=self.interior_start)==bool(phase) and group_meta[i][3]==0),default=0)
                                 for phase in range(2)])
        return dict(meta=np.array(meta, np.int32).reshape(-1, 3), data=np.array(data),
                    groups=np.array(group_meta, np.int32).reshape(-1, 4), radii=np.array(radii),
                    unique_radii=np.array(unique_radii),radius_groups=np.array(radius_groups,np.int32),
                    radius_offsets=np.array(radius_offsets,np.int32),
                    radius_modes=np.array(radius_modes,np.int32).reshape(-1,2),
                    interior_start=np.array([self.interior_start],np.int32),interior_limit=np.array([self.interior_limit]),
                    primitives=np.array(prims, np.int32).reshape(-1, 4),
                    terms=np.array(terms, np.int32).reshape(-1, 2), factors=np.array(factors),
                    offsets=np.array(offsets, np.int32))
