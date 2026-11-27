"""Fifth-power first moments against independent polar area integration."""
from functools import lru_cache

import numpy as np
import pytest
import warp as wp

from warpSPHBoundaries.fluxbridge._triangle_power5_first import first_moment_function
from warpSPHBoundaries.validation.power5 import fixtures, scalar_oracle
from test_resident_search import DEVICES, TYPES


@lru_cache(None)
def first_pair(precision,kernel):
    real = getattr(wp, precision)
    vec = wp.vec2 if precision == 'float32' else wp.vec2d
    pair = first_moment_function(precision,kernel)

    @wp.kernel(module='unique',enable_backward=False)
    def evaluate(vertices: wp.array2d(dtype=vec), query: wp.array(dtype=vec),
                 support: wp.array(dtype=real), out: wp.array(dtype=vec)):
        i = wp.tid()
        out[i] = pair(vertices[i,0],vertices[i,1],vertices[i,2],query[i],support[i])
    return evaluate


def first_moment_cases(precision, kernel):
    yield from fixtures(precision)
    if kernel == 'cubic':
        yield ('knot_crossing', np.array([[.38,.13],[.63,.15],[.4,.39]],dtype=precision),
               np.zeros(2,dtype=precision))
        yield ('exterior_sliver', np.array([[.78,.11],[.91,.14],[.86,.16]],dtype=precision),
               np.zeros(2,dtype=precision))


@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('precision,budget',TYPES)
@pytest.mark.parametrize('kernel',['w2','w4','w6','cubic'])
def test_first_pair_against_area_reference(device,precision,budget,kernel):
    vertices,queries,supports,expected,labels = [],[],[],[],[]
    for label,triangle,query in first_moment_cases(precision,kernel):
        for scale in (1.,.7):
            h = np.dtype(precision).type(scale)
            tri = np.asarray(triangle*h,dtype=precision)
            q = np.asarray(query*h,dtype=precision)
            vref,qref = tri.astype(float)/float(h), q.astype(float)/float(h)
            ref = [scalar_oracle(vref,qref,256,alpha=a,kernel=kernel) for a in ((1,0),(0,1))]
            if kernel == 'cubic':
                coarse = [scalar_oracle(vref,qref,128,alpha=a,kernel=kernel)
                          for a in ((1,0),(0,1))]
                if label.startswith('exterior'):
                    first_nonzero = 1 if label == 'exterior_wall' else 0
                    np.testing.assert_allclose(coarse[first_nonzero:],ref[first_nonzero:],
                                               rtol=1e-11,atol=0.)
                else:
                    np.testing.assert_allclose(coarse,ref,rtol=1e-11,atol=1e-14)
            for winding in (tri,tri[::-1]):
                vertices.append(winding)
                queries.append(q)
                supports.append(h)
                expected.append(ref)
                labels.append(label)
    real = getattr(wp,precision)
    vec = wp.vec2 if precision=='float32' else wp.vec2d
    out = wp.empty(len(expected),dtype=vec,device=device)
    wp.launch(first_pair(precision,kernel),len(expected),
              inputs=[wp.array(np.array(vertices),dtype=vec,device=device),
                      wp.array(np.array(queries),dtype=vec,device=device),
                      wp.array(supports,dtype=real,device=device),out],device=device)
    for label,got,ref in zip(labels,out.numpy().astype(float),expected):
        np.testing.assert_allclose(got,ref,rtol=budget,atol=budget)
        if label.startswith('exterior'):
            # The x moment of the symmetric horizontal wall vanishes exactly.
            if label=='exterior_wall':
                assert got[0]==0
                np.testing.assert_allclose(got[1],ref[1],rtol=budget,atol=0)
            else:
                np.testing.assert_allclose(got,ref,rtol=budget,atol=0)
