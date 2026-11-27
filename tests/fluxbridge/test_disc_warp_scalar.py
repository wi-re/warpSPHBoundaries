"""Warp C2 disc primitive against independent volume and high-precision arc controls."""
import mpmath as mp
import numpy as np
import pytest
import warp as wp

from test_disc_scalar_derivation import CASES, circle_mass
from test_resident_search import DEVICES, TYPES
from warpSPHBoundaries.fluxbridge._disc_scalar import mass_function


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
def test_warp_disc_scalar(device, precision, budget):
    real = getattr(wp, precision)
    dtype = getattr(np, precision)
    mass = mass_function(precision)
    @wp.kernel(module='unique', enable_backward=False)
    def evaluate(radius:wp.array(dtype=real), distance:wp.array(dtype=real), out:wp.array(dtype=real)):
        i = wp.tid()
        out[i] = mass(radius[i], distance[i])
    cases = [(dtype(c['radius']),dtype(c['radius'])+dtype(c['distance']),float(c['invariants'][0])) for c in CASES]
    with mp.workdps(60):
        for r in (.125,.25,.5,.75,1.,1.5,2.,4.,8.,16.):
            for offset in (-.875,-.5,-.2,-.05,0.,.05,.2,.5,.875):
                d = dtype(r)+dtype(offset)
                if d >= 0:
                    cases.append((r,d,float(circle_mass(mp.mpf(r),mp.mpf(float(d))-r))))
    r,d,truth = np.array(cases).T
    radii = wp.array(r,dtype=real,device=device)
    distances = wp.array(d,dtype=real,device=device)
    out = wp.empty_like(radii)
    wp.launch(evaluate, len(cases), inputs=[radii,distances,out], device=device)
    actual = out.numpy().astype(float)
    error = abs(actual-truth)/(1+abs(truth))
    assert error.max() <= budget, (cases[error.argmax()],actual[error.argmax()],error.max())


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('precision,budget', TYPES)
def test_disc_positive_cap_at_support(device, precision, budget):
    """Check mass relative to the overlap for both recurrence directions and full arcs."""
    real = getattr(wp, precision)
    dtype = getattr(np, precision)
    mass = mass_function(precision)

    @wp.kernel(module='unique', enable_backward=False)
    def evaluate(radius:wp.array(dtype=real), distance:wp.array(dtype=real), out:wp.array(dtype=real)):
        i = wp.tid()
        out[i] = mass(radius[i], distance[i])

    cases = [(radius, dtype(radius)+dtype(offset)) for radius in (.125,.25,.5,.75,1.,1.5,2.,4.,8.,16.)
             for offset in (-1.,-.995,-.99,-.975,-.95,-.9,-.875,-.5,-.2,-.05,0.,
                            .05,.2,.5,.75,.875,.9,.925,.95,.975,.99,.995,1.)
             if dtype(radius)+dtype(offset) >= 0]
    # Whole solid arcs, the crossover of the two recurrences, and coincident centres.
    if precision=='float32':
        cases.extend((r,dtype(r)+dtype(off)) for r in (.125,.25,.5,2.,16.)
                     for off in (.365,.37,.375,.405,.495,.5,.505,.65,.745,.87))
        cases.extend(((.517838597,.519845664),(.482944936,.527292013),
                      (.434845060,.536556721),(.420448214,.614198208),
                      (.420448214,.725448251),(.125,.445),
                      (.632478058,.931509614),(.666609585,.976551592)))
    cases += [(r,d) for r,d in ((.94,0.),(.025,.925),(.0625,.9375),(.125,1.),
                               (1.,.125),(.9375,.0625),(1.01,.1))]
    radii, distances = np.asarray(cases, dtype=dtype).T
    r = wp.array(radii.copy(), dtype=real, device=device)
    d = wp.array(distances.copy(), dtype=real, device=device)
    out = wp.empty_like(r)
    wp.launch(evaluate, len(cases), inputs=[r,d,out], device=device)
    actual = out.numpy().astype(float)
    with mp.workdps(75):
        truth = np.array([float(circle_mass(mp.mpf(float(a)),mp.mpf(float(b))-float(a)))
                          for a,b in zip(radii,distances)])
    assert np.all((actual >= 0) & (actual <= 1))
    scaled = abs(actual-truth)/(1+abs(truth))
    assert max(scaled) <= budget
    gap = distances - radii
    exterior = gap >= dtype(0)
    np.testing.assert_allclose(actual[exterior],truth[exterior],rtol=budget,atol=0.)
