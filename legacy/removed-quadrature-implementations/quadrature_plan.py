"""Backend-independent polished host Gauss rules."""
from functools import lru_cache
import numpy as np

@lru_cache(None)
def gauss_rule(count):
    """Polish NumPy's rule in extended host precision before fp64 rounding."""
    x, _ = np.polynomial.legendre.leggauss(count)
    x = x.astype(np.longdouble)
    for iteration in range(3):
        p0, p1 = np.ones_like(x), x.copy()
        for k in range(2, count + 1):
            p0, p1 = p1, ((2*k-1)*x*p1-(k-1)*p0)/k
        derivative = count*(x*p1-p0)/(x*x-1) if count > 1 else np.ones_like(x)
        x -= p1/derivative
    p0, p1 = np.ones_like(x), x.copy()
    for k in range(2, count + 1):
        p0, p1 = p1, ((2*k-1)*x*p1-(k-1)*p0)/k
    derivative = count*(x*p1-p0)/(x*x-1) if count > 1 else np.ones_like(x)
    weights = 2/((1-x*x)*derivative*derivative)
    return np.asarray(np.stack([x, weights], axis=-1), dtype=float)
