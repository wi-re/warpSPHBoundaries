"""Normalized moments from the coefficients of a single Carlson duplication per parity."""
import warp as wp
from warpSPHCore.wp_type_config import scalar_t
from warpSPHBoundaries.fluxbridge.math.elliptic import _DUPLICATION_LIMIT, _duplication_step

# The highest requested power is 13, i.e. r^-1 (r²)^7.
coeffs_t = wp.types.vector(length=8, dtype=scalar_t)


@wp.func
def root_coefficients(value: coeffs_t, degree: int):
    root = coeffs_t()
    root[0] = wp.sqrt(value[0])
    if root[0] > scalar_t(0):
        for n in range(1, degree + 1):
            residual = value[n]
            for j in range(1, n):
                residual -= root[j] * root[n-j]
            root[n] = residual / (scalar_t(2) * root[0])
    # The only zero root is the identically zero first argument at a turning point.
    return root


@wp.func
def carlson_coefficients(x0: scalar_t, y0: scalar_t, z0: scalar_t,
                         vary_y: int, degree: int):
    """Coefficients of RF(x,y,z(1-t)), with y also multiplied by 1-t if requested."""
    x = coeffs_t()
    y = coeffs_t()
    z = coeffs_t()
    x[0] = x0
    y[0] = y0
    z[0] = z0
    z[1] = -z0
    if vary_y:
        y[1] = -y0
    quarter = scalar_t(0.25)
    for step in range(wp.static(_DUPLICATION_LIMIT)):
        a = root_coefficients(x, degree)
        b = root_coefficients(y, degree)
        c = root_coefficients(z, degree)
        next_x, next_y, next_z, unused_root, unused_shifted = _duplication_step(x[0], y[0], z[0])
        x[0] = next_x
        y[0] = next_y
        z[0] = next_z
        for n in range(1, degree + 1):
            shift = scalar_t(0)
            for j in range(n+1):
                shift += a[j]*(b[n-j]+c[n-j]) + b[j]*c[n-j]
            x[n] = quarter*(x[n]+shift)
            y[n] = quarter*(y[n]+shift)
            z[n] = quarter*(z[n]+shift)
    # Carlson's common-mean limit. The linear deviations from the mean sum to zero.
    mean = (x+y+z)/scalar_t(3)
    result = coeffs_t()
    result[0] = scalar_t(1)/wp.sqrt(mean[0])
    # Differentiate 2 mean f' + mean' f = 0, where f = mean^(-1/2).
    for n in range(1, degree + 1):
        total = scalar_t(0)
        for j in range(1, n+1):
            total -= scalar_t(2*n-j)*mean[j]*result[n-j]
        result[n] = total/(scalar_t(2*n)*mean[0])
    return result


@wp.func
def radial_powers(base: coeffs_t, z: scalar_t, complement: scalar_t, degree: int):
    """Integrate (z + complement X)^k from moments of X via the binomial identity."""
    moments = coeffs_t()
    level = base
    moments[0] = base[0]
    for k in range(1, degree+1):
        for j in range(degree+1-k):
            level[j] = z*level[j] + complement*level[j+1]
        moments[k] = level[0]
    return moments
