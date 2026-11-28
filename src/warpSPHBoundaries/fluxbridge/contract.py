"""Versioned, solver-independent Cartesian kernel-integral requests."""
from dataclasses import dataclass
from numbers import Integral

CONTRACT_VERSION = 1
KERNELS = ("w2", "w4", "w6", "cubic")
MAX_DEGREE = 9


@dataclass(frozen=True)
class Request:
    alpha: tuple
    derivative: tuple = ()
    profile: str = "kernel"

    def __post_init__(self):
        if not isinstance(self.alpha,(tuple,list)) or not isinstance(self.derivative,(tuple,list)):
            raise ValueError('request powers/derivative axes must be static Python tuples or lists of integers')
        object.__setattr__(self, "alpha", tuple(self.alpha))
        object.__setattr__(self, "derivative", tuple(self.derivative))
        d = len(self.alpha)
        if d not in (2, 3) or any(not isinstance(a, Integral) or a < 0 for a in self.alpha):
            raise ValueError("alpha must contain two or three nonnegative integers")
        if sum(self.alpha) > MAX_DEGREE:
            raise ValueError("polynomial degree exceeds nine")
        if len(self.derivative) > 2 or any(not isinstance(j, Integral) or j not in range(d) for j in self.derivative):
            raise ValueError("kernel derivatives must have order 0..2 and valid axes")
        if self.profile not in ("kernel", "cone", "kernel_power5", "support", "viscosity_alpha", "viscosity_morris"):
            raise ValueError("unsupported analytic profile")
        if self.profile == "viscosity_alpha" and (d != 2 or self.derivative or not 2 <= sum(self.alpha) <= 4):
            raise ValueError("alpha viscosity requires 2D moments of degree 2..4 without kernel derivatives")
        if self.profile == "viscosity_morris" and (d != 2 or self.derivative or sum(self.alpha)>2):
            raise ValueError("Morris viscosity requires 2D moments of degree 0..2 without kernel derivatives")
        if self.profile == "cone" and d != 2:
            raise ValueError("normalized cover cone is a 2D profile")

    @property
    def scale(self):
        extra = len(self.alpha) if self.profile == "support" else -4*len(self.alpha) if self.profile == "kernel_power5" else -4 if self.profile == "viscosity_alpha" else -2 if self.profile == "viscosity_morris" else 0
        return sum(self.alpha)-len(self.derivative)+extra


RIGID_GRADIENT_REQUESTS = tuple(Request((0,0),(axis,)) for axis in range(2)) + tuple(
    Request(power,(axis,)) for power in ((1,0),(0,1)) for axis in range(2))
RIGID_MORRIS_REQUESTS = (Request((0,0)),) + tuple(
    Request(power,profile='viscosity_morris') for power in ((1,0),(0,1),(2,0),(1,1),(0,2)))


def monomials(dimension, degree):
    if not isinstance(dimension,Integral) or dimension not in (2, 3) or not isinstance(degree, Integral) or degree not in range(10):
        raise ValueError("dimension must be 2 or 3 and degree 0..9")
    def lattice(d, n):
        if d == 1:
            return [(n,)]
        return [(i,)+b for i in range(n, -1, -1) for b in lattice(d-1, n-i)]
    return tuple(a for n in range(degree+1) for a in lattice(dimension, n))


def baseline(dimension):
    """Stored baseline moments, first gradient moments, plus symmetric Hessian."""
    z = (0,)*dimension
    return tuple(Request(a) for a in monomials(dimension, 2)) + tuple(
        Request(a, (j,)) for a in monomials(dimension, 1) for j in range(dimension)) + tuple(
        Request(z, (i,j)) for i in range(dimension) for j in range(i, dimension))
