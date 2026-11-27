"""Analytic continuum dam-release initial data, for simulation diagnostics only.

This initializes pressure, never boundary integrals. The harmonic mixed-boundary
solution has p=0 on the top/right free faces, dp/dx=0 at the left wall and
dp/dy=-rho*g at the bed. The 256-mode expansion is evaluated in the input type
and device. Its convergence must be checked at the actual particle centres;
it is not a runtime integration fallback or an exact discrete SPH equilibrium.
"""
import math
import torch


def dam_release_pressure(positions, lo, width, height, density, gravity, modes=256):
    x, y = positions[:, 0] - lo[0], positions[:, 1] - lo[1]
    pressure = height - y
    for n in range(modes):
        k = (n + .5) * math.pi / height
        # Stable cosh(k*x)/cosh(k*width), including the high modes.
        ratio = (torch.exp(k*(x-width)) + torch.exp(-k*(x+width))) / (1+math.exp(-2*k*width))
        pressure = pressure - 2/(height*k*k)*torch.cos(k*y)*ratio
    return density*gravity*pressure
