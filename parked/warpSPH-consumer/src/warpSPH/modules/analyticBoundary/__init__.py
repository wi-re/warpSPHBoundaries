"""Canonical Warp analytic-wall solver hooks, independent of fluid backend selection."""
from .wallTerms import resolveWall, updateWall, wallDensity, wallContinuity, wallPressureAcceleration
from .shifting import wallShiftRaw, wallUChar, wallConcentrationGradient
from .detector import detectFreeSurfaceAnalytic, sym2LamPinv
__all__ = ['resolveWall', 'updateWall', 'wallDensity', 'wallContinuity', 'wallPressureAcceleration',
           'wallShiftRaw', 'wallUChar', 'wallConcentrationGradient',
           'detectFreeSurfaceAnalytic', 'sym2LamPinv']
