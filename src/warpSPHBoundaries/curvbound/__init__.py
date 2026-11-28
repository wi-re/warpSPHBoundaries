"""Kernel shape table (exact rational Wendland/cubic profiles).

Merged with edge.kernels in PLAN.md step 2.
"""
from .kernels import KERNELS, Kernel, kernel

__all__ = ["KERNELS", "Kernel", "kernel"]
