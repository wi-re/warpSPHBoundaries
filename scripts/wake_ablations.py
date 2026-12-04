"""Eager diagnostic substitutions for the freely decaying sampled wake."""

from dataclasses import replace
from functools import partial
from unittest.mock import patch

import torch
from warpSPHCore import OperationDirection


ABLATIONS = ("wall-pressure", "fluid-pressure", "wall-continuity",
             "continuity", "wall-drag", "density-diffusion", "shifting")


def operator_ablation(term):
    if term in ("wall-pressure", "fluid-pressure"):
        from warpSPH.modules.pressure import surfaceAware

        evaluate = surfaceAware.computePressureSurfaceAwareWarp
        direction = (OperationDirection.FluidToFluid if term == "wall-pressure"
                     else OperationDirection.BoundaryToFluid)

        def pressure_pairs(state, operationProperties, domain, **kwargs):
            if operationProperties.operationMode == OperationDirection.AllToAll:
                operationProperties = replace(operationProperties, operationMode=direction)
            elif term == "wall-pressure" and operationProperties.operationMode == OperationDirection.FluidToBoundary:
                return torch.zeros_like(state.velocities)
            return evaluate(state, operationProperties, domain, **kwargs)

        return patch.object(surfaceAware, "computePressureSurfaceAwareWarp", pressure_pairs)

    if term == "wall-continuity":
        from warpSPH.modules.momentum import inconsistent

        evaluate = inconsistent.warpOperation

        def fluid_pairs(state, properties, **kwargs):
            return evaluate(state, replace(properties, operationMode=OperationDirection.FluidToFluid), **kwargs)

        return patch.object(inconsistent, "warpOperation", fluid_pairs)

    if term == "continuity":
        from warpSPH.schemes.weaklyCompressible import deltaSPH

        def zero_continuity(state, config, scheme, adjacency):
            return torch.zeros_like(state.densities)

        return patch.object(deltaSPH, "computeMomentum", zero_continuity)

    if term == "wall-drag":
        from warpSPH.modules.deltaSPH import stages

        fluid_viscosity = partial(stages.computeVelocityDiffusion, wall=False,
                                  operationMode=OperationDirection.FluidToFluid)
        return patch.object(stages, "computeVelocityDiffusion", fluid_viscosity)

    raise ValueError(f"No operator substitution for {term!r}")
