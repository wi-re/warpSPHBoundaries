"""Finite canonical ACSPH step domain; unsupported models reject explicitly."""
from ...enumTypes import PressureForceScheme,PressureSmoothingScheme


def validate(scheme):
    ap=scheme.acParams
    ap.validate()
    errors=[]
    from ...configurations.moduleConfigurations.surfaceDetection import SurfaceDetectionScheme,NormalSource
    surface=scheme.surfaceDetectionConfig
    if surface.active and (surface.scheme!=SurfaceDetectionScheme.Barecasco or surface.normalSource!=NormalSource.LambdaGrad):
        errors.append('Barecasco detection with LambdaGrad normals')
    if not isinstance(scheme.pressureForceTerm,PressureForceScheme):errors.append('a registered pressure selector')
    if scheme.pressureForceTerm==PressureForceScheme.i:
        errors.append('a standalone pressure model: i is the query-pressure component and cannot supply an interior pressure gradient')
    if scheme.pressureForceTerm==PressureForceScheme.conservative:
        errors.append('a qualified standalone pressure model: the conservative complete solve hits the iteration cap')
    if ap.cavitationProjection=='wall':
        errors.append('qualified wall-only impact iteration (implicit zero-pressure switch awaits complete contact qualification)')
    if ap.cavitationProjection=='wall' and scheme.pressureForceTerm!=PressureForceScheme.nonConservative:
        raise ValueError("cavitationProjection='wall' requires nonConservative pressure")
    if ap.wallPressureEdgeRelax not in ('off','zero','lambda'):raise ValueError('Unknown wallPressureEdgeRelax')
    if ap.pressureSmoothing != PressureSmoothingScheme.renormalizedBiLaplacian:errors.append('AC-2L smoothing')
    if ap.referenceModel!='none':errors.append('ordinary ACSPH reference model')
    if scheme.shiftProperties.active:
        from ...configurations.moduleConfigurations.shifting import ShiftingScheme,ShiftingProjectionScheme
        shift=scheme.shiftProperties
        if shift.scheme!=ShiftingScheme.michel2022 or shift.projectionScheme!=ShiftingProjectionScheme.michel2022:
            errors.append('external Michel shift and projection')
        if shift.summationDensity:errors.append('constant-density shifting')
    if getattr(scheme,'fluxbridgeLatticeNormalization',False):errors.append('uncalibrated physical volumes')
    if getattr(scheme,'cudaGraph',False):errors.append('whole pseudo-time graph capture disabled')
    if errors:raise NotImplementedError('Canonical ACSPH step requires '+', '.join(errors))
