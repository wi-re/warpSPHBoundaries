"""Requested shifting contractions on canonical FluxBridge walls."""
from .wallTerms import _wall

def wallShiftRaw(wall, state, config, schemeConfig, R, volumeWeighted=False):
    return _wall(wall).shift(state, R, volumeWeighted)

def wallUChar(wall, state, *, fluid=None):
    return _wall(wall).characteristic(state, fluid=fluid)

def wallConcentrationGradient(wall, state, schemeConfig):
    _wall(wall)
    raise NotImplementedError('Implicit shifting concentration assembly is not connected to FluxBridge')
