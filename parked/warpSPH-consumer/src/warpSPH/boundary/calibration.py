"""Legacy calibration entry points are removed; canonical preparation owns its calibration."""
def calibrateAnalyticLattice(*args, **kwargs):
    raise NotImplementedError('Legacy analytic lattice calibration is removed; configure canonical FluxBridge preparation explicitly')
