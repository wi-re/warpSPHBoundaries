"""Taylor–Couette flow between a rotating inner and a fixed outer cylinder.

The case requires a moving inner disc and a fixed outer circular cavity.
"""
from ...runner import Case, RunContext, caseMain, registerCase
from ..common.weaklyCompressible import WEAKLY_COMPRESSIBLE_DEFAULTS, WEAKLY_COMPRESSIBLE_PARAMS

__all__ = ['taylorCouetteCase']


def buildSystem(ctx: RunContext):
    raise NotImplementedError('Taylor–Couette requires moving-disc wall integration in FluxBridge')


taylorCouetteCase = registerCase(Case(
    name='taylorCouette',
    scheme='deltaSPH',
    description='Taylor–Couette flow between a rotating inner and a fixed outer cylinder. '
                'Requires moving-disc wall integration in FluxBridge.',
    buildSystem=buildSystem,
    defaults=dict(
        WEAKLY_COMPRESSIBLE_DEFAULTS,
        caseName='taylorCouette',
        nx=48,                        # particles per unit length
        L=1.0,
        n_h=4.0,
        kernel='Wendland2',
        integrationScheme='rungeKutta2',
        periodic=False,
        tLimit=25.0,
        plotInterval=200,
    ),
    params=dict(
        WEAKLY_COMPRESSIBLE_PARAMS,
        alpha=0.5,
        soundSpeed=10.0,
        targetDt=2e-4,
        W=0.5,
        r1=0.2,
        r2=0.5,
        omega=1.0,
        f=0.0,
        wallBC='noSlip',
        fluidViscosity='morris',
        wallViscosityClosure='noslipMoment',
        complementMoments=True,
        bodyForceAtWall=True,
        shearWave=False,
        fShear=0.0,
        u0=0.05,
        nuReference=None,
        nuPhysical=0.0185,
        wallCut=None,
        shifting=True,
        shiftScheme='michel2022',
        shiftProjection='michel2022',
        wallPressureViscous=False,
    ),
))


if __name__ == '__main__':
    caseMain(taylorCouetteCase)
