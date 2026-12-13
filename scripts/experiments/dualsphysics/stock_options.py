"""Read sampled-wall, viscosity and density-diffusion inputs for a comparison with a stock DualSPHysics deck."""

from typing import NamedTuple


class StockOptions(NamedTuple):
    density: str
    velocity: str
    contact: str
    artificial: bool
    viscosity: float
    wall_factor: float
    diffusion: str
    delta: float

    def configure(self, scheme):
        from warpSPH.enumTypes import DensityDiffusionScheme

        scheme.diffusionParams.densityDiffusionTerm = DensityDiffusionScheme[self.diffusion]
        scheme.diffusionParams.densityDelta = self.delta
        scheme.mdbcDensityScheme = self.density
        scheme.mdbcNoPenShiftMode = self.contact
        scheme.viscoBoundFactor = self.wall_factor
        scheme.diffusionParams.inviscid = self.artificial
        if self.artificial:
            scheme.diffusionParams.inviscidAlpha = self.viscosity
        else:
            scheme.diffusionParams.viscidNu = self.viscosity


def stock_options(xml):
    parameters = {p.get('key'): p.get('value') for p in xml.findall('execution/parameters/parameter')}
    # JSph::LoadConfig uses DBC and artificial viscosity by default.
    boundary = int(parameters.get('Boundary', 1))
    slip = int(parameters.get('SlipMode', 1))
    contact = 'off'
    if boundary == 1:
        density, velocity = 'dualsphysicsDBC', 'constant'
    elif boundary == 2 and slip == 1:
        density, velocity = 'dualsphysicsOriginal', 'constant'
    elif boundary == 2 and slip in (2, 3):
        density, velocity = 'english2025', 'noSlip' if slip == 2 else 'freeSlip'
        no_penetration = parameters.get('NoPenetration', '0').lower()
        if no_penetration not in ('0', '1', 'false', 'true'):
            raise ValueError(f'Invalid DualSPHysics NoPenetration={no_penetration}')
        if no_penetration in ('1', 'true'):
            contact = 'finalize'
    else:
        raise ValueError(f'Unknown DualSPHysics Boundary={boundary}, SlipMode={slip}')
    treatment = int(parameters.get('ViscoTreatment', 1))
    if treatment == 2:
        raise ValueError('The warpSPH DualSPHysics scheme does not implement laminar + SPS viscosity')
    if treatment not in (1, 3):
        raise ValueError(f'Unknown DualSPHysics ViscoTreatment={treatment}')
    modes = {0: 'dualsphysicsNone', 1: 'dualsphysicsDDT1', 2: 'dualsphysicsDDT2', 3: 'dualsphysicsDDT2Full'}
    if 'DeltaSPH' in parameters:
        if 'DensityDT' in parameters:
            raise ValueError('DualSPHysics rejects combined DeltaSPH and DensityDT inputs')
        delta = float(parameters['DeltaSPH'])
        mode = int(delta > 0)
    else:
        mode = int(parameters.get('DensityDT', 0))
        delta = float(parameters.get('DensityDTvalue', .1))
    if mode not in modes:
        raise ValueError(f'Unknown DualSPHysics DensityDT={mode}')
    return StockOptions(density, velocity, contact, treatment == 1, float(parameters['Visco']),
                        float(parameters.get('ViscoBoundFactor', 1.)), modes[mode], delta if mode else 0.)
