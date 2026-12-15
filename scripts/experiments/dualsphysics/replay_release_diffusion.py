"""Replay the Lobovský DBC release from the observe_release_density_diffusion probe.

Pass the generated stock XML and stdout log. Run in the selected warpSPH
installation with warpSPHCore_PRECISION=float32 or float64. Each output
row compares the diffusion rate on all fluid particles at one native stage.
"""
import argparse
import json
import re
import xml.etree.ElementTree as ET

import numpy as np
import torch
import warp as wp
from warpSPHCore import KernelFunctions, ParticleState, get_torch_precision
from warpSPH.configurations.simulationConfig import SimulationConfig
from warpSPH.modules.deltaSPH import computeDensityDiffusion
from warpSPH.modules.dualsphysics.interactions import cpuInteractionRates
from warpSPH.schemes.builder import buildScheme
from warpSPH.utils.domain import buildDomainDescription

from warpSPHCases.dualsphysics import stock_options


def replay(xml, log, device, support_source):
    deck = ET.parse(xml).getroot()
    constants = deck.find('execution/constants')
    options = stock_options(deck)
    if options.density != 'dualsphysicsDBC' or options.diffusion != 'dualsphysicsDDT1':
        raise ValueError('This release comparison requires the DBC mode-1 Lobovský deck.')
    def value(name):
        return float(constants.find(name).get('value'))

    with open(log) as stream:
        header, records = [], []
        for line in stream:
            if line.startswith('DIFF,'):
                records.append(line[5:])
            elif not records:
                header.append(line)
    run = ''.join(header)
    if not all(option in run for option in ('Kernel="Wendland"', 'Shifting="None"', 'PeriodicActive="None"')):
        raise ValueError('The release replay expects the unshifted nonperiodic Wendland run.')
    sound_speed = float(re.search(r'^Cs0=(\S+)', run, re.MULTILINE).group(1))
    data = np.loadtxt(records, delimiter=',', ndmin=2)
    dtype = get_torch_precision()
    def tensor(values):
        return torch.as_tensor(values, device=device, dtype=dtype)

    scheme = buildScheme('DualSPHysics')
    sc = scheme.SimulationConfig()
    options.configure(sc)
    sc.fluid.fixedSoundSpeed = tensor(sound_speed)
    sc.fluid.restDensity = value('rhop0')
    sc.fluid.polytropicExponent = value('gamma')
    support = 2 * value('h')
    if support_source == 'stock':
        support = float(np.float32(support))
    domain = buildDomainDescription(2., 2, False, device, dtype)
    domain.min = tensor(data[:, 3:5].min(axis=0) - support)
    domain.max = tensor(data[:, 3:5].max(axis=0) + support)
    cfg = SimulationConfig(device=device, dtype=dtype, dim=2, kernel=KernelFunctions.Wendland2,
                           integrationScheme=scheme.integrationMethod, domain=domain)
    sc.validate(cfg)
    for stage in (0, 1):
        rows = data[data[:, 0] == stage]
        rows = rows[np.argsort(rows[:, 2])]
        if not len(rows) or len(np.unique(rows[:, 2])) != len(rows):
            raise ValueError(f'Missing stage or duplicate particle IDs in stage {stage}')
        wall = rows[:, 1] == 1
        # Stock stores positions in double and all recorded force input fields in float.
        fields = rows[:, 5:].astype(np.float32)
        state = ParticleState(positions=tensor(rows[:, 3:5]),
                              supports=tensor(np.full(len(rows), support)),
                              masses=tensor(np.where(wall, value('massbound'), value('massfluid'))),
                              densities=tensor(fields[:, 0]),
                              kinds=torch.as_tensor(wall, device=device, dtype=torch.int32))
        state.pressures = tensor(fields[:, 2])
        state.velocities = tensor(fields[:, 3:5])
        state.surfaceIndicators = torch.zeros(len(rows), device=device, dtype=torch.int32)
        pairs = computeDensityDiffusion(state, cfg, sc, None, None, None)
        applied = cpuInteractionRates(state, cfg, sc, None)[3]
        reference = fields[~wall, 1].astype(np.float64)
        def rms(values):
            return float(np.sqrt(np.mean(np.square(values))))
        computed = applied.detach().cpu().double().numpy()[~wall]
        yield dict(stage=('predictor', 'corrector')[stage], fluid_particles=len(reference),
                   stock_rms=rms(reference), pair_only_error_rms=rms(pairs.detach().cpu().double().numpy()[~wall] - reference),
                   applied_error_rms=rms(computed - reference), stock_zero=int((reference == 0).sum()),
                   extra_zero=int(((reference != 0) & (computed == 0)).sum()),
                   missing_zero=int(((reference == 0) & (computed != 0)).sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('xml')
    parser.add_argument('log')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--support-source', choices=('stock', 'xml'), default='stock',
                        help='Use the stock stored single-precision support or the XML value.')
    args = parser.parse_args()
    wp.init()
    print(json.dumps(list(replay(args.xml, args.log, torch.device(args.device), args.support_source)), indent=2))
