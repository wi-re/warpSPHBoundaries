"""Read-only kinetic work audit for the registered symplectic cylinder wake."""

from dataclasses import replace
import json
from pathlib import Path

import torch
from warpSPH.enumTypes import PressureForceScheme
from warpSPH.modules.pressure import computePressureForceSurfaceAware
from warpSPH.modules.pressure.surfaceAware import antuonoSwitch
from warpSPH.modules.pressure.elementWall import pressureWallAcceleration
from warpSPH.schemes.weaklyCompressible.deltaSPH import _deltaSPH_rhs
from warpSPHCore.math import periodic_difference


class WakeEnergy:
    def __init__(self, output):
        self.output = Path(output)
        self.first_entry_recorded = False
        self.step = 0
        self.stage = None
        self.previous_velocity = None
        self.work = {}
        self.snapshot_steps = {0, 303, 560, 700, 1000, 1400, 1993, 2081, 2400}

    def trace(self, frame, event, result):
        if event == 'return' and result is not None and frame.f_code is _deltaSPH_rhs.__code__:
            self.stage = frame.f_locals

    def local(self, ctx, state):
        domain = ctx.config.domain
        return periodic_difference(state.positions, ctx.scratch['monitorCentre'],
                                   domain.periodic, domain.max - domain.min)

    def accept(self, ctx, system, step, original):
        # The last RHS is k1. Symplectic Euler applies its full kick to
        # the previous accepted velocity, then finalizes and applies the seam BC.
        stage = self.stage
        state = system.state
        pre_seam = state.velocities
        mass = state.masses * (state.kinds == 0)
        midpoint_velocity = (self.previous_velocity + pre_seam) * 0.5
        weight = midpoint_velocity * (mass * ctx.config.dt).unsqueeze(1)
        gap = self.local(ctx, stage['currentState']).norm(dim=1) - ctx.param('obstacleSize')
        exterior = (gap >= 0) & (gap < state.supports) & (mass > 0)
        pressure = (weight * stage['dvdt_pressure']).sum(dim=1)
        viscous = (weight * stage['dvdt_diss']).sum(dim=1)
        wall_pressure = (weight * stage['wallPressure']).sum(dim=1) if stage['wallPressure'] is not None else torch.zeros_like(pressure)
        wall_viscous = (weight * stage['wallViscosity']).sum(dim=1) if stage['wallViscosity'] is not None else torch.zeros_like(viscous)
        kick = (midpoint_velocity * (pre_seam - self.previous_velocity)).sum(dim=1) * mass
        self.work = {
            'pair_pressure': (pressure - wall_pressure).sum(),
            'pair_viscosity': (viscous - wall_viscous).sum(),
            'wall_pressure': wall_pressure.sum(),
            'wall_viscosity': wall_viscous.sum(),
            'wall_pressure_exterior': (wall_pressure * exterior).sum(),
            'wall_viscosity_exterior': (wall_viscous * exterior).sum(),
            'wall_viscosity_exterior_positive': (wall_viscous.clamp_min(0) * exterior).sum(),
            'work_residual': (kick - (pressure + viscous)).sum(),
        }
        # Freeze the midpoint stencil and isolate the response to the local
        # constant part of the pressure. Audit both sides of the same sum.
        midpoint = stage['currentState']
        scheme = ctx.schemeConfig
        if scheme.pressureForceTerm != PressureForceScheme.Antuono or scheme.pressureForceRenormalized:
            raise ValueError('The wake work decomposition requires the unrenormalized Antuono force')
        unit = replace(midpoint, pressures=torch.ones_like(midpoint.pressures))
        unit_pair = computePressureForceSurfaceAware(unit, ctx.config, scheme, stage['adjacency'])
        p = midpoint.pressures
        surface = midpoint.surfaceIndicators
        if surface is None:
            surface = torch.zeros_like(midpoint.kinds)
        scale = torch.where(antuonoSwitch(p, surface) > 0, p, 0).unsqueeze(1)
        pair_constant = (weight * scale * unit_pair).sum(dim=1)
        self.work['pair_constant_pressure'] = pair_constant.sum()
        if stage['wallPressure'] is not None:
            unit_wall = pressureWallAcceleration(stage['boundary'], unit, ctx.config, scheme,
                                                 torch.zeros_like(midpoint.positions))
            wall_constant = (weight * scale * unit_wall).sum(dim=1)
            self.work['wall_constant_pressure'] = wall_constant.sum()
            self.work['wall_contact_increment'] = (wall_pressure - wall_constant).sum()
            self.work['constant_pressure_exterior'] = ((pair_constant + wall_constant) * exterior).sum()
            self.work['wall_contact_increment_exterior'] = ((wall_pressure - wall_constant) * exterior).sum()
        vmax = pre_seam.square().sum(dim=1).masked_fill(mass == 0, -torch.inf).argmax()
        at_peak = torch.stack((gap / ctx.config.dx, pressure - wall_pressure, viscous - wall_viscous,
                               wall_pressure, wall_viscous), dim=1).index_select(0, vmax.reshape(1))[0]
        self.work.update(zip(('fastest_midpoint_gap_dx', 'fastest_pair_pressure', 'fastest_pair_viscosity',
                             'fastest_wall_pressure', 'fastest_wall_viscosity'), at_peak.unbind(), strict=True))

        speed2 = pre_seam.square().sum(dim=1)
        original(ctx, system, step)
        self.work['seam_reset'] = (mass * 0.5 * (state.velocities.square().sum(dim=1) - speed2)).sum()
        self.step = step

    def observe(self, ctx, system, local, gap, fluid, inside):
        state = system.state
        speed2 = state.velocities.square().sum(dim=1)
        energy = .5 * state.masses * speed2
        exterior = fluid & (gap >= 0) & (gap < state.supports)
        q_minus_1 = state.densities.double() / ctx.schemeConfig.fluid.restDensity - 1
        assert ctx.schemeConfig.fluid.eosType.name == 'isoThermal'
        compression = ctx.schemeConfig.fluid.fixedSoundSpeed**2 * (torch.log1p(q_minus_1) - q_minus_1 / (1 + q_minus_1))
        readings = {
            'kinetic_energy': (energy * fluid).sum(),
            'compression_energy': (state.masses * compression * fluid).sum(),
            'exterior_band_energy': (energy * exterior).sum(),
            'exterior_band_mass': (state.masses * exterior).sum(),
            'exterior_fast_count': (exterior & (speed2 > (3 * ctx.param('U_target'))**2)).sum(),
            'fast_count': (fluid & (speed2 > (3 * ctx.param('U_target'))**2)).sum(),
            **self.work,
        }
        if self.step in self.snapshot_steps:
            diameter = 2 * ctx.param('obstacleSize')
            x = local / diameter
            keep = fluid & (x[:, 0] > -1.2) & (x[:, 0] < 3) & (x[:, 1].abs() < 1.5)
            torch.save(dict(position=x[keep].cpu(), velocity=state.velocities[keep].cpu(),
                            time=ctx.readTime(system)), self.output / f'energy-frame-{self.step:04d}.pt')
        if inside and not self.first_entry_recorded and self.stage is not None and self.stage['wallPressure'] is not None:
            selected = fluid & (gap < 0)
            stage = self.stage
            midpoint = stage['currentState']
            radial = self.local(ctx, midpoint)[selected]
            normal = torch.nn.functional.normalize(radial, dim=1)

            def outward(vector):
                return (normal * vector[selected]).sum(dim=1).tolist()

            before_shift = local[selected]
            if system.elementWallShift is not None:
                before_shift = before_shift - system.elementWallShift[selected]
            radius = ctx.param('obstacleSize')
            entry = dict(step=self.step, uids=state.UIDs[selected].tolist(),
                         midpoint_gap_dx=((radial.norm(dim=1) - radius) / ctx.config.dx).tolist(),
                         pre_shift_gap_dx=((before_shift.norm(dim=1) - radius) / ctx.config.dx).tolist(),
                         accepted_gap_dx=(gap[selected] / ctx.config.dx).tolist(),
                         pressure=midpoint.pressures[selected].tolist(),
                         midpoint_outward_speed=outward(midpoint.velocities),
                         accepted_outward_speed=outward(state.velocities),
                         wall_pressure_acceleration=outward(stage['wallPressure']),
                         pair_pressure_acceleration=outward(stage['dvdt_pressure'] - stage['wallPressure']),
                         viscous_acceleration=outward(stage['dvdt_diss']),
                         wall_continuity=stage['wallRate'][selected].tolist(),
                         pair_continuity=(stage['drhodt'] - stage['wallRate'])[selected].tolist(),
                         density_diffusion=stage['drhodt_diss'][selected].tolist())
            (self.output / 'first-entry.json').write_text(json.dumps(entry, indent=2))
            self.first_entry_recorded = True
        self.stage = None
        self.previous_velocity = state.velocities
        return dict(zip(readings, torch.stack(tuple(readings.values())).tolist(), strict=True))
