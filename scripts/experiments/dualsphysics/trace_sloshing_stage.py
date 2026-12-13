"""Observe the existing delta-SPH stage operators during a short particle replay."""

from contextlib import ExitStack, contextmanager
import json
from unittest.mock import patch


@contextmanager
def record_stages(path, particle):
    from warpSPH.schemes.weaklyCompressible import deltaSPH as solver
    from warpSPH.modules.pressure.wp_surfaceAware import computePressureSurfaceAwareWarp
    from warpSPH.modules.deltaSPH.densityDiffusion import computeScalarFieldDiffusion
    from warpSPH.enumTypes import DensityDiffusionScheme, PressureForceScheme
    from warpSPHCore import OperationDirection, OperationProperties, SupportScheme

    rhs = solver._deltaSPH_rhs
    pressure_force = solver.computePressureForceSurfaceAware
    assemble = solver.assembleUpdate
    rows = []
    stage = {}

    def at_stage(system, dt, config, scheme_config, verbose=False, stageIndex=None):
        stage.clear()
        stage.update(time_s=float(system.t), stage=None if stageIndex is None else int(stageIndex))
        return rhs(system, dt, config, scheme_config, verbose, stageIndex)

    def pressure_terms(state, config, scheme_config, adjacency, **kwargs):
        force = pressure_force(state, config, scheme_config, adjacency, **kwargs)
        selections = [('wall', OperationDirection.BoundaryToFluid, scheme_config.pressureForceTerm),
                      ('fluid', OperationDirection.FluidToFluid, scheme_config.pressureForceTerm)]
        if scheme_config.pressureForceTerm == PressureForceScheme.nonConservative:
            selections.extend([('wall_from_fluid_p', OperationDirection.BoundaryToFluid, PressureForceScheme.i),
                               ('wall_from_wall_p', OperationDirection.BoundaryToFluid, PressureForceScheme.j)])
        for label, direction, term in selections:
            part = computePressureSurfaceAwareWarp(state, OperationProperties(kernel=config.kernel,
                supportMode=SupportScheme.SuperSymmetric, operationMode=direction), config.domain,
                pressureTerm=term, queryPressures=state.pressures,
                querySurfaceMask=state.surfaceIndicators, adjacency=adjacency,
                renormalizationState=kwargs.get('renormalizationState'))
            stage[label+'_pressure_m_s2'] = part[particle].tolist()
        diff = scheme_config.diffusionParams
        if diff.densityDiffusionTerm == DensityDiffusionScheme.dualsphysicsDDT1:
            scale = diff.densityDelta * state.supports[particle] / 2 * scheme_config.fluid.fixedSoundSpeed
            for label, direction in [('fluid', OperationDirection.FluidToFluid), ('wall', OperationDirection.BoundaryToFluid)]:
                part = computeScalarFieldDiffusion(state, config, adjacency, diff.densityDiffusionTerm,
                                                   operationMode=direction)
                stage[label+'_diffusion_kg_m3_s'] = float(scale*part[particle])
        return force

    def observed(state, pressure, forcing, gravity, dissipation, contact, continuity, diffusion):
        update = assemble(state, pressure, forcing, gravity, dissipation, contact, continuity, diffusion)
        row = dict(stage, theta_rad=float(state.bodyPoses[0, 2]), omega_rad_s=float(state.bodyVelocities[0, 2]))
        for name, field in [('position_m', state.positions), ('velocity_m_s', state.velocities),
                            ('pressure_pa', state.pressures), ('density_kg_m3', state.densities),
                            ('pressure_m_s2', pressure), ('viscosity_m_s2', dissipation),
                            ('gravity_m_s2', gravity), ('forcing_m_s2', forcing), ('contact_m_s2', contact),
                            ('continuity_kg_m3_s', continuity), ('diffusion_kg_m3_s', diffusion)]:
            row[name] = field[particle].tolist()
        rows.append(row)
        return update

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(solver, '_deltaSPH_rhs', at_stage))
        hooks.enter_context(patch.object(solver, 'computePressureForceSurfaceAware', pressure_terms))
        hooks.enter_context(patch.object(solver, 'assembleUpdate', observed))
        yield
    if not rows:
        raise RuntimeError('No force stages were observed')
    path.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
