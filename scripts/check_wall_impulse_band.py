"""Measure sampled-wall impulses and containment in the registered obstacle cases."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from warpSPH.cases import importCase
from warpSPH.cases.common.weaklyCompressible import paramShapeSdf, shapeArgs, shapeSdf
from warpSPH.cases.wallBounded.obstaclePair import obstacleGeometry
from warpSPH.modules.eos.weaklyCompressible import weaklyCompressibleEOS
from warpSPH.modules.liu.wp_mat import computeLiuMatricesWarp
from warpSPH.modules.mdbc.density2025 import computeMdbcDensity
from warpSPH.modules.mdbc.english2025 import computeMdbcDensityEnglish2025
from warpSPH.modules.pressure.wp_surfaceAware import computePressureSurfaceAwareWarp
from warpSPH.runner import RunConfiguration, run
from warpSPHCore import OperationDirection, OperationProperties, SupportScheme
from warpSPHCore.math import periodic_positions
from warpSPHCore.wp_type_config import scalar_t


def measure(variant, steps, device, mode, trace_shift, mdbc_density=None, video_root=None,
            *, single_disc=False, no_shifting=False, target_dt=None, sound_speed=None,
            freestream=False, cylinder_wake=False, trace_density=False, closeup=False,
            freely_decaying=False, ablation=None, pressure_form=None, tait=False, closeup_window=None,
            sun2017=False, symplectic=False, stop_at_crossing=False):
    from warpSPH.enumTypes import EquationOfState, PressureForceScheme
    from warpSPH.modules.momentum import computeMomentum
    from warpSPH.modules.shifting.transport import shiftTransport
    if stop_at_crossing and (not trace_shift or target_dt is None):
        raise ValueError('Stopping at a crossing requires crossing tracing and a fixed step')
    from warpSPH.schemes.weaklyCompressible.deltaSPH import _deltaSPH_rhs

    pair = importCase("obstaclePair")
    case_overrides = {}
    if cylinder_wake:
        case = importCase("cylinderWake")
        params = dict(case.params)
        single_disc = freestream = True
        if sun2017:
            case_overrides["scheme"] = "sun2017DeltaSPH"
            if symplectic:
                case_overrides["integrationScheme"] = "symplecticEuler"
    elif single_disc:
        case = importCase("movingObstacle")
        params = dict(case.params)
        # Keep the lower obstacle of circleBox at its original site.
        length = pair.defaults["L"]
        radius = length / 8
        params.update(obstacleShape="circle", obstacleSize=radius,
                      obstacleOffset=[0., -radius - 3 * length / 128], obstacleOmega=0.)
        if freestream:
            params["flowDrive"] = "freestream"
        case_overrides["integrationScheme"] = pair.defaults["integrationScheme"]
    else:
        case = pair
        params = RunConfiguration(case=pair.name, variant=variant).resolve(pair).params
    if target_dt is not None:
        params = dict(params, targetDt=target_dt, soundSpeed=sound_speed)
    if closeup:
        from plot_wake_closeup import wake_closeup

        setup_plot, update_plot = wake_closeup(closeup_window)
        case = replace(case, setupPlot=setup_plot, updatePlot=update_plot)
        case_overrides["plotInterval"] = 1 if closeup_window is not None else 20
    history, corrections, sdfs = [], [], []
    density_history = []
    initial_volume = None
    initial_energy = None
    crossings = {}
    before_shift = None
    stages = []
    pressure_clone = None
    ghost_fit = None

    def trace(frame, event, values):
        nonlocal before_shift, pressure_clone, ghost_fit
        if event != "return" or values is None:
            return
        if (trace_shift and frame.f_code is computeLiuMatricesWarp.__code__
                and frame.f_back.f_code is computeMdbcDensityEnglish2025.__code__):
            _, rhs, matrix, _ = values
            ghost_fit = rhs, matrix, frame.f_locals["referenceQuantities"]
        elif trace_shift and frame.f_code is computeMdbcDensityEnglish2025.__code__:
            fields = frame.f_locals
            pressure_clone = (fields["P_g"], fields["P_b"], fields["nNbFluid"],
                              fields["ghostRows"], ghost_fit)
            ghost_fit = None
        elif frame.f_code is _deltaSPH_rhs.__code__ and (trace_shift or len(history) % 50 == 0):
            args = frame.f_locals
            stages.append((args["currentState"], args["adjacency"], args["dvdt_pressure"],
                           args["dvdt_diss"], args["dvdt_forcing"], args["densityPerturbation"],
                           pressure_clone, args["drhodt"], args["drhodt_diss"]))
            pressure_clone = None
        elif trace_shift and frame.f_code is shiftTransport.__code__:
            before_shift = frame.f_locals["self"].state.positions.detach().clone()

    def acceleration_at_crossing(ctx, rows, normals):
        scheme, config = ctx.schemeConfig, ctx.config
        properties = OperationProperties(kernel=config.kernel, supportMode=SupportScheme.SuperSymmetric,
                                         operationMode=OperationDirection.BoundaryToFluid)
        result = []
        rho0, c0 = scheme.fluid.restDensity, scheme.fluid.fixedSoundSpeed
        linear_eos = scheme.fluid.eosType == EquationOfState.isoThermal
        for state, adjacency, pressure, viscosity, forcing, perturbation, clone, continuity, diffusion in stages:
            def pressure_acceleration(reference, reference_pressures, *,
                                      direction=OperationDirection.BoundaryToFluid,
                                      form=scheme.pressureForceTerm, query_pressures=state.pressures):
                return computePressureSurfaceAwareWarp(
                    state, replace(properties, operationMode=direction), config.domain, pressureTerm=form,
                    queryPressures=query_pressures, querySurfaceMask=state.surfaceIndicators,
                    adjacency=adjacency, referenceParticles=reference, referencePressures=reference_pressures,
                )

            wall = pressure_acceleration(state, state.pressures)
            # Change only the reference volume in a fresh evaluation of this
            # frozen stage. The pair pressure, query density and geometry are
            # the same as in the baseline.
            reference = replace(state, densities=torch.where(state.kinds == 1, rho0, state.densities))
            wall_at_rest = pressure_acceleration(reference, state.pressures)
            linear_wall_fit = linear_eos and clone is not None
            if linear_wall_fit:
                eq8_densities = state.densities.clone()
                eq8_pressures = state.pressures.clone()
            wall_candidates = []
            for row in rows.tolist():
                first, count = int(adjacency.edgeOffsets[row]), int(adjacency.numNeighbors[row])
                neighbors = adjacency.paddedJ[first:first + count].long()
                neighbors = neighbors[state.kinds[neighbors] == 1]
                rho = state.densities[neighbors].double()
                p = state.pressures[neighbors].double()
                detail = dict(row=row, neighbor_rows=neighbors.tolist(), densities=rho.tolist(),
                              pressures=p.tolist(), at_rest_count=int((rho == rho0).sum()))
                if linear_wall_fit:
                    ghost = state.ghostIndices[neighbors].long()
                    ghost_pressure, wall_pressure, count, ghost_rows, (rhs, matrix, field) = clone
                    detail.update(ghost_pressures=ghost_pressure[ghost].tolist(),
                                  mdbc_wall_pressures=wall_pressure[ghost].tolist(),
                                  ghost_fluid_counts=count[ghost].tolist())
                    # The runtime already gathers this Eq. (8) system for its
                    # neighbour count. Evaluate the corrected ghost value on
                    # those recorded matrices. The trajectory is stock.
                    ids = torch.searchsorted(ghost_rows, ghost)
                    assert torch.equal(ghost_rows[ids], ghost)
                    local = matrix[ids]
                    inverse, info = torch.linalg.inv_ex(local)
                    scaled_condition = (config.dx**2 * torch.linalg.matrix_norm(local, ord=float("inf"))
                                        * torch.linalg.matrix_norm(inverse, ord=float("inf")))
                    accepted = (info == 0) & (scaled_condition <= 50)
                    fluid = state.kinds == 0
                    centered_rhs = rhs[ids]
                    if torch.equal(field[fluid], state.densities[fluid]):
                        # Older runs assembled the uncentred density system.
                        centered_rhs = centered_rhs - rho0 * local[:, :, 0]
                    else:
                        torch.testing.assert_close(field[fluid], state.densities[fluid] - rho0,
                                                   rtol=0, atol=0)
                    matrix_pressure = c0**2 * (inverse[:, 0] * centered_rhs).sum(1)
                    # Eq. (8) falls back to Shepard for poorly conditioned rows.
                    eq8_pressure = torch.where(accepted, matrix_pressure, ghost_pressure[ghost])
                    detail.update(eq8_scaled_condition=scaled_condition.tolist(),
                                  eq8_matrix_fit=accepted.tolist(), eq8_ghost_pressure=eq8_pressure.tolist(),
                                  eq8_kernel_sum=local[:, 0, 0].tolist(),
                                  eq8_determinant=torch.linalg.det(local).tolist())
                    increment = eq8_pressure - ghost_pressure[ghost]
                    eq8_densities[neighbors] = state.densities[neighbors] + increment / c0**2
                    eq8_pressures[neighbors] = state.pressures[neighbors] + increment
                if perturbation is not None:
                    mdbc_delta = perturbation[neighbors].double()
                    detail.update(mdbc_density_perturbations=mdbc_delta.tolist(),
                                  density_minus_mdbc_inverse=(rho - rho0 - mdbc_delta).tolist())
                if linear_eos:
                    inverse = (p - scheme.fluid.backgroundPressure) / c0**2
                    detail["density_minus_pressure_inverse"] = (rho - rho0 - inverse).tolist()
                wall_candidates.append(detail)
            stage = dict(pressure=(pressure[rows] * normals).sum(1).tolist(),
                         sampled_wall_pressure=(wall[rows] * normals).sum(1).tolist(),
                         sampled_wall_pressure_at_rest_density=(wall_at_rest[rows] * normals).sum(1).tolist(),
                         viscosity=(viscosity[rows] * normals).sum(1).tolist(),
                         forcing=(forcing[rows] * normals).sum(1).tolist(),
                         velocities=state.velocities[rows].tolist(),
                         continuity_rate=continuity[rows].tolist(), density_diffusion_rate=diffusion[rows].tolist(),
                         density=state.densities[rows].tolist(), wall_candidates=wall_candidates)
            if freely_decaying and ablation is None:
                from warpSPHCore.math import periodic_difference

                def full_pressure(field, form):
                    return pressure_acceleration(state, field, direction=OperationDirection.AllToAll,
                                                 form=form, query_pressures=field)

                def outward(acceleration):
                    return (acceleration[rows] * normals).sum(dim=1).tolist()

                difference = PressureForceScheme.conservative  # p_j - p_i
                sum_form = PressureForceScheme.nonConservative  # p_j + p_i
                unit = torch.ones_like(state.pressures)
                domain = config.domain
                affine_response = []
                for row, normal in zip(rows, normals):
                    offsets = periodic_difference(state.positions, state.positions[row], domain.periodic,
                                                  domain.max - domain.min)
                    field = (offsets * normal).sum(dim=1)
                    gradient = -state.densities[row] * full_pressure(field, difference)[row]
                    magnitude_normal = (gradient * normal).sum()
                    magnitude_tangent = (gradient - magnitude_normal * normal).norm()
                    affine_response.append(dict(normal=float(magnitude_normal), tangent=float(magnitude_tangent)))
                rigid_velocity = torch.where((state.kinds == 1).unsqueeze(1), 0., state.velocities)
                rigid_continuity = computeMomentum(replace(state, velocities=rigid_velocity), config, scheme, adjacency)
                stage["pressure_stencil"] = dict(
                    query_pressure=state.pressures[rows].tolist(),
                    fluid_pressure=outward(pressure - wall),
                    difference_pressure=outward(full_pressure(state.pressures, difference)),
                    sum_pressure=outward(full_pressure(state.pressures, sum_form)),
                    constant_difference_pressure=outward(full_pressure(unit, difference)),
                    constant_sum_pressure=outward(full_pressure(unit, sum_form)),
                    unit_affine_gradient=affine_response,
                    rigid_wall_continuity_rate=rigid_continuity[rows].tolist(),
                )
            if linear_wall_fit:
                corrected = replace(state, densities=eq8_densities)
                wall_eq8 = pressure_acceleration(corrected, eq8_pressures)
                stage["sampled_wall_pressure_eq8"] = (wall_eq8[rows] * normals).sum(1).tolist()
                ramped_density = computeMdbcDensity(state, config, scheme, adjacency)
                ramped = replace(state, densities=ramped_density)
                ramped_pressure = weaklyCompressibleEOS(ramped, scheme)
                wall_ramped = pressure_acceleration(ramped, ramped_pressure)
                stage["sampled_wall_pressure_ramped_mdbc"] = (wall_ramped[rows] * normals).sum(1).tolist()
                if single_disc and not freestream:
                    wall_rows = state.sampledWallRows.rows
                    # The case's stage drive is uniform on the fluid. Evaluate
                    # its pressure-clone contribution on this frozen state.
                    increment = rho0 * (state.ghostOffsets[wall_rows] * forcing[rows[0]]).sum(dim=1)
                    reference_pressure = state.pressures.clone()
                    reference_pressure[wall_rows] += increment
                    reference_density = state.densities.clone()
                    reference_density[wall_rows] += increment / c0**2
                    driven_wall = pressure_acceleration(replace(state, densities=reference_density), reference_pressure)
                    stage["sampled_wall_pressure_with_drive"] = (driven_wall[rows] * normals).sum(1).tolist()
            result.append(stage)
        return result

    def initialize(ctx, system):
        nonlocal initial_volume, initial_energy
        case.initialConditions(ctx, system)
        if single_disc:
            body, = system.state.rigidBodies
            assert body.discretization is None
            if freestream:
                assert body.kind.name == "noSlip"
            sdfs.append(paramShapeSdf(ctx))
        ctx.schemeConfig.mdbcNoPenShiftMode = mode
        if freely_decaying:
            ctx.schemeConfig.boundaryConditions = []
        if no_shifting or ablation == "shifting":
            ctx.schemeConfig.shiftProperties.active = False
        if ablation == "density-diffusion":
            ctx.schemeConfig.diffusionParams.densityDelta = 0.
        if pressure_form is not None:
            ctx.schemeConfig.pressureForceTerm = (PressureForceScheme.nonConservative if pressure_form == "sum"
                                                 else PressureForceScheme.conservative)
        if tait:
            ctx.schemeConfig.fluid.eosType = EquationOfState.stiffTait
        if mdbc_density is not None:
            ctx.schemeConfig.mdbcDensityScheme = mdbc_density
        if trace_density or freely_decaying:
            state = system.state
            fluid = state.kinds == 0
            initial_volume = (state.masses[fluid] / state.densities[fluid]).double().sum()
            if freely_decaying:
                initial_energy = 0.5 * (state.masses[fluid] * state.velocities[fluid].square().sum(dim=1)).double().sum()

    def record_density(ctx, accepted):
        state, adjacency, _, _, _, _, _, continuity, diffusion = stages[-1]
        config, scheme = ctx.config, ctx.schemeConfig
        domain = config.domain
        positions = periodic_positions(state.positions, domain.periodic, domain.min, domain.max)
        fluid = state.kinds == 0
        seam = (fluid & (scheme.boundaryConditions[0].sdf(positions)[0] < 0)
                if scheme.boundaryConditions else torch.zeros_like(fluid))
        with torch.enable_grad():
            wall = fluid & (sdfs[0](positions)[0] < state.supports)
        rigid_velocity = torch.where((state.kinds == 1).unsqueeze(1), 0, state.velocities)
        rigid_continuity = (continuity if ablation == "continuity"
                            else computeMomentum(replace(state, velocities=rigid_velocity), config, scheme, adjacency))
        volume_weight = -state.masses / state.densities.square()
        terms = torch.stack((continuity, diffusion, continuity - rigid_continuity)) * volume_weight
        rates = torch.stack([terms[:, rows].double().sum(dim=1) for rows in (wall, seam, fluid & ~(wall | seam))])
        accepted_fluid = accepted.kinds == 0
        volume = (accepted.masses[accepted_fluid] / accepted.densities[accepted_fluid]).double().sum()
        values = torch.cat(((volume / initial_volume).view(1), (rates / initial_volume).flatten()))
        density_history.append((len(history) + 1, values))

    def observe(ctx, system, step):
        if case.postStep is not None:
            case.postStep(ctx, system, step)
        if not sdfs:
            sdfs.extend(shapeSdf(kind, args=shapeArgs(kind, radius), offset=centre)
                        for kind, radius, centre in obstacleGeometry(ctx))
        assert ctx.schemeConfig.mdbcNoPenShiftMode == mode
        if no_shifting:
            assert not ctx.schemeConfig.shiftProperties.active
        state = system.state
        if trace_density and stages and len(history) % 50 == 0:
            record_density(ctx, state)
        dx = ctx.spec.L / ctx.spec.nx
        _, fluid, diagnostic = system.stepDiagnostics.raw
        # This mode updates velocity only. Recover the input velocity from the
        # sampled wall correction to the rounding of the accepted velocity.
        before = state.velocities
        if diagnostic is not None:
            impulse, active = diagnostic
            before = before - impulse
            corrections.append((len(history) + 1,
                                torch.stack((active.any(dim=1).sum(), impulse.norm(dim=1).max()))))
        summaries = []
        with torch.enable_grad():
            for body, sdf in enumerate(sdfs):
                gap, normal = sdf(state.positions)
                near = fluid & (gap < dx / 4)
                inside = fluid & (gap < 0)
                inward = -(normal * before).sum(dim=1)
                summaries.append(torch.stack((
                    gap.masked_fill(~fluid, torch.inf).min() / dx,
                    near.sum(),
                    inward.clamp_min(0).masked_fill(~near, 0).max(),
                    inside.sum(),
                )))
                if trace_shift and body not in crossings and bool(inside.any()):
                    rows = inside.nonzero().flatten()
                    prior_gap, _ = sdf(before_shift[rows])
                    crossings[body] = dict(
                        step=len(history) + 1, rows=rows.tolist(),
                        gaps_before_shift_over_dx=(prior_gap / dx).tolist(),
                        gaps_after_shift_over_dx=(gap[rows] / dx).tolist(),
                        positions_before_shift=before_shift[rows].tolist(),
                        positions_after_shift=state.positions[rows].tolist(),
                        velocities_before_impulse=before[rows].tolist(),
                        outward_acceleration_by_stage=acceleration_at_crossing(ctx, rows, normal[rows]),
                    )
        history.append(torch.stack(summaries))
        stages.clear()
        if stop_at_crossing and crossings:
            ctx.spec.tLimit = float(system.t)

    previous = sys.getprofile()
    if trace_shift or trace_density:
        sys.setprofile(trace)
    start = perf_counter()
    try:
        if ablation in (None, "density-diffusion", "shifting"):
            substitution = nullcontext()
        else:
            from wake_ablations import operator_ablation

            substitution = operator_ablation(ablation)
        with substitution:
            if stop_at_crossing:
                case_overrides.update(tLimit=(steps - 0.5) * target_dt)
            result = run(replace(case, initialConditions=initialize, postStep=observe),
                         params=params, nSteps=None if stop_at_crossing else steps, device=device,
                         precision=scalar_t.__name__, cudaGraph=False, plot=video_root is not None,
                         video=video_root is not None, exportRoot=video_root, plotBackend="vispy",
                         store=False, show=False, progress=True, quiet=True,
                         stallProgress=1e-3, velocityAlarmPlotInterval=1, **case_overrides)
    finally:
        if trace_shift or trace_density:
            sys.setprofile(previous)
    wall_seconds = perf_counter() - start
    stopped_at_crossing = stop_at_crossing and bool(crossings)
    if (not history or result.ctx.spec.nx != case.defaults["nx"]
            or (len(history) != steps and not (result.diverged or stopped_at_crossing))):
        raise RuntimeError("Expected measured steps at the matched obstacle resolution")
    readings = torch.stack(history).cpu()
    nonfinite_steps = (~readings.isfinite().all(dim=(1, 2))).nonzero().flatten()
    observed_steps = int(nonfinite_steps[0]) if len(nonfinite_steps) else len(readings)
    if observed_steps == 0:
        raise RuntimeError("No finite containment measurements")
    bodies = []
    for body_readings in readings[:observed_steps].transpose(0, 1):
        gap, near, inward, inside = body_readings.unbind(1)
        inside_steps = (inside > 0).nonzero().flatten()
        bodies.append(dict(min_gap_over_dx=float(gap.min()), min_gap_step=int(gap.argmin()) + 1,
                           steps_in_impulse_band=int((near > 0).sum()),
                           steps_approaching_in_band=int((inward > 0).sum()),
                           max_approach_speed=float(inward.max()), steps_inside=len(inside_steps),
                           first_step_inside=int(inside_steps[0]) + 1 if len(inside_steps) else None,
                           max_rows_inside=int(inside.max())))
    window_report = {}
    if closeup_window is not None:
        first, last = closeup_window
        window_rows = readings[first - 1:min(last, observed_steps), 0].tolist()
        window_report["closeup_samples"] = [
            dict(step=step, min_gap_over_dx=gap, rows_inside=int(inside))
            for step, (gap, _, _, inside) in enumerate(window_rows, start=first)
        ]
    applied = dict(steps_with_correction=0, first_correction_step=None,
                   corrected_row_steps=0, max_velocity_correction=0.0)
    corrections = [(step, row) for step, row in corrections if step <= observed_steps]
    if corrections:
        correction_steps, readings = zip(*corrections)
        count, magnitude = torch.stack(readings).cpu().unbind(1)
        active_steps = (count > 0).nonzero().flatten()
        applied.update(steps_with_correction=len(active_steps),
                       first_correction_step=correction_steps[int(active_steps[0])] if len(active_steps) else None,
                       corrected_row_steps=int(count.sum()), max_velocity_correction=float(magnitude.max()))
    scheme = result.ctx.schemeConfig
    if density_history:
        sample_steps, values = zip(*density_history)
        density_samples = []
        for step, row in zip(sample_steps, torch.stack(values).cpu().tolist()):
            if step > observed_steps:
                break
            density_samples.append(dict(step=step, fluid_volume_ratio=row[0], wall=row[1:4],
                                        seam=row[4:7], bulk=row[7:10]))
    else:
        density_samples = []
    end_state = {}
    if freely_decaying:
        from warpSPH.modules.gravity import bodyForceVector

        assert not scheme.boundaryConditions and not scheme.gravityConfig.active and bodyForceVector(scheme) is None
        if not result.diverged:
            state = result.state.state
            fluid = state.kinds == 0
            volume = (state.masses[fluid] / state.densities[fluid]).double().sum()
            energy = 0.5 * (state.masses[fluid] * state.velocities[fluid].square().sum(dim=1)).double().sum()
            end_state.update(final_fluid_volume_ratio=float(volume / initial_volume),
                             final_fluid_kinetic_energy_ratio=float(energy / initial_energy))
    elif freestream and not result.diverged:
        boundary, = scheme.boundaryConditions
        assert not boundary.forcingFunctions
        state = result.state.state
        domain = result.ctx.config.domain
        positions = periodic_positions(state.positions, domain.periodic, domain.min, domain.max)
        in_buffer = (boundary.sdf(positions)[0] < 0) & (state.kinds == 0)
        error = state.velocities[in_buffer, 0] - result.ctx.param("U_target")
        end_state = dict(inlet_fluid_rows=error.numel(), inlet_speed_error=float(error.abs().max()),
                         wall_body_speed=float(state.bodyVelocities.abs().max()))
        assert end_state["inlet_speed_error"] == end_state["wall_body_speed"] == 0
    return dict(case=case.name, variant="cylinder-wake" if cylinder_wake else ("single-disc" if single_disc else variant),
                mode=mode, nx=result.ctx.spec.nx, steps=steps,
                observed_steps=observed_steps, diverged=result.diverged,
                stop_reason=result.stopReason or ("first wall crossing" if stopped_at_crossing else None),
                flow_drive="decay" if freely_decaying else ("freestream" if freestream else "mean"),
                ablation=ablation,
                scheme=result.ctx.scheme.name,
                pressure_form=scheme.pressureForceTerm.name,
                dt=float(result.ctx.config.dt),
                integration_scheme=result.ctx.spec.integrationScheme,
                freeze_diffusion_across_stages=scheme.freezeDiffusionAcrossStages,
                shifting=scheme.shiftProperties.active,
                density_diffusion=scheme.diffusionParams.densityDiffusionTerm.name,
                mdbc_density=scheme.mdbcDensityScheme, eos=scheme.fluid.eosType.name,
                rest_density=scheme.fluid.restDensity, sound_speed=scheme.fluid.fixedSoundSpeed,
                wall_seconds=wall_seconds, wall_ms_per_step=1000 * wall_seconds / len(history),
                time=float(result.state.t), **end_state, **applied, bodies=bodies, first_crossings=crossings,
                density_samples=density_samples, **window_report)


if __name__ == "__main__":
    from wake_ablations import ABLATIONS

    parser = argparse.ArgumentParser(description=__doc__)
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument("--variant", choices=("default", "circleBox"), default="circleBox")
    geometry.add_argument("--single-disc", action="store_true",
                          help="Use the registered movingObstacle with the lower disc fixed in place")
    geometry.add_argument("--cylinder-wake", action="store_true", help="Use the registered low-blockage cylinder wake")
    parser.add_argument("--sun2017", action="store_true", help="Select the registered Sun 2017 δ⁺-SPH wake")
    parser.add_argument("--symplectic", action="store_true", help="Use symplectic Euler with unfrozen dissipation for the Sun wake")
    parser.add_argument("--mode", choices=("impulse", "off"), help="Default off for Sun 2017, impulse otherwise")
    parser.add_argument("--freestream", action="store_true", help="Use the streamwise inlet buffer")
    parser.add_argument("--freely-decaying", action="store_true", help="Release the wake without its streamwise inlet buffer")
    parser.add_argument("--ablate", choices=ABLATIONS, help="Omit one term from the freely decaying wake")
    parser.add_argument("--pressure-form", choices=("sum", "difference"), help="Select a pressure form on the full stencil")
    parser.add_argument("--tait", action="store_true", help="Use the existing stiff Tait EOS")
    parser.add_argument("--no-shifting", action="store_true", help="Disable particle shifting")
    parser.add_argument("--mdbc-density", choices=("english2025", "ramped", "band"),
                        help="Compare an existing sampled-wall density scheme on matched inputs")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--target-dt", type=float, help="Prescribe a timestep with unchanged acoustics")
    parser.add_argument("--sound-speed", type=float, help="Fixed sound speed for a timestep comparison")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--trace-shift", action="store_true",
                        help="Compare gaps immediately before and after shifting at the first crossing")
    parser.add_argument("--trace-density", action="store_true", help="Sample fluid volume and its stage rates")
    parser.add_argument("--video", action="store_true", help="Save the registered case video with the diagnostics")
    parser.add_argument("--closeup", action="store_true", help="Render density and penetrated fluid near the disc")
    parser.add_argument("--closeup-window", nargs=2, type=int, metavar=("FIRST", "LAST"),
                        help="Render each completed step in this inclusive close-up window")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]
                        / "results" / "step13-normal-shift")
    args = parser.parse_args()
    if args.mode is None:
        args.mode = "off" if args.sun2017 else "impulse"
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.freestream and not args.single_disc:
        parser.error("--freestream requires --single-disc")
    if args.freely_decaying and not args.cylinder_wake:
        parser.error("--freely-decaying requires --cylinder-wake")
    if args.sun2017 and not args.cylinder_wake:
        parser.error("--sun2017 requires --cylinder-wake")
    if args.symplectic and not args.sun2017:
        parser.error("--symplectic requires --sun2017")
    if args.ablate and not args.freely_decaying:
        parser.error("--ablate requires --freely-decaying")
    if (args.pressure_form or args.tait) and not args.freely_decaying:
        parser.error("pressure form and EOS comparisons require --freely-decaying")
    if args.trace_density and not (args.freestream or args.cylinder_wake):
        parser.error("--trace-density requires a freestream case")
    if args.closeup and not (args.cylinder_wake and args.video):
        parser.error("--closeup requires --cylinder-wake --video")
    if args.closeup_window is not None:
        first, last = args.closeup_window
        if not args.closeup or not 2 <= first <= last <= args.steps:
            parser.error("--closeup-window requires --closeup and 2 <= FIRST <= LAST <= --steps")
    if (args.target_dt is None) != (args.sound_speed is None):
        parser.error("--target-dt and --sound-speed must be supplied together")
    if args.target_dt is not None and not (args.single_disc or args.cylinder_wake):
        parser.error("fixed timestep comparisons require --single-disc or --cylinder-wake")
    if args.target_dt is not None and not (args.target_dt > 0 and args.sound_speed > 0):
        parser.error("timestep and sound speed must be positive")
    measurements = measure(args.variant, args.steps, args.device, args.mode, args.trace_shift,
                           args.mdbc_density, str(args.output / scalar_t.__name__) if args.video else None,
                           single_disc=args.single_disc, no_shifting=args.no_shifting,
                           target_dt=args.target_dt, sound_speed=args.sound_speed, freestream=args.freestream,
                           cylinder_wake=args.cylinder_wake, trace_density=args.trace_density, closeup=args.closeup,
                           freely_decaying=args.freely_decaying, ablation=args.ablate,
                           pressure_form=args.pressure_form, tait=args.tait, closeup_window=args.closeup_window,
                           sun2017=args.sun2017, symplectic=args.symplectic)
    report = json.dumps(measurements, indent=2) + "\n"
    args.output.mkdir(parents=True, exist_ok=True)
    scheme = f"-{args.mdbc_density}" if args.mdbc_density else ""
    geometry_name = measurements["variant"]
    drive = "-decay" if args.freely_decaying else ("-freestream" if args.freestream else "")
    ablation = f"-no-{args.ablate}" if args.ablate else ""
    pressure = f"-pressure-{args.pressure_form}" if args.pressure_form else ""
    preset = "-sun2017" if args.sun2017 else ""
    integrator = "-symplectic" if args.symplectic else ""
    eos = "-tait" if args.tait else ""
    shifting = "-no-shifting" if args.no_shifting else ""
    timestep = f"-dt{args.target_dt:g}" if args.target_dt is not None else ""
    window = f"-steps{first}-{last}" if args.closeup_window is not None else ""
    name = (f"impulse-band-{geometry_name}{drive}{preset}{integrator}{ablation}{pressure}{eos}{shifting}-{args.mode}-"
            f"{args.steps}{scheme}{timestep}{window}-{scalar_t.__name__}.json")
    (args.output / name).write_text(report)
    print(report, end="")
    if measurements["diverged"]:
        sys.exit(1)
