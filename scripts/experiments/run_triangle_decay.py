"""Unforced flow past one fixed triangle in a two-periodic square."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import torch
from warpSPH.cases.common.weaklyCompressible import (
    WEAKLY_COMPRESSIBLE_DEFAULTS, WEAKLY_COMPRESSIBLE_PARAMS, boundaryRegion, buildRegionSystem,
    configureWeaklyCompressible, domainFluidSdf, fluidRegion, setupTimestep, shapeSdf,
)
from warpSPH.configurations.region import BCType
from warpSPH.configurations.rigidBody import RigidBody
from warpSPH.enumTypes import PressureForceScheme
from warpSPH.geometry.sdf import getSDF
from warpSPH.modules.gravity import bodyForceVector
from warpSPH.modules.noise.sampleDivergenceFree import sampleDivergenceFreeNoise
from warpSPH.modules.shockCapturing.Rosswog2020.switch import smoothStep
from warpSPH.modules.shifting.transport import shiftTransport
from warpSPH.rigidBody import attachRigidBodies, withRoster
from warpSPH.runner import Case, run
from warpSPH.runner.configuration import resolvedConfiguration
from warpSPHBoundaries.fluxbridge import Discretization, require_terms
from warpSPHCore.math import periodic_positions

# OmniSPH's pointed-upstream 0.5 by 0.25 triangle, translated to zero centroid.
VERTICES = ((-1 / 3, 0.), (1 / 6, -.125), (1 / 6, .125))


def simulate(output, wall, until, *, pressure_only=False, frame_stride=100, velocity_x=1.,
             random_speed=None, precision='float32', pressure_force_term=None, contact_mode='off',
             disable_shifting=False, audit_shift=False, additional_wall_terms=(), polygonal=False,
             initial_ramp_width=0., ramp_streamfunction=False):
    if initial_ramp_width < 0 or (initial_ramp_width and random_speed is not None):
        raise ValueError('The wall-distance ramp requires a nonnegative width and a streamwise initial flow.')
    if ramp_streamfunction and not initial_ramp_width:
        raise ValueError('The streamfunction ramp needs a positive width.')
    output.mkdir(parents=True, exist_ok=True)
    frames = output / 'frames'
    frames.mkdir(exist_ok=True)
    sdf = shapeSdf('triangle', args=VERTICES)
    distance = getSDF('triangle')['function']
    initial, history = {}, []
    previous_positions = before_shift = first = None
    raw_shift = None
    shift_history = []
    raw_total = applied_total = None

    def configure(ctx):
        configureWeaklyCompressible(ctx)
        if pressure_force_term is not None:
            ctx.schemeConfig.pressureForceTerm = PressureForceScheme[pressure_force_term]
        if pressure_only or disable_shifting:
            ctx.schemeConfig.shiftProperties.active = False
        if pressure_only:
            diffusion = ctx.schemeConfig.diffusionParams
            diffusion.inviscidAlpha = 0.
            diffusion.densityDelta = 0.

    def build(ctx):
        fluid = fluidRegion(ctx, domainFluidSdf(ctx))
        if wall == 'sampled' or random_speed is not None:
            sampled = buildRegionSystem(ctx, [fluid, boundaryRegion(ctx, sdf, kind=BCType.noSlip)])
            if random_speed is not None:
                # The generator uses particle neighbours and boundary-region SDFs.
                # Seed both simulations on the same sampled geometry before stepping.
                state = sampled.state
                real = state.kinds == 0
                velocity = sampleDivergenceFreeNoise(
                    state, ctx.config.domain, ctx.config, ctx.schemeConfig, ctx.spec.nx * 2,
                    baseFrequency=2, seed=45906734)[real]
                velocity /= velocity.norm(dim=1).max()
                ctx.scratch['triangleNoise'] = state.positions[real], velocity
            if wall == 'sampled':
                return sampled
            fluid = fluidRegion(ctx, domainFluidSdf(ctx))
        system = buildRegionSystem(ctx, [fluid], solidSdfs=(sdf,))
        state = system.state
        vertices = state.positions.new_tensor(VERTICES)
        if polygonal:
            geometry = Discretization('polygons', torch.stack((vertices, vertices.roll(-1, 0)), dim=1))
        else:
            exposed = torch.full((1,), 7, dtype=torch.uint8, device=vertices.device)
            geometry = Discretization('triangles', vertices.unsqueeze(0), exposed_edges=exposed)
        body = RigidBody(
            mass=None, inertia=None, kind=BCType.noSlip, sdf=sdf,
            discretization=geometry,
            particlePositions=None, particleVelocities=None, particleMasses=None, particleUIDs=None,
            particleIndices=None, particleBoundaryDistances=None, particleBoundaryNormals=None,
            ghostParticlePositions=None, ghostParticleIndices=None, ghostParticleUIDs=None,
            ghostParticleBoundaryDistances=None, ghostParticleBoundaryNormals=None,
        )
        zero = state.positions.new_zeros((1, 3))
        system.state = withRoster(state, (body,), bodyPoses=zero, bodyVelocities=zero.clone(),
                                  bodyAccelerations=zero.clone())
        return system

    def initialize(ctx, system):
        if wall == 'sampled':
            system.state = attachRigidBodies(system.state, ctx.config.regions)
        state = system.state
        fluid = state.kinds == 0
        if additional_wall_terms:
            require_terms(state.rigidBodies, additional_wall_terms, ctx.config.kernel, ctx.config.domain)
        if random_speed is None:
            state.velocities[fluid, 0] = ctx.param('velocityX')
            if initial_ramp_width:
                vertices = state.positions.new_tensor(VERTICES)
                gap = distance(state.positions[fluid], *vertices)
                if ramp_streamfunction:
                    # Curl of U*y*s(distance), as in the registered cylinder wake.
                    with torch.enable_grad():
                        x = state.positions[fluid].detach().requires_grad_(True)
                        psi = velocity_x * x[:, 1] * smoothStep(distance(x, *vertices) / initial_ramp_width)
                        grad, = torch.autograd.grad(psi.sum(), x)
                    state.velocities[fluid] = torch.stack((grad[:, 1], -grad[:, 0]), dim=1)
                else:
                    state.velocities[fluid, 0] *= smoothStep(gap / initial_ramp_width)
                initial['initial_ramp_width_m'] = initial_ramp_width
                initial['initial_ramp_profile'] = 'streamfunction' if ramp_streamfunction else 'velocity'
        else:
            positions, unit_velocity = ctx.scratch.pop('triangleNoise')
            assert torch.equal(positions, state.positions[fluid])
            state.velocities[fluid] = unit_velocity * random_speed
            initial.update(random_speed=random_speed, seed=45906734, unit_velocity_hash=sha256(
                unit_velocity.contiguous().cpu().numpy().tobytes()).hexdigest())
        setupTimestep(ctx, system)
        assert ctx.config.domain.min.tolist() == [-1, -1] and ctx.config.domain.max.tolist() == [1, 1]
        assert ctx.config.domain.periodic.all() and not ctx.schemeConfig.boundaryConditions
        assert not ctx.schemeConfig.gravityConfig.active and bodyForceVector(ctx.schemeConfig) is None
        assert ctx.schemeConfig.shiftProperties.active == (not (pressure_only or disable_shifting))
        if pressure_only:
            diffusion = ctx.schemeConfig.diffusionParams
            assert diffusion.inviscid and diffusion.inviscidAlpha == 0 and diffusion.densityDelta == 0
        assert len(state.rigidBodies) == 1 and not state.rigidBodies[0].dynamic
        assert ctx.schemeConfig.mdbcNoPenShiftMode == contact_mode
        if random_speed is None:
            far = fluid.clone()
            if initial_ramp_width:
                far[fluid] = gap >= initial_ramp_width
                assert state.velocities[fluid].isfinite().all()
            assert (state.velocities[far] == state.velocities.new_tensor([velocity_x, 0])).all()
        else:
            assert torch.isclose(state.velocities[fluid].norm(dim=1).max(),
                                 state.velocities.new_tensor(random_speed), rtol=1e-6, atol=0.)
        initial.update(wall=wall, velocity_x=velocity_x, pressure_only=pressure_only, frame_stride=frame_stride, vertices=VERTICES, dx=ctx.config.dx, dt=float(ctx.config.dt),
                       n=int(fluid.sum()), fluid_position_hash=sha256(
                           state.positions[fluid].contiguous().cpu().numpy().tobytes()).hexdigest())
        ctx.scratch['triangleVertices'] = state.positions.new_tensor(VERTICES)
        (output / 'configuration.json').write_text(json.dumps(resolvedConfiguration(ctx), indent=2))

    def observe_shift(system, *args, **kwargs):
        nonlocal before_shift, raw_shift
        if first is None or audit_shift:
            before_shift = system.state.positions.clone()
        result = shiftTransport(system, *args, **kwargs)
        if audit_shift:
            raw_shift = result[0].clone()
        return result

    def diagnostics(ctx, system):
        nonlocal previous_positions, first, raw_total, applied_total
        s = system.state
        fluid = s.kinds == 0
        domain = ctx.config.domain

        def in_box(positions):
            return periodic_positions(positions, domain.periodic, domain.min, domain.max)

        x, v = in_box(s.positions[fluid]), s.velocities[fluid]
        verts = ctx.scratch['triangleVertices']
        gap = distance(x, *verts)
        speed2 = v.square().sum(dim=1)
        inside = gap < 0
        mass = s.masses[fluid]
        rho = s.densities[fluid]
        eos = ctx.schemeConfig.fluid
        # Specific compression energy relative to rest, integrating p(rho)/rho².
        assert eos.eosType.name == 'isoThermal' and eos.backgroundPressure == 0
        eta = (rho - eos.restDensity) / eos.restDensity
        compression = eos.fixedSoundSpeed**2 * (torch.log1p(eta) - eta / (1 + eta))
        peak2, fastest = speed2.max(dim=0)
        values = torch.stack((inside.sum(), gap.min() / ctx.config.dx, (mass * speed2).sum() * .5,
                              peak2.sqrt(), (mass * v[:, 0]).sum() / mass.sum(),
                              rho.min(), rho.max(),
                              x[fastest, 0], x[fastest, 1], gap[fastest] / ctx.config.dx,
                              (mass * compression).sum())).tolist()
        row = dict(zip(('inside', 'min_gap_dx', 'kinetic_energy', 'max_speed', 'mean_vx',
                        'density_min', 'density_max', 'fastest_x', 'fastest_y', 'fastest_gap_dx',
                        'compression_energy'), values))
        observation = row.copy()
        row.update(t=ctx.readTime(system), step=len(history))
        if first is None and row['inside']:
            if before_shift is None or previous_positions is None:
                raise ValueError('Initial fluid already intersects the triangle')
            rows = fluid.nonzero().flatten()[inside]
            first = dict(step=row['step'], t=row['t'], uids=s.UIDs[rows].tolist(), xy=x[inside].tolist(),
                         prior_dx=(distance(in_box(previous_positions[rows]), *verts) / ctx.config.dx).tolist(),
                         before_shift_dx=(distance(in_box(before_shift[rows]), *verts) / ctx.config.dx).tolist(),
                         after_shift_dx=(gap[inside] / ctx.config.dx).tolist())
        if audit_shift and previous_positions is None:
            raw_total = torch.zeros_like(x)
            applied_total = torch.zeros_like(x)
        if audit_shift and previous_positions is not None:
            dx = ctx.config.dx
            previous = distance(in_box(previous_positions[fluid]), *verts) / dx
            pre = distance(in_box(before_shift[fluid]), *verts) / dx
            raw = distance(in_box((before_shift + raw_shift)[fluid]), *verts) / dx
            final = gap / dx
            applied = system.elementWallShift[fluid]
            raw_total += raw_shift[fluid]
            applied_total += applied
            mismatch = (in_box(before_shift[fluid] + applied) - x).abs().max() / dx
            # A geometric crossing is a sign change. The tolerance only
            # separates resolved displacement from roundoff in the reductions.
            tol = 1e-10
            exterior = (pre >= 0) & (pre < 1)
            interior = pre < 0

            def maximum_on(values, mask):
                return torch.where(mask, values, 0.).clamp_min(0.).max()

            metrics = {
                'integrated_entries': ((previous >= 0) & interior).sum(),
                'shift_entries': ((pre >= 0) & (final < 0)).sum(),
                'raw_shift_entries': ((pre >= 0) & (raw < 0)).sum(),
                'interior_particle_steps': interior.sum(),
                'interior_raw_outward': (interior & (raw > pre + tol)).sum(),
                'interior_raw_exits': (interior & (raw >= 0)).sum(),
                'interior_shift_exits': (interior & (final >= 0)).sum(),
                'max_interior_raw_outward_dx': maximum_on(raw - pre, interior),
                'max_interior_applied_length_dx': maximum_on(applied.norm(dim=1) / dx, interior),
                'max_exterior_raw_inward_dx': maximum_on(pre - raw, exterior),
                'max_exterior_applied_inward_dx': maximum_on(pre - final, exterior),
                'max_application_error_dx': mismatch,
            }
            values = torch.stack(list(metrics.values())).tolist()
            shift_history.append({'t': row['t'], **dict(zip(metrics, values))})
        if first is None or audit_shift:
            previous_positions = s.positions.clone()
        if len(history) % frame_stride == 0 or (first and row['step'] == first['step']):
            frame = dict(t=row['t'], x=x.cpu(), speed=speed2.sqrt().cpu(), inside=inside.cpu())
            if audit_shift:
                frame.update(raw_shift_total=raw_total.cpu(), applied_shift_total=applied_total.cpu(),
                             rho=rho.cpu(), uid=s.UIDs[fluid].cpu())
            torch.save(frame, frames / f"{row['step']:05d}.pt")
        history.append(row)
        return observation

    case = Case(name='triangleDecay', scheme='deltaSPH', buildSystem=build,
                configureScheme=configure, initialConditions=initialize, diagnostics=diagnostics,
                params=dict(WEAKLY_COMPRESSIBLE_PARAMS, targetDt=.00025, soundSpeed=26., velocityX=velocity_x),
                defaults=dict(WEAKLY_COMPRESSIBLE_DEFAULTS, nx=128, L=2., adaptiveDt=False,
                              integrationScheme='symplecticEuler'))
    try:
        with patch('warpSPH.systems.weaklyCompressible.shiftTransport', observe_shift):
            result = run(case, device='cuda:0', precision=precision, tLimit=until, cudaGraph=False,
                         plot=False, video=False, store=False, show=False, progress=False, quiet=True,
                         exportRoot=str(output), schemeOverrides={'mdbcNoPenShiftMode': contact_mode})
        initial.update(diverged=result.diverged, reason=result.stopReason)
    except Exception as error:
        initial.update(reason=f'{type(error).__name__}: {error}')
        raise
    finally:
        if audit_shift:
            (output / 'shift-audit.json').write_text(json.dumps(shift_history))
        (output / 'trajectory.json').write_text(json.dumps(history))
        (output / 'summary.json').write_text(json.dumps(dict(initial=initial, first=first,
                                                          final=history[-1] if history else None), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--wall', choices=('analytic', 'sampled'), default='analytic')
    parser.add_argument('--until', type=float, default=2.)
    parser.add_argument('--precision', choices=('float32', 'float64'), default='float32')
    parser.add_argument('--pressure-only', action='store_true',
                        help='Evolve continuity and pressure with shifting, viscosity and density diffusion off.')
    velocity = parser.add_mutually_exclusive_group()
    velocity.add_argument('--random-speed', type=float, help='Peak speed of the seeded random flow in m/s.')
    velocity.add_argument('--velocity-x', type=float, default=1., help='Initial streamwise fluid velocity in m/s.')
    parser.add_argument('--frame-stride', type=int, default=100, help='Accepted steps between video frames.')
    args = parser.parse_args()
    if args.frame_stride < 1:
        parser.error('--frame-stride must be positive')
    if args.random_speed is not None and not (0. < args.random_speed < float('inf')):
        parser.error('--random-speed must be positive and finite')
    simulate(args.output.resolve(), args.wall, args.until, pressure_only=args.pressure_only,
             frame_stride=args.frame_stride, velocity_x=0. if args.random_speed is not None else args.velocity_x,
             random_speed=args.random_speed, precision=args.precision)
