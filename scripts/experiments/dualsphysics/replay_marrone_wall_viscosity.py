"""Replay a native Marrone force-stage trace through the registered warpSPH dam break.

The input trace comes from observe_dambreak_equations.patch with its sampled
step set to the cumulative step of the desired native output. Both stages
start from the recorded native state and use the physical wall reconstruction.
"""
import argparse
from copy import copy
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np


def replay(native, clock, trace, output, source, checkpoint):
    sys.meta_path[:] = [f for f in sys.meta_path if type(f).__module__ != '_warpSPH_editable']
    sys.path.insert(0, str(source.resolve()))
    sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
    import run_marrone_scheme_comparison as comparison
    import torch
    from warpSPH.modules.deltaSPH import velocityDissipation
    from warpSPH.runner.runner import deviceScalar

    def rows(tag):
        with trace.open() as f:
            return np.loadtxt((line[len(tag)+1:] for line in f if line.startswith(tag+',')), delimiter=',')

    pairs, walls = rows('PAIR'), rows('WALL')
    step = int(pairs[:, 0].max())
    if step == 0:
        raise ValueError('Expected an observation after release')
    with clock.open() as stream:
        native_dt = next(float(line.split(',')[3]) for line in stream if line.startswith(f'ACCEPTED_DT,{step},'))
    release = comparison.pv.read(native/'DamBreak_All.vtk')
    initial_fluid = release['Type'] == 3
    if checkpoint:
        saved = comparison.pv.read(checkpoint)
        fluid_rows = np.flatnonzero(saved['Type'] == 3)
        order = fluid_rows[np.argsort(saved['Idp'][fluid_rows])]
        initial = pairs[(pairs[:,0] == step) & (pairs[:,1] == 0) & (pairs[:,3] == 1)]
        initial = initial[np.argsort(initial[:,2])]
        np.testing.assert_array_equal(saved['Idp'][order],initial[:,2])
        np.testing.assert_array_equal(saved.points[order][:,[0,2]],initial[:,5:7].astype('float32'))
        np.testing.assert_array_equal(saved['Vel'][order][:,[0,2]],initial[:,7:9].astype('float32'))
        np.testing.assert_array_equal(saved['Rhop'][order],initial[:,9].astype('float32'))
    output.mkdir(parents=True, exist_ok=True)
    original_run = comparison.run
    original_op = velocityDissipation.computeVelocityDiffusionDeltaSPH
    stages = {}

    class Finished(Exception):
        pass

    def observe(case, spec):
        def initialize(ctx, system):
            case.initialConditions(ctx, system)
            st = system.state
            fi = torch.where(st.kinds == 0)[0]
            wi = torch.where(st.kinds == 1)[0]
            tensor = st.positions.new_tensor
            origin = ctx.scratch['interiorDomain'].min
            fids = release['Idp'][initial_fluid]
            wids = release['Idp'][~initial_fluid]
            ctx.config.dt = deviceScalar(native_dt,ctx)
            for stage in (0,1):
                selected = pairs[(pairs[:,0]==step)&(pairs[:,1]==stage)&(pairs[:,3]==1)]
                f = selected[np.argsort(selected[:,2])]
                w = walls[(walls[:,0]==step)&(walls[:,1]==stage)]
                w = w[np.argsort(w[:,2])]
                np.testing.assert_array_equal(fids, f[:,2])
                np.testing.assert_array_equal(wids, w[:,2])
                sample = system.initializeNewState()
                state = sample.state
                state.positions[fi] = tensor(f[:,5:7]) + origin
                state.velocities[fi] = tensor(f[:,7:9].astype('float32'))
                state.densities[fi] = tensor(f[:,9].astype('float32'))
                ghosts = state.ghostIndices[wi]
                state.positions[wi] = tensor(w[:,3:5]) + origin
                state.positions[ghosts] = state.positions[wi] + state.ghostOffsets[ghosts]
                sample.t = tensor(f[0,4] + stage*native_dt/2)
                sample.adjacency = None
                captured = {}

                def capture(particles, **kwargs):
                    value = original_op(particles, **kwargs)
                    if kwargs['operationProperties'].operationMode.name == 'BoundaryToFluid':
                        acceleration = value[0] if isinstance(value, tuple) else value
                        captured['acceleration'] = acceleration[fi].cpu().numpy().copy()
                        captured['reference'] = kwargs['referenceVelocities'][wi].cpu().numpy().copy()
                        # Native sets the pair mass to zero for BMODE_MDBC2OFF.
                        # Repeat only this frozen sum with its observed mask.
                        reference = copy(particles)
                        reference.masses = particles.masses.clone()
                        disabled = torch.as_tensor(w[:,7] == 2,device=wi.device)
                        reference.masses[wi[disabled]] = 0.
                        masked = original_op(particles,**dict(kwargs,referenceParticles=reference))
                        masked_acceleration = masked[0] if isinstance(masked,tuple) else masked
                        captured['native_mask_acceleration'] = masked_acceleration[fi].cpu().numpy().copy()
                    return value

                velocityDissipation.computeVelocityDiffusionDeltaSPH = capture
                try:
                    ctx.stepFunction(sample,ctx.config.dt/2,ctx.config,ctx.schemeConfig,stageIndex=stage)
                finally:
                    velocityDissipation.computeVelocityDiffusionDeltaSPH = original_op
                # Validate the state on which the operators actually ran.
                np.testing.assert_allclose((state.positions[fi]-origin).cpu().numpy(),f[:,5:7],rtol=0,atol=5e-16)
                np.testing.assert_array_equal(state.velocities[fi].cpu().numpy(),f[:,7:9].astype('float32'))
                np.testing.assert_array_equal(state.densities[fi].cpu().numpy(),f[:,9].astype('float32'))
                native_acceleration = f[:,15:17].astype('float32').astype(float)
                active = np.linalg.norm(native_acceleration,axis=1)>0
                actual = captured['acceleration']
                delta = actual-native_acceleration
                masked_error = captured['native_mask_acceleration']-native_acceleration
                zero_exceptions = (~active) & (np.linalg.norm(actual,axis=1) > 1.e-8)
                def vrms(arr):
                    return float(np.sqrt(np.mean(np.sum(arr**2,axis=1))))
                valid_wall = w[:,7] == 1
                sampled = captured['reference'][valid_wall] - w[valid_wall,8:10].astype('float32')
                stages[str(stage)] = dict(step=step, time_s=float(sample.t),native_dt_s=native_dt,
                    nonzero_native_wall_viscosity_particles=int(active.sum()), fluid_particles=len(f),
                    native_rms_over_nonzero_m_s2=vrms(native_acceleration[active]),
                    warp_rms_over_nonzero_m_s2=vrms(actual[active]),
                    error_rms_over_nonzero_m_s2=vrms(delta[active]),
                    error_rms_all_m_s2=vrms(delta),
                    native_max_m_s2=float(np.linalg.norm(native_acceleration,axis=1).max()),
                    error_max_m_s2=float(np.linalg.norm(delta,axis=1).max()),
                    native_zero_warp_above_1e_8_m_s2_ids=f[zero_exceptions,2].astype(int).tolist(),
                    with_native_wall_mask_error_rms_all_m_s2=vrms(masked_error),
                    with_native_wall_mask_error_max_m_s2=float(np.linalg.norm(masked_error,axis=1).max()),
                    wall_velocity_rms_on_native_active_walls_m_s=vrms(sampled),
                    native_active_wall_rows=int(valid_wall.sum()))
                np.savez(output/f'stage-{stage}.npz',native_ids=f[:,2],fluid_position=f[:,5:7],
                         native_wall_acceleration=native_acceleration,warp_wall_acceleration=actual,
                         native_wall_id=w[:,2],wall_active=valid_wall,native_wall_velocity=w[:,8:10],
                         warp_wall_velocity=captured['reference'])
            raise Finished

        return original_run(replace(case,initialConditions=initialize),spec.merged(device='cpu'))

    comparison.run = observe
    try:
        comparison.simulate(native,clock,output/'driver','DualSPHysics',1)
    except Finished:
        (output/'viscosity.json').write_text(json.dumps(stages,indent=2)+'\n')
    finally:
        comparison.run=original_run


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('native','clock','trace','output','source'):
        parser.add_argument(field,type=Path)
    parser.add_argument('--checkpoint',type=Path,help='PartVTK export for independent predictor-state verification')
    args=parser.parse_args()
    replay(args.native,args.clock,args.trace,args.output,args.source,args.checkpoint)
