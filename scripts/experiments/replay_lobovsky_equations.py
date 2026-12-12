"""Evaluate the warpSPH force stages on recorded DualSPHysics dam-break fluid states."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch

from run_lobovsky_impact import configure, dambreakCase
from warpSPH.runner import CaseSpec, run
from warpSPH.runner.runner import deviceScalar
from warpSPH.schemes.weaklyCompressible.deltaSPH import _deltaSPH_rhs
from warpSPH.modules.deltaSPH.densityDiffusion import computeScalarFieldDiffusion
from warpSPH.modules.deltaSPH.velocityDissipation import computeVelocityDiffusion
from warpSPH.modules.mdbc.viscosityVelocity import computeViscosityBoundaryVelocities
from warpSPH.modules.pressure.surfaceAware import computePressureForceSurfaceAware, computePressureSurfaceAwareWarp
from warpSPH.modules.momentum import computeMomentum
from warpSPH.modules.eos.weaklyCompressible import weaklyCompressibleEOS
from warpSPHCore import (GradientScheme, OperationDirection, OperationProperties, SupportScheme,
                         WarpOperation, warpOperation)


def read_rows(path, tag):
    with path.open() as stream:
        return np.loadtxt((line[len(tag)+1:] for line in stream if line.startswith(tag+',')), delimiter=',')


def by_id(values, col):
    ordered = values[values[:, col].argsort()]
    assert len(np.unique(ordered[:, col])) == len(ordered)
    return ordered


def replay(root, spec_file, wall_fit=False, stock_ghosts=None, trajectory=None, stock_release=False):
    if wall_fit:
        from lobovsky_wall_fit import capture_fit, compare_wall_fit, wall_controls
        native_fit = read_rows(root/'dual.log', 'GHOST')
    pairs = read_rows(root/'dual.log', 'PAIR')
    observed_steps = np.unique(pairs[:,0]).astype(int)
    assert len(observed_steps) == 2 and observed_steps[0] == 0
    focus_step = int(observed_steps[1])
    boundaries = read_rows(root/'dual.log', 'WALL')
    steps = read_rows(root/'dual.log', 'STEP_STATE')
    steps = [by_id(steps[steps[:,1] == i], 0) for i in range(3)]
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))
    rows = []

    def compare(step, stage, name, reference, observed, region='all fluid'):
        error = observed-reference
        scale = rms(reference)
        rows.append(dict(step=step, stage=stage, region=region, quantity=name, count=len(error),
                         stock_rms=scale, warp_rms=rms(observed), error_rms=rms(error),
                         error_percent=100*rms(error)/scale if scale else None,
                         error_max_abs=float(np.max(np.abs(error)))))

    def evaluate(ctx, system):
        dambreakCase.initialConditions(ctx, system)
        state = system.state
        if stock_ghosts is not None:
            from lobovsky_wall_fit import install_stock_ghosts
            install_stock_ghosts(state, ctx.scratch['interiorDomain'].min, ctx.config.dx, stock_ghosts)
            system.adjacency = None
        assert ctx.scheme.name == 'DualSPHysics' and state.positions.dtype == torch.float64
        assert ctx.schemeConfig.pressureForceTerm.name == 'nonConservative'
        assert ctx.schemeConfig.diffusionParams.densityDiffusionTerm.name == 'dualsphysicsDDT1'
        assert not ctx.schemeConfig.shiftProperties.active and ctx.schemeConfig.mdbcNoPenShiftMode == 'off'
        origin = ctx.scratch['interiorDomain'].min.detach().cpu().numpy()
        kind = state.kinds.cpu().numpy()
        original = state.positions.cpu().numpy()-origin
        cells = np.rint(original/ctx.config.dx-.5).astype(int)
        def map_rows(kind_value, positions, require_all=True):
            lookup = {tuple(cells[i]):i for i in np.flatnonzero(kind == kind_value)}
            indices = [lookup.get(tuple(c),-1) for c in np.rint(positions/ctx.config.dx-.5).astype(int)]
            found = np.array(indices) >= 0
            if require_all:
                assert found.all() and len(indices) == len(lookup)
            mapped = np.array(indices)[found]
            assert len(mapped) == len(np.unique(mapped))
            np.testing.assert_allclose(original[mapped], positions[found], atol=2e-7, rtol=0)
            return torch.as_tensor(mapped,device=state.positions.device), found
        init = by_id(pairs[(pairs[:,0]==0)&(pairs[:,1]==0)&(pairs[:,3]==0)], 2)
        fi, _ = map_rows(0,init[:,5:7])
        if stock_release:
            state.densities[fi] = state.densities.new_tensor(init[:,9].astype('float32'))
        release_density = state.densities[fi].clone()
        compare(0, 'initial', 'density_kg_m3', init[:,9], release_density.cpu().numpy())
        initial_pressure = weaklyCompressibleEOS(state, ctx.schemeConfig)[fi].detach().cpu().numpy()
        compare(0, 'initial', 'fluid_pressure_Pa', init[:,10], initial_pressure)
        for step in observed_steps:
            for index, stage_name in enumerate(['predictor','corrector']):
                selected = pairs[(pairs[:,0]==step)&(pairs[:,1]==index)]
                f,b = (by_id(selected[selected[:,3]==k],2) for k in (0,1))
                np.testing.assert_array_equal(f[:,2],init[:,2])
                np.testing.assert_array_equal(f[:,4:11],b[:,4:11])
                assert len(f)==7200
                d = steps[index] if step else None
                dt = steps[0][0,3] if step else float(next(l.split('=')[1] for l in
                    (root/'run/Run.out').read_text().splitlines() if l.startswith('DtIni=')))
                w = by_id(boundaries[(boundaries[:,0]==step)&(boundaries[:,1]==index)],2)
                wi, common = map_rows(1,w[:,3:5],False)
                ctx.config.dt = deviceScalar(dt, ctx)
                # Each invocation gets the native stage's fluid inputs. Each solver
                # constructs the walls on its own normal path.
                sample = system.initializeNewState()
                st = sample.state
                tensor = st.positions.new_tensor
                st.positions[fi] = tensor(f[:,5:7]+origin)
                st.velocities[fi] = tensor(f[:,7:9].astype('f4'))
                st.densities[fi] = tensor(f[:,9].astype('f4'))
                sample.t = tensor(f[0,4])
                sample.adjacency = None
                if step and index == 0:
                    initial = sample.initializeNewState()
                observed = {}
                measure_wall = wall_fit and step == 6800 and index == 1
                def capture(frame,event,result):
                    if measure_wall:
                        capture_fit(frame,event,observed,origin,wi)
                    if event=='return' and frame.f_code is _deltaSPH_rhs.__code__:
                        for field in ('drhodt_diss','dvdt_pressure','dvdt_diss','dvdt_gravity','dvdt_forcing'):
                            observed[field] = frame.f_locals[field][fi].detach().cpu().numpy()
                    if event=='return' and frame.f_code is computeViscosityBoundaryVelocities.__code__:
                        observed['viscosity_wall_velocity'] = result[wi].detach().cpu().numpy()
                def measure_stage(stage):
                    previous = sys.getprofile()
                    try:
                        sys.setprofile(capture)
                        return ctx.stepFunction(stage,ctx.config.dt/2,ctx.config,ctx.schemeConfig,stageIndex=index)
                    finally:
                        sys.setprofile(previous)
                update,adj,st,*_ = measure_stage(sample)
                np.testing.assert_allclose(st.positions[fi].detach().cpu().numpy()-origin, f[:,5:7], atol=2e-16, rtol=0)
                np.testing.assert_array_equal(st.velocities[fi].detach().cpu().numpy(), f[:,7:9].astype('f4'))
                np.testing.assert_array_equal(st.densities[fi].detach().cpu().numpy(), f[:,9].astype('f4'))
                ref = f[:,11:17]+b[:,11:17]
                reference_a = ref[:,2:4]+ref[:,4:6]+[0,-9.81]
                reference_r = ref[:,0]+ref[:,1]
                if d is not None:
                    np.testing.assert_array_equal(d[:,0],f[:,2])
                    np.testing.assert_allclose(d[:,4:6],f[:,5:7],atol=1e-12,rtol=0)
                    np.testing.assert_array_equal(d[:,6:9],f[:,7:10])
                    np.testing.assert_allclose(reference_a,d[:,9:11],rtol=5e-5,atol=.001)
                    np.testing.assert_allclose(reference_r,d[:,11],rtol=3e-5,atol=.05)
                terms = {
                    'fluid_pressure_Pa':(f[:,10],st.pressures[fi].detach().cpu().numpy()),
                    'continuity_kg_m3_s':(ref[:,0],update.drhodt_kin[fi].detach().cpu().numpy()),
                    'density_diffusion_kg_m3_s':(ref[:,1],observed['drhodt_diss']),
                    'total_density_rate_kg_m3_s':(reference_r,update.drhodt[fi].detach().cpu().numpy()),
                    'pressure_m_s2':(ref[:,2:4],observed['dvdt_pressure']),
                    'viscosity_m_s2':(ref[:,4:6],observed['dvdt_diss']),
                    'gravity_m_s2':(np.broadcast_to([0.,-9.81],reference_a.shape),observed['dvdt_gravity']),
                    'external_forcing_m_s2':(np.zeros_like(reference_a),observed['dvdt_forcing']),
                    'total_acceleration_m_s2':(reference_a,update.dvdt[fi].detach().cpu().numpy())}
                bed = f[:,6] < .02
                clearance = np.min(np.c_[f[:,5],1.61-f[:,5],f[:,6],.60-f[:,6]],axis=1)
                if step == 6800 and stage_name == 'corrector':
                    stock_pressure_accel, warp_pressure_accel = terms['pressure_m_s2']
                    with (root/'impact-pressure-acceleration.csv').open('w', newline='') as stream:
                        writer = csv.writer(stream)
                        writer.writerow(('id', 'x_m', 'z_m', 'stock_ax_m_s2', 'stock_az_m_s2',
                                         'warp_ax_m_s2', 'warp_az_m_s2'))
                        writer.writerows(zip(f[:,2].astype(int), f[:,5], f[:,6],
                                             *stock_pressure_accel.T, *warp_pressure_accel.T, strict=True))
                for name,(native,warp) in terms.items():
                    for band,mask in [('all fluid',np.ones(len(f),bool)),('near wall',clearance<.02),
                                      ('near bed',bed),('interior',clearance>=.02)]:
                        compare(step,stage_name,name,native[mask],warp[mask],band)
                direction = OperationDirection.FluidToFluid
                props = OperationProperties(kernel=ctx.config.kernel, supportMode=SupportScheme.SuperSymmetric,
                                            operationMode=direction)
                p_acc = computePressureSurfaceAwareWarp(st, operationProperties=props,domain=ctx.config.domain,
                    adjacency=adj,queryPressures=st.pressures,pressureTerm=ctx.schemeConfig.pressureForceTerm,
                    querySurfaceMask=st.surfaceIndicators)
                visc = computeVelocityDiffusion(st,ctx.config,ctx.schemeConfig,adj,wall=False,operationMode=direction)
                dp = ctx.schemeConfig.diffusionParams
                diffusion = computeScalarFieldDiffusion(st,ctx.config,adj,dp.densityDiffusionTerm,operationMode=direction)
                diffusion = diffusion * (dp.densityDelta*st.supports/2*ctx.schemeConfig.fluid.fixedSoundSpeed)
                divergence = warpOperation(st,replace(props,operation=WarpOperation.Divergence,
                    gradientMode=GradientScheme.Difference),queryValues=st.velocities,domain=ctx.config.domain,
                    adjacency=adj,consistentDivergence=False)
                for name,raw,col in [('pressure_m_s2',p_acc,slice(13,15)),('viscosity_m_s2',visc,slice(15,17)),
                                     ('continuity_kg_m3_s',-st.densities*divergence,11),
                                     ('density_diffusion_kg_m3_s',diffusion,12)]:
                    only_fluid = raw[fi].detach().cpu().numpy()
                    compare(step,stage_name,name,f[:,col],only_fluid,'from fluid neighbours')
                    compare(step,stage_name,name,b[:,col],terms[name][1]-only_fluid,'from wall neighbours')
                    compare(step,stage_name,name,f[bed,col],only_fluid[bed],'near bed, from fluid neighbours')
                    compare(step,stage_name,name,b[bed,col],(terms[name][1]-only_fluid)[bed],'near bed, from wall neighbours')
                wet = np.abs(w[common,6])>1.0
                compare(step,stage_name,'wall_pressure_Pa',w[common,6][wet],
                        st.pressures[wi].detach().cpu().numpy()[wet],'matched wall sites |stock p| > 1 Pa')
                compare(step,stage_name,'wall_density_kg_m3',w[common,5][wet],
                        st.densities[wi].detach().cpu().numpy()[wet],'matched wall sites |stock p| > 1 Pa')
                compare(step,stage_name,'viscosity_wall_velocity_m_s',w[common,8:10][wet],
                        observed['viscosity_wall_velocity'][wet],'matched wall sites |stock p| > 1 Pa')
                # Replay the pair operators with the exact physical wall sites, active masses,
                # density, pressure and tangential viscosity velocity recorded by the stock solver.
                assert common.all() and len(wi)==4520
                if step == 0 and index == 0:
                    release_walls = np.column_stack((
                        w[:,2:5], w[:,7], w[:,5].astype('f4'), st.densities[wi].detach().cpu().numpy(),
                        w[:,6].astype('f4'), st.pressures[wi].detach().cpu().numpy()))
                    np.savetxt(root/'release-walls.csv', release_walls, delimiter=',', comments='',
                               header='id,x_m,z_m,dual_mode,dual_density_kg_m3,warp_density_kg_m3,dual_pressure_Pa,warp_pressure_Pa')
                shared = replace(st, masses=st.masses.clone(), densities=st.densities.clone(),
                                 pressures=st.pressures.clone(), velocities=st.velocities.clone())
                shared.masses[st.kinds==1] = 0
                shared.masses[wi] = tensor(.025*(w[:,7]!=2))
                shared.densities[wi] = tensor(w[:,5].astype('f4'))
                shared.pressures[wi] = tensor(w[:,6].astype('f4'))
                shared.pressures[fi] = tensor(f[:,10].astype('f4'))
                for label,control in [
                    ('stock wall pressure and density only',
                     replace(st,pressures=st.pressures.clone(),densities=shared.densities)),
                    ('stock wall masses only',replace(st,masses=shared.masses)),
                ]:
                    if label == 'stock wall pressure and density only':
                        control.pressures[wi] = shared.pressures[wi]
                    pressure = computePressureForceSurfaceAware(control,ctx.config,ctx.schemeConfig,adj)
                    diff = computeScalarFieldDiffusion(control,ctx.config,adj,dp.densityDiffusionTerm,
                        operationMode=OperationDirection.AllToFluid)
                    diff = diff * (dp.densityDelta*st.supports/2*ctx.schemeConfig.fluid.fixedSoundSpeed)
                    for name,value in [('pressure_m_s2',pressure),('density_diffusion_kg_m3_s',diff)]:
                        compare(step,stage_name,name,terms[name][0],value[fi].detach().cpu().numpy(),label)
                        compare(step,stage_name,name,terms[name][0][bed],value[fi].detach().cpu().numpy()[bed],
                                'near bed, ' + label)
                if measure_wall:
                    compare_wall_fit(root,native_fit,w,observed,st,wi)
                    for label,control,neighbors in wall_controls(st,ctx.config,ctx.schemeConfig,adj,wi,
                                                                     origin,native_fit,w,observed):
                        pressure = computePressureForceSurfaceAware(control,ctx.config,ctx.schemeConfig,neighbors)
                        diff = computeScalarFieldDiffusion(control,ctx.config,neighbors,dp.densityDiffusionTerm,
                            operationMode=OperationDirection.AllToFluid)
                        diff = diff * (dp.densityDelta*st.supports/2*ctx.schemeConfig.fluid.fixedSoundSpeed)
                        for name,value in [('pressure_m_s2',pressure),('density_diffusion_kg_m3_s',diff)]:
                            compare(step,stage_name,name,terms[name][0],value[fi].detach().cpu().numpy(),label)
                shared.velocities[wi] = 0.
                kin = computeMomentum(shared,ctx.config,ctx.schemeConfig,adj)
                diff = computeScalarFieldDiffusion(shared,ctx.config,adj,dp.densityDiffusionTerm,
                    operationMode=OperationDirection.AllToFluid)
                diff = diff * (dp.densityDelta*st.supports/2*ctx.schemeConfig.fluid.fixedSoundSpeed)
                pressure = computePressureForceSurfaceAware(shared,ctx.config,ctx.schemeConfig,adj)
                shared.velocities[wi] = tensor(w[:,8:10].astype('f4'))
                visc = computeVelocityDiffusion(shared,ctx.config,ctx.schemeConfig,adj,wall=False)
                for name,value in [('continuity_kg_m3_s',kin),('density_diffusion_kg_m3_s',diff),
                                   ('pressure_m_s2',pressure),('viscosity_m_s2',visc)]:
                    compare(step,stage_name,name,terms[name][0],value[fi].detach().cpu().numpy(),
                            'native physical pair inputs')
                    compare(step,stage_name,name,terms[name][0][bed],value[fi].detach().cpu().numpy()[bed],
                            'near bed, native physical pair inputs')
                if index == 0 and (step == 0 or trajectory is not None):
                    alternate = sample.initializeNewState()
                    other = alternate.state
                    if step == 0:
                        other.densities[fi] = release_density
                    else:
                        import h5py
                        with h5py.File(trajectory) as history:
                            key = f'frame_{step-1:05d}'
                            assert abs(float(history['times'][key][0]) - f[0,4]) < 1e-12
                            np.testing.assert_allclose(history['combinedPositions'][:][fi.cpu().numpy()],
                                                       init[:,5:7]+origin,rtol=0,atol=4e-8)
                            for field in ('positions', 'velocities', 'densities'):
                                getattr(other,field)[fi] = tensor(history[field][key][:][fi.cpu().numpy()])
                    alternate.adjacency = None
                    alt_update,_,alt_state,*_ = measure_stage(alternate)
                    for name,observed_value in [
                        ('pressure_m_s2',observed['dvdt_pressure']),('viscosity_m_s2',observed['dvdt_diss']),
                        ('total_acceleration_m_s2',alt_update.dvdt[fi].detach().cpu().numpy()),
                        ('total_density_rate_kg_m3_s',alt_update.drhodt[fi].detach().cpu().numpy()),
                        ('fluid_pressure_Pa',alt_state.pressures[fi].detach().cpu().numpy())]:
                        compare(step,stage_name,name,terms[name][0][bed],observed_value[bed],
                                'near bed, independently evolved fluid')
                    if step and trajectory is not None:
                        columns = [f[:,2]]
                        header = ['id']
                        for term, field in [('pressure', 'dvdt_pressure'), ('viscosity', 'dvdt_diss')]:
                            native, common = terms[term+'_m_s2']
                            for label, values in [('dual', native), ('common', common), ('evolved', observed[field])]:
                                columns.append(values)
                                header.extend(f'{label}_{term}_{axis}_m_s2' for axis in ('x','z'))
                        np.savetxt(root/'predictor-accelerations.csv', np.column_stack(columns), delimiter=',',
                                   header=','.join(header), comments='')
                        accepted = ctx.integrator.function(state=alternate,dt=ctx.config.dt,f=ctx.stepFunction,
                            config=ctx.config,schemeConfig=ctx.schemeConfig,verbose=False).state.state
                        with h5py.File(trajectory) as history:
                            next_frame = f'frame_{step:05d}'
                            for field in ('positions','velocities','densities'):
                                stored = history[field][next_frame][:][fi.cpu().numpy()]
                                actual = getattr(accepted,field)[fi].detach().cpu().numpy()
                                np.testing.assert_allclose(actual,stored,rtol=1e-11,atol=1e-11)
        own_stages = []
        def velocity_density_position(st):
            return np.column_stack((st.positions[fi].detach().cpu().numpy()-origin,
                                    st.velocities[fi].detach().cpu().numpy(),
                                    st.densities[fi].detach().cpu().numpy()))
        def own_force(sample, stage_dt, **kwargs):
            result = ctx.stepFunction(sample,stage_dt,**kwargs)
            own_stages.append(velocity_density_position(result[2]))
            return result
        end = ctx.integrator.function(state=initial,dt=ctx.config.dt,f=own_force,config=ctx.config,
                                      schemeConfig=ctx.schemeConfig,verbose=False)
        own_stages.append(velocity_density_position(end.state.state))
        assert len(own_stages)==3
        for name,actual,ref in zip(('start','midpoint','accepted'),own_stages,steps,strict=True):
            for quantity,cols in [('position_m',slice(0,2)),('velocity_m_s',slice(2,4)),('density_kg_m3',4)]:
                # Normalize by the reference increment, not the position or density offset.
                baseline = steps[0][:,4:9][:,cols]
                compare(focus_step,name,quantity,ref[:,4:9][:,cols]-baseline,actual[:,cols]-baseline,
                        'full step from stock start')
        with (root/'rates.csv').open('w') as out:
            writer=csv.DictWriter(out,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    spec = CaseSpec.load(spec_file).merged(nSteps=0, tLimit=0., plot=False, video=False,
        store=False, progress=False, exportRoot=str(root/'warp-setup'))
    case = replace(dambreakCase, configureScheme=configure, initialConditions=evaluate)
    run(case,spec)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('spec',type=Path)
    parser.add_argument('--wall-fit', action='store_true', help='Compare observed mDBC fits at impact')
    parser.add_argument('--stock-ghosts', type=Path, help='Use the same reference geometry as the trajectory experiment')
    parser.add_argument('--trajectory', type=Path, help='Also evaluate the independently evolved fluid at the recorded predictor time')
    parser.add_argument('--stock-release', action='store_true', help='Use the observed initial fluid density in the release comparison')
    args=parser.parse_args()
    replay(args.root,args.spec,args.wall_fit,args.stock_ghosts,args.trajectory,args.stock_release)
