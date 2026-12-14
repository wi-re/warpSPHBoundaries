"""Advance the registered dam-break solver from the Marrone GenCase release."""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from dualsphysics.stock_options import stock_options

import numpy as np
import pyvista as pv
import torch

from compare_channel_work import write_csv
from dualsphysics.run_dambreak import GEOMETRIES, MARRONE_GAUGES, MARRONE_OFFSETS, marrone_diaphragm_weights
from warpSPH.cases.freeSurface.dambreak import dambreakCase, prepareRegions
from warpSPH.configurations.region import RegionType
from warpSPH.enumTypes import EquationOfState
from warpSPH.geometry import ParticleSet
from warpSPH.initializers import initializeWeaklyCompressibleSimulation
from warpSPH.runner import CaseSpec, run, resolvedConfiguration
from warpSPHCore.kernels.host_wendland import wendland2_C_d, wendland2_k


DX, SUPPORT, MASS = .015, .06, .225
C0, GRAVITY, DENSITY = 97.04431783984057, 9.81, 1000.
LENGTH, HEIGHT, WIDTH, FILL = GEOMETRIES['marrone']


def gauge_readings(x, rho, gauge_z, strip_weights):
    # Evaluate the native point probes, keep points with coverage >= 0.10,
    # then integrate in strips across the circular diaphragm.
    near = np.abs(x[:, 0]-LENGTH) < SUPPORT
    x, rho = x[near], rho[near]
    pressure = DENSITY*C0**2/7 * ((rho/DENSITY)**7-1)
    readings = []
    for z in gauge_z:
        q = np.hypot(x[:, 0]-LENGTH, x[:, 1]-z)/SUPPORT
        use = q < 1
        kernel = np.array([wendland2_k(r) for r in q[use]])*float(wendland2_C_d(2))/SUPPORT**2
        weights = MASS/rho[use]*kernel
        readings.append(np.dot(weights, pressure[use])/weights.sum() if weights.sum() >= .10 else 0.)
    diaphragm = np.array(readings[1:]).reshape(len(MARRONE_GAUGES), -1) @ strip_weights
    return np.r_[readings[0], diaphragm]/(DENSITY*GRAVITY*FILL)


def simulate(native, log, out, scheme, max_steps, base_default_viscosity=False):
    out.mkdir(parents=True, exist_ok=True)
    boundary = stock_options(ET.parse(native/'DamBreak.xml').getroot()) if scheme == 'DualSPHysics' else None
    with log.open() as stream:
        dt = np.loadtxt((s[len('ACCEPTED_DT,'):] for s in stream if s.startswith('ACCEPTED_DT,')), delimiter=',')
    np.testing.assert_array_equal(dt[:, 0], np.arange(len(dt)))
    np.testing.assert_array_equal(dt[:-1, 1]+dt[:-1, 2], dt[1:, 1])
    times = np.r_[dt[:, 1], dt[-1, 1]+dt[-1, 2]]
    with (native/'run/RunPARTs.csv').open() as stream:
        parts = [r for r in csv.DictReader(stream, delimiter=';') if r['Part'].isdigit()]
    steps = np.cumsum([int(r['Steps'].replace(',', '')) for r in parts])
    np.testing.assert_allclose(times[steps], [float(r['TimeStep [s]']) for r in parts], rtol=0, atol=1e-12)
    part_by_step = dict(zip(steps, range(len(parts)), strict=True))
    release = pv.read(native/'DamBreak_All.vtk')
    fluid = release['Type'] == 3
    assert (fluid.sum(), (~fluid).sum()) == (3200, 2325)
    positions = np.asarray(release.points)[:, [0, 2]].astype(float)
    # Every GenCase site is on the declared half-spacing lattice. Restore
    # those coordinates after its single-precision VTK visualization export.
    sites = np.rint(positions/DX-.5)
    np.testing.assert_allclose(positions, (sites+.5)*DX, rtol=0, atol=2e-7)
    positions = (sites+.5)*DX
    offsets = None
    if boundary is None or boundary.density != 'dualsphysicsDBC':
        normals = pv.read(native/'run/CfgInit_NormalsGhost.vtk')
        np.testing.assert_array_equal(normals['Idp'], release['Idp'][~fluid])
        np.testing.assert_array_equal(normals.points, release.points[~fluid])
        offsets = np.asarray(normals['Normal'])[:, [0, 2]]
        if boundary is None:
            assert np.all(np.linalg.norm(offsets, axis=1) > 0)
    accepted_release = pv.read(log.parent/'release_0000.vtk')
    order = np.argsort(accepted_release['Idp'])
    np.testing.assert_array_equal(release['Idp'], accepted_release['Idp'][order])
    np.testing.assert_array_equal(release['Rhop'], accepted_release['Rhop'][order])
    np.testing.assert_array_equal(release.points, accepted_release.points[order])
    stop = len(dt) if max_steps is None else max_steps
    gauge_z = [0., *(z+dz for z in MARRONE_GAUGES for dz in MARRONE_OFFSETS)]
    strip_weights = marrone_diaphragm_weights()
    samples = []

    def configure(ctx):
        dambreakCase.configureScheme(ctx)
        water = ctx.schemeConfig.fluid
        water.restDensity, water.polytropicExponent = DENSITY, 7.
        if boundary is None:
            water.eosType = EquationOfState.stiffTait
        else:
            boundary.configure(ctx.schemeConfig)
        if boundary is None and not base_default_viscosity:
            ctx.schemeConfig.diffusionParams.approachOnly = True
        ctx.config.domain.periodic[:] = False

    def build(ctx):
        regions = prepareRegions(ctx)
        assert {r.type for r in regions} == {RegionType.Fluid, RegionType.Boundary} and len(regions) == 2
        origin = ctx.scratch['interiorDomain'].min
        for r in regions:
            mask = fluid if r.type == RegionType.Fluid else ~fluid
            x = origin.new_tensor(positions[mask]) + origin
            rho = origin.new_tensor(np.asarray(release['Rhop'])[mask])
            r.particles = ParticleSet(x, torch.full_like(rho, SUPPORT), torch.full_like(rho, MASS/DENSITY), rho)
            r.initialConditions = dict(densities=lambda pos, rho=rho: rho)
        return initializeWeaklyCompressibleSimulation(regions, ctx.config, ctx.schemeConfig,
                            ctx.SimulationSystem, ctx.SimulationState, verbose=False, ghostPlacement='simple')

    def initialize(ctx, system):
        dambreakCase.initialConditions(ctx, system)
        state = system.state
        if offsets is not None:
            wall = state.kinds == 1
            ghost = state.ghostIndices[wall]
            disp = state.positions.new_tensor(offsets)
            state.ghostOffsets[wall] = -disp
            state.ghostOffsets[ghost] = disp
            state.positions[ghost] = state.positions[wall]+disp
            system.adjacency = None
        ctx.config.dt = dt[0, 2]
        assert not ctx.schemeConfig.shiftProperties.active and ctx.schemeConfig.mdbcNoPenShiftMode == 'off'
        assert abs(ctx.schemeConfig.fluid.fixedSoundSpeed-C0) < 1e-10
        assert np.allclose(state.masses.cpu().numpy(), MASS, rtol=0, atol=1e-15)
        assert state.positions.dtype == torch.float64 and ctx.scheme.name == scheme
        np.testing.assert_array_equal(state.densities[state.kinds == 0].cpu().numpy(), release['Rhop'][fluid])
        (out/'configuration.json').write_text(json.dumps(resolvedConfiguration(ctx), indent=2)+'\n')

    def index(ctx, system):
        t = ctx.readTime(system)
        i = int(np.searchsorted(times, t-1e-12))
        assert abs(times[i]-t) < 1e-12
        return i

    def timestep(ctx, system):
        return float(dt[min(index(ctx, system), len(dt)-1), 2])

    def observe(ctx, system):
        i = index(ctx, system)
        if i in part_by_step:
            state = system.state
            f = state.kinds == 0
            x = (state.positions[f]-ctx.scratch['interiorDomain'].min).cpu().numpy()
            rho = state.densities[f].cpu().numpy()
            probes = gauge_readings(x, rho, gauge_z, strip_weights)
            samples.append(dict(part=part_by_step[i], time_s=times[i], step=i, fluid=len(x), front_m=x[:, 0].max(),
                                min_clearance_m=np.min([x[:, 0], LENGTH-x[:, 0], x[:, 1]]),
                                P0=probes[0], P1=probes[1], P2=probes[2], P3=probes[3]))
            if len(samples)%100 == 0:
                write_csv(out/'samples.csv', samples)
        return {}

    case = replace(dambreakCase, configureScheme=configure, buildSystem=build, initialConditions=initialize,
                   timestep=timestep, diagnostics=observe)
    overrides = dict(mdbcNoPenShiftMode=boundary.contact if boundary else 'off')
    if scheme == 'deltaSPH':
        overrides['pressureForceTerm'] = 'nonConservative'
    spec = CaseSpec(caseName=case.name, scheme=scheme, params=dict(case.params)).merged(**case.defaults)
    spec = spec.merged(scheme=scheme, device='cuda:0', precision='float64', nx=120, L=HEIGHT, n_h=4.,
                       nSteps=stop, tLimit=times[stop], kernel='Wendland2', integrationScheme='symplecticEuler',
                       cudaGraph=False, cflFactor=.2, progress=False, plot=False, video=False, store=False,
                       exportRoot=str(out), params=dict(W=LENGTH, fillRatio=FILL/HEIGHT, fluidWidth=WIDTH/LENGTH,
                       wallPeriodic=False, alignBoundaryLattice=False, fullyPeriodic=False, semiPeriodic=False,
                       hydrostaticInit=False, alpha=.01, shifting=False, wallBC=boundary.velocity if boundary else 'freeSlip', obstacleActive=False,
                       referenceVelocity=C0*.1, machTarget=.1),
                       schemeOverrides=overrides)
    spec.save(out/'caseSpec.json')
    result = run(case, spec)
    write_csv(out/'samples.csv', samples)
    (out/'end.json').write_text(json.dumps(dict(steps=result.nSteps, time=result.trajectory[-1]['t'],
                                                 reason=result.stopReason, diverged=result.diverged))+'\n')
    assert not result.diverged and result.nSteps == stop
    np.testing.assert_allclose([r['t'] for r in result.trajectory], times[:stop+1], rtol=0, atol=1e-12)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('native', 'observer_log', 'output'):
        parser.add_argument(field, type=Path)
    parser.add_argument('scheme', choices=('DualSPHysics','deltaSPH'))
    parser.add_argument('--max-steps', type=int)
    parser.add_argument('--base-default-viscosity', action='store_true',
                        help='Use the base all-pair viscosity for a separate control')
    args = parser.parse_args()
    if args.base_default_viscosity and args.scheme != 'deltaSPH':
        parser.error('--base-default-viscosity applies only to deltaSPH')
    simulate(args.native, args.observer_log, args.output, args.scheme, args.max_steps, args.base_default_viscosity)
