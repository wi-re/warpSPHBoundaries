"""Projection sampled-gravity dispatch inside accepted IISPH dam-break steps."""
from dataclasses import replace
from functools import wraps
import json,os
import pytest,torch
from warpSPH.runner import run as run_case
from warpSPH.cases.freeSurface.dambreak import dambreakCase
from warpSPHCore._backend import OPERATORS
from _liu_contract import close
pytestmark=pytest.mark.skipif(OPERATORS!='native',reason='native operator selection required')


def test_native_sampled_gravity_accepted_iisph_steps(monkeypatch):
    from warpSPH.modules.iisph.native import nt_projection
    from warpSPH.modules.iisph.wp_sampledGravity import _SAMPLED_GRAVITY
    from warpSPHCore.autograd.operator_spec import launchOperator
    from warpSPH.configurations.moduleConfigurations.surfaceDetection import SurfaceDetectionScheme,NormalSource
    original=nt_projection._gravity;backend=['native'];in_step=[False]
    calls={'native':0,'warp':0};step_calls={'native':[],'warp':[]};peaks={'native':0.,'warp':0.}
    def selected(ctx,extras):
        result=original(ctx,extras) if backend[0]=='native' else launchOperator(_SAMPLED_GRAVITY,ctx,**{k:v for k,v in extras.items() if k!='rowStart'})
        if in_step[0]:calls[backend[0]]+=1;peaks[backend[0]]=max(peaks[backend[0]],float(result.detach().abs().max()))
        return result
    monkeypatch.setattr(nt_projection,'_gravity',selected)
    def configure(ctx):
        dambreakCase.configureScheme(ctx)
        ctx.schemeConfig.iisph.boundaryPressure='contactShepard'
        ctx.schemeConfig.iisph.boundaryRepresentation='particles'
        surface=ctx.schemeConfig.surfaceDetectionConfig
        surface.active=True;surface.scheme=SurfaceDetectionScheme.ColorField;surface.normalSource=NormalSource.LambdaGrad
    def build(ctx):
        system=dambreakCase.buildSystem(ctx);step=ctx.stepFunction
        from types import SimpleNamespace
        from warpSPH.caseUtils.weaklyCompressible import analyticTankBody
        from warpSPH.boundary import buildBoundaryProvider
        from warpSPH.configurations.region import RegionType
        # Keep the existing sampled wall particles. This static contour is used
        # only to locate contacts for the sampled pressure/gravity extension.
        region=SimpleNamespace(type=RegionType.Boundary,representation=analyticTankBody(ctx.scratch['interiorDomain']))
        ctx.schemeConfig.boundaryProvider=buildBoundaryProvider([region],ctx.device)
        ctx.schemeConfig.boundaryProvider.rigidBodies=[]
        @wraps(step)
        def observed(*a,**k):
            in_step[0]=True;before=calls[backend[0]]
            try:return step(*a,**k)
            finally:in_step[0]=False;step_calls[backend[0]].append(calls[backend[0]]-before)
        ctx.bundle=replace(ctx.bundle,stepFunction=observed);return system
    fixture=replace(dambreakCase,configureScheme=configure,buildSystem=build)
    def run(name):
        backend[0]=name
        return run_case(fixture,device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),scheme='iisph',dim=2,nx=8,nSteps=3,maxDt=.0001,tLimit=.002,
            plot=False,video=False,store=False,progress=True,show=False,quiet=True,cudaGraph=False,pipelineOutputs=False)
    control=run('warp');native=run('native')
    print(json.dumps(dict(device=os.environ.get('WARPSPH_TEST_DEVICE','cpu'),precision=str(native.state.state.positions.dtype),timings={name:dict(wall_seconds=result.wallTime,mean_step_ms=float(result.series('stepTime_ms')[-result.nSteps:].mean()),last_two_step_ms=float(result.series('stepTime_ms')[-2:].mean()),step_ms=result.series('stepTime_ms')[-result.nSteps:].tolist(),steps=result.nSteps) for name,result in [('warp',control),('native',native)]},scope='Dispatch-observed three-step A/B; setup included; video omitted for this tiny fixture'),sort_keys=True),flush=True)
    assert control.nSteps==native.nSteps==3 and not control.diverged and not native.diverged
    assert calls['native']>0 and calls['native']==calls['warp'] and min(peaks.values())>0
    assert len(step_calls['native'])>=3 and step_calls['native']==step_calls['warp'] and all(n>0 for n in step_calls['native']+step_calls['warp'])
    for field in ('positions','velocities','pressures','densities','supports'):
        a,b=getattr(native.state.state,field),getattr(control.state.state,field);assert a.isfinite().all();close(a,b)
