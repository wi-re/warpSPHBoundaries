"""Measure physical polygon derivative coefficient loads on a square."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp

from fluxbridge_direct_adoption import resources
from fluxbridge_search_balance import measure
from warpSPHBoundaries.fluxbridge import DeviceSearch, FieldEvaluator, Geometry, PolynomialField
from warpSPHBoundaries.validation.execution import AllocationPeak, ResidentExecution
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots


def run(side, precision, device, degree, mode, window, verify_only=False, kernel="w2"):
    real = getattr(wp,precision)
    vec = wp.vec3 if precision=='float32' else wp.vec3d
    def array(data,dtype=real):
        return wp.array(np.asarray(data),dtype=dtype,device=device)

    axis = (np.arange(side,dtype=precision)+.5)/side
    x,y = np.meshgrid(axis,axis)
    positions = np.column_stack((x.ravel(),y.ravel()))
    n = len(positions)
    h = np.dtype(precision).type(2.6/side)
    world = array(positions)
    queries = array(np.pad(positions,((0,0),(0,1))),vec)
    supports = wp.full(n,h,dtype=real,device=device)
    volumes = wp.full(n,1/n,dtype=real,device=device)
    corners = np.array([[0,0],[1,0],[1,1],[0,1]])
    edges = array(np.stack((corners,np.roll(corners,-1,axis=0)),axis=1))
    geometry = Geometry.polygon(edges)
    domain = SimpleNamespace(dim=2,min=array([0,0]),max=array([1,1]),periodic=array([False,False],wp.bool))
    slots = makeHashMapSlots(n,domain,array([h]),device=device)
    grid = slots.update_device(world,supports)
    search = DeviceSearch(geometry,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,
                          cell_capacity=48*side+64,device=device)
    coefficients = np.array([[[1.,-.5],[.25,1.],[-.5,.75],[.25,.75],[-.125,.375],[.875,-.5],[.125,-.25],[-.25,.125],[.0625,.25],[-.125,.1875]]])
    coefficients = coefficients[:,:((degree+1)*(degree+2)//2)]
    field = PolynomialField(geometry,array(coefficients),degree=degree,origin=array([.5,.5]))
    bundle = mode=='bundle'
    derivative = {'gradient':(0,), 'hessian':(0,1), 'bundle':()}[mode]
    evaluator = FieldEvaluator(field,derivative=derivative,differential=bundle,hessian=bundle,
                               kernel=kernel,precision=precision,device=device,search=search)
    capacity = 16*side+64
    batch = evaluator.prepare_device(queries,supports,pair_capacity=capacity,transpose=True)
    result = wp.empty_like(evaluator.coefficients)
    host_loads = np.column_stack((positions[:,0]-.25,.75-positions[:,1]))
    if bundle:
        host_loads = {'gradient':np.stack((host_loads,-host_loads[:,::-1]),axis=2),
                      'laplacian':host_loads*.125}
        loads = {k:array(v) for k,v in host_loads.items()}
    else:
        loads = array(host_loads)

    def transpose():
        batch.transpose_device(loads,volumes,result)

    def complete():
        slots.update_device(world,supports)
        batch.update_device(queries,supports)
        if bundle:
            batch.launch(loads=loads,volumes=volumes,coefficient_loads=result)
        else:
            batch.launch()
            transpose()

    complete()
    batch.check()
    pair_count = batch.neighbors.check()
    accepted = result.numpy().astype(float)
    if bundle:
        work = sum(np.sum(batch.results[key].numpy().astype(float)*v) for key,v in host_loads.items())/n
    else:
        work = np.sum(batch.values.numpy().astype(float)*host_loads)/n
    budget = 1.e-5 if precision=='float32' else 1.e-10
    error = abs(np.sum(accepted*coefficients)-work)/(1+abs(work))
    assert error <= budget,(precision,side,degree,mode,error)
    actions = {'transpose':transpose,'complete':complete}
    if window:
        stream = evaluator.prepare_streamed_device(queries,supports,query_capacity=window,
                                                   pair_capacity=capacity,transpose=True)
        streamed = wp.empty_like(result)
        def windowed():
            slots.update_device(world,supports)
            stream.transpose_device(loads,volumes,streamed)
        windowed()
        stream.check()
        np.testing.assert_allclose(streamed.numpy(),accepted,rtol=budget,atol=budget)
        actions['windowed'] = windowed
    if verify_only:
        return dict(device=str(device),precision=precision,degree=degree,mode=mode,kernel=kernel,queries=n,work_error=error)
    timings = {key:measure(call,device,5) for key,call in actions.items()}
    with AllocationPeak() as peak:
        with ResidentExecution(device,allocations=True,precision=precision) as audit:
            complete()
            if window:
                windowed()
        wp.synchronize_device(device)
        allocations = peak.snapshot()
    row = dict(device=str(device),precision=precision,degree=degree,mode=mode,kernel=kernel,queries=n,pairs=pair_count,
               timings=timings,rates={key:pair_count/ms['milliseconds']/1000 for key,ms in timings.items()},
               work_error=error,pair_and_work_bytes=batch.pairs.capacity+batch.work.capacity,
               coefficient_partial_bytes=batch.coefficient_partials.capacity,native=allocations,
               launches=list(audit.launches.values()))
    if window:
        row['window_workspace_bytes'] = stream.workspace_bytes
    if len(batch.partial_actions)>1:
        row['phase_plan_bytes'] = sum(
            getattr(plan,name).capacity
            for _,plan in batch.partial_actions for name in plan._cls.vars
            if isinstance(getattr(plan,name),wp.array)
        )
    if device.is_cuda:
        row['resources'] = [resources(stage,device,batch.transpose_lanes) for stage,_ in batch.partial_actions]
    return row


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device')
    parser.add_argument('output',type=Path)
    parser.add_argument('sides',type=int,nargs='+')
    parser.add_argument('--kernel',choices=('w2','w4','w6','cubic'),default='w2')
    parser.add_argument('--degree',type=int,choices=(0,1,2,3),default=1)
    parser.add_argument('--mode',choices=('gradient','hessian','bundle'),required=True)
    parser.add_argument('--window',type=int)
    parser.add_argument('--verify-only',action='store_true',help='validate and compile without timing')
    args = parser.parse_args()
    device = wp.get_device(args.device)
    with args.output.open('w') as output:
        for side in args.sides:
            for precision in ('float32','float64'):
                row = run(side,precision,device,args.degree,args.mode,args.window,args.verify_only,args.kernel)
                print(json.dumps(row),file=output,flush=True)
                print(side,precision,row.get('rates',row['work_error']),flush=True)
