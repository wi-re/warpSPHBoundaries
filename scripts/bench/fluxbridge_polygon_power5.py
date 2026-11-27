"""Scale direct polygon P0 fifth-power kernel jets through the public evaluator."""
import argparse
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp

from fluxbridge_direct_adoption import resources
from fluxbridge_search_balance import measure
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request, monomials
from warpSPHBoundaries.validation.execution import AllocationPeak, ResidentExecution
from warpSPHBoundaries.validation.periodic_power5 import fixture, periodic_reference, whole_support
from warpSPHBoundaries.validation.power5 import polygon_c6_power5_gradient, polygon_c6_power5_hessian, scalar_oracle
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots


def run(side,precision,device,kernel,verify_only=False,operator="gradient",layout="bounded",solid="inside"):
    real = getattr(wp,precision)
    vec = wp.vec3 if precision=='float32' else wp.vec3d
    def array(values,dtype=real):
        return wp.array(values,dtype=dtype,device=device)
    periodic = layout!='bounded'
    if periodic:
        directed,seams,rectangles,center,_ = fixture(layout)
        low,high = [-2.,-2.],[2.,2.]
        period = 4.
    else:
        corners = np.array([[0,0],[1,0],[1,1],[0,1]])
        directed = np.stack((corners,np.roll(corners,-1,axis=0)),axis=1)
        seams = None
        low,high = [0.,0.],[1.,1.]
        period = 1.
    source = array(directed)
    mesh = Geometry.polygon(source,solid=solid,periodic_seams=None if seams is None else array(seams,wp.int32))
    coord = low[0]+period*(np.arange(side,dtype=precision)+.5)/side
    x,y = np.meshgrid(coord,coord)
    positions = np.column_stack((x.ravel(),y.ravel()))
    n = len(positions)
    weighted_mixed = operator in ('weighted-mixed','weighted-mixed-hessian')
    viscosity = operator.startswith('viscosity-')
    viscosity_mixed = viscosity and operator.endswith('-mixed')
    coupled = weighted_mixed or viscosity_mixed or operator in ('shift','mixed','p1')
    h = np.dtype(precision).type(period*(3.0 if kernel=='w6' or coupled or periodic else 2.6)/side)
    supports = wp.full(n,h,dtype=real,device=device)
    domain = SimpleNamespace(dim=2,min=array(low),max=array(high),periodic=array([periodic,False],wp.bool))
    world = array(positions)
    queries = wp.empty(n,dtype=vec,device=device) if periodic else array(np.pad(positions,((0,0),(0,1))),vec)
    slots = makeHashMapSlots(n,domain,array([h]),device=device)
    grid = slots.update_device(world,supports)
    image_options = dict(frame=(array(center),array(np.eye(2))),periodic=domain.periodic,domain_max=domain.max,
                         image_capacity=64) if periodic else {}
    search = DeviceSearch(mesh,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,
                          cell_capacity=64*side+64,device=device,**image_options)
    if periodic:
        frame_status=wp.empty(1,dtype=int,device=device)
        search.local_queries_device(world,out=queries,status=frame_status)
    selectors = {
        'scalar': ((),),
        'gradient': ((0,),(1,)),
        'hessian': ((0,0),(0,1),(1,1)),
        'jet': ((),(0,),(1,),(0,0),(0,1),(1,1)),
    }.get(operator,()) if kernel=='w6' or periodic else ((),(0,),(1,),(0,0),(0,1),(1,1))
    z = (0,0)
    requests = [Request(z,item,profile='kernel_power5') for item in selectors]
    weighted = operator in ('weighted-scalar','weighted-gradient','weighted-xy','weighted-hessian')
    if weighted:
        requests = [Request(a,profile='kernel_power5') for a in ((1,0),(0,1))]
        if operator=='weighted-xy':
            requests = [Request((1,1),profile='kernel_power5')]
        if operator=='weighted-hessian':
            requests = [Request(a,d,profile='kernel_power5') for a in ((1,0),(0,1)) for d in ((0,0),(0,1),(1,1))]
        if operator=='weighted-gradient':
            requests.extend(Request(a,(i,),profile='kernel_power5') for a in ((1,0),(0,1)) for i in range(2))
    if coupled:
        requests = [
            Request(z), *(Request(z,(axis,)) for axis in range(2)),
            *(Request(alpha,(axis,)) for alpha in ((1,0),(0,1)) for axis in range(2)),
            *(Request(z,(axis,),profile='cone') for axis in range(2)),
            Request(z,(0,0)), Request(z,(1,1)),
            *(Request(z,(axis,),profile='kernel_power5') for axis in range(2)),
            Request(z,profile='support'),
        ]
        if weighted_mixed or operator=='p1':
            requests.extend((Request((1,0)),Request((0,1))))
        if weighted_mixed or operator=='mixed':
            requests.extend((Request(z,(0,1)), Request(z,profile='kernel_power5'),
                             *(Request(z,d,profile='kernel_power5') for d in ((0,0),(0,1),(1,1)))))
    if weighted_mixed:
        requests.extend(Request(a,d,profile='kernel_power5') for a in ((1,0),(0,1)) for d in ((),(0,),(1,)))
        if operator=='weighted-mixed-hessian':
            requests.extend(Request(a,d,profile='kernel_power5') for a in ((1,0),(0,1))
                            for d in ((0,0),(0,1),(1,1)))
    if viscosity:
        morris = operator.startswith('viscosity-morris')
        powers = monomials(2, 2) if morris else tuple(a for a in monomials(2, 4) if sum(a) >= 2)
        profile = 'viscosity_morris' if morris else 'viscosity_alpha'
        if not viscosity_mixed:
            requests = []
        requests.extend(Request(alpha, profile=profile) for alpha in powers)
    options = dict(kernel=kernel,precision=precision,device=device,search=search)
    ev = Evaluator(mesh,requests,**options)
    batch = ev.prepare_device(queries,supports,pair_capacity=48*side+64 if periodic else 16*side+64)
    def update_hash():
        slots.update_device(world,supports)
    def update_neighbors():
        if periodic:
            search.local_queries_device(world,out=queries,status=frame_status)
        batch.update_device(queries,supports)
    def update_geometry():
        mesh.update_device(source)
        search.rebuild_device()
    def complete():
        update_hash()
        update_neighbors()
        batch.launch()
    complete()
    batch.check()
    sample = [0,1,2,side+1,n//2,n//2+side//2,n-1]
    if periodic:
        anchors = ((-2.,.5),(1.25,.5),(-1.75,.25)) if layout=='compact' else (
            (-2.,1.),(-.75,.25),(-.75,1.),(.75,-.25),(1.25,0.),(1.,-.5))
        for px,py in anchors:
            i,j = [int((v+2.)*side/4.) for v in (px,py)]
            sample.append(i+j*side)
    normalized = batch.values.numpy()[sample].astype(float)
    normalized *= np.array([float(h)**(-request.scale) for request in requests])
    points = positions[sample]
    def reference(order):
        if periodic:
            return periodic_reference(rectangles,points,np.full(len(points),h,dtype=precision),
                                      requests,kernel,order)
        normalized_points = points.astype(float)/float(h)
        if coupled:
            values = np.zeros((len(points),len(requests)))
            for i,p in enumerate(normalized_points):
                for profile in ('kernel','cone','support','kernel_power5'):
                    for c,r in enumerate(requests):
                        if r.profile==profile:
                            values[i,c] = scalar_oracle(corners/float(h),p,order,kernel=kernel,
                                                        profile=profile,alpha=r.alpha,derivative=r.derivative)
            return values
        if kernel=='w6' and operator in ('gradient','hessian'):
            rule = polygon_c6_power5_gradient if operator=='gradient' else polygon_c6_power5_hessian
            return np.array([rule(directed,p,h,order).sum(0) for p in positions[sample]],dtype=float)*float(h)**(-requests[0].scale)
        triangles = corners[[[0,1,2],[0,2,3]]]/float(h)
        return np.array([[sum(scalar_oracle(triangle,p,order,kernel=kernel,alpha=r.alpha,derivative=r.derivative)
                              for triangle in triangles) for r in requests] for p in normalized_points])
    expected,coarse = reference(96),reference(64)
    if solid=='outside':
        full=whole_support(requests,kernel)
        expected,coarse=full-expected,full-coarse
    budget = 1.e-5 if precision=='float32' else 1.e-10
    scale = 1+abs(expected)
    refinement,error = (abs(expected-coarse)/scale).max(),(abs(normalized-expected)/scale).max()
    assert max(refinement,error) <= budget,(side,precision,kernel,refinement,error,normalized,expected)
    pairs = batch.neighbors.check()
    if verify_only:
        return dict(device=str(device),precision=precision,kernel=kernel,operator=operator,layout=layout,side=side,
                    queries=n,pairs=pairs,solid=solid,error=error,refinement=refinement)
    calls = dict(prepared=batch.launch,complete=complete)
    if kernel!='w6' and not coupled and not periodic and not weighted:
        for label,slice_ in (('scalar',slice(1)),('gradient',slice(1,3)),('hessian',slice(3,6))):
            selected = Evaluator(mesh,requests[slice_],**options).prepare_device(queries,supports,pair_capacity=16*side+64)
            selected.launch()
            selected.check()
            calls[label] = selected.launch
    times = {label:measure(call,device,5) for label,call in calls.items()}
    row = dict(device=str(device),precision=precision,kernel=kernel,operator=operator,layout=layout,side=side,queries=n,pairs=pairs,solid=solid,times=times,
               rates={k:pairs/v['milliseconds']/1000 for k,v in times.items()},error=error,refinement=refinement,
               pair_and_work_bytes=batch.pairs.capacity+batch.work.capacity)
    if kernel=='w6' or coupled or periodic or weighted:
        stages = dict(hash=update_hash, search=update_neighbors, geometry=update_geometry)
        row['stages'] = {label:measure(call,device,5) for label,call in stages.items()}
        row['output_bytes'] = n*len(requests)*np.dtype(precision).itemsize
    if coupled:
        action_names = ('powered_scalar','powered_gradient','powered_hessian')
        orders = sorted({len(r.derivative) for r in requests if r.profile=='kernel_power5'})
        inputs = [batch.q,batch.h,ev.facets,ev.starts,batch.offsets,batch.pe,batch.shifts,
                  batch.status,batch.values]
        stage_names = tuple(action_names[i] for i in orders)
        if weighted_mixed:
            stage_names += ('weighted_values','weighted_diagonal_mass','weighted_gradients')
            if periodic and (kernel=='cubic' or solid=='outside'):
                stage_names += ('weighted_periodic_gradient',)
            if precision=='float32' and (kernel=='cubic' or periodic):
                stage_names += ('weighted_exterior_gradients',)
            if operator=='weighted-mixed-hessian':
                stage_names += ('weighted_hessian',)
                if precision=='float32':
                    stage_names += ('weighted_exterior_hessian',)
        stages = {name:partial(wp.launch,k,n,inputs=[*inputs,getattr(mesh,'cut_chart',None)],device=device)
                  for name,k in zip(stage_names,ev.polygon_powered_actions)}
        stages['ordinary'] = partial(wp.launch,ev.polygon_ordinary_action,n,
                                     inputs=[*inputs,ev.plan,getattr(mesh,'cut_chart',None),None],device=device)
        row['integration_stages'] = {name:measure(call,device,5) for name,call in stages.items()}
    with AllocationPeak() as peak:
        with ResidentExecution(device,allocations=True,precision=precision) as audit:
            update_geometry()
            complete()
        wp.synchronize_device(device)
        row['native'] = peak.snapshot()
        row['launches'] = list(audit.launches.values())
    if device.is_cuda:
        stages = ev.polygon_powered_actions
        ordinary = getattr(ev,'polygon_ordinary_action',None)
        if batch.indexed_viscosity_actions is not None:
            stages += batch.indexed_viscosity_actions
        elif ordinary is not None:
            stages += (ordinary,)
        row['resources'] = [resources(k,device,256) for k in stages]
    return row


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device')
    parser.add_argument('output',type=Path)
    parser.add_argument('side',nargs='+',type=int)
    parser.add_argument('--kernel',default='cubic',choices=('cubic','w2','w4','w6'))
    parser.add_argument('--operator',default='gradient',choices=('scalar','gradient','hessian','jet','shift','mixed','p1','weighted-scalar','weighted-gradient','weighted-mixed','weighted-mixed-hessian','weighted-xy','weighted-hessian','viscosity-morris','viscosity-alpha','viscosity-morris-mixed','viscosity-alpha-mixed'))
    parser.add_argument('--layout',default='bounded',choices=('bounded','compact','spanning'))
    parser.add_argument('--precision',choices=('float32','float64'))
    parser.add_argument('--solid',default='inside',choices=('inside','outside'))
    parser.add_argument('--verify-only',action='store_true',help='compile and validate without timing')
    args = parser.parse_args()
    if args.operator.startswith('viscosity-') and (args.layout == 'bounded' or args.solid == 'outside'):
        parser.error('viscosity scaling uses occupied periodic polygons')
    device = wp.get_device(args.device)
    precisions = (args.precision,) if args.precision else ('float32','float64')
    with args.output.open('w') as out:
        for side in args.side:
            for precision in precisions:
                entry = run(side,precision,device,args.kernel,args.verify_only,args.operator,args.layout,args.solid)
                print(json.dumps(entry),file=out,flush=True)
                print(side,precision,entry.get('rates'),entry['error'],flush=True)
