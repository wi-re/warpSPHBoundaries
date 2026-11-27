"""Measure polygon P0 resistance, compact integrals and distributed torque."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp

from fluxbridge_direct_adoption import resources
from fluxbridge_search_balance import measure
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
from warpSPHBoundaries.fluxbridge import DeviceSearch, Geometry, ResistanceMaterial
from warpSPHBoundaries.validation.execution import AllocationPeak, ResidentExecution
from warpSPHBoundaries.validation.polygon_field import rectangle_monomials


def run(side, precision, device, kernel, framed, stream_capacity, layout="bounded"):
    real = getattr(wp,precision)
    vec = wp.vec3 if precision=='float32' else wp.vec3d
    def array(a,dtype=real):
        return wp.array(np.asarray(a),dtype=dtype,device=device)
    periodic = layout!='bounded'
    width=4. if periodic else 1.
    lower=-2. if periodic else 0.
    coords=lower+width*(np.arange(side,dtype=precision)+.5)/side
    x,y=np.meshgrid(coords,coords)
    positions=np.column_stack((x.ravel(),y.ravel()))
    n=len(positions)
    h=np.dtype(precision).type(width*(3. if periodic else 2.6)/side)
    support=wp.full(n,h,dtype=real,device=device)
    if layout=='spanning':
        corners=np.array([[-2,-1],[2,-1],[2,1],[-2,1]])
        seams=array([[3,1]],wp.int32)
        rectangles=[(-2.,2.,-1.,1.)]
        translation=np.zeros(2)
    elif layout=='compact':
        corners=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
        seams=None
        rectangles=[(1.25,2.25,-.5,.5)]
        translation=np.array([1.75,0.])
    else:
        corners=np.array([[0,0],[1,0],[1,1],[0,1]])
        seams=None
        translation=np.zeros(2)
    edges=array(np.stack((corners,np.roll(corners,-1,axis=0)),axis=1))
    mesh=Geometry.polygon(edges,periodic_seams=seams)
    domain=SimpleNamespace(dim=2,min=array([lower,lower]),max=array([lower+width,lower+width]),
                           periodic=array([periodic,False],wp.bool))
    slots=makeHashMapSlots(n,domain,array([h]),device=device)
    frame_options={}
    rotation=np.eye(2)
    if periodic:
        frame=array(translation),array(rotation)
        frame_options=dict(frame=frame,periodic=domain.periodic,domain_max=domain.max,image_capacity=64)
        world=array(positions)
    else:
        if framed:
            rotation=np.array([[0.,-1.],[1.,0.]])
            translation=np.array([1.,0.])
            frame=array(translation),array(rotation)
            frame_options={'frame':frame}
        world=array(positions@rotation.T+translation)
    query=array(np.pad(positions,((0,0),(0,1))),vec)
    grid=slots.update_device(world,support)
    search=DeviceSearch(mesh,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,
                        cell_capacity=(64 if periodic else 48)*side+64,device=device,**frame_options)
    frame_status=wp.zeros(1,dtype=int,device=device) if framed or periodic else None
    if framed or periodic:
        search.local_queries_device(world,out=query,status=frame_status)
    D = np.array([[1.5,.375],[.375,.75]])
    u = np.array([.625,.375])
    us = np.array([.25,-.25])
    m = 1/n
    velocity,mass = array(np.tile(u,(n,1))), wp.full(n,m,dtype=real,device=device)
    resistance_controls,skeleton_controls = array(D[None,None]),array(us[None,None])
    model = ResistanceMaterial(mesh,resistance_controls,skeleton_controls,velocity_degree=0)
    owner = model.compile(kernel=kernel,precision=precision,device=device,search=search)
    pair_capacity=(48 if periodic else 16)*side+64
    batch=owner.prepare_device(query,support,pair_capacity=pair_capacity)
    center = np.array([.25,.375])
    center_array = array((rotation@center+translation)[None])
    integrals = batch.prepare_integrals_device()
    bodies = batch.prepare_body_loads(array([0],wp.int32),1)
    def point():
        batch.apply_device(velocity,mass)
    def torque():
        bodies.apply_device(center_array,velocity=velocity,masses=mass)
    def prepare_queries():
        slots.update_device(world,support)
        if framed and not periodic:
            search.update_frame_device(*frame)
        if framed or periodic:
            search.local_queries_device(world,out=query,status=frame_status)

    def prepare():
        prepare_queries()
        batch.update_device(query,support)

    def complete():
        prepare()
        torque()
        integrals.launch()
    complete()
    batch.check()
    integrals.check()
    bodies.check()
    tol = 1.e-5 if precision=='float32' else 1.e-10
    chosen = [0,1,2,side+1,n//2,n//2+side//2,n-1]
    if periodic:
        from warpSPHBoundaries.fluxbridge import Request
        from warpSPHBoundaries.validation.periodic_power5 import periodic_reference
        anchors=((-2.,1.),(2.-width/side,-1.),(-2.,.5)) if layout=='spanning' else (
            (-1.75,.5),(1.25,-.5),(-2.,-.5))
        chosen.extend(int((x-lower)*side/width)+side*int((y-lower)*side/width) for x,y in anchors)
        weights=periodic_reference(rectangles,positions[chosen],np.full(len(chosen),h,dtype=precision),
                                   [Request((0,0))],kernel,96)[:,0]
    else:
        weights=np.array([rectangle_monomials([[0,0],[1,1]],positions[i].astype(float),float(h),center,
                                               ((0,0),),kernel,96)[0] for i in chosen])
    slip = u-us
    force = batch.force.numpy().astype(float)
    np.testing.assert_allclose(force[chosen],-m*weights[:,None]*(D@slip),rtol=tol,atol=tol*m)
    np.testing.assert_allclose(integrals.resistance.numpy()[chosen],weights[:,None,None]*D,rtol=tol,atol=tol)
    np.testing.assert_allclose(integrals.forcing.numpy()[chosen],weights[:,None]*(D@us),rtol=tol,atol=tol)
    body_force = bodies.force.numpy()[0]
    np.testing.assert_allclose(body_force,-rotation@force.sum(0),rtol=tol,atol=tol)
    centroid=np.zeros(2) if periodic else np.full(2,.5)
    arm=rotation@(centroid-center)
    np.testing.assert_allclose(bodies.torque.numpy()[0],arm[0]*body_force[1]-arm[1]*body_force[0],rtol=tol,atol=tol)
    calls = dict(prepare=prepare,point=point,integrals=integrals.launch,torque=torque,complete=complete)
    times = {name:measure(call,device,5) for name,call in calls.items()}
    pairs = batch.batch.neighbors.check()
    report = dict(device=str(device),precision=precision,kernel=kernel,framed=framed,layout=layout,side=side,queries=n,pairs=pairs,
                  times=times,rates={key:pairs/1000/value['milliseconds'] for key,value in times.items()},
                  torque_workspace_bytes=bodies.workspace_bytes,point_reduction_bytes=batch.energy_reduction.array_bytes,
                  moment_workspace_bytes=batch.batch.work.capacity+batch.batch.pairs.capacity)
    with AllocationPeak() as peak:
        with ResidentExecution(device,allocations=True,precision=precision) as audit:
            mesh.update_device(edges)
            search.rebuild_device()
            owner.update_device(resistance_controls,skeleton_controls)
            complete()
        wp.synchronize_device(device)
        report['warmed_execution'] = dict(native=peak.snapshot(),launches=list(audit.launches.values()))
    if stream_capacity is not None:
        stream = owner.prepare_streamed_device(query,support,query_capacity=stream_capacity,
                                               pair_capacity=pair_capacity)
        stream_body = stream.prepare_body_loads(array([0],wp.int32),1)
        def stream_point():
            stream.apply_device(velocity,mass)
        def stream_torque():
            stream_body.apply_device(center_array,velocity=velocity,masses=mass)
        def stream_complete():
            prepare_queries()
            stream_torque()
        stream_complete()
        stream.check()
        stream_body.check()
        for name in ('force','power','reaction','dissipation'):
            np.testing.assert_allclose(getattr(stream,name).numpy(),getattr(batch,name).numpy(),rtol=tol,atol=tol)
        np.testing.assert_allclose(stream_body.force.numpy(),bodies.force.numpy(),rtol=tol,atol=tol)
        np.testing.assert_allclose(stream_body.torque.numpy(),bodies.torque.numpy(),rtol=tol,atol=tol)
        timings = {name:measure(call,device,5) for name,call in (
            ('point',stream_point),('point_and_torque',stream_torque),('complete',stream_complete))}
        with AllocationPeak() as peak:
            with ResidentExecution(device,allocations=True,precision=precision) as audit:
                stream_complete()
            wp.synchronize_device(device)
            native = peak.snapshot()
        report['stream'] = dict(times=timings,rates={k:pairs/1000/v['milliseconds'] for k,v in timings.items()},
                                query_capacity=stream_capacity,windows=len(stream.windows),native=native,
                                workspace_bytes=stream.workspace_bytes,torque_workspace_bytes=stream_body.workspace_bytes,
                                launches=list(audit.launches.values()))
    if device.is_cuda:
        report['resources'] = {name:resources(k,device,block) for name,k,block in (
            ('point',batch.kernels.apply,256),('integrals',integrals.kernel,256),
            ('torque',bodies.kernels.partial_torque,bodies.lanes))}
        if bodies.kernels.cut_correction is not None:
            report['resources']['cut_correction']=resources(bodies.kernels.cut_correction,device,bodies.lanes)
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device')
    parser.add_argument('output',type=Path)
    parser.add_argument('side',nargs='+',type=int)
    parser.add_argument('--kernel',choices=('w2','w4','w6','cubic'),default='w2')
    parser.add_argument('--layout',choices=('bounded','compact','spanning'),default='bounded')
    parser.add_argument('--framed',action='store_true',help='include frame rebuild and local query projection')
    parser.add_argument('--stream-capacity',type=int,help='compare with bounded point-action windows')
    args = parser.parse_args()
    device = wp.get_device(args.device)
    with args.output.open('w') as output:
        for side in args.side:
            for precision in ('float32','float64'):
                row = run(side,precision,device,args.kernel,args.framed,args.stream_capacity,args.layout)
                print(json.dumps(row),file=output,flush=True)
                print(side,precision,row['rates'],flush=True)
