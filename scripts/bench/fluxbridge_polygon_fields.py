"""Compare a polygon's affine field and its three raw moments on a filled square."""
import argparse
import json
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import warp as wp

from warpSPHBoundaries.fluxbridge import (
    DeviceSearch, Evaluator, FieldEvaluator, Geometry, PolynomialField, Request, monomials,
)
from warpSPHBoundaries.validation.polygon_field import boundary_hessian
from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
from fluxbridge_direct_adoption import resources
from fluxbridge_search_balance import measure


@lru_cache(None)
def gauss_nodes(order):
    return np.polynomial.legendre.leggauss(order)


def square_gradient_reference(bounds, axis, order):
    """Independent C2 area mass and affine-field fluxes on a clipped unit-support square."""
    nodes, weights = gauss_nodes(order)
    lo, hi = np.asarray(bounds[:2]), np.asarray(bounds[2:])

    def kernel(x, y):
        r = np.hypot(x,y)
        return (7/np.pi)*np.maximum(1-r, 0)**4*(1+4*r)

    # Integrate positive Cartesian strips, splitting where a horizontal face
    # meets the circle. The sin map smooths the square-root limits at ±1.
    cuts = [lo[0], hi[0]]
    for y in lo[1], hi[1]:
        for x in (-np.sqrt(1-y*y), np.sqrt(1-y*y), 0.):
            if lo[0]<x<hi[0]:
                cuts.append(x)
    cuts = sorted(set(cuts))
    mass = 0.
    for left,right in zip(cuts,cuts[1:]):
        u = (np.pi/2)*nodes
        x = (left+right)/2+(right-left)*np.sin(u)/2
        wx = weights*np.cos(u)*(right-left)*np.pi/4
        cap = np.sqrt(1-x*x)
        bottom,top = np.maximum(-cap,lo[1]),np.minimum(cap,hi[1])
        # The odd radial powers are only finitely differentiable at the query.
        # Give the quadrature separate intervals on each side of that endpoint.
        middle = np.clip(0.,bottom,top)
        for y0,y1 in ((bottom,middle),(middle,top)):
            y = (y0+y1)[:,None]/2+(y1-y0)[:,None]*nodes/2
            mass += np.sum(wx * (y1-y0)/2 * (kernel(x[:,None],y)@weights))

    flux = np.zeros(3)
    other = 1-axis
    for face,sign in ((lo[axis],1),(hi[axis],-1)):
        cap = np.sqrt(1-face*face)
        bottom,top = max(-cap,lo[other]),min(cap,hi[other])
        if top<=bottom:
            continue
        cuts = [bottom,0.,top] if bottom<0<top else [bottom,top]
        for a,b in zip(cuts,cuts[1:]):
            t = (a+b)/2+(b-a)*nodes/2
            w = sign*(b-a)/2*weights*kernel(face,t)
            flux[0] += w.sum()
            flux[1+axis] += face*w.sum()
            flux[1+other] += w@t
    return mass,flux


def boundary_error(positions, h, derivative, coefficients, physical, actual, interior):
    """Check every edge and corner query against area quadrature and integration by parts."""
    rows = np.flatnonzero(~interior)
    xy = positions[rows].astype(float)
    bounds = np.clip(np.column_stack((-xy,1-xy))/h,-1.,1.)
    shapes, group = np.unique(bounds,axis=0,return_inverse=True)
    largest = dict(scaled_error=0., oracle_refinement=0.)
    axis = derivative[0]
    for i,shape in enumerate(shapes):
        ids = rows[group==i]
        def reference(order):
            mass,flux = square_gradient_reference(tuple(shape),axis,order)
            return (coefficients[1+axis]*mass + (flux[1:] @ coefficients[1:]) +
                    physical[ids]*(flux[0]/h))
        expected = reference(96)
        coarse = reference(64)
        errors = abs(actual[ids]-expected)/(1+abs(expected))
        j,c = np.unravel_index(np.argmax(errors),errors.shape)
        largest['oracle_refinement'] = max(largest['oracle_refinement'],
            float(np.max(abs(expected-coarse)/(1+abs(expected)))))
        if errors[j,c]>largest['scaled_error']:
            largest.update(scaled_error=float(errors[j,c]),component=int(c),query=int(ids[j]),
                           xy=xy[group==i][j].tolist(),expected=float(expected[j,c]),
                           actual=float(actual[ids[j],c]))
    return largest


def boundary_hessian_error(positions, h, coefficients, physical, actual, interior, kernel):
    rows = np.flatnonzero(~interior)
    xy = positions[rows].astype(float)
    bounds = np.clip(np.column_stack((-xy, 1-xy))/h, -1., 1.)
    shapes, group = np.unique(bounds, axis=0, return_inverse=True)
    largest = dict(scaled_error=0., oracle_refinement=0.)
    for i, (xlo, ylo, xhi, yhi) in enumerate(shapes):
        ids = rows[group == i]
        corners = np.array([[xlo,ylo],[xhi,ylo],[xhi,yhi],[xlo,yhi]])
        edges = np.stack((corners,np.roll(corners,-1,axis=0)),axis=1)
        def reference(order):
            weights = boundary_hessian(edges, np.zeros((1,2)), [1.], np.eye(3), np.zeros(2), kernel, order)[0]
            return (np.einsum('nc,ij->ncij', physical[ids], weights[:,:,0])/h**2
                    + np.einsum('ijk,kc->cij', weights[:,:,1:], coefficients[1:])/h)
        expected, coarse = reference(96), reference(64)
        errors = abs(actual[ids]-expected)/(1+abs(expected))
        j,c,u,v = np.unravel_index(np.argmax(errors),errors.shape)
        largest['oracle_refinement'] = max(largest['oracle_refinement'],
            float(np.max(abs(expected-coarse)/(1+abs(expected)))))
        if errors[j,c,u,v]>largest['scaled_error']:
            largest.update(scaled_error=float(errors[j,c,u,v]), component=int(c), axes=[int(u),int(v)],
                           query=int(ids[j]), xy=xy[group==i][j].tolist(),
                           expected=float(expected[j,c,u,v]), actual=float(actual[ids[j],c,u,v]))
    return largest


def run(side, precision, device, derivative=(), *, hessian=False, kernel='w2', transpose=False,
        stream_capacity=None, framed=False):
    real = getattr(wp, precision)

    def array(values, dtype=real):
        return wp.array(values, dtype=dtype, device=device)

    coordinates = (np.arange(side, dtype=precision) + 0.5) / side
    x, y = np.meshgrid(coordinates, coordinates)
    positions = np.column_stack((x.ravel(), y.ravel()))
    count = len(positions)
    h = 2.6 / side
    support = array(np.full(count, h, dtype=precision))
    domain = SimpleNamespace(dim=2, min=array([0., 0.]), max=array([1., 1.]),
                             periodic=array([False, False], wp.bool))
    slots = makeHashMapSlots(count, domain, array([h]), device=device)
    frame_options = {}
    if framed:
        center = np.array([1.,0.])
        rotation = np.array([[0.,-1.],[1.,0.]])
        frame = array(center),array(rotation)
        frame_options = {'frame':frame}
        planar = array(positions@rotation.T+center)
    else:
        planar = array(positions)
    grid = slots.update_device(planar, support)
    queries = array(np.pad(positions, ((0, 0), (0, 1))),
                    wp.vec3 if precision == 'float32' else wp.vec3d)
    corners = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]], dtype=precision)
    geometry = Geometry.polygon(array(np.stack((corners, np.roll(corners, -1, axis=0)), axis=1)))
    search = DeviceSearch(geometry, particle_grid=grid, cell_width=slots.hCell,
                          support_bound=array([h]), cell_capacity=48*side+64, device=device,**frame_options)
    local_status = wp.zeros(1,dtype=int,device=device) if framed else None
    if framed:
        search.local_queries_device(planar,out=queries,status=local_status)
    origin = np.array([.5, .5])
    coefficients = np.array([[1., -.5], [.25, 1.], [-.5, .75]])
    field = PolynomialField(geometry, array(coefficients[None]), degree=1, origin=array(origin))
    options = dict(kernel=kernel, precision=precision, device=device, search=search)
    pair_capacity = 16*side + 64
    owner = FieldEvaluator(field, derivative=derivative, differential=hessian, hessian=hessian, **options)
    batch = owner.prepare_device(queries,support,pair_capacity=pair_capacity,transpose=transpose)
    moments = [Request(alpha, derivative) for alpha in ((0, 0), (1, 0), (0, 1))]
    raw = Evaluator(geometry, moments, **options).prepare_device(queries, support, pair_capacity=pair_capacity)

    def prepare_queries():
        slots.update_device(planar, support)
        if framed:
            search.update_frame_device(*frame)
            search.local_queries_device(planar,out=queries,status=local_status)

    def prepare():
        prepare_queries()
        batch.update_device(queries, support)

    def complete():
        prepare()
        batch.launch()

    complete()
    batch.check()
    live = batch.neighbors.check()
    if framed:
        raw.update_device(queries,support)
    raw.launch()
    raw.check()
    values = raw.numpy().astype(float)
    interior = (positions.min(axis=1) > h) & (positions.max(axis=1) < 1-h)
    physical = coefficients[0] + (positions.astype(float)-origin) @ coefficients[1:]
    result = batch.numpy().astype(float)
    expected = physical * values[:, 0, None] + values[:, 1:] @ coefficients[1:]
    error = np.max(abs(expected-result) / (1+abs(expected)))
    interior_ref = coefficients[derivative[0]+1] if derivative else physical[interior]
    interior_error = np.max(abs(interior_ref-result[interior]) / (1+abs(interior_ref)))
    support_radius = float(np.dtype(precision).type(h))
    boundary = None
    if hessian:
        tensor = batch.results['hessian'].numpy().astype(float)
        boundary = boundary_hessian_error(positions,support_radius,coefficients,physical,tensor,interior,kernel)
        interior_error = max(interior_error, np.max(abs(tensor[interior])))
    elif derivative:
        boundary = boundary_error(positions,support_radius,derivative,coefficients,physical,result,interior)
    budget = 1e-5 if precision == 'float32' else 1e-10
    if boundary:
        assert boundary['oracle_refinement'] < budget, (side,precision,derivative,boundary)
    assert max(error,interior_error,boundary['scaled_error'] if boundary else 0.) < budget, (
        side,precision,derivative,error,interior_error,boundary)
    stages = {name: measure(call, device, 5)['milliseconds'] for name, call in
              [('prepare', prepare), ('raw', raw.launch), ('action', batch.launch), ('complete', complete)]}
    row = dict(derivative=derivative, hessian=hessian, kernel=kernel, framed=framed, device=str(device),
               precision=precision, side=side, queries=count,
               edge_pairs=live, stage_ms=stages, query_Ms=count/stages['action']/1e3,
               edge_Ms=live/stages['action']/1e3, complete_edge_Ms=live/stages['complete']/1e3,
               raw_bytes=raw.bytes, field_bytes=batch.bytes,
               pair_and_work_bytes=[batch.pairs.capacity, batch.work.capacity],
               max_scaled_error=float(error), interior_error=float(interior_error), boundary=boundary)
    if device.is_cuda:
        row['resources'] = resources(batch.contract_polygon, device, 256)
    if transpose:
        volumes_cpu = np.full(count,1/count,dtype=precision)
        loads_cpu = np.column_stack((positions[:,0]-.25,.75-positions[:,1])).astype(precision)
        volumes, loads = array(volumes_cpu), array(loads_cpu)
        output = wp.empty_like(owner.coefficients)
        def assemble():
            batch.transpose_device(loads,volumes,output)
        def complete_transpose():
            prepare()
            assemble()
        assemble()
        batch.check()
        weights = values.copy()
        weights[:,1:] += (positions.astype(float)-origin)*values[:,0,None]
        expected_loads = weights.T @ (loads_cpu.astype(float)*volumes_cpu[:,None].astype(float))
        actual_loads = output.numpy()[0]
        np.testing.assert_allclose(actual_loads,expected_loads,rtol=budget,atol=budget)
        work = np.sum(result*loads_cpu.astype(float)*volumes_cpu[:,None].astype(float))
        np.testing.assert_allclose(work,np.sum(actual_loads*coefficients),rtol=budget,atol=budget)
        assembled = measure(assemble,device,5)['milliseconds']
        complete_ms = measure(complete_transpose,device,5)['milliseconds']
        row['transpose'] = dict(action_ms=assembled,complete_ms=complete_ms,
                                action_M_pairs_s=live/assembled/1000,complete_M_pairs_s=live/complete_ms/1000,
                                partial_bytes=batch.coefficient_partials.capacity,
                                max_scaled_error=float(np.max(abs(actual_loads-expected_loads)/(1+abs(expected_loads)))))
        if device.is_cuda:
            row['transpose']['resources'] = resources(batch.field_api.partials,device,batch.transpose_lanes)
    if stream_capacity is not None:
        from warpSPHBoundaries.validation.execution import AllocationPeak, ResidentExecution
        stream = owner.prepare_streamed_device(queries,support,query_capacity=stream_capacity,
                                               pair_capacity=pair_capacity,transpose=transpose)
        def complete_stream():
            prepare_queries()
            stream.launch()
        complete_stream()
        stream.check()
        reference = batch.results if hessian else {'values':batch.values}
        for name,value in stream.outputs.items():
            np.testing.assert_allclose(value.numpy(),reference[name].numpy(),rtol=budget,atol=budget)
        if transpose:
            def stream_transpose():
                stream.transpose_device(loads,volumes,output)
            stream_transpose()
            stream.check()
            np.testing.assert_allclose(output.numpy()[0],expected_loads,rtol=budget,atol=budget)
        with AllocationPeak() as peak:
            with ResidentExecution(device,allocations=True,precision=precision) as audit:
                complete_stream()
                if transpose:
                    stream_transpose()
            wp.synchronize_device(device)
            native = peak.snapshot()
        calls = {'action':stream.launch,'complete':complete_stream}
        if transpose:
            calls['transpose_with_values'] = stream_transpose
        times = {name:measure(call,device,5) for name,call in calls.items()}
        row['stream'] = dict(query_capacity=stream_capacity,windows=len(stream.windows),
                             workspace_bytes=stream.workspace_bytes,total_bytes=stream.bytes,
                             times=times,edge_Ms={k:live/v['milliseconds']/1000 for k,v in times.items()},
                             native=native,launches=list(audit.launches.values()))
    return row


def run_periodic_field(side,precision,device,kernel,layout,degree=0):
    from warpSPHBoundaries.validation.execution import AllocationPeak, ResidentExecution
    from warpSPHBoundaries.validation.periodic_power5 import fixture, periodic_reference

    real=getattr(wp,precision)
    vec=wp.vec3 if precision=='float32' else wp.vec3d
    array=lambda data,dtype=real: wp.array(data,dtype=dtype,device=device)
    directed,seams,rectangles,center,_=fixture(layout)
    if degree:
        vertices=np.array([[-1.875,-.5],[1.875,-.5],[1.875,.5],[-1.875,.5]])
        directed=np.stack((vertices,np.roll(vertices,-1,axis=0)),axis=1)
    corners=-2.+4.*(np.arange(side,dtype=precision)+.5)/side
    xx,yy=np.meshgrid(corners,corners)
    positions=np.column_stack((xx.ravel(),yy.ravel()))
    size=len(positions)
    radius=np.dtype(precision).type(12./side)
    support=wp.full(size,radius,dtype=real,device=device)
    world=array(positions)
    domain=SimpleNamespace(dim=2,min=array([-2.,-2.]),max=array([2.,2.]),periodic=array([True,False],wp.bool))
    slots=makeHashMapSlots(size,domain,array([radius]),device=device)
    grid=slots.update_device(world,support)
    geometry=Geometry.polygon(array(directed),periodic_seams=None if seams is None else array(seams,int))
    search=DeviceSearch(geometry,particle_grid=grid,cell_width=slots.hCell,support_bound=slots.radius,
                        cell_capacity=64*side+64,device=device,frame=(array(center),array(np.eye(2))),
                        periodic=domain.periodic,domain_max=domain.max,image_capacity=64)
    queries=wp.empty(size,dtype=vec,device=device)
    status=wp.empty(1,dtype=int,device=device)
    search.local_queries_device(world,out=queries,status=status)
    origin=np.array([.125,-.25],dtype=precision)
    alphas = monomials(2, degree)
    coefficients = np.array([[1.375, -.625], [.5, -2.], [-1., .125],
                             [.125, .25], [-.375, .0625], [.1875, -.125],
                             [-.1875, .03125], [.0625, .125], [.125, -.1875],
                             [-.0625, .09375]], dtype=precision)[:len(alphas)]
    field=PolynomialField(geometry,array(coefficients[None]),degree=degree,origin=array(origin))
    owner=FieldEvaluator(field,kernel=kernel,precision=precision,device=device,search=search,
                         differential=True,hessian=True)
    batch=owner.prepare_device(queries,support,pair_capacity=48*side+64,transpose=True)
    host_load=np.stack((positions[:,0]/4.,positions[:,1]/4.),axis=-1)
    gradient_load=np.stack((host_load,host_load+.25),axis=-1)
    hessian_load=np.stack((gradient_load,.5-gradient_load),axis=-1)
    physical_loads={'interpolation':host_load,'gradient':gradient_load,'hessian':hessian_load}
    loads={key:array(value,batch.results[key].dtype) for key,value in physical_loads.items()}
    volumes=wp.full(size,1./size,dtype=real,device=device)
    reaction=wp.empty_like(owner.coefficients)

    def prepare():
        slots.update_device(world,support)
        search.local_queries_device(world,out=queries,status=status)
        batch.update_device(queries,support)

    def assemble():
        batch.transpose_device(loads,volumes,reaction)

    def complete():
        prepare()
        batch.launch(loads=loads,volumes=volumes,coefficient_loads=reaction)

    complete()
    batch.check()
    pairs=batch.neighbors.check()
    sites=((-2.,1.),(-.75,.25),(.75,0.),(1.,-.5)) if layout=='spanning' else (
        (-2.,.5),(1.25,.5),(-1.75,.25),(-1.75,.4375))
    if degree:
        sites=((-0.375,.4375),(-.125,.5),(-.25,-.5),(.25,-.125))
    sample=[int((x+2)*side/4)+side*int((y+2)*side/4) for x,y in sites]
    derivatives=((),(0,),(1,),(0,0),(0,1),(1,1))
    if degree:
        from warpSPHBoundaries.validation.polygon_field import rectangle_monomials
        bounds=vertices[[0,2]]
        expected=np.array([[sum(rectangle_monomials(bounds,q.astype(float)-center-[4*image,0],radius,origin,
                                                   alphas,kernel,96,d) for image in (-1,0,1))
                            @coefficients[:,0]*float(radius)**len(d) for d in derivatives] for q in positions[sample]])
    else:
        requests=[Request((0,0),d) for d in derivatives]
        expected=periodic_reference(rectangles,positions[sample],np.full(len(sample),radius,dtype=precision),
                                    requests,kernel,96)*coefficients[0,0]
    result=batch.results
    recovered=np.column_stack((result['interpolation'].numpy()[sample,0],
                               result['gradient'].numpy()[sample,0,:]*float(radius),
                               result['hessian'].numpy()[sample,0,:,:][:,(0,0,1),(0,1,1)]*float(radius)**2))
    budget=1.e-5 if precision=='float32' else 1.e-10
    error=float(np.max(np.abs(recovered-expected)/(1+np.abs(expected))))
    assert error<=budget,(layout,side,precision,kernel,error)
    action_work=sum(np.sum(result[key].numpy()*value)/size for key,value in physical_loads.items())
    coefficient_work=np.sum(reaction.numpy()[0]*coefficients)
    np.testing.assert_allclose(action_work,coefficient_work,rtol=budget,atol=budget)

    with AllocationPeak() as peak:
        with ResidentExecution(device,allocations=True,precision=precision) as audit:
            complete()
        wp.synchronize_device(device)
        native=peak.snapshot()
    calls={'forward':batch.launch,'coefficient_loads':assemble,'complete_joint':complete}
    times={name:measure(call,device,5) for name,call in calls.items()}
    row=dict(layout=layout,degree=degree,device=str(device),precision=precision,kernel=kernel,side=side,
             queries=size,pairs=pairs,max_scaled_error=error,times=times,
             rates={name:pairs/record['milliseconds']/1000 for name,record in times.items()},
             pair_and_work_bytes=batch.pairs.capacity+batch.work.capacity,
             partial_bytes=batch.coefficient_partials.capacity,native=native,launches=list(audit.launches.values()))
    if device.is_cuda:
        row['resources'] = {
            'forward': [resources(kernel, device, 256) for kernel, _ in batch.forward_actions],
            'coefficient_loads': [resources(kernel, device, batch.transpose_lanes)
                                  for kernel, _ in batch.partial_actions],
        }
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device')
    parser.add_argument('output')
    parser.add_argument('--axis', type=int, choices=(0,1), help='integrate one query-coordinate kernel derivative')
    parser.add_argument('--hessian', action='store_true', help='evaluate the full P1 value, gradient and Hessian bundle')
    parser.add_argument('--transpose', action='store_true', help='time physical P1 coefficient assembly')
    parser.add_argument('--stream-capacity', type=int, help='compare with fixed-capacity resident windows')
    parser.add_argument('--framed', action='store_true', help='include a rigid transform and frame rebuild')
    parser.add_argument('--kernel', choices=('w2','w4','w6','cubic'), default='w2')
    parser.add_argument('--sides', type=int, nargs='+')
    parser.add_argument('--periodic-constant', choices=('compact','spanning'), help='time the periodic P0 jet and physical coefficient loads')
    parser.add_argument('--periodic-affine',action='store_true',help='time the compact periodic P1 jet and physical coefficient loads')
    parser.add_argument('--periodic-quadratic', action='store_true')
    parser.add_argument('--periodic-cubic-field', action='store_true')
    args = parser.parse_args()
    if args.axis is not None and (args.hessian or args.kernel != 'w2'):
        parser.error('the single-axis oracle covers the C2 gradient')
    if args.transpose and (args.axis is not None or args.hessian):
        parser.error('coefficient assembly uses the value action')
    device = wp.get_device(args.device)
    sides = args.sides or ([128, 512, 1024, 2048] if device.is_cuda else [128, 256])
    with wp.ScopedDevice(device), open(args.output, 'w') as output:
        for side in sides:
            for precision in ('float32', 'float64'):
                if args.periodic_cubic_field:
                    row = run_periodic_field(side,precision,device,args.kernel,'compact',degree=3)
                elif args.periodic_quadratic:
                    row = run_periodic_field(side,precision,device,args.kernel,'compact',degree=2)
                elif args.periodic_affine:
                    row = run_periodic_field(side,precision,device,args.kernel,'compact',degree=1)
                elif args.periodic_constant:
                    row = run_periodic_field(side,precision,device,args.kernel,args.periodic_constant)
                else:
                    row = run(side, precision, device, () if args.axis is None else (args.axis,),
                              hessian=args.hessian, kernel=args.kernel, transpose=args.transpose,
                              stream_capacity=args.stream_capacity, framed=args.framed)
                print(json.dumps(row), file=output, flush=True)
