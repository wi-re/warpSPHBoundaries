"""Replay nearest contact through warpSPH's existing local mirror wall law."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import warp as wp

from warpSPH.modules.analyticBoundary.viscosity import mirrorViscousAcceleration
from warpSPH.modules.analyticBoundary.fluxbridgeActions import bindRigidBodyLoads
from warpSPH.rigidBody.stages import advanceBodies
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.validation.particle_hash import ParticleHashFixture
from warpSPHBoundaries.validation.polygon_field import shape_profile


def boundary_trace(edges, query, support, order):
    """Independent C2 gradient and Laplacian on translated world segments."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    gradient, laplacian = np.zeros(2), 0.
    for a,b in (edges-query)/support:
        span = np.linalg.norm(b-a)
        tangent = (b-a)/span
        normal = np.array([tangent[1],-tangent[0]])
        offset, foot = a@normal, -a@tangent
        if abs(offset) >= 1:
            continue
        reach = np.sqrt(1-offset*offset)
        lo,hi = max(0,foot-reach), min(span,foot+reach)
        if lo >= hi:
            continue
        points = a + ((lo+hi)/2+(hi-lo)/2*nodes[:,None])*tangent
        radius = np.linalg.norm(points,axis=1)
        shape,slope = shape_profile(radius,'w2')
        measure = (hi-lo)/2*weights
        gradient -= normal*np.dot(shape,measure)/support
        radial = np.divide(slope,radius,out=np.zeros_like(radius),where=radius!=0)
        laplacian += offset*np.dot(radial,measure)/support**2
    return gradient,laplacian


def nearest(edges, x, center, linear, spin):
    best = None
    for image in range(-3,4):
        shift = np.array([4*image,0])
        for feature,(a,b) in enumerate(edges+shift):
            tangent = b-a
            t = np.clip((x-a)@tangent/(tangent@tangent),0,1)
            p = a+t*tangent
            d = np.linalg.norm(x-p)
            lever = p-(center+shift)
            value = (d, feature, p, linear+spin*np.array([-lever[1],lever[0]]))
            if best is None or (d,feature) < best[:2]:
                best = value
    return best


def run(device, precision):
    real = getattr(wp,precision)
    torch_dtype = getattr(torch,precision)
    vec = wp.vec3 if precision == 'float32' else wp.vec3d
    cast = np.dtype(precision).type

    def array(a,dtype=real):
        return wp.array(np.asarray(a),dtype=dtype,device=device)

    q = np.array([[2.,.125],[-2.125,.1875],[1.75,.125],[1.875,.25],
                  [1.9375,.9375],[2.0625,.3125],[1.5,.1875]],dtype=precision)
    h = np.full(len(q), .25, dtype=precision)
    q_projected = q.copy()
    q_projected[:,0] = (q_projected[:,0]+2)%4-2
    grid = ParticleHashFixture(q_projected,h,device=device,precision=precision,qmin=(-2,-2),
                               cells=(8,8),width=.5,bound=.25)
    positions, support = array(q), array(h)
    period, upper = array([True, False],bool), array([2,2])
    wall = np.array([[-2,-.5],[2,-.5],[2,0],[-2,0]],dtype=precision)
    square = np.array([[-.25,-.25],[.25,-.25],[.25,.25],[-.25,.25]],dtype=precision)
    lower_center, square_center = np.array([0,0],dtype=precision), np.array([1.8125,.625],dtype=precision)
    lower_r, square_r = np.eye(2,dtype=precision), np.array([[.8,-.6],[.6,.8]],dtype=precision)
    lower_speed, square_speed = np.array([.375,-.25],dtype=precision), np.array([.125,.375],dtype=precision)
    spin = cast(1.25)
    requests = [Request((0,0),(0,)),Request((0,0),(1,)),Request((0,0),(0,0)),Request((0,0),(1,1))]
    status = wp.empty(1, dtype=int, device=device)

    def build(vertices, center, rotation, linear, omega, seams=None):
        source = array(vertices[[[0,1,2],[0,2,3]]])
        mesh = Geometry(source,2,boundary_sides=array([0,1,4,5],int),
                        periodic_seams=array(seams,int) if seams is not None else None)
        search = DeviceSearch(mesh,particle_grid=grid,cell_width=grid.width,support_bound=grid.bound,
                              frame=(array(center),array(rotation)),periodic=period,domain_max=upper,
                              cell_capacity=2048,image_capacity=64,device=device)
        qlocal = wp.empty(len(q),dtype=vec,device=device)
        search.local_queries_device(positions,out=qlocal,status=status)
        ev = Evaluator(mesh,requests,precision=precision,device=device,search=search)
        batch = ev.prepare_device(qlocal,support,pair_capacity=128)
        batch.launch()
        batch.check()
        return batch,array(linear),array([omega])

    lower = build(wall,lower_center,lower_r,lower_speed,0,[[3,1]])
    rotating = build(square,square_center,square_r,square_speed,spin)
    body_ids, flags = wp.empty(len(q),dtype=int,device=device), wp.empty(len(q),dtype=bool,device=device)
    feature = wp.empty(len(q),dtype=int,device=device)
    distance = wp.empty(len(q),dtype=real,device=device)
    # Torch owns the storage consumed by warpSPH. Warp receives zero-copy views
    # of the exact output dtype and writes the hit velocity on the same stream.
    point, normal, wall_velocity = [torch.empty((len(q),3),dtype=torch_dtype,device=str(device)) for _ in range(3)]
    particle = torch.tensor([-.5,.25],dtype=torch_dtype,device=str(device)).expand(len(q),2)
    density = torch.ones(len(q),dtype=torch_dtype,device=str(device))
    if device.is_cuda:
        stream = wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(str(device))))
    else:
        from contextlib import nullcontext
        stream = nullcontext()
    wp.synchronize_device(device)
    options = dict(world_point=wp.from_torch(point,dtype=vec),wall_velocity=wp.from_torch(wall_velocity,dtype=vec),
                   status=status,body_ids=body_ids,solid_support=flags,world_positions=positions)

    def contact(body, label, extra=()):
        batch, linear, omega = body
        batch.rigid_contact_device(distance,wp.from_torch(normal,dtype=vec),feature,linear_velocity=linear,
                                   angular_velocity=omega,body_id=label,additional_bodies=extra,**options)

    world_edges = []
    for vertices,center,R in [(wall,lower_center,lower_r),(square,square_center,square_r)]:
        u = vertices.astype(float)@R.astype(float).T+center.astype(float)
        world_edges.append(np.stack((u,np.roll(u,-1,axis=0)),axis=1))
    physical = [world_edges[0][[0,2]],world_edges[1]]
    refs = [[nearest(edges,x,c,U,w) for x in q.astype(float)] for edges,c,U,w in
            zip(physical,[lower_center,square_center],[lower_speed,square_speed],[0,float(spin)])]
    expected_distances = np.array([[entry[0] for entry in ref] for ref in refs])
    strictly_positive = np.all(expected_distances>0,axis=0)
    both = np.all(expected_distances<.25,axis=0)
    assert np.any(both & strictly_positive)
    worst = {}
    tolerance = 1.e-5 if precision == 'float32' else 1.e-10
    mu = 1/32
    def tensor(value):
        return torch.as_tensor(value,dtype=torch_dtype,device=str(device))

    theta = float(np.arctan2(square_r[1,0],square_r[0,0]))
    bodies = [SimpleNamespace(centerOfMass=tensor(center),linearVelocity=tensor(speed),
                              angularVelocity=tensor(omega),orientation=tensor(angle),
                              mass=tensor(1.5),inertia=tensor(.25),representation=body[0].evaluator.geometry,
                              dynamic=label==1)
              for label,(center,speed,omega,angle,body) in enumerate(
                  ((lower_center,lower_speed,0,0,lower),(square_center,square_speed,spin,theta,rotating)))]
    storage = torch.empty((2,2,3),dtype=torch_dtype,device=str(device))
    pressure_loads, viscosity_loads = bindRigidBodyLoads(bodies,storage)
    references = []
    diagnostics = []
    pressure, particle_mass = .75, 1/64
    def wrench(force,lever):
        return torch.cat((force.sum(0),(lever[:,0]*force[:,1]-lever[:,1]*force[:,0]).sum().reshape(1)))

    with stream:
        for label,body in enumerate((lower,rotating)):
            contact(body,label)
            moments = wp.to_torch(body[0].values)
            laplacian = moments[:,2]+moments[:,3]
            result = mirrorViscousAcceleration(particle,wall_velocity[:,:2],normal[:,:2],laplacian,
                                               viscosity=mu,wallVolume=1,density=density,freeSlip=False)
            delta = particle-wall_velocity[:,:2]
            slip_work = (result*delta).sum(-1)
            wp.synchronize_device(device)
            assert status.numpy()[0] == 0
            array_velocity = wall_velocity.cpu().numpy()[:,:2].astype(float)
            reference_velocity = np.array([entry[3] for entry in refs[label]])
            np.testing.assert_allclose(array_velocity,reference_velocity,rtol=tolerance,atol=tolerance)
            edges = np.concatenate([physical[label]+[4*i,0] for i in range(-3,4)])
            fine = [boundary_trace(edges,x,float(r),128) for x,r in zip(q,h)]
            coarse = [boundary_trace(edges,x,float(r),96) for x,r in zip(q,h)]
            gradient_oracle,lap_oracle = np.array([x[0] for x in fine]), np.array([x[1] for x in fine])
            lap_coarse = np.array([x[1] for x in coarse])
            np.testing.assert_allclose(lap_oracle,lap_coarse,rtol=1.e-11,atol=1.e-11)
            np.testing.assert_allclose(gradient_oracle,[x[0] for x in coarse],rtol=1.e-11,atol=1.e-11)
            relative = np.array([-.5,.25])-reference_velocity
            reference_force = -2*mu*lap_oracle[:,None]*relative
            np.testing.assert_allclose(result.cpu().numpy(),reference_force,rtol=tolerance,atol=tolerance)
            np.testing.assert_allclose(slip_work.cpu().numpy(),np.sum(reference_force*relative,axis=1),
                                       rtol=tolerance,atol=tolerance)
            worst[str(label)] = float(np.max(abs(result.cpu().numpy()-reference_force)/(1+abs(reference_force))))
            # Keep the connected-square coupling's particle-lever convention.
            # Each solid receives its own supported pressure and viscosity
            # reactions, including queries whose nearest hit belongs to the other.
            rigid = bodies[label]
            lever = tensor(q)-rigid.centerOfMass
            lever[:,0] = torch.remainder(lever[:,0]+2,4)-2
            rotation = lower_r if label == 0 else square_r
            gradient_world = moments[:,:2]@tensor(rotation).T
            pressure_reaction = 2*particle_mass*pressure*gradient_world
            viscosity_reaction = -particle_mass*result
            pressure_loads[label] = wrench(pressure_reaction,lever)
            viscosity_loads[label] = wrench(viscosity_reaction,lever)
            reference_lever = q.astype(float)-rigid.centerOfMass.cpu().numpy()
            reference_lever[:,0] = (reference_lever[:,0]+2)%4-2
            references.append([np.r_[f.sum(0), np.sum(reference_lever[:,0]*f[:,1]-reference_lever[:,1]*f[:,0])]
                               for f in (2*particle_mass*pressure*gradient_oracle,-particle_mass*reference_force)])
            combined = wrench(-particle_mass*(result-2*pressure*gradient_world),lever)
            summed = pressure_loads[label]+viscosity_loads[label]
            hit_work = (viscosity_reaction*wall_velocity[:,:2]).sum()
            rigid_work = viscosity_loads[label,:2]@rigid.linearVelocity+viscosity_loads[label,2]*rigid.angularVelocity
            diagnostics.append(dict(combined_acceleration_torque_delta=float((summed[2]-combined[2]).item()),
                                    viscous_hit_work_minus_rigid_work=float((hit_work-rigid_work).item())))
        contact(lower,0,((rotating[0],1,rotating[1],rotating[2]),))
        dt = 1/64
        advanceBodies(SimpleNamespace(state=None,adjacency=None),dt,None,
                      SimpleNamespace(rigidBodies=bodies,gravityConfig=SimpleNamespace(active=False)))
    wp.synchronize_device(device)
    assert status.numpy()[0] == 0
    chosen = np.argmin(expected_distances,axis=0)
    assert set(chosen) == {0,1}
    np.testing.assert_array_equal(body_ids.numpy(),chosen)
    np.testing.assert_allclose(point.cpu().numpy()[:,:2],[refs[label][i][2] for i,label in enumerate(chosen)],atol=tolerance)
    np.testing.assert_allclose(wall_velocity.cpu().numpy()[:,:2],[refs[label][i][3] for i,label in enumerate(chosen)],atol=tolerance)
    physical_loads = np.asarray(references)
    np.testing.assert_allclose(storage.permute(1,0,2).cpu().numpy(),physical_loads,rtol=tolerance,atol=tolerance)
    body = bodies[1]
    expected_velocity = square_speed+(dt/1.5)*physical_loads[1,:,:2].sum(0)
    expected_spin = spin+(dt/.25)*physical_loads[1,:,2].sum()
    np.testing.assert_allclose(body.linearVelocity.cpu().numpy(),expected_velocity,rtol=tolerance,atol=tolerance)
    np.testing.assert_allclose(body.angularVelocity.item(),expected_spin,rtol=tolerance,atol=tolerance)
    np.testing.assert_allclose(body.orientation.item(),theta+dt*expected_spin,rtol=tolerance,atol=tolerance)
    return dict(device=str(device),precision=precision,particles=len(q),both_supported=int(np.sum(both)),
                worst_force_scaled=worst,work_and_torque_diagnostics=diagnostics,
                consumer='warpSPH.modules.analyticBoundary.viscosity.mirrorViscousAcceleration',
                rigid_stage='warpSPH.rigidBody.stages.advanceBodies')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device')
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    device = wp.get_device(args.device)
    result = [run(device,precision) for precision in ('float32','float64')]
    args.output.write_text(json.dumps(result,indent=2)+'\n')
