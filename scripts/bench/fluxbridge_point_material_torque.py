"""Compare warmed P0 force/body force with the integrated torque action on wall rows."""
import argparse
from hashlib import sha256
import json
from math import comb
from pathlib import Path

import numpy as np
import warp as wp
import warpSPHCore

from fluxbridge_particle_hash import typed_core_grid
from fluxbridge_primal import timed, audit, provenance
from warpSPHBoundaries.fluxbridge import Geometry, DeviceSearch, ResistanceMaterial
from warpSPHBoundaries.fluxbridge._device_fields import lattice


def shape(r,kernel):
    d=1-r
    if kernel=='cubic':return (80/(7*np.pi))*(d**3-4*np.maximum(.5-r,0)**3)
    if kernel=='w2':return (7/np.pi)*d**4*(1+4*r)
    if kernel=='w4':return (9/np.pi)*d**6*(1+6*r+35*r*r/3)
    return (78/(7*np.pi))*d**8*(1+8*r+25*r*r+32*r**3)


def angular_moments(r, lower, upper, degree, symmetric=False):
    """Independent angular integrals of x^k and y*x^k on one radius."""
    cos_l,cos_u=np.cos(lower),np.cos(upper)
    sin_l,sin_u=np.sin(lower),np.sin(upper)
    values=np.zeros((degree+2,len(r)))
    values[0]=upper-lower
    if not symmetric:
        values[1]=sin_u-sin_l
    for k in range(2,degree+2):
        if not symmetric or k%2==0:
            values[k]=(sin_u*cos_u**(k-1)-sin_l*cos_l**(k-1)+(k-1)*values[k-2])/k
    moments=values*r**np.arange(degree+2)[:,None]
    mixed=np.stack([r**(k+1)*(cos_l**(k+1)-cos_u**(k+1))/(k+1) for k in range(degree+1)])
    if symmetric:
        mixed[1::2]=0
    return moments,mixed


def cap(gap, order, kernel, degree):
    """Independent angular and radial integration on a half-plane."""
    t, weights = np.polynomial.legendre.leggauss(order)
    t = (t + 1) / 2
    limits=[gap,.5,1.] if kernel=='cubic' and gap<.5 else [gap,1.]
    moment=np.zeros(degree+2)
    mixed=np.zeros(degree+1)
    for lo,hi in zip(limits[:-1],limits[1:]):
        r=lo+(hi-lo)*t*t
        wr=weights*(hi-lo)*t*shape(r,kernel)
        theta=np.arccos(gap/r)
        a,b=angular_moments(r,np.pi/2-theta,np.pi/2+theta,degree,symmetric=True)
        moment+=a@(wr*r)
        mixed+=b@(wr*r)
    return moment,mixed


def corner_cap(a,b,order,kernel,degree):
    """Independent angular integrals on a quarter-plane slit by a disk."""
    z,weights=np.polynomial.legendre.leggauss(order)
    gap=np.hypot(a,b)
    r=gap+(1-gap)*(1+z)/2
    wr=weights*(1-gap)/2*shape(r,kernel)
    lower,upper=np.arcsin(b/r),np.arccos(a/r)
    moments,mixed=angular_moments(r,lower,upper,degree)
    return moments@(wr*r),mixed@(wr*r)


def case(n, grouped, device, precision, repeats, kernel,resistance_degree=0,shallow=False,corner=False):
    # A quarter-support particle spacing and four rows near a flat wall.
    # Every disk intersects only its triangle's horizontal base.
    if corner and not grouped:
        raise ValueError('the corner workload uses grouped elements')
    per = 4 if corner else (64 if grouped else n)
    e = n//per
    side = int(np.ceil(np.sqrt(e)))
    spacing = 4 if corner else 20
    origins = np.column_stack((np.arange(e)%side,np.arange(e)//side))*spacing
    margin = 2 if grouped else 32
    length = per//16 + 2*margin
    height = length/2 if grouped else length/32
    if corner:length=height=1.5
    third_x=0. if corner else length/2
    vertices = origins[:,None,:] + np.array([[[0,0],[length,0],[third_x,height]]])
    owners = np.arange(e)//4
    bodies = owners[-1]+1
    qid = np.arange(n)//per
    lane = np.arange(n)%per
    gap_levels=np.asarray([.9,.94,.97,.98] if shallow or corner else [.0625,.3125,.5625,.8125],dtype=precision)
    gaps=gap_levels[lane%4]
    local = np.column_stack((margin + .125 + .25*(lane//4), -gaps))
    if corner:
        angle=np.deg2rad(np.array([15.,35.,55.,75.])[lane%4])
        local=-gaps[:,None]*np.column_stack((np.cos(angle),np.sin(angle)))
    q = (origins[qid] + local).astype(precision)
    radii = np.ones(n,dtype=precision)
    real = getattr(wp,precision)
    vec = wp.vec3 if precision=='float32' else wp.vec3d
    geo = Geometry(wp.array(vertices,dtype=real,device=device),2)
    grid,width,bound,_,slots = typed_core_grid(q,radii,device,precision,domain_min=(-2.,-2.),
        domain_max=(float(vertices[...,0].max()+2),float(vertices[...,1].max()+2)))
    cell_capacity = int(e * (length+5) * (height+5))
    search = DeviceSearch(geo,particle_grid=grid,cell_width=width,support_bound=bound,cell_capacity=cell_capacity,device=device)
    vertex_x=np.array([0.,1.,third_x/length])
    factors=(np.array([1+np.prod(vertex_x**alpha) for alpha in lattice(resistance_degree)])
             if resistance_degree else np.array([1.]))
    D=wp.array(np.tile(factors[:,None,None]*np.eye(2),(e,1,1,1)),dtype=real,device=device)
    U = wp.zeros((e,1,2),dtype=real,device=device)
    owner = ResistanceMaterial(geo,D,U,resistance_degree=resistance_degree,velocity_degree=0).compile(
        precision=precision,kernel=kernel,device=device,search=search)
    qp = wp.array(np.pad(q, ((0,0),(0,1))),dtype=vec,device=device)
    hw = wp.array(radii,dtype=real,device=device)
    batch = owner.prepare_device(qp,hw,pair_capacity=n)
    uid = wp.array(owners,dtype=int,device=device)
    force = batch.prepare_body_loads(uid,bodies,torque=False)
    combined = batch.prepare_body_loads(uid,bodies)
    centers = origins[::4].astype(precision)
    origin = wp.array(centers,dtype=real,device=device)
    density = np.array([.5,.625])
    v = wp.array(np.tile(density,(n,1)),dtype=real,device=device)
    mass = wp.ones(n,dtype=real,device=device)
    def force_only():
        batch.apply_device(v,mass)
        force.apply_device()
    def torque():
        combined.apply_device(origin,velocity=v,masses=mass)
    force_only()
    torque()
    force.check()
    combined.check()
    assert batch.batch.neighbors.check()==n
    reference = np.zeros((bodies,3))
    ids=owners[qid]
    arm = q.astype(float)-centers[ids]
    local=q.astype(float)-origins[qid]
    if corner:
        unique,gap_id=np.unique(-local,axis=0,return_inverse=True)
        table=[corner_cap(x,y,64,kernel,resistance_degree) for x,y in unique]
    else:
        unique,gap_id=np.unique(-local[:,1],return_inverse=True)
        table=[cap(g,64,kernel,resistance_degree) for g in unique]
    moments=np.stack([row[0] for row in table])[gap_id].T
    mixed=np.stack([row[1] for row in table])[gap_id].T
    I,Jx,Jy=moments[0].copy(),moments[1].copy(),mixed[0].copy()
    if resistance_degree:
        for j in range(resistance_degree+1):
            scale=comb(resistance_degree,j)*local[:,0]**(resistance_degree-j)/length**resistance_degree
            I+=scale*moments[j]
            Jx+=scale*moments[j+1]
            Jy+=scale*mixed[j]
    np.add.at(reference[:,0],ids,I*density[0])
    np.add.at(reference[:,1],ids,I*density[1])
    np.add.at(reference[:,2],ids,I*(arm[:,0]*density[1]-arm[:,1]*density[0])-Jy*density[0]+Jx*density[1])
    measured=np.column_stack((combined.force.numpy(),combined.torque.numpy()))
    error=np.max(abs(measured-reference)/(1+abs(reference)),axis=0)
    positive=True
    max_power_relative=None
    if shallow or corner:
        expected_power=I*(density@density)
        observed_power=batch.power.numpy()
        positive=bool(np.all(observed_power>0) and np.all(expected_power>0))
        max_power_relative=float(np.max(abs(observed_power-expected_power)/expected_power))
    result=dict(queries=n,interactions=n,elements=e,bodies=int(bodies),device=str(device),precision=precision,
        kernel=kernel,resistance_degree=resistance_degree,shallow=shallow,corner=corner,layout='grouped' if grouped else 'long',max_scaled_error=error.tolist(),
        positive_power=positive,max_power_relative=max_power_relative,
        qualified=bool(np.all(error<=(1e-5 if precision=='float32' else 1e-10)) and positive and
                       (max_power_relative is None or max_power_relative<=(1e-4 if precision=='float32' else 1e-9))),
        body_workers=combined.workers,borrowed_partial_bytes=combined.torque_partials.capacity if combined.workers>1 else 0,
        body_workspace_force=force.workspace_bytes,body_workspace_combined=combined.workspace_bytes,
        body_retained_extra_bytes=combined.array_bytes-force.array_bytes,
        torque_compiler_table_bytes=combined.cap_series.capacity,
        torque_live_extra_bytes=combined.array_bytes-force.array_bytes-combined.cap_series.capacity,
        force_compiler_table_bytes=getattr(getattr(batch.batch.owner,'cap_series',None),'capacity',0),
        material_batch_bytes=batch.bytes,force_body_bytes=force.array_bytes,combined_body_bytes=combined.array_bytes,
        adjacency_bytes=batch.batch.neighbors.array_bytes,pair_workspace=batch.batch.work.capacity,
        moment_tile_bytes=batch.batch.moments_storage.capacity,existing_pair_bytes=batch.batch.pairs.capacity,extra_pair_bytes=0,
        force_audit=audit(force_only,device),combined_audit=audit(torque,device))
    if device.is_cuda:
        result['torque_kernel_resources']=wp.get_cuda_kernel_properties(combined.integrate_torque,device=device)
    for name,action in [('force',force_only),('combined',torque)]:
        stats=timed(action,device,repeats)
        result[name]=stats
        result[name+'_Mps']=n/(stats['median_ms']*1000)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cpu')
    p.add_argument('--counts',type=int,nargs='+',default=[4096,16384,65536])
    p.add_argument('--precision',nargs='+',choices=['float32','float64'],default=['float32','float64'])
    p.add_argument('--corner',action='store_true',help='four shallow partial chords per triangle near a physical corner')
    p.add_argument('--shallow',action='store_true',help='use four positive grazing wall gaps from 0.90h to 0.98h')
    p.add_argument('--resistance-degree',type=int,choices=range(4),default=0)
    p.add_argument('--kernel',choices=['w2','w4','w6','cubic'],default='w2')
    p.add_argument('--layout',nargs='+',choices=['grouped','long'],default=['grouped','long'])
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    device=wp.get_device(args.device)
    core=Path(warpSPHCore.__file__).resolve().parents[2]
    scripts={str(f.relative_to(core)):sha256(f.read_bytes()).hexdigest() for f in sorted((core/'src').rglob('*.py'))}
    source=provenance()
    report=dict(source=source,device=device.name,warp=wp.__version__,core_root=str(core),core_files=scripts,rows=[])
    for precision in args.precision:
        for n in args.counts:
            if n%64 or n<=0:raise ValueError('counts must be positive multiples of 64')
            for layout in args.layout:
                row=case(n,layout=='grouped',device,precision,args.repeats,args.kernel,args.resistance_degree,args.shallow,args.corner)
                report['rows'].append(row)
                args.out.write_text(json.dumps(report,indent=2)+'\n')
                print(precision,n,row['layout'],row['max_scaled_error'],row['force_Mps'],row['combined_Mps'],flush=True)
    if not all(row['qualified'] for row in report['rows']):raise SystemExit(1)
