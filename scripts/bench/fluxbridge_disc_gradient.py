"""Scale analytic kernel and viscosity requests on circular obstacles."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import warp as wp
import warpSPHCore

from fluxbridge_disc_frontend import COUNTS, PRECISIONS, action_resources, rates, setup_time, warmed_audit
from fluxbridge_disc_scalar import oracle as mass_oracle
from fluxbridge_particle_hash import typed_core_grid
from fluxbridge_primal import provenance
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.validation.disc_alpha import alpha_cartesian,alpha_tensor
from warpSPHBoundaries.validation.disc_gradient import disc_mass, disc_gradient, disc_hessian
from warpSPHBoundaries.validation.disc_morris import morris_first,morris_scalar,morris_second
from warpSPHBoundaries.validation.disc_tensile import tensile_cross_weight,tensile_first_weights,tensile_gradient,tensile_hessian,tensile_linear_hessian,tensile_mass
from warpSPHBoundaries.validation.disc_weighted import (first_weight_hessian,first_weights,higher_first_weights,
                                                       higher_weighted_gradient,second_weight_gradient,second_weight_hessian,
                                                       second_weights,third_weight_gradient,third_weight_hessian,third_weights,fourth_weights,higher_spatial_weights)
from warpSPHBoundaries.validation.execution import CudaPool


GRADIENT = (Request((0, 0), (0,)), Request((0, 0), (1,)))
HESSIAN = (Request((0, 0), (0, 0)), Request((0, 0), (0, 1)), Request((0, 0), (1, 1)))
MASS = Request((0, 0))
FIRST = (Request((1,0)),Request((0,1)))
SECOND = (Request((2,0)),Request((1,1)),Request((0,2)))
FOURTH = tuple(Request((4-j,j)) for j in range(5))
FIFTH = tuple(Request((5-j,j)) for j in range(6))
SIXTH = tuple(Request((6-j,j)) for j in range(7))
THIRD_HESSIAN = tuple(Request(a,d) for a in ((3,0),(2,1),(1,2),(0,3)) for d in ((0,0),(0,1),(1,1)))
THIRD_GRADIENT = tuple(Request(a,(axis,)) for a in ((3,0),(2,1),(1,2),(0,3)) for axis in range(2))
SECOND_GRADIENT = tuple(Request(a,(axis,)) for a in ((2,0),(1,1),(0,2)) for axis in range(2))
FIRST_HESSIAN = tuple(Request(a,axes) for a in ((1,0),(0,1)) for axes in ((0,0),(0,1),(1,1)))
SECOND_HESSIAN = tuple(Request(a,axes) for a in ((2,0),(1,1),(0,2)) for axes in ((0,0),(0,1),(1,1)))
THIRD = tuple(Request(a) for a in ((3,0),(2,1),(1,2),(0,3)))
PROJECTED = tuple(Request(a,profile="viscosity_alpha") for a in ((2,0),(1,1),(0,2)))
FIRST_ALPHA = tuple(Request((3-i,i),profile="viscosity_alpha") for i in range(4))
SECOND_ALPHA = tuple(Request((4-i,i),profile="viscosity_alpha") for i in range(5))
MORRIS = Request((0,0),profile="viscosity_morris")
FIRST_MORRIS = tuple(Request(a,profile="viscosity_morris") for a in ((1,0),(0,1)))
SECOND_MORRIS = tuple(Request(a,profile="viscosity_morris") for a in ((2,0),(1,1),(0,2)))
COVARIANCE = tuple(Request(alpha,(axis,)) for alpha in ((1,0),(0,1)) for axis in range(2))
TENSILE = tuple(Request((0,0),(axis,),profile="kernel_power5") for axis in range(2))
POWER5_MASS = Request((0,0),profile="kernel_power5")
POWER5_XY = Request((1,1),profile="kernel_power5")
POWER5_FIRST = tuple(Request(a,profile="kernel_power5") for a in ((1,0),(0,1)))
POWER5_COVARIANCE = tuple(Request(a,(i,),profile="kernel_power5") for a in ((1,0),(0,1)) for i in (0,1))
POWER5_LINEAR_HESSIAN = tuple(Request(a,d,profile="kernel_power5") for a in ((1,0),(0,1))
                              for d in ((0,0),(0,1),(1,1)))
POWER5_HESSIAN = tuple(Request((0,0),axes,profile="kernel_power5") for axes in ((0,0),(0,1),(1,1)))
BUNDLES = {"mass": (MASS,), "gradient": GRADIENT, "mass-gradient": (MASS, *GRADIENT),
           "hessian": HESSIAN, "gradient-hessian": (*GRADIENT, *HESSIAN), "jet": (MASS, *GRADIENT, *HESSIAN),
           "first-moment": FIRST, "weighted-gradient": COVARIANCE,
           "second-moment": SECOND, "quadratic-moments": (MASS,*FIRST,*SECOND),
           "second-weighted-gradient": SECOND_GRADIENT,
           "first-weighted-hessian": FIRST_HESSIAN, "second-weighted-hessian": SECOND_HESSIAN,
           "quadratic-jet": (MASS,*GRADIENT,*FIRST,*COVARIANCE,*SECOND,*SECOND_GRADIENT),
           "third-moment": THIRD,"fourth-moment": FOURTH,"fifth-moment": FIFTH,"sixth-moment": SIXTH,"third-weighted-gradient": THIRD_GRADIENT,"third-weighted-hessian": THIRD_HESSIAN, "cubic-moments": (MASS,*FIRST,*SECOND,*THIRD),
           "projected": PROJECTED, "pressure-projected": (MASS,*GRADIENT,*PROJECTED),
           "first-projected": FIRST_ALPHA, "second-projected": SECOND_ALPHA,
           "projected-quadratic": (*PROJECTED,*FIRST_ALPHA,*SECOND_ALPHA),
           "morris": (MORRIS,), "pressure-morris": (MASS,*GRADIENT,MORRIS),
           "first-morris": FIRST_MORRIS, "morris-linear": (MORRIS,*FIRST_MORRIS),
           "second-morris": SECOND_MORRIS, "morris-quadratic": (MORRIS,*FIRST_MORRIS,*SECOND_MORRIS),
           "hydrostatic": (MASS,*GRADIENT,*COVARIANCE),
           "tensile": TENSILE, "pressure-tensile": (MASS,*GRADIENT,*TENSILE),
           "power5-hessian": POWER5_HESSIAN, "power5-jet": (*TENSILE,*POWER5_HESSIAN),
           "power5-mass": (POWER5_MASS,), "power5-mass-gradient": (POWER5_MASS,*TENSILE),
           "power5-value-jet": (POWER5_MASS,*TENSILE,*POWER5_HESSIAN),
           "power5-cross-moment": (POWER5_XY,), "power5-first-moment": POWER5_FIRST, "power5-weighted-gradient": POWER5_COVARIANCE,
           "power5-linear-bundle": (POWER5_MASS,*TENSILE,*POWER5_FIRST,*POWER5_COVARIANCE),
           "power5-first-hessian": POWER5_LINEAR_HESSIAN,
           "power5-linear-jet": (POWER5_MASS,*TENSILE,*POWER5_FIRST,*POWER5_COVARIANCE,*POWER5_LINEAR_HESSIAN)}


def fixture(count, precision, name, radius, kernel='w2', *, contained=False, long_arc=False,
            near_morris=False,surface_morris=False):
    # The resolved R/h=4 control has h/dx=4. For the sub-support
    # coverage workload, h/dx=16 resolves its full and clipped arcs.
    # Distinct discs and translated stencils are separated by 16 supports.
    width = 128
    discs, remainder = divmod(count, width)
    if remainder or not discs:
        raise ValueError(f"query count must be a positive multiple of {width}")
    refined_morris=near_morris or surface_morris
    spacing = .25 if radius == 4. and not refined_morris else 1./16
    reach = int(np.ceil((radius+1.25*spacing)/spacing+1/spacing))
    axis = np.arange(-reach, reach+1)
    samples = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    square = np.sum(samples*samples, axis=1)
    low = 16 if radius == 4. and not refined_morris else 0
    high = 21 if radius == 4. and not refined_morris else int(round((radius+1)/spacing))+1
    samples = samples[(square >= low**2) & (square <= high**2)]
    if MORRIS in BUNDLES[name] or FIRST_MORRIS[0] in BUNDLES[name] or SECOND_MORRIS[0] in BUNDLES[name]:
        distances=np.linalg.norm(samples*spacing,axis=1)-radius
        if surface_morris:
            samples=samples[abs(distances)<.03125]
        elif near_morris:
            samples=samples[(abs(distances)>=.0315)&(abs(distances)<.125)]
        elif radius>=1.:
            samples=samples[distances>=.125]
    if contained:
        d=np.linalg.norm(samples*spacing,axis=1)
        samples=samples[(d>=radius)&(d+radius<1.)]
    elif long_arc:
        d=np.linalg.norm(samples*spacing,axis=1)
        samples=samples[(d+radius>1.)&(d*d+radius*radius<1.)]
    elif TENSILE[0] in BUNDLES[name] and radius < 1.:
        d=np.linalg.norm(samples*spacing,axis=1)
        samples=samples[d>=1.-radius]
    small_polynomial=radius<1. and kernel in ('w4','w6','cubic')
    if small_polynomial and not (contained or long_arc):
        d=np.linalg.norm(samples*spacing,axis=1)
        live=d>0.
        live[live] &= (d[live]+radius>1.)&((1-abs(d[live]-radius))<1.28*np.minimum(radius,d[live]))
        if MASS in BUNDLES[name]:
            live &= d*d+radius*radius>=1.
        samples=samples[live]
    fixed = samples[np.linspace(0, len(samples)-1, width, dtype=int)]*spacing
    fixed[0] = [3.75,2.] if radius == 4. else [.5,.25]
    if small_polynomial:
        fixed[0]=[.875,.375]
    if contained:
        fixed[0]=[.4375,.1875]
    elif long_arc:
        fixed[0]=[.625,.375]
    if near_morris:
        fixed[0]=[3.8125,1.4375]
    if surface_morris:
        fixed[0]=[4.,.0625]
    cols = int(np.ceil(np.sqrt(discs)))
    ids = np.arange(discs)
    centers = (16*np.column_stack((ids%cols, ids//cols))).astype(precision)
    queries = (centers[:, None, :]+fixed).reshape(count, 2).astype(precision)
    distance = np.linalg.norm(fixed, axis=1)
    requests = BUNDLES[name]

    def reference(order, mass_order):
        parts = []
        if MASS in requests:
            if kernel=='w2':
                parts.append(np.array([mass_oracle(radius,d,mass_order) for d in distance]))
            else:
                parts.append(np.array([disc_mass([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed]))
        if GRADIENT[0] in requests:
            parts.append(np.array([disc_gradient([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed]))
        if HESSIAN[0] in requests:
            hessians = np.array([disc_hessian([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed])
            parts.append(hessians[:, (0,0,1), (0,1,1)])
        if FIRST[0] in requests or COVARIANCE[0] in requests:
            if kernel=='w2':
                weights = [first_weights([0.,0.],radius,x,1.,order) for x in fixed]
                if FIRST[0] in requests:
                    parts.append(np.array([moment for moment,_ in weights]))
                if COVARIANCE[0] in requests:
                    parts.append(np.array([gradient.ravel() for _,gradient in weights]))
            else:
                if FIRST[0] in requests:
                    parts.append(np.array([higher_first_weights([0.,0.],radius,x,1.,order,kernel=kernel)
                                           for x in fixed]))
                if COVARIANCE[0] in requests:
                    parts.append(np.array([higher_weighted_gradient([0.,0.],radius,x,1.,order,kernel=kernel).ravel()
                                           for x in fixed]))
        if POWER5_MASS in requests:
            parts.append(np.array([tensile_mass([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed]))
        if TENSILE[0] in requests:
            parts.append(np.array([tensile_gradient([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed]))
        if POWER5_HESSIAN[0] in requests:
            tensors=np.array([tensile_hessian([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed])
            parts.append(tensors[:,(0,0,1),(0,1,1)])
        if POWER5_XY in requests:
            parts.append(np.array([tensile_cross_weight([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed]))
        if POWER5_FIRST[0] in requests or POWER5_COVARIANCE[0] in requests:
            components=[tensile_first_weights([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed]
            if POWER5_FIRST[0] in requests:
                parts.append(np.array([v[0] for v in components]))
            if POWER5_COVARIANCE[0] in requests:
                parts.append(np.array([v[1].ravel() for v in components]))
        if POWER5_LINEAR_HESSIAN[0] in requests:
            values=np.array([tensile_linear_hessian([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed])
            parts.append(np.column_stack([values[:,a,i,j] for a in (0,1) for i,j in ((0,0),(0,1),(1,1))]))
        if SECOND[0] in requests:
            tensors=np.array([second_weights([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed])
            parts.append(tensors[:,(0,0,1),(0,1,1)])
        if SECOND_GRADIENT[0] in requests:
            gradients=np.array([second_weight_gradient([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed])
            parts.append(gradients[:,(0,0,1),(0,1,1),:].reshape(len(fixed),6))
        if FIRST_HESSIAN[0] in requests:
            hessians=np.array([first_weight_hessian([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed])
            parts.append(hessians[:,:,(0,0,1),(0,1,1)].reshape(len(fixed),6))
        if SECOND_HESSIAN[0] in requests:
            hessians=np.array([second_weight_hessian([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed])
            axes=((0,0),(0,1),(1,1))
            parts.append(np.column_stack([hessians[:,a,b,i,j] for a,b in axes for i,j in axes]))
        if THIRD[0] in requests:
            parts.append(np.array([third_weights([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed]))
        if FOURTH[0] in requests:
            parts.append(np.array([fourth_weights([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed]))
        for degree,columns in ((5,FIFTH),(6,SIXTH)):
            if columns[0] in requests:
                parts.append(np.array([higher_spatial_weights([0.,0.],radius,x,1.,order,kernel=kernel,degree=degree) for x in fixed]))
        if THIRD_GRADIENT[0] in requests:
            values=np.array([third_weight_gradient([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed])
            parts.append(values[:,(0,0,0,1),(0,0,1,1),(0,1,1,1),:].reshape(len(fixed),8))
        if THIRD_HESSIAN[0] in requests:
            values=np.array([third_weight_hessian([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed])
            parts.append(np.column_stack([values[:,a,b,c,j,k] for a,b,c in ((0,0,0),(0,0,1),(0,1,1),(1,1,1))
                                          for j,k in ((0,0),(0,1),(1,1))]))
        if PROJECTED[0] in requests:
            if kernel=='w2':
                tensors=np.array([alpha_tensor([0.,0.],radius,x,1.,order) for x in fixed])
                parts.append(tensors[:,(0,0,1),(0,1,1)])
            else:
                parts.append(np.array([alpha_cartesian([0.,0.],radius,x,1.,2,order,kernel=kernel)
                                       for x in fixed]))
        if FIRST_ALPHA[0] in requests:
            parts.append(np.array([alpha_cartesian([0.,0.],radius,x,1.,3,order,kernel=kernel) for x in fixed]))
        if SECOND_ALPHA[0] in requests:
            parts.append(np.array([alpha_cartesian([0.,0.],radius,x,1.,4,order,kernel=kernel) for x in fixed]))
        if MORRIS in requests:
            parts.append(np.array([morris_scalar([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed]))
        if FIRST_MORRIS[0] in requests:
            parts.append(np.array([morris_first([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed]))
        if SECOND_MORRIS[0] in requests:
            tensors=np.array([morris_second([0.,0.],radius,x,1.,order,kernel=kernel) for x in fixed])
            parts.append(tensors[:,(0,0,1),(0,1,1)])
        return np.column_stack(parts)

    expected, coarse = reference(160, 256), reference(96, 128)
    refinement=abs(expected-coarse)
    if POWER5_MASS in BUNDLES[name] or POWER5_HESSIAN[0] in BUNDLES[name] or POWER5_COVARIANCE[0] in BUNDLES[name]:
        refinement/=1.+abs(expected)
    return centers, queries, np.tile(expected, (discs, 1)), int(discs*(distance < radius+1).sum()), float(np.max(refinement))


def case(device, precision, name, count, repeats, radius, kernel, *, contained=False, long_arc=False,
         near_morris=False,surface_morris=False):
    centers, queries, expected, live, uncertainty = fixture(count, precision, name, radius, kernel,
                                                            contained=contained,long_arc=long_arc,
                                                            near_morris=near_morris,surface_morris=surface_morris)
    real = getattr(wp, precision)
    vec = wp.vec3 if precision == "float32" else wp.vec3d
    h = np.ones(count, dtype=precision)
    grid, width, bound, _, slots = typed_core_grid(queries, h, device, precision,
                                                 domain_min=(-8., -8.), domain_max=tuple(queries.max(axis=0)+8.))
    slots.check()
    q2 = wp.array(queries, dtype=real, device=device)
    q3 = wp.array(np.pad(queries, ((0, 0), (0, 1))), dtype=vec, device=device)
    support = wp.array(h, dtype=real, device=device)
    g = Geometry.discs(wp.array(centers, dtype=real, device=device),
                       wp.full(len(centers),radius,dtype=real,device=device))
    search = DeviceSearch(g, particle_grid=grid, cell_width=width, support_bound=bound,
                          cell_capacity=len(centers)*196, device=device)
    ev = Evaluator(g,BUNDLES[name],kernel=kernel,precision=precision,device=device,search=search)
    batch = ev.prepare_device(q3, support, pair_capacity=live)
    _, first_ms = setup_time(batch.launch, device)
    batch.check()
    assert batch.neighbors.check() == live

    def complete():
        batch.update_device(q3, support)
        batch.launch()

    def with_core():
        slots.update_device(q2, support)
        complete()

    with_core()
    timings, audits = {}, {}
    pool = CudaPool(device) if device.is_cuda and device.is_mempool_enabled else None
    for label, action in (("evaluate", batch.launch), ("complete", complete), ("with_core", with_core)):
        timings[label] = rates(action, device, repeats, count, live)
        audits[label] = warmed_audit(action, device, precision, pool)
    resources = action_resources(batch.launch, device)
    batch.check()
    actual = batch.numpy().astype(float)
    error = float(np.max(abs(expected-actual)/(1+abs(expected))))
    budget = 1e-5 if precision == "float32" else 1e-10
    assert not batch.pairs.size and not batch.work.size and not batch.neighbors.build_reverse
    warm = all(not any(a["native"].values()) for a in audits.values())
    requests = BUNDLES[name]
    if GRADIENT[0] in requests:
        indices = [requests.index(derivative) for derivative in GRADIENT]
        outward = queries.astype(float)-np.repeat(centers, 128, axis=0).astype(float)
        assert np.all(np.sum(actual[:, indices]*outward, axis=1) <= 0.)
    if HESSIAN[0] in requests:
        indices = [requests.index(HESSIAN[i]) for i in (0,2)]
        laplacian = expected[:, indices].sum(axis=1)
        error = max(error,float(np.max(abs(actual[:, indices].sum(axis=1)-laplacian)/(1+abs(laplacian)))))
    return dict(precision=precision,kernel=kernel,bundle=name,radius_support=radius,
                contained=contained,long_arc=long_arc,near_morris=near_morris,surface_morris=surface_morris,
                queries=count,discs=len(centers),live=live,
                passed=error<=budget and uncertainty<=budget/10 and warm,
                max_scaled_error=error, oracle_refinement=uncertainty,
                oracle_refinement_metric='scaled' if (POWER5_MASS in BUNDLES[name] or
                                                      POWER5_HESSIAN[0] in BUNDLES[name] or
                                                      POWER5_COVARIANCE[0] in BUNDLES[name]) else 'absolute',
                first_ms=first_ms,
                timings=timings, audits=audits, resources=resources,
                storage_bytes=dict(geometry=g.array_bytes, search=search.array_bytes, batch=batch.bytes,
                                   core=slots.array_bytes, pairs=batch.pairs.capacity, workspace=batch.work.capacity))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device")
    parser.add_argument("output", type=Path)
    parser.add_argument("--counts", type=int, nargs="+")
    parser.add_argument("--precisions", nargs="+", choices=PRECISIONS, default=PRECISIONS)
    parser.add_argument("--bundles", nargs="+", choices=BUNDLES, default=("gradient", "mass-gradient"))
    parser.add_argument("--radius-support", type=float, choices=(.375,.625,4.), default=4.)
    parser.add_argument("--contained",action="store_true",help="use small exterior sites with the entire disc inside support")
    parser.add_argument("--long-arc",action="store_true",help="use clipped small-disc arcs wider than a half-circle")
    morris=parser.add_mutually_exclusive_group()
    morris.add_argument("--near-morris",action="store_true",help="use signed near-wall sites with absolute gap at least 1/32")
    morris.add_argument("--surface-morris",action="store_true",help="use signed sites with absolute normalized gap below 1/32")
    parser.add_argument("--kernel",choices=("w2","w4","w6","cubic"),default="w2")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.radius_support<1. and any(
            set((SECOND[0],SECOND_GRADIENT[0],SECOND_HESSIAN[0],THIRD[0],THIRD_GRADIENT[0],THIRD_HESSIAN[0],FOURTH[0],FIFTH[0],SIXTH[0])) & set(BUNDLES[name]) for name in args.bundles):
        parser.error("higher spatial moments use the resolved support domain")
    if set(args.bundles)&{'power5-hessian','power5-jet','power5-value-jet'} and args.radius_support<1.:
        parser.error("fifth-power Hessian scaling uses resolved discs")
    if set(args.bundles)&{'power5-mass','power5-mass-gradient','power5-first-moment','power5-weighted-gradient',
                          'power5-linear-bundle','power5-cross-moment','power5-first-hessian','power5-linear-jet'} and args.radius_support<1.:
        parser.error("fifth-power value and first-moment scaling uses resolved discs")
    jet={'mass','mass-gradient','gradient','hessian','gradient-hessian','jet'}
    polynomial=jet|{'first-moment','weighted-gradient','hydrostatic','morris','pressure-morris','projected','pressure-projected'}
    c2_small={'projected','pressure-projected','first-projected','second-projected','projected-quadratic','morris','pressure-morris','first-morris','morris-linear','second-morris','morris-quadratic','first-weighted-hessian'}
    if args.kernel in ('w4','w6','cubic'):
        polynomial|={'first-projected','second-projected','projected-quadratic',
                     'first-morris','morris-linear','second-morris','morris-quadratic'}
    if args.contained:
        allowed=c2_small|{'tensile','pressure-tensile'} if args.kernel=='w2' else polynomial
        if args.radius_support!=.375 or not set(args.bundles)<=allowed:
            parser.error("contained scaling uses supported C2 or C4/C6/cubic bundles at radius/support .375")
    allowed=c2_small if args.kernel=='w2' else polynomial
    if args.long_arc and (args.contained or args.radius_support!=.625 or not set(args.bundles)<=allowed):
        parser.error("long-arc scaling uses supported C2 or C4/C6/cubic bundles at radius/support .625")
    if args.near_morris or args.surface_morris:
        morris_bundles={'morris','pressure-morris'}
        if args.kernel in ('w2','w4','w6','cubic'):
            morris_bundles|={'first-morris','morris-linear','second-morris','morris-quadratic'}
        if args.radius_support!=4. or not set(args.bundles)<=morris_bundles:
            parser.error("near-Morris scaling uses the supported Morris bundles at radius/support 4")
    if args.kernel!='w2':
        if args.radius_support>=1.:
            polynomial|={'tensile','pressure-tensile','power5-hessian','power5-jet','power5-mass','power5-mass-gradient','power5-value-jet','power5-first-moment','power5-weighted-gradient','power5-linear-bundle','power5-cross-moment','power5-first-hessian','power5-linear-jet','first-weighted-hessian'}
        if args.kernel in ('w4','w6','cubic') and args.radius_support>=1.:
            polynomial|={'second-moment','quadratic-moments','second-weighted-gradient','quadratic-jet','second-weighted-hessian','third-moment','cubic-moments','third-weighted-gradient','third-weighted-hessian','fourth-moment','fifth-moment','sixth-moment'}
        if not set(args.bundles)<=polynomial:
            parser.error("choose a supported C4, C6 or cubic polynomial bundle")
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("generated evidence must be outside the checkout")
    device = wp.get_device(args.device)
    counts = args.counts or COUNTS["cuda" if device.is_cuda else "cpu"]
    core = Path(warpSPHCore.__file__).resolve().parents[2]
    core_hashes = {str(p.relative_to(core)): sha256(p.read_bytes()).hexdigest()
                   for p in sorted((core/"src").rglob("*.py"))}
    report = dict(source=provenance(), device=str(device), hardware=device.name, warp=wp.__version__,
                  core_source_files=core_hashes, rows=[])
    for precision in args.precisions:
        for bundle in args.bundles:
            for count in counts:
                row = case(device,precision,bundle,count,args.repeats,args.radius_support,args.kernel,
                           contained=args.contained,long_arc=args.long_arc,near_morris=args.near_morris,
                           surface_morris=args.surface_morris)
                report["rows"].append(row)
                args.output.write_text(json.dumps(report, indent=2)+"\n")
                print(precision, bundle, count, row["live"], row["max_scaled_error"],
                      *(round(t["million_pairs_per_second"], 4) for t in row["timings"].values()), flush=True)
    if not all(row["passed"] for row in report["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
