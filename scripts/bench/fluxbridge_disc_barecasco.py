"""Scale the disc cone gradient, directional area and their combined action."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import warp as wp
import warpSPHCore

from fluxbridge_disc_frontend import COUNTS, PRECISIONS, action_resources, rates, setup_time, warmed_audit
from fluxbridge_particle_hash import typed_core_grid
from fluxbridge_primal import provenance
from warpSPHBoundaries.fluxbridge import DeviceSearch, Evaluator, Geometry, Request
from warpSPHBoundaries.validation.disc_directional import disc_cone_gradient, disc_sector_area
from warpSPHBoundaries.validation.execution import CudaPool


CONE = (Request((0,0),(0,),profile="cone"),Request((0,0),(1,),profile="cone"))
AREA = Request((0,0),profile="support")
OPERATORS = ("cone","sector","cone-area-sector")


def fixture(count,precision):
    # R/h=4 and h/dx=4, matching the circular-obstacle pressure case.
    width = 128
    n,remainder = divmod(count,width)
    if remainder or not n:
        raise ValueError(f"count must be a positive multiple of {width}")
    axis = np.arange(-21,22)
    sample = np.stack(np.meshgrid(axis,axis),axis=-1).reshape(-1,2)
    square = np.sum(sample**2,axis=1)
    sample = sample[(square >= 16**2)&(square <= 21**2)]
    sites = sample[np.linspace(0,len(sample)-1,width,dtype=int)]/4.
    sites[0] = [3.75,2.]
    rotation = np.arange(width)*(.75*np.pi/(width-1))
    unit = -sites/np.linalg.norm(sites,axis=1)[:,None]
    axes = (np.cos(rotation)[:,None]*unit+np.sin(rotation)[:,None]*unit[:,::-1]*[-1.,1.]).astype(precision)
    half = float(np.array(np.pi/6,dtype=precision))
    cols = int(np.ceil(np.sqrt(n)))
    ids = np.arange(n)
    centers = (16*np.column_stack((ids%cols,ids//cols))).astype(precision)
    queries = (centers[:,None,:]+sites).reshape(count,2).astype(precision)
    live = n*int(np.count_nonzero(np.sum(sites**2,axis=1)<25.))

    def reference(order):
        cone = np.array([disc_cone_gradient([0.,0.],4.,x,1.,order) for x in sites])
        sector = np.array([disc_sector_area([0.,0.],4.,x,1.,a,half,order) for x,a in zip(sites,axes)])
        area = np.array([disc_sector_area([0.,0.],4.,x,1.,[1.,0.],np.pi,order) for x in sites])
        return np.column_stack((cone,area,sector))

    expected,coarse = reference(128),reference(64)
    uncertainty = float(np.max(abs(expected-coarse)))
    return centers,queries,np.tile(axes,(n,1)),half,live,np.tile(expected,(n,1)),uncertainty


def case(device,precision,operator,count,repeats):
    centers,queries,axes,half,live,expected,uncertainty = fixture(count,precision)
    real = getattr(wp,precision)
    vec = wp.vec3 if precision == "float32" else wp.vec3d
    supports = np.ones(count,dtype=precision)
    grid,width,bound,_,slots = typed_core_grid(queries,supports,device,precision,
                                             domain_min=(-8.,-8.),domain_max=tuple(queries.max(axis=0)+8.))
    geometry = Geometry.discs(wp.array(centers,dtype=real,device=device),
                             wp.full(len(centers),4.,dtype=real,device=device))
    search = DeviceSearch(geometry,particle_grid=grid,cell_width=width,support_bound=bound,
                          cell_capacity=len(centers)*196,device=device)
    cone,sector = operator != "sector",operator != "cone"
    terms = (*CONE,AREA) if cone and sector else (CONE if cone else (AREA,))
    evaluator = Evaluator(geometry,terms,precision=precision,device=device,search=search)
    q2 = wp.array(queries,dtype=real,device=device)
    q3 = wp.array(np.pad(queries,((0,0),(0,1))),dtype=vec,device=device)
    h = wp.array(supports,dtype=real,device=device)
    batch = evaluator.prepare_device(q3,h,pair_capacity=live)
    directions = wp.array(np.pad(axes,((0,0),(0,1))),dtype=vec,device=device)
    angles = wp.full(count,half,dtype=real,device=device)
    area = wp.empty(count,dtype=real,device=device)

    def evaluate():
        if cone:
            batch.launch()
        if sector:
            batch.sector_area_device(directions,angles,area)

    def complete():
        batch.update_device(q3,h)
        evaluate()

    def with_core():
        slots.update_device(q2,h)
        complete()

    _,first = setup_time(evaluate,device)
    batch.check()
    assert batch.neighbors.check() == live
    with_core()
    timings,audits = {},{}
    pool = CudaPool(device) if device.is_cuda and device.is_mempool_enabled else None
    for label,action in (("evaluate",evaluate),("complete",complete),("with_core",with_core)):
        timings[label] = rates(action,device,repeats,count,live)
        audits[label] = warmed_audit(action,device,precision,pool)
    resources = action_resources(evaluate,device)
    values = ((batch.numpy(),area.numpy()[:,None]) if cone and sector
              else ((batch.numpy(),) if cone else (area.numpy()[:,None],)))
    expected = expected[:,:2] if not sector else (expected if cone else expected[:,-1:])
    error = float(np.max(abs(np.column_stack(values)-expected)/(1.+abs(expected))))
    budget = 1e-5 if precision == "float32" else 1e-10
    warm = all(not any(a["native"].values()) for a in audits.values())
    assert not batch.pairs.capacity and not batch.work.capacity and not batch.neighbors.build_reverse
    return dict(precision=precision,operator=operator,queries=count,live=live,first_ms=first,
                passed=error<=budget and uncertainty<=budget/10 and warm,max_scaled_error=error,
                oracle_refinement=uncertainty,timings=timings,audits=audits,resources=resources,
                storage_bytes=dict(geometry=geometry.array_bytes,search=search.array_bytes,batch=batch.bytes,
                                   pair_workspace=0,axes_angles_and_sector=count*(4*wp.types.type_size_in_bytes(real)+
                                                                                  wp.types.type_size_in_bytes(real))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device")
    parser.add_argument("output",type=Path)
    parser.add_argument("--counts",type=int,nargs="+")
    parser.add_argument("--precisions",nargs="+",choices=PRECISIONS,default=PRECISIONS)
    parser.add_argument("--operators",nargs="+",choices=OPERATORS,default=OPERATORS)
    parser.add_argument("--repeats",type=int,default=7)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("generated evidence must be outside the checkout")
    device = wp.get_device(args.device)
    counts = args.counts or COUNTS["cuda" if device.is_cuda else "cpu"]
    core = Path(warpSPHCore.__file__).resolve().parents[2]
    report = dict(source=provenance(),device=str(device),hardware=device.name,warp=wp.__version__,rows=[],
                  core_source_files={str(p.relative_to(core)):sha256(p.read_bytes()).hexdigest()
                                     for p in sorted((core/"src").rglob("*.py"))})
    for precision in args.precisions:
        for operator in args.operators:
            for count in counts:
                row = case(device,precision,operator,count,args.repeats)
                report["rows"].append(row)
                args.output.write_text(json.dumps(report,indent=2)+"\n")
                print(precision,operator,count,row["live"],row["max_scaled_error"],
                      *(round(t["million_pairs_per_second"],4) for t in row["timings"].values()),flush=True)
    if not all(row["passed"] for row in report["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
