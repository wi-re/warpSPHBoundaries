"""Measure signed edge contributions, face traces and tetrahedral sums in support units."""
import argparse
from copy import copy
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/polyhedral-face"
KERNELS = ("Wendland2","Wendland4","Wendland6","CubicSpline","QuarticSpline","QuinticSpline","B7")
EDGE = np.array([[0,0,0],[1,0,0]], dtype=np.float32)
FACE = np.array([[-.75,-.5,0],[.875,-.375,0],[-.25,.875,0]], dtype=np.float32)


TET = np.vstack((FACE, np.array([[.125,-.125,.75]],dtype=np.float32)))
OUTER_FACES = np.array([[1,2,3],[0,3,2],[0,1,3],[0,2,1]],dtype=np.int32)
CELLS = np.array([[0,1,2,3]],dtype=np.int32)
PARTITION = np.column_stack((OUTER_FACES,np.full(4,4,dtype=np.int32)))
PARTITION_POINTS = np.vstack((TET,TET.mean(axis=0)))


GEOMETRY = {"edge":EDGE, "face":FACE, "face moments":FACE, "tetrahedron":TET,
            "partition":PARTITION_POINTS, "closed mesh":TET}
CONNECTIVITY = {"face moments":np.array([[0,1,2]],dtype=np.int32),
                "tetrahedron":CELLS,"partition":PARTITION,"closed mesh":OUTER_FACES}
VOLUME = ("tetrahedron","partition","closed mesh")
MATRIX = ("face moments",*VOLUME)
MOMENTS = ("Occupancy","Gx","Gy","Gz","m1x","m1y","m1z",
           *(f"C{j}{k}" for j in "xyz" for k in "xyz"),"L0","Lx","Ly","Lz",
           "Lxx","Lxy","Lxz","Lyy","Lyz","Lzz","Trace L2")
DIMENSIONS = (0,-1,-1,-1,1,1,1,*([0]*9),-2,-1,-1,-1,*([0]*7))
TERMS = {
    "edge": ("W trace", "K1 trace", "Line W", "Line tangent W", "Line J", "Face J", "Occupancy"),
    "face": ("W trace", "K1 trace"),
    **{geometry:MOMENTS for geometry in MATRIX},
}
PREFIX = {"edge":"edge-wall-", "face":"","face moments":"face-local-",
          "tetrahedron":"tet-local-","partition":"partition-local-","closed mesh":"mesh-local-"}
FACE_VISITS = {"edge":0,"face":1,"face moments":1,"tetrahedron":4,"partition":16,"closed mesh":4}

def paths(args, precision):
    prefix = PREFIX[args.geometry]
    return OUT / f"{prefix}{args.kernel}-{args.device.replace(':','-')}-{precision}-n{args.size}-z{args.height:g}.npz"


def setup(args, geometry, queries):
    from warpSPHCore.enumTypes import KernelFunctions
    from warpSPHCore.wp_type_config import scalar_t
    import warp as wp
    from polyhedral.face_traces import compact_face_grid, face_grid, moment_values, oriented_faces_grid, vec2, vec3
    from polyhedral.tetrahedron import tetrahedron_grid
    from polyhedral.edge import edge_grid, edge_values

    entries = {"edge":edge_grid,"face":face_grid,"face moments":compact_face_grid,
               "closed mesh":oriented_faces_grid,"partition":tetrahedron_grid,"tetrahedron":tetrahedron_grid}
    indices = CONNECTIVITY.get(args.geometry) if args.geometry != "face moments" else None
    vertex_array = wp.array(geometry,dtype=vec3)
    params = [vertex_array]
    if indices is not None:
        params.append(wp.array(indices,dtype=wp.vec3i if indices.shape[1]==3 else wp.vec4i))
    value_type = {"edge":edge_values,"face":vec2}.get(args.geometry,moment_values)
    out = wp.empty(len(queries),dtype=value_type)
    q = wp.array(queries.astype(scalar_t.__name__),dtype=vec3)
    params.extend((q,KernelFunctions[args.kernel].value,out))
    return entries[args.geometry],params,out


def measure(args):
    import warp as wp
    from warpSPHCore.wp_type_config import scalar_t
    from polyhedral.edge import vec3

    precision = scalar_t.__name__
    geometry = GEOMETRY[args.geometry]
    coords = np.linspace(-2,2,args.size,dtype=np.float32)
    x,y = np.meshgrid(coords,coords)
    queries = np.stack((x,y,np.full_like(x,args.height)),axis=-1).reshape(-1,3)
    with wp.ScopedDevice(args.device):
        entry,params,out = setup(args,geometry,queries)
        q = params[-3]
        wp.launch(entry,len(q),inputs=params)
        wp.synchronize_device(args.device)
        timings = {}
        for size in sorted({min(n,len(q)) for n in (4096,65536,len(q))}):
            sampled = q if size==len(q) else wp.array(
                queries[np.linspace(0,len(q)-1,size,dtype=int)].astype(precision),dtype=vec3)
            params[-3] = sampled
            wp.synchronize_device(args.device)
            elapsed = []
            for _ in range(5):
                start = perf_counter()
                wp.launch(entry,size,inputs=params)
                wp.synchronize_device(args.device)
                elapsed.append(perf_counter()-start)
            timings[size] = float(np.median(elapsed))*1000
        grid = out.numpy().reshape(args.size,args.size,-1)
        if args.resources and args.device.startswith("cuda"):
            from straight_moments.edge_resources import capture
            resource_dir = OUT / f"resources-{PREFIX[args.geometry]}{precision}"
            resource_dir.mkdir(exist_ok=True)
            capture(entry,wp.get_device(args.device),256,resource_dir,shutil.which("ptxas"),
                    {"entry":entry.key,"kernel":args.kernel,"geometry":args.geometry})
    rates = {n:n/ms/1000 for n,ms in timings.items()} if args.device.startswith("cuda") or args.geometry not in MATRIX else {}
    np.savez_compressed(paths(args,precision),coords=coords,grid=grid,timings=json.dumps(rates),wall_ms=json.dumps(timings))
    print(f"{precision} {args.device} {args.kernel} {args.geometry} batch wall ms {timings}",flush=True)


def benchmark_edges(args):
    """Time the joint seven-moment edge entry on mixed and support-intersecting queries."""
    import warp as wp
    from warpSPHCore.enumTypes import KernelFunctions
    from warpSPHCore.wp_type_config import scalar_t
    from polyhedral.edge import edge_grid, edge_values, vec3

    precision = scalar_t.__name__
    sizes = (4096, 65536, 262144, 1048576)
    coords = np.linspace(-2, 2, 513, dtype=np.float32)
    x,y = np.meshgrid(coords, coords)
    queries = np.stack((x,y,np.full_like(x,args.height)),axis=-1).reshape(-1,3)
    x,y,z = queries.astype(np.float64).T
    dx = x - np.clip(x,0,1)
    intersects = (dx*dx+y*y+z*z < 1) & (y!=0)
    if not intersects.any():
        raise ValueError("No support-intersecting edge queries at this height")
    grid_case = copy(args)
    grid_case.geometry,grid_case.size = "edge",513
    rows = []
    device = wp.get_device(args.device)
    with wp.ScopedDevice(device):
        vertices = wp.array(EDGE.astype(precision),dtype=vec3)
        out = wp.empty(max(sizes),dtype=edge_values)
        if device.is_cuda:
            start_event,end_event = (wp.Event(device,enable_timing=True) for _ in range(2))
        for workload,indices in [("full grid",np.arange(len(queries))),("intersecting",np.flatnonzero(intersects))]:
            # Same sampling order across profiles, devices and precisions.
            ids = indices[np.random.default_rng(713).integers(len(indices),size=max(sizes))]
            q = wp.array(queries[ids].astype(precision),dtype=vec3)
            for kernel in KERNELS:
                inputs = [vertices,q,KernelFunctions[kernel].value,out]
                for count in sizes:
                    cmd = wp.launch(edge_grid,count,inputs=inputs,device=device,record_cmd=True)
                    cmd.launch()
                    wp.synchronize_device(device)
                    wall,event = [],[]
                    for _ in range(5):
                        start = perf_counter()
                        if device.is_cuda:
                            wp.record_event(start_event)
                        cmd.launch()
                        if device.is_cuda:
                            wp.record_event(end_event)
                        wp.synchronize_device(device)
                        wall.append((perf_counter()-start)*1000)
                        if device.is_cuda:
                            event.append(wp.get_event_elapsed_time(start_event,end_event))
                    rows.append(dict(kernel=kernel,workload=workload,count=count,
                                     wall_ms=float(np.median(wall)),event_ms=float(np.median(event)) if event else None))
                grid_case.kernel = kernel
                with np.load(paths(grid_case,precision)) as saved:
                    expected = saved["grid"].reshape(-1,7)[ids]
                if not np.array_equal(out.numpy(),expected) or not np.isfinite(expected).all():
                    raise ValueError(f"Timed {kernel} outputs differ from the measured grid on {workload}")
    dest = OUT / f"edge-wall-timings-{args.device.replace(':','-')}-{precision}-z{args.height:g}.json"
    dest.write_text(json.dumps(dict(device=args.device,precision=precision,height=args.height,
        grid_points=len(queries),intersecting_points=int(intersects.sum()),rows=rows),indent=2)+"\n")
    print(dest,flush=True)


def maple_values(args, geometry, probes, support, faces=OUTER_FACES):
    def xyz(p):
        return "["+",".join(str(Fraction(float(v))) for v in p)+"]"
    vertices = "["+",".join(xyz(p) for p in geometry)+"]"
    h = str(Fraction(float(support)))
    source = ['read "maple/polyhedral_reference.mpl":']
    for (j,i),query in probes.items():
        pos = xyz(query)
        if args.geometry in VOLUME:
            # All three numerical representations share this outward-skin
            # reference. The partition exercise independently tests its sum.
            indices = str((faces+1).tolist())
            source.append(f'traces := PolyhedralReference:-SolidMatrix({vertices},{indices},{pos},{h},"{args.kernel}"):')
        elif args.geometry == "face moments":
            source.append(f'traces := PolyhedralReference:-FaceMatrix({vertices},{pos},{h},"{args.kernel}"):')
        elif args.geometry == "edge":
            source.append(f'traces := PolyhedralReference:-EdgeInventory({pos},1,"{args.kernel}"):')
        else:
            source.append(f'traces := PolyhedralReference:-FaceTraces({vertices},{pos},1,"{args.kernel}"):')
        fmt = " ".join(["%.32e"]*len(TERMS[args.geometry]))
        source.append(f'printf("PROBE {j} {i} {fmt}\\n",op(evalf[70](traces))):')
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp)/"probes.mpl"
        script.write_text("\n".join(source+["quit:"]))
        exe = os.environ.get("MAPLE") or shutil.which("maple") or Path.home()/"maple2026/bin/maple"
        result = subprocess.run([exe,"-q",script],cwd=ROOT,text=True,capture_output=True,check=True)
    rows = [line.split() for line in result.stdout.splitlines() if line.startswith("PROBE ")]
    if len(rows)!=len(probes) or "Error," in result.stdout+result.stderr:
        raise RuntimeError(result.stdout+result.stderr)
    return {(int(j),int(i)):list(map(float,values)) for _,j,i,*values in rows}


def plot(args, render=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    low,high = [np.load(paths(args,p)) for p in ("float32","float64")]
    coords = high["coords"]
    a,b = low["grid"],high["grid"]
    delta = abs(a.astype(float)-b)
    if not np.isfinite(delta).all():
        raise ValueError(f"Nonfinite field differences: {np.count_nonzero(~np.isfinite(delta))}")
    worst = [tuple(map(int,np.unravel_index(delta[:,:,k].argmax(),delta.shape[:2]))) for k in range(a.shape[2])]
    middle = len(coords)//2
    points = [*worst, (middle,middle)]
    if args.geometry in VOLUME:
        vector_gap = np.linalg.norm(a[:,:,4:7].astype(float)-b[:,:,4:7],axis=2)
        points.append(tuple(map(int,np.unravel_index(vector_gap.argmax(),vector_gap.shape))))
    if args.geometry == "edge":
        # Include the coplanar first-moment outlier on the same probe schedule across kernels.
        for x,y in [(0.5,0),(1,0),(0.5,0.125),(1.25,0.25),(0.5,1.5),(29/64,-21/128)]:
            points.append((int(np.argmin(abs(coords-y))),int(np.argmin(abs(coords-x)))))
    for x,y,z in GEOMETRY[args.geometry]:
        if z == np.float32(args.height):
            cols = np.flatnonzero(coords == x)
            rows = np.flatnonzero(coords == y)
            if cols.size and rows.size:
                points.append((int(rows[0]), int(cols[0])))
    probes = maple_values(args,GEOMETRY[args.geometry],
                         {(j,i):[coords[i],coords[j],np.float32(args.height)] for j,i in points},1)
    nrows = len(TERMS[args.geometry])
    render = render and args.geometry not in MATRIX
    if render:
        fig,axes = plt.subplots(nrows,3,figsize=(12,4*nrows),layout="constrained",sharex=True,sharey=True)
    step = float(coords[1]-coords[0])
    extent = [coords[0]-step/2,coords[-1]+step/2]*2
    section = EDGE if args.geometry == "edge" else np.vstack((FACE,FACE[:1]))
    data = {"device":args.device,"kernel":args.kernel,"z":args.height,"size":args.size,
            "M_element_queries_s":{p:json.loads(v["timings"].item()) for p,v in zip(("FP32","FP64"),(low,high))},
            "face_visits_per_query":FACE_VISITS[args.geometry],
            "probes":[],"terms":{}}
    for k,name in enumerate(TERMS[args.geometry]):
        peak = np.max(abs(b[:,:,k]))
        gap = 100*delta[:,:,k]/peak if peak else np.full_like(delta[:,:,k],np.nan)
        j,i = worst[k]
        data["terms"][name] = {"peak":float(peak),"max_abs_gap":float(delta[j,i,k]),"max_peak_pct":float(gap[j,i]) if peak else None,
            "negative_fp32":int(np.count_nonzero(a[:,:,k]<0)),"nonfinite":0}
        if not render:
            continue
        row = k
        for col,(title,values) in enumerate(zip(("FP32","FP64","Difference / field peak (%)"),(a[:,:,k],b[:,:,k],gap))):
            ax = axes[row,col]
            ax.set_title(f"{name} · {title}")
            vmin = min(0,float(a[:,:,k].min()),float(b[:,:,k].min())) if col<2 else 0
            vmax = max(float(a[:,:,k].max()),float(b[:,:,k].max())) if col<2 else (gap.max() if peak else 1)
            cmap = "viridis" if col<2 else "magma"
            if args.geometry != "face" and col<2:
                vmax = max(abs(vmin),abs(vmax))
                vmin = -vmax
                cmap = "RdBu_r"
            image = ax.imshow(values,origin="lower",extent=extent,interpolation="nearest",
                              cmap=cmap,vmin=vmin,vmax=vmax)
            ax.plot(section[:,0],section[:,1],"w--",lw=.9)
            ax.plot(coords[i],coords[j],"+",color="cyan",ms=10)
            fig.colorbar(image,ax=ax,shrink=.78)
            if row==nrows-1: ax.set_xlabel("x/h")
            if col==0: ax.set_ylabel("y/h")
    if args.geometry in VOLUME:
        vector_peak = np.linalg.norm(b[:,:,4:7],axis=2).max()
        data["first_moment_vector"] = {"peak":float(vector_peak),"max_gap":float(vector_gap.max())}
    for (j,i),ref in probes.items():
        data["probes"].append({"xy":[float(coords[i]),float(coords[j])],"maple":ref,
                               "fp32":a[j,i].tolist(),"fp64":b[j,i].tolist()})
    outline = {"edge":"directed edge", "face":"face footprint"}.get(args.geometry)
    if render:
        fig.suptitle(f"{args.kernel} · {args.device} · query z/h = {args.height:g} · dashed {outline}")
    prefix = PREFIX[args.geometry]
    dest = OUT / f"slice-{prefix}{args.kernel}-{args.device.replace(':','-')}-n{args.size}-z{args.height:g}"
    if render:
        fig.savefig(str(dest)+".png",dpi=135)
        plt.close(fig)
    Path(str(dest)+".json").write_text(json.dumps(data,indent=2)+"\n")
    print(data["terms"])


def compare_slice(args):
    """Check the extrema of both revisions against Maple and draw them on one scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("Lxy", "Lxz", "Lyz")
    components = [TERMS[args.geometry].index(label) for label in labels]
    stem = paths(args,"float64").name
    ordinary = copy(args)
    ordinary.height = .25
    with np.load(args.baseline/paths(ordinary,"float64").name) as base:
        peaks = np.max(abs(base["grid"][:,:,components]),axis=(0,1))
        coords = base["coords"]
    revisions = []
    locations = set()
    for folder in (args.baseline, OUT):
        with np.load(folder/stem) as hi, np.load(folder/paths(args,"float32").name) as lo:
            if any(not np.array_equal(coords,item["coords"]) for item in (lo,hi)):
                raise ValueError("Revisions must have identical grids")
            low = lo["grid"][:,:,components].astype(float)
            high = hi["grid"][:,:,components]
        if not (np.isfinite(low).all() and np.isfinite(high).all()):
            raise ValueError("Nonfinite mixed Laplacian")
        gap = 100*abs(low-high)/peaks
        worst = [np.unravel_index(gap[:,:,k].argmax(),gap.shape[:2]) for k in range(len(labels))]
        locations.update(worst)
        revisions.append((low,high,gap,worst))
    oracle = maple_values(args,GEOMETRY[args.geometry],
                          {p:[coords[p[1]],coords[p[0]],np.float32(args.height)] for p in locations},1)
    fig,axes = plt.subplots(len(labels),2,figsize=(8,9),sharex=True,sharey=True,layout="constrained")
    rows = []
    step = float(coords[1]-coords[0])
    extent = [coords[0]-step/2,coords[-1]+step/2]*2
    for k,(label,component) in enumerate(zip(labels,components,strict=True)):
        limit = max(float(rev[2][:,:,k].max()) for rev in revisions)
        for col,(low,high,gap,worst) in enumerate(revisions):
            ax = axes[k,col]
            im = ax.imshow(gap[:,:,k],origin="lower",extent=extent,cmap="magma",
                           interpolation="nearest",vmin=0,vmax=limit)
            j,i = worst[k]
            ax.scatter(coords[i],coords[j],color="cyan",marker="+",s=80)
            ax.set_title(f"{label} · {'Before' if col==0 else 'After'} · max {gap[j,i,k]:.3g}%")
            for (y,x),v in sorted(oracle.items()):
                ref = v[component]
                rows.append(dict(term=label,revision=("before","after")[col],xy=[float(coords[x]),float(coords[y])],
                                 maple=ref,fp32=float(low[y,x,k]),fp64=float(high[y,x,k]),
                                 percent_of_ordinary_peak=100*abs(float(low[y,x,k])-ref)/peaks[k]))
        fig.colorbar(im,ax=axes[k,:],label="Difference / ordinary peak (%)",shrink=.86)
    fig.supxlabel("x/h")
    fig.supylabel("y/h")
    fig.suptitle(f"{args.kernel} · {args.geometry} · {args.device} · z/h = {args.height:g}\n"
                 "FP32–FP64 difference on the grid · + Maple-checked maximum")
    dest = OUT/("compare-"+stem.removesuffix(".npz").replace("-float64",""))
    fig.savefig(str(dest)+".png",dpi=150)
    plt.close(fig)
    Path(str(dest)+".json").write_text(json.dumps(rows,indent=2)+"\n")
    print(dest)


def off_grid_probe(args):
    """Compare an oblique rotated chart or an exact represented vertex with Maple."""
    import warp as wp
    from warpSPHCore.wp_type_config import scalar_t

    points = TET
    query = np.asarray(args.point)
    if args.rotate:
        rotation = [[3/5,-4/5,0],[4/5,3/5,0],[0,0,1]]
        points = points @ np.transpose(rotation) + [0.5,-0.25,1]
        query = query @ np.transpose(rotation) + [0.5,-0.25,1]
    points = np.asarray(points,dtype=np.float32)
    if args.vertex is not None:
        query = points[args.vertex]
    query = np.asarray(query,dtype=np.float32)
    reference = maple_values(args,points,{(0,0):query},args.support)[0,0]
    result = dict(kernel=args.kernel,precision=scalar_t.__name__,device=args.device,
                  support=args.support,points=points.tolist(),query=query.tolist(),maple=reference)
    for geometry in VOLUME:
        case = copy(args)
        case.geometry = geometry
        vertices = points
        if geometry == "partition":
            vertices = np.vstack((points,points.mean(axis=0)))
        with wp.ScopedDevice(args.device):
            entry,params,out = setup(case,vertices/args.support,query[None,:]/args.support)
            wp.launch(entry,1,inputs=params)
            values = out.numpy()[0].astype(float)*np.power(float(args.support),DIMENSIONS)
        result[geometry] = {"value":values.tolist(),"error":(values-reference).tolist()}
    print(json.dumps(result))


def benchmark_matrix(args):
    """Measure joint matrix launches and their actual face or cell visits."""
    import warp as wp
    from warpSPHCore.wp_type_config import scalar_t

    device = wp.get_device(args.device)
    sizes = (4096,65536,262144,1048576) if device.is_cuda else (4096,16384)
    coords = np.linspace(-2,2,513,dtype=np.float32)
    x,y = np.meshgrid(coords,coords)
    grid = np.stack((x,y,np.full_like(x,args.height)),axis=-1).reshape(-1,3)
    ids = np.random.default_rng(713).integers(len(grid),size=max(sizes))
    queries = grid[ids]
    rows = []
    with wp.ScopedDevice(device):
        if device.is_cuda:
            start_event,end_event = (wp.Event(device,enable_timing=True) for _ in range(2))
        for kind in MATRIX:
            for kernel in KERNELS:
                case = copy(args)
                case.geometry,case.kernel = kind,kernel
                entry,params,out = setup(case,GEOMETRY[kind],queries)
                for count in sizes:
                    cmd = wp.launch(entry,count,inputs=params,device=device,record_cmd=True)
                    cmd.launch()
                    wp.synchronize_device(device)
                    wall,event = [],[]
                    for _ in range(5):
                        start = perf_counter()
                        if device.is_cuda:
                            wp.record_event(start_event)
                        cmd.launch()
                        if device.is_cuda:
                            wp.record_event(end_event)
                        wp.synchronize_device(device)
                        wall.append((perf_counter()-start)*1000)
                        if device.is_cuda:
                            event.append(wp.get_event_elapsed_time(start_event,end_event))
                    wall_ms = float(np.median(wall))
                    event_ms = float(np.median(event)) if event else None
                    elements = len(CONNECTIVITY[kind])
                    rows.append(dict(geometry=kind,kernel=kernel,count=count,wall_ms=wall_ms,event_ms=event_ms,
                                     face_visits=FACE_VISITS[kind],elements_per_query=elements,
                                     million_query_element_s=count*elements/wall_ms/1000 if device.is_cuda else None))
                if not np.isfinite(out.numpy()).all():
                    raise ValueError(f"Nonfinite batch result for {kind} {kernel}")
    dest = OUT / f"matrix-local-timings-{args.device.replace(':','-')}-{scalar_t.__name__}-z{args.height:g}.json"
    dest.write_text(json.dumps(dict(device=args.device,precision=scalar_t.__name__,height=args.height,rows=rows),indent=2)+"\n")
    print(dest,flush=True)


def compare_representations(args):
    """Compare the full volume fields and their separately checked Maple probes."""
    dest = OUT / f"matrix-local-comparison-{args.device.replace(':','-')}.json"
    rows = []
    for kernel in KERNELS:
        case = copy(args)
        case.kernel = kernel
        for height in (0,.25,.875):
            case.height,case.size = height,129
            for precision in ("float32","float64"):
                grids = {}
                for geometry in VOLUME:
                    case.geometry = geometry
                    with np.load(paths(case,precision)) as receipt:
                        grids[geometry] = receipt["grid"].astype(float)
                        coords = receipt["coords"]
                case.geometry = "closed mesh"
                with np.load(paths(case,"float64")) as receipt:
                    peak = np.max(np.abs(receipt["grid"]),axis=(0,1))
                for geometry in ("tetrahedron","partition"):
                    errors = np.abs(grids[geometry]-grids["closed mesh"])
                    for k,name in enumerate(MOMENTS):
                        j,i = np.unravel_index(errors[:,:,k].argmax(),errors.shape[:2])
                        error = errors[j,i,k]
                        percent = 100*error/peak[k] if peak[k] else None
                        rows.append(dict(kernel=kernel,height=height,precision=precision,geometry=geometry,
                                         field=name,xy=[float(coords[i]),float(coords[j])],peak=float(peak[k]),
                                         absolute=float(error),percent=float(percent) if percent is not None else None,
                                         above_peak_budget=bool(percent is not None and percent>0.1)))
    dest.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    print(dest,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["measure","plot","edge-timings","matrix-timings","compare-matrix","compare-slice","probe"])
    parser.add_argument("--results", type=Path, default=OUT, help="Directory for this measurement revision")
    parser.add_argument("--baseline", type=Path, help="Previous grid directory for compare-slice")
    parser.add_argument("--kernel",choices=KERNELS,default="Wendland2")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--size",type=int,default=513)
    parser.add_argument("--height",type=float,default=.25)
    parser.add_argument("--all-slices",action="store_true",help="Fill missing results for every geometry, kernel and report plane on this device")
    parser.add_argument("--resources",action="store_true")
    parser.add_argument("--point",type=float,nargs=3,default=(.13,-.17,.27))
    parser.add_argument("--vertex",type=int,choices=range(4))
    parser.add_argument("--rotate",action="store_true")
    parser.add_argument("--support",type=float,default=1)
    kind = parser.add_mutually_exclusive_group()
    parser.set_defaults(geometry="face")
    kind.add_argument("--edge",dest="geometry",action="store_const",const="edge",help="Measure one directed edge from x/h=0 to 1")
    kind.add_argument("--face-moments",dest="geometry",action="store_const",const="face moments")
    kind.add_argument("--tet",dest="geometry",action="store_const",const="tetrahedron")
    kind.add_argument("--partition",dest="geometry",action="store_const",const="partition")
    kind.add_argument("--mesh",dest="geometry",action="store_const",const="closed mesh")
    args = parser.parse_args()
    if args.size<3 or args.size%2!=1 or not np.isfinite(args.height):
        parser.error("use an odd grid side >= 3 and a finite height")
    OUT = args.results
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=="compare-slice":
        if args.baseline is None or args.geometry not in MATRIX:
            parser.error("compare-slice requires --baseline and a face or solid moment geometry")
        compare_slice(args)
    elif args.action=="edge-timings":
        benchmark_edges(args)
    elif args.action=="matrix-timings":
        benchmark_matrix(args)
    elif args.action=="compare-matrix":
        compare_representations(args)
    elif args.action=="probe":
        if args.support<=0 or not np.isfinite(args.support) or np.frexp(args.support)[0] != .5:
            parser.error("probe support must be a power of two to preserve represented coordinates")
        args.geometry = "tetrahedron"
        off_grid_probe(args)
    elif args.all_slices:
        if args.action=="measure":
            from warpSPHCore.wp_type_config import scalar_t
            import warp as wp
            precision = "float32" if scalar_t is wp.float32 else "float64"
        for geometry in ([args.geometry] if args.geometry!="face" else ("edge","face",*MATRIX)):
            cases = ([(.25,129),(0,129),(.875,129)] if geometry in MATRIX
                     else [(.25,513),(0,513),(-.875,513),(.875,513),(0,65),(1,65)])
            for height,size in cases:
                for kernel in KERNELS:
                    case = copy(args)
                    case.geometry,case.height,case.size,case.kernel = geometry,height,size,kernel
                    if args.action=="measure":
                        if not paths(case,precision).is_file():
                            measure(case)
                    else:
                        grid = paths(case,"float32")
                        receipt = grid.with_name("slice-"+grid.name.replace("-float32-","-")).with_suffix(".json")
                        if not receipt.is_file():
                            plot(case,render=geometry=="face")
    else:
        (measure if args.action=="measure" else plot)(args)
