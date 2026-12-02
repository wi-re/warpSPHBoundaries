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


GEOMETRY = {"edge":EDGE, "face":FACE, "tetrahedron":TET}
TERMS = {
    "edge": ("W trace", "K1 trace", "Line W", "Line tangent W", "Line J", "Face J", "Occupancy"),
    "face": ("W trace", "K1 trace"),
    "tetrahedron": ("Gx", "Gy", "Gz", "L0", "m1x", "m1y", "m1z"),
}
PREFIX = {"edge":"edge-wall-", "face":"", "tetrahedron":"tet-wall-"}

def paths(args, precision):
    prefix = PREFIX[args.geometry]
    return OUT / f"{prefix}{args.kernel}-{args.device.replace(':','-')}-{precision}-n{args.size}-z{args.height:g}.npz"


def measure(args):
    from warpSPHCore.enumTypes import KernelFunctions
    from warpSPHCore.wp_type_config import scalar_t
    import warp as wp
    from polyhedral.face_traces import face_grid, vec2, vec3
    from polyhedral.tetrahedron import tetrahedron_grid, tet_values
    from polyhedral.edge import edge_grid, edge_values

    entry = {"tetrahedron":tetrahedron_grid, "edge":edge_grid, "face":face_grid}[args.geometry]
    geometry = GEOMETRY[args.geometry]

    precision = "float32" if scalar_t is wp.float32 else "float64"
    coords = np.linspace(-2,2,args.size,dtype=np.float32)
    x,y = np.meshgrid(coords,coords)
    queries = np.stack((x,y,np.full_like(x,args.height)),axis=-1).reshape(-1,3)
    with wp.ScopedDevice(args.device):
        vertices = wp.array(geometry.astype(precision),dtype=vec3)
        q = wp.array(queries.astype(precision),dtype=vec3)
        value_type = {"tetrahedron":tet_values, "edge":edge_values, "face":vec2}[args.geometry]
        out = wp.empty(len(queries),dtype=value_type)
        params = [vertices,q,KernelFunctions[args.kernel].value,out]
        wp.launch(entry,len(q),inputs=params)
        wp.synchronize_device(args.device)
        timings = {}
        for size in sorted({min(n,len(q)) for n in (4096,65536,len(q))}):
            sampled = q if size==len(q) else wp.array(
                queries[np.linspace(0,len(q)-1,size,dtype=int)].astype(precision),dtype=vec3)
            params[1] = sampled
            wp.synchronize_device(args.device)
            elapsed = []
            for _ in range(5):
                start = perf_counter()
                wp.launch(entry,size,inputs=params)
                wp.synchronize_device(args.device)
                elapsed.append(perf_counter()-start)
            timings[size] = size/np.median(elapsed)/1e6
        grid = out.numpy().reshape(args.size,args.size,-1)
        if args.resources and args.device.startswith("cuda"):
            from straight_moments.edge_resources import capture
            resource_dir = OUT / f"resources-{PREFIX[args.geometry]}{precision}"
            resource_dir.mkdir(exist_ok=True)
            capture(entry,wp.get_device(args.device),256,resource_dir,shutil.which("ptxas"),
                    {"entry":entry.key,"kernel":args.kernel,"geometry":args.geometry})
    np.savez_compressed(paths(args,precision),coords=coords,grid=grid,timings=json.dumps(timings))
    print(f"{precision} {args.device} {args.kernel} M {entry.key} queries/s {timings}",flush=True)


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


def maple_probes(args, coords, points):
    def xyz(p):
        return "["+",".join(str(Fraction(float(v))) for v in p)+"]"
    face = "["+",".join(xyz(p) for p in GEOMETRY[args.geometry])+"]"
    source = ['read "maple/polyhedral_reference.mpl":']
    for j,i in points:
        pos = xyz([coords[i],coords[j],np.float32(args.height)])
        if args.geometry == "tetrahedron":
            source.extend([f'tet := PolyhedralReference:-TetMoments({face},{pos},1,"{args.kernel}"):',
                           'traces := [op(tet[1]),tet[2],op(tet[3])]:'])
        elif args.geometry == "edge":
            source.append(f'traces := PolyhedralReference:-EdgeInventory({pos},1,"{args.kernel}"):')
        else:
            source.append(f'traces := PolyhedralReference:-FaceTraces({face},{pos},1,"{args.kernel}"):')
        fmt = " ".join(["%.32e"]*len(TERMS[args.geometry]))
        source.append(f'printf("PROBE {j} {i} {fmt}\\n",op(evalf[70](traces))):')
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp)/"probes.mpl"
        script.write_text("\n".join(source+["quit:"]))
        exe = os.environ.get("MAPLE") or shutil.which("maple") or Path.home()/"maple2026/bin/maple"
        result = subprocess.run([exe,"-q",script],cwd=ROOT,text=True,capture_output=True,check=True)
    rows = [line.split() for line in result.stdout.splitlines() if line.startswith("PROBE ")]
    if len(rows)!=len(points) or "Error," in result.stdout+result.stderr:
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
    if args.geometry == "tetrahedron":
        vector_gap = np.linalg.norm(a[:,:,4:].astype(float)-b[:,:,4:],axis=2)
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
    probes = maple_probes(args,coords,list(dict.fromkeys(points)))
    nrows = {"edge":7,"tetrahedron":5,"face":2}[args.geometry]
    if render:
        fig,axes = plt.subplots(nrows,3,figsize=(12,4*nrows),layout="constrained",sharex=True,sharey=True)
    step = float(coords[1]-coords[0])
    extent = [coords[0]-step/2,coords[-1]+step/2]*2
    section = EDGE if args.geometry == "edge" else np.vstack((FACE,FACE[:1]))
    data = {"device":args.device,"kernel":args.kernel,"z":args.height,"size":args.size,
            "M_element_queries_s":{p:json.loads(v["timings"].item()) for p,v in zip(("FP32","FP64"),(low,high))},
            "probes":[],"terms":{}}
    # Draw the actual tetrahedron section. Outside the cell the slice has no outline.
    if args.geometry == "tetrahedron":
        fraction = float(np.float32(args.height))/TET[3,2]
        section = section*(1-fraction)+TET[3]*fraction if 0<=fraction<=1 else section[:0]
    for k,name in enumerate(TERMS[args.geometry]):
        peak = np.max(abs(b[:,:,k]))
        gap = 100*delta[:,:,k]/peak if peak else np.full_like(delta[:,:,k],np.nan)
        j,i = worst[k]
        data["terms"][name] = {"peak":float(peak),"max_abs_gap":float(delta[j,i,k]),"max_peak_pct":float(gap[j,i]) if peak else None,
            "negative_fp32":int(np.count_nonzero(a[:,:,k]<0)),"nonfinite":0}
        if not render or (args.geometry == "tetrahedron" and k<2):
            continue
        row = k-2 if args.geometry == "tetrahedron" else k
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
    if args.geometry == "tetrahedron":
        vector_peak = np.linalg.norm(b[:,:,4:],axis=2).max()
        data["first_moment_vector"] = {"peak":float(vector_peak),"max_gap":float(vector_gap.max())}
    for (j,i),ref in probes.items():
        data["probes"].append({"xy":[float(coords[i]),float(coords[j])],"maple":ref,
                               "fp32":a[j,i].tolist(),"fp64":b[j,i].tolist()})
    outline = {"tetrahedron":"tetrahedron section", "edge":"directed edge", "face":"face footprint"}[args.geometry]
    if render:
        fig.suptitle(f"{args.kernel} · {args.device} · query z/h = {args.height:g} · dashed {outline}")
    prefix = PREFIX[args.geometry]
    dest = OUT / f"slice-{prefix}{args.kernel}-{args.device.replace(':','-')}-n{args.size}-z{args.height:g}"
    if render:
        fig.savefig(str(dest)+".png",dpi=135)
        plt.close(fig)
    Path(str(dest)+".json").write_text(json.dumps(data,indent=2)+"\n")
    print(data["terms"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["measure","plot","edge-timings"])
    parser.add_argument("--kernel",choices=KERNELS,default="Wendland2")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--size",type=int,default=513)
    parser.add_argument("--height",type=float,default=.25)
    parser.add_argument("--all-slices",action="store_true",help="Fill missing results for every geometry, kernel and report plane on this device")
    parser.add_argument("--resources",action="store_true")
    kind = parser.add_mutually_exclusive_group()
    parser.set_defaults(geometry="face")
    kind.add_argument("--edge",dest="geometry",action="store_const",const="edge",help="Measure one directed edge from x/h=0 to 1")
    kind.add_argument("--tet",dest="geometry",action="store_const",const="tetrahedron",help="Assemble four faces and measure G, L0 and the first value moment")
    args = parser.parse_args()
    if args.size<3 or args.size%2!=1 or not np.isfinite(args.height):
        parser.error("use an odd grid side >= 3 and a finite height")
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=="edge-timings":
        benchmark_edges(args)
    elif args.all_slices:
        if args.action=="measure":
            from warpSPHCore.wp_type_config import scalar_t
            import warp as wp
            precision = "float32" if scalar_t is wp.float32 else "float64"
        for geometry in ([args.geometry] if args.geometry!="face" else GEOMETRY):
            for height,size in [(0.25,513),(0,513),(-0.875,513),(0.875,513),(0,65),(1,65)]:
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
