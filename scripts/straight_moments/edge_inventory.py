"""Representative components of the normalized per-edge integral families."""
from check_straight_moments import KERNELS

# Each field uses one common representative in the tangent/outward-normal frame.
PROFILES = (
    ("mass", "Occupancy deficit"),
    ("trace", "Kernel line trace"),
    ("affine", "Tangential kernel trace"),
    ("first", "Mass moment, tangent"),
    ("morris", "Morris scalar"),
    ("bulk", "Gradient moment, tangent squared"),
    ("second", "Radial second derivative"),
    ("laplace", "Direct Laplacian"),
    ("weighted", "Laplacian moment, tangent"),
    ("projected", "Projected viscosity, tangent squared"),
    ("hessian", "Radial Hessian, tangent squared"),
    ("approach", "Approach-only projected, s > 0"),
    ("cutoff", "Cutoff trace, tangent"),
)
GEOMETRY = (("area", "Area share"), ("cone", "Cone line trace"),
            ("surface", "Surface linear moment"), ("sector", "Half-disk area share"))
FIELDS = tuple((kind,kernel,title) for kind,title in PROFILES for kernel in KERNELS) + tuple(
    (kind,"",title) for kind,title in GEOMETRY)
KINDS = [kind for kind,_ in PROFILES + GEOMETRY]


def grid_kernel():
    import warp as wp
    from warpSPHCore.enumTypes import KernelFunctions
    from warpSPHCore.wp_type_config import scalar_t
    from warpSPHBoundaries.fluxbridge.types.geometry import vec2
    from warpSPHBoundaries.fluxbridge.edges.affine_trace import tangent_kernel_trace, wendland_tangent_bernstein
    from warpSPHBoundaries.fluxbridge.edges.angular_moments import projected_moment, hessian_radial_moment
    from warpSPHBoundaries.fluxbridge.edges.coverage import area_share, cone_trace, half_plane_span
    from warpSPHBoundaries.fluxbridge.edges.kernel_trace import kernel_interval
    from warpSPHBoundaries.fluxbridge.edges.laplacian import laplacian_flux, laplacian_moment
    from warpSPHBoundaries.fluxbridge.edges.occupancy import occupancy_interval
    from warpSPHBoundaries.fluxbridge.edges.spatial_moments import mass_moment, gradient_moment, radial_second_moment, clipped_line
    from warpSPHBoundaries.fluxbridge.edges.surface_moments import surface_moment, cutoff_tangent

    @wp.kernel(enable_backward=False)
    def grid(heights: wp.array(dtype=scalar_t), spans: wp.array(dtype=vec2), kernel: int, kind: int,
             out: wp.array2d(dtype=scalar_t)):
        i,j = wp.tid()
        d = heights[i]
        lo = spans[j][0]
        hi = spans[j][1]
        value = scalar_t(0)
        if kind == wp.static(KINDS.index("mass")):
            value = occupancy_interval(d,lo,hi,kernel)
        elif kind == wp.static(KINDS.index("trace")):
            value = kernel_interval(d*d,lo,hi,kernel)
        elif kind == wp.static(KINDS.index("affine")):
            if (kernel == wp.static(KernelFunctions.Wendland2.value)
                or kernel == wp.static(KernelFunctions.Wendland4.value)
                or kernel == wp.static(KernelFunctions.Wendland6.value)):
                value = wendland_tangent_bernstein(d,lo,hi,kernel)
            else:
                value = tangent_kernel_trace(d,lo,hi,kernel)
        elif kind == wp.static(KINDS.index("first")):
            value = mass_moment(d,lo,hi,kernel,1,0)
        elif kind == wp.static(KINDS.index("morris")):
            value = gradient_moment(d,lo,hi,kernel,0,0)
        elif kind == wp.static(KINDS.index("bulk")):
            value = gradient_moment(d,lo,hi,kernel,2,0)
        elif kind == wp.static(KINDS.index("second")):
            value = radial_second_moment(d,lo,hi,kernel,0,0)
        elif kind == wp.static(KINDS.index("laplace")):
            value = laplacian_flux(d,lo,hi,kernel)
        elif kind == wp.static(KINDS.index("weighted")):
            value = laplacian_moment(d,lo,hi,kernel,1,0)
        elif kind == wp.static(KINDS.index("projected")):
            value = projected_moment(d,lo,hi,kernel,2,0)
        elif kind == wp.static(KINDS.index("hessian")):
            value = hessian_radial_moment(d,lo,hi,kernel,2,0)
        elif kind == wp.static(KINDS.index("cutoff")):
            value = cutoff_tangent(d,lo,hi,kernel)
        elif kind == wp.static(KINDS.index("approach")):
            first,last = half_plane_span(d,lo,hi,scalar_t(0),scalar_t(1),scalar_t(0))
            value = projected_moment(d,first,last,kernel,2,0)
        elif kind == wp.static(KINDS.index("sector")):
            first,last = half_plane_span(d,lo,hi,scalar_t(0),scalar_t(1),scalar_t(0))
            value = area_share(d,first,last)
        elif kind == wp.static(KINDS.index("area")):
            value = area_share(d,lo,hi)
        elif kind == wp.static(KINDS.index("cone")):
            value = cone_trace(d,lo,hi)
        else:
            line = clipped_line(d,lo,hi,scalar_t(1))
            value = surface_moment(d,line.lo,line.hi,1,0)
        out[i,j] = value

    return grid


def plot_inventory(args, low, high, folder):
    import csv
    from fractions import Fraction
    import subprocess

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LogNorm

    from plot_straight_edge_fields import draw_boundary, field_key, residual_steps, ROOT

    x, y = low["x"], low["y"]
    assert np.array_equal(low["upper"], high["upper"])
    dx, dy = (x[1]-x[0])/2, (y[1]-y[0])/2
    extent = (x[0]-dx,x[-1]+dx,y[0]-dy,y[-1]+dy)
    records = []
    summary = []
    for kernel in (*KERNELS,""):
        group = [field for field in FIELDS if field[1] == kernel]
        for page in range(0,len(group),5):
            shown = group[page:page+5]
            fig, axes = plt.subplots(len(shown),4,figsize=(13,2.15*len(shown)),squeeze=False,
                                     layout="constrained",sharex=True,sharey=True)
            for row, (kind,_,title) in zip(axes, shown, strict=True):
                key = field_key(kind,kernel)
                f, g = low[key], high[key]
                err = np.abs(f.astype(float)-g)
                step = residual_steps(f,g)
                scale = np.max(abs(g))
                peak = np.unravel_index(err.argmax(),err.shape)
                summary.append([key,scale,err.max(),err.max()/scale,step.max()])
                for sample, (i,j) in [
                    ("peak-disagreement",peak),
                    ("oblique-radius",(np.argmin(abs(y-0.375)),np.argmin(abs(x+0.25)))),
                    ("on-line",(np.argmin(abs(y)),np.argmin(abs(x+0.125)))),
                    ("grazing",(np.argmin(abs(y-0.875)),np.argmin(abs(x+0.125))))]:
                    records.append(dict(kind=kind,kernel=kernel,sample=sample,height=float(y[i]),
                                        lo=float(-x[j]),hi=float(low["upper"][j]),fp32=float(f[i,j]),fp64=float(g[i,j])))
                rel = np.ma.divide(err,np.ma.masked_equal(abs(g),0))
                panels = ((g,"FP64 signed field"),(err/scale,"Absolute difference / peak"),
                          (rel,"Signal-relative difference"),(step/scale,"Adjacent jump / peak"))
                for col,(ax,(values,label)) in enumerate(zip(row,panels,strict=True)):
                    style = dict(cmap="RdBu_r",vmin=-scale,vmax=scale) if col==0 else dict(
                        cmap="magma",norm=LogNorm(1e-9,1 if col==2 else 1e-3))
                    im = ax.imshow(values if col==0 else np.ma.masked_less_equal(values,0),
                                   origin="lower",extent=extent,aspect="auto",interpolation="nearest",**style)
                    draw_boundary(ax,args.length,1)
                    if ax.get_subplotspec().rowspan.start==0:
                        ax.set_title(label,fontsize=9)
                    if col==0:
                        ax.set_ylabel(title,fontsize=8)
                    fig.colorbar(im,ax=ax,shrink=0.78)
            fig.suptitle(f"{kernel or 'Geometry'} · normalized edge of length {args.length:g} · {args.device}")
            fig.savefig(folder/f"{kernel or 'geometry'}-{1+page//5}.png",dpi=125)
            plt.close(fig)
    with (folder/"summary.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["field","peak_fp64","max_abs_fp32_minus_fp64","max_abs_over_peak","max_adjacent_jump"])
        writer.writerows(summary)
    if args.maple:
        source = ['read "maple/49_edge_inventory.mpl":','Digits := 120:']
        for row in records:
            coords = ",".join(str(Fraction(row[k])) for k in ("height","lo","hi"))
            source.append(f'printf("ROW %.36e\\n",evalf(EdgeInventory:-Field("{row["kind"]}","{row["kernel"]}",{coords}))):')
        script = folder/"maple-spots.mpl"
        script.write_text("\n".join(source+["quit:"]))
        process = subprocess.run([args.maple,"-q",str(script.resolve())],cwd=ROOT,capture_output=True,text=True,check=True)
        output = process.stdout+process.stderr
        (folder/"maple-spots.log").write_text(output)
        values = [float(line.split()[1]) for line in output.splitlines() if line.startswith("ROW ")]
        if "Error," in output or len(values)!=len(records):
            raise RuntimeError(f"Incomplete Maple comparison in {folder}")
        for row,ref in zip(records,values,strict=True):
            row.update(maple=ref,fp32_error=abs(row["fp32"]-ref),fp64_error=abs(row["fp64"]-ref))
    with (folder/"spots.csv").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    write_index(args, folder, len(x), len(y), dict((row[0], row[3]) for row in summary), records)


def write_index(args, folder, nx, ny, peak_differences, records):
    import csv
    from plot_straight_edge_fields import field_key

    def rates(precision):
        directory = args.output/f"{args.device.replace(':','-')}-{precision}"
        with (directory/f"length-{args.length:g}-timing.csv").open() as stream:
            return {r["field"]: float(r["million_per_second"]) for r in csv.DictReader(stream)}

    rate32, rate64 = rates("float32"), rates("float64")
    report = [f"# Straight-edge baselines on {args.device}", "",
              f"Matched {nx} × {ny} grid with edge length {args.length:g} in support units.",
              "Peak-relative differences use the largest FP64 magnitude of each field. "
              "Maple errors cover sampled points. Rates count query-edge evaluations, including support misses.", "",
              "| Term | Kernel | Maximum difference / peak | Maximum sampled FP32 error vs Maple | FP32 M/s | FP64 M/s |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for kind, kernel, title in FIELDS:
        kinds = PROFILES if kernel else GEOMETRY
        page = 1 + [k for k,_ in kinds].index(kind)//5
        key = field_key(kind, kernel)
        checked = [r["fp32_error"] for r in records if r["kind"]==kind and r["kernel"]==kernel and "fp32_error" in r]
        error = f"{max(checked):.3g}" if checked else "pending"
        report.append(f"| [{title}]({kernel or 'geometry'}-{page}.png) | {kernel or 'geometry'} | "
                      f"{peak_differences[key]:.3g} | {error} | {rate32[key]:.3g} | {rate64[key]:.3g} |")
    (folder/"index.md").write_text("\n".join(report)+"\n")
