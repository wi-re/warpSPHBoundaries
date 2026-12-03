"""Interactive diagnostic controls and matched-input sampling for the polygon notebook."""
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from html import escape
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import ipywidgets as widgets
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRESETS = {
    "Oblique triangle · sweep 28": [(1/64, -1.25), (-65/64, 95/64), (-79/64, 40/64)],
    "Right triangle · aligned edges": [(-1, -1), (1, -1), (-1, 1)],
    "Skew triangle · narrow altitude": [(-1, -.25), (1, .25), (.25, .5)],
    "Small triangle · overlapping caps": [(-.25, -.125), (.375, -.125), (.125, .375)],
    "Large triangle · isolated long edge": [(-2, -.5), (2, -.5), (.25, 2)],
    "Square loop": [(-1, -1), (1, -1), (1, 1), (-1, 1)],
    "Concave loop · reentrant corner": [(-1, -1), (1, -1), (1, 0), (0, 0), (0, 1), (-1, 1)],
}
TERMS = {"Occupancy": (0, 0), "Gradient x": (1, 0), "Gradient y": (1, 1),
         "Direct Laplacian": (2, 0), "Weighted Laplacian x · radial moments": (3, 0),
         "Weighted Laplacian y · radial moments": (3, 1), "Weighted Laplacian x · Green": (4, 0),
         "Weighted Laplacian y · Green": (4, 1),
         "Quadratic Laplacian trace · rigid rotation": (5, 0)}
TERMS.update({f"First mass moment {axis}": (6, i) for i, axis in enumerate(("x", "y"))})
for label, term in (("Affine gradient", 7), ("Quadratic Laplacian", 8), ("Kernel Hessian", 9),
                    ("Projected viscosity", 10)):
    TERMS.update({f"{label} {axes}": (term, i) for i, axes in enumerate(("xx", "xy", "yy"))})
TERMS["Scalar Morris"] = (11, 0)
KERNELS = ("Wendland6", "Wendland4", "Wendland2", "CubicSpline", "QuarticSpline", "QuinticSpline", "B7")


def _work(vertices, xs, ys, kernel, term, component, device):
    from polygon_fields import evaluate
    return evaluate(vertices, xs, ys, kernel, term, component, device)


def _precision(name):
    os.environ["warpSPHCore_PRECISION"] = name
    os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / "results/polygon-explorer/warp-cache"))


def validated_vertices(points):
    # Quantize once. Shape validation uses the exact same vertices sent to both workers.
    v = np.asarray(points, dtype=np.float32).astype(np.float64)
    if v.ndim != 2 or v.shape[1] != 2 or len(v) < 3 or not np.isfinite(v).all():
        raise ValueError("Supply at least three finite 2D vertices.")
    if len(np.unique(v, axis=0)) != len(v):
        raise ValueError("Vertices coincide at FP32 precision.")
    def cross(a, b):
        return a[0]*b[1] - a[1]*b[0]
    def intersects(a,b,c,d):
        if (np.maximum(np.minimum(a,b), np.minimum(c,d)) > np.minimum(np.maximum(a,b), np.maximum(c,d))).any():
            return False
        return (np.sign(cross(b-a,c-a))*np.sign(cross(b-a,d-a)) <= 0 and
                np.sign(cross(d-c,a-c))*np.sign(cross(d-c,b-c)) <= 0)
    n = len(v)
    for i in range(n):
        a, b, c = v[i-1], v[i], v[(i+1)%n]
        if cross(b-a,c-b) == 0 and np.dot(a-b,c-b) > 0:
            raise ValueError("Adjacent edges overlap.")
        for j in range(i+2,n):
            if (j+1)%n != i and intersects(b,c,v[j],v[(j+1)%n]):
                raise ValueError("The contour crosses or touches itself.")
    area2 = sum(cross(v[i]-v[0], v[i+1]-v[0]) for i in range(1,n-1))
    if area2 == 0:
        raise ValueError("The contour has zero area.")
    return v, area2


def shape_label(v, area2):
    lengths = np.linalg.norm(np.roll(v,-1,axis=0)-v, axis=1)
    if len(v) != 3:
        return f"{len(v)} vertices · area {abs(area2)/2:.4g} h² · shortest edge {min(lengths):.4g} h"
    a, b = np.roll(v,1,axis=0)-v, np.roll(v,-1,axis=0)-v
    angles = np.degrees(np.arctan2(abs(area2), np.sum(a*b,axis=1)))
    return f"Minimum angle {min(angles):.2f}° · longest edge / shortest altitude {max(lengths)**2/abs(area2):.3g}"


def maple_expression(args, term, component):
    if term == 0:
        return f'MomentReference:-Moment({args},"W",[0,0])'
    if term == 1:
        return f'MomentReference:-Gradient({args})[{component+1}]'
    if term == 5:
        return f'MomentReference:-Laplacian({args},[2,0])+MomentReference:-Laplacian({args},[0,2])'
    linear = ("[1,0]", "[0,1]")
    quadratic = ("[2,0]", "[1,1]", "[0,2]")
    if term == 6:
        return f'MomentReference:-Moment({args},"W",{linear[component]})'
    if term == 7:
        return f'MomentReference:-Moment({args},"K1",{quadratic[component]})'
    if term == 9:
        return f'MomentReference:-HessianComponent({args},{component//2+1},{(component+1)//2+1})'
    if term == 8:
        return f'MomentReference:-Laplacian({args},{quadratic[component]})'
    if term == 10:
        return f'MomentReference:-Moment({args},"Wr/r^3",{quadratic[component]})'
    if term == 11:
        return f'MomentReference:-Moment({args},"K1",[0,0])'
    powers = "[0,0]" if term == 2 else linear[component]
    return f'MomentReference:-Laplacian({args},{powers})'


def maple_value(vertices, query, kernel, term, component):
    if kernel not in KERNELS:
        raise ValueError("Unknown kernel")
    executable = os.environ.get("MAPLE") or shutil.which("maple") or str(Path.home()/"maple2026/bin/maple")
    def point(p):
        return "["+",".join(str(Fraction(float(x))) for x in p)+"]"
    args = f'geom,{point(query)},1,"{kernel}"'
    expr = maple_expression(args, term, component)
    loop = "["+",".join(map(point,vertices))+"]"
    source = f'''read "maple/moment_reference.mpl":
geom := ["polygon",[{loop}]]:
z := {expr}:
printf("REF %.30e\\n",evalf[80](z)):
quit:
'''
    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory)/"probe.mpl"
        script.write_text(source)
        run = subprocess.run([executable,"-q",str(script)], cwd=ROOT, text=True, capture_output=True, timeout=120)
    for line in run.stdout.splitlines():
        if line.startswith("REF "):
            return float(line.split()[1])
    raise RuntimeError((run.stderr+run.stdout)[-1000:])


class PolygonExplorer:
    def __init__(self, default_grid=257):
        from IPython.display import display
        self.vertices, _ = validated_vertices(next(iter(PRESETS.values())))
        self.drag = None
        self.probe_xy = None
        self.values = None
        self.workers = [ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"),
                                            initializer=_precision, initargs=(p,))
                        for p in ("float32","float64")]
        self.preset = widgets.Dropdown(options=list(PRESETS), description="Geometry")
        self.term = widgets.Dropdown(options=list(TERMS), value="Weighted Laplacian x · radial moments",
                                     description="Term", layout=widgets.Layout(width="365px"))
        self.kernel = widgets.Dropdown(options=KERNELS, description="Kernel")
        self.device = widgets.Dropdown(options=["cpu","cuda:0"], description="Device")
        self.size = widgets.Dropdown(options=[129,257,513,769], value=default_grid, description="Grid side")
        self.metric = widgets.Dropdown(options=["Difference / grid peak (%)","Absolute difference",
                                               "Difference / local |FP64| (%)"], description="Error view")
        self.info, self.readout, self.oracle = widgets.HTML(), widgets.HTML(), widgets.HTML()
        self.check = widgets.Button(description="Check point in Maple", layout=widgets.Layout(width="180px"))
        self.check.on_click(self.check_point)
        with plt.ioff():
            self.fig, self.axes = plt.subplots(1,3,figsize=(12,4.1),layout="constrained",sharex=True,sharey=True)
        self.fig.canvas.toolbar_visible = False
        self.fig.canvas.header_visible = False
        self.images, self.bars, self.outlines, self.markers = [], [], [], []
        for ax, name in zip(self.axes, ["FP32","FP64","FP32–FP64 difference"]):
            ax.set_title(name)
            ax.set_xlabel("x/h")
            image = ax.imshow(np.zeros((2,2)), origin="lower",interpolation="nearest",aspect="equal")
            self.images.append(image)
            self.bars.append(self.fig.colorbar(image,ax=ax,location="bottom",shrink=.85,pad=.12))
            line, = ax.plot([],[],"o-",mfc="white",mec="#183341",color="#183341",ms=6,lw=1)
            self.outlines.append(line)
            marker, = ax.plot([],[],"+",color="#00ba91",ms=12,mew=2)
            self.markers.append(marker)
        self.axes[0].set_ylabel("y/h")
        for event, callback in [("button_press_event",self.press),("motion_notify_event",self.motion),
                                ("button_release_event",self.release)]:
            self.fig.canvas.mpl_connect(event,callback)
        for widget in [self.term,self.kernel,self.device,self.size]:
            widget.observe(lambda _: self.refresh(), names="value")
        self.preset.observe(lambda change: self.set_vertices(PRESETS[change.new]), names="value")
        self.metric.observe(lambda _: self.plot_values(), names="value")
        self.vertex = widgets.Dropdown(options=list(range(len(self.vertices))),description="Vertex")
        self.ex = widgets.FloatText(description="x/h")
        self.ey = widgets.FloatText(description="y/h")
        self.vertex.observe(lambda _: self.fill_editor(),names="value")
        apply = widgets.Button(description="Move vertex")
        apply.on_click(self.edit_vertex)
        self.fill_editor()
        peak = widgets.Button(description="Locate peak error")
        peak.on_click(self.locate_peak)
        self.controls = widgets.VBox([widgets.HBox([self.preset,self.term]),widgets.HBox([self.kernel,self.device]),
            widgets.HBox([self.size,self.metric]),self.info,self.fig.canvas,self.readout,
            widgets.HBox([self.vertex,self.ex,self.ey,apply],layout=widgets.Layout(flex_flow="row wrap")),
            widgets.HBox([peak,self.check]),self.oracle])
        display(self.controls)
        self.refresh()

    def refresh(self):
        self.values = None
        self.check.disabled = True
        self.oracle.value = ""
        self.info.value = "Evaluating both precisions…"
        try:
            v, area2 = validated_vertices(self.vertices)
            self.ccw = v if area2 > 0 else v[::-1].copy()
            # One support radius beyond all vertices; both precisions get the same binary grid.
            start, end = v.min(axis=0)-1, v.max(axis=0)+1
            self.x, self.y = [np.linspace(a,b,self.size.value,dtype=np.float32) for a,b in zip(start,end)]
            term, axis = TERMS[self.term.value]
            jobs = [worker.submit(_work,self.ccw,self.x,self.y,self.kernel.value,term,axis,self.device.value)
                    for worker in self.workers]
            self.values = tuple(job.result() for job in jobs)
            self.info.value = shape_label(v,area2)
            self.check.disabled = False
            self.plot_values()
        except Exception as exc:
            self.info.value = f"<b>Evaluation failed</b> · {escape(str(exc))}"
            self.readout.value = ""
            for image in self.images:
                image.set_data(np.ma.masked_all((2,2)))
            self.outline(self.vertices)
            self.fig.canvas.draw_idle()

    def plot_values(self):
        if self.values is None:
            return
        low, high = self.values
        gap = np.abs(low.astype(float)-high)
        finite = np.isfinite(high)
        peak = np.max(np.abs(high[finite]),initial=0.)
        if self.metric.index == 0:
            errors = 100*gap/peak if peak else np.full_like(gap,np.nan)
        elif self.metric.index == 1:
            errors = gap
        else:
            errors = np.divide(100*gap,np.abs(high),out=np.full_like(gap,np.nan),where=high!=0)
        self.errors = errors
        scale = max(peak, np.max(np.abs(low[np.isfinite(low)]),initial=0.))
        limit = np.max(errors[np.isfinite(errors)],initial=0.)
        dx,dy = float(self.x[1]-self.x[0]),float(self.y[1]-self.y[0])
        extent = [self.x[0]-dx/2,self.x[-1]+dx/2,self.y[0]-dy/2,self.y[-1]+dy/2]
        self.axes[2].set_title(self.metric.value)
        for i,(image,data) in enumerate(zip(self.images,(*self.values,errors))):
            image.set_data(np.ma.masked_invalid(data))
            cmap = plt.get_cmap("RdBu_r" if i<2 else "magma").copy()
            cmap.set_bad("#aab7bd")
            image.set_cmap(cmap)
            image.set_norm(Normalize(-(scale or 1) if i<2 else 0, (scale or 1) if i<2 else (limit or 1)))
            image.set_extent(extent)
        self.axes[0].set(xlim=extent[:2],ylim=extent[2:])
        self.outline(self.vertices)
        if self.probe_xy is None:
            self.locate_peak()
        else:
            x,y = self.probe_xy
            self.probe(np.argmin(abs(self.y-y)), np.argmin(abs(self.x-x)))
        self.fig.canvas.draw_idle()

    def locate_peak(self, _=None):
        self.probe_xy = None
        if self.values is not None and np.isfinite(self.errors).any():
            j,i = np.unravel_index(np.argmax(np.where(np.isfinite(self.errors),self.errors,-np.inf)),self.errors.shape)
            self.probe(j,i)
            self.fig.canvas.draw_idle()
        elif self.values is not None:
            self.probe(len(self.y)//2,len(self.x)//2)

    def outline(self, vertices):
        closed = np.vstack((vertices,vertices[0]))
        for line in self.outlines:
            line.set_data(closed[:,0],closed[:,1])

    def probe(self,j,i):
        self.point = int(j),int(i)
        x,y = self.x[i],self.y[j]
        for marker in self.markers:
            marker.set_data([x],[y])
        low,high = (float(a[j,i]) for a in self.values)
        invalid = sum((~np.isfinite(a)).sum() for a in self.values)
        notice = f"Nonfinite FP32/FP64 field values: {invalid}" if invalid else ""
        self.readout.value = (f"<table><tr><th>x/h</th><td>{x:.8g}</td><th>y/h</th><td>{y:.8g}</td></tr>"
                              f"<tr><th>FP32</th><td>{low:.9g}</td><th>FP64</th><td>{high:.12g}</td></tr>"
                              f"<tr><th>Absolute difference</th><td>{abs(low-high):.5g}</td>"
                              f"<th>{self.metric.value}</th><td>{self.errors[j,i]:.6g}</td></tr></table>{notice}")
        self.oracle.value = ""

    def press(self,event):
        if event.inaxes not in self.axes or event.button!=1 or self.values is None:
            return
        dist = np.linalg.norm(event.inaxes.transData.transform(self.vertices)-[event.x,event.y],axis=1)
        index = int(dist.argmin())
        if dist[index] <= 10:
            self.drag = index,self.vertices.copy()
            self.vertex.value = index
        else:
            j, i = np.argmin(abs(self.y-event.ydata)), np.argmin(abs(self.x-event.xdata))
            self.probe_xy = self.x[i], self.y[j]
            self.probe(j,i)
            self.fig.canvas.draw_idle()

    def motion(self,event):
        if self.drag is not None and event.inaxes in self.axes:
            i,points = self.drag
            points[i] = [event.xdata,event.ydata]
            self.outline(points)
            self.fig.canvas.draw_idle()

    def release(self,event):
        if self.drag is not None:
            _,points = self.drag
            self.drag = None
            self.set_vertices(points)

    def set_vertices(self,points):
        try:
            v,_ = validated_vertices(points)
        except ValueError as exc:
            self.info.value = f"<b>Edit rejected</b> · {escape(str(exc))}"
            self.outline(self.vertices)
            self.fig.canvas.draw_idle()
            self.fill_editor()
            return
        self.vertices = v
        self.probe_xy = None
        self.vertex.options = list(range(len(v)))
        self.fill_editor()
        self.refresh()

    def fill_editor(self):
        if self.vertex.value is not None:
            self.ex.value,self.ey.value = self.vertices[self.vertex.value]

    def edit_vertex(self,_):
        points = self.vertices.copy()
        points[self.vertex.value] = self.ex.value,self.ey.value
        self.set_vertices(points)

    def check_point(self,_):
        if self.values is None:
            return
        j,i = self.point
        self.check.disabled = True
        self.oracle.value = "Evaluating Maple…"
        try:
            ref = maple_value(self.ccw,(self.x[i],self.y[j]),self.kernel.value,*TERMS[self.term.value])
            a,b = (float(grid[j,i]) for grid in self.values)
            self.oracle.value = f"Maple {ref:.13g} &nbsp; |FP32 − Maple| {abs(a-ref):.5g} &nbsp; |FP64 − Maple| {abs(b-ref):.5g}"
        except (OSError,RuntimeError,subprocess.TimeoutExpired) as exc:
            self.oracle.value = escape(str(exc))
        finally:
            self.check.disabled = False

    def close(self):
        for worker in self.workers:
            worker.shutdown()
        plt.close(self.fig)
        self.controls.close()
