"""Render close wall views from registered CRK trajectory exports.

Use probe_crkWallControl.py with --store --storeMode trajectory. Supply the
export roots containing resolved.json and contact.csv, sampled first for
Sedov. No simulation is run. Each picture uses an accepted state, with no
interpolation between particles or across the last common Sedov frame.
Pressure is the solver reader's ideal-gas EOS evaluated from the saved
density and internal energy. The trajectory does not store the RHS pressure.

    python scripts/render_crk_contact.py contact results/nose-wake "$bow"
    python scripts/render_crk_contact.py disc results/bow-pressure "$bow"
    python scripts/render_crk_contact.py squeeze results/squeeze "$bow"
    python scripts/render_crk_contact.py sedov results/wall-detail "$sampled" "$reflected"
    python scripts/render_crk_contact.py blast results/blast-pressure "$sampled" "$reflected"
    python scripts/render_crk_contact.py recovery results/return "$reflected"

The two blast runs need matching output times. The comparison shows gas
centres only, including for the sampled control. Red centres and the
reported count refer to the current camera window. Δx₀ is the original
gas spacing. Marker diameters are for visibility and have no physical size.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Polygon, Rectangle

from warpSPH.runner.media import encodeFrames
from warpSPHPlotting.backends.matplotlib_backend import MatplotlibBackend
from warpSPHPlotting.options import PlottingOptions
from warpSPHPlotting.scatter import updateScatterVisualize

from crk_contact_frames import Recording

WIDTH, DPI = 1440, 120
PAPER, GAS, SOLID = "#101C2A", "#071225", "#27384C"
TEXT, MUTED, HOT = "#F2F7FD", "#B1C5D9", "#FF5864"
DENSITY = LinearSegmentedColormap.from_list("gas_density", ["#6197E4", "#41C6EE", "#4DE1CD", "#CCED86", "#FFDA68"])
PRESSURE = LinearSegmentedColormap.from_list(
    "gas_pressure", ["#344C91", "#327BC2", "#40D7E8", "#ABF4CA", "#FFE97F", "#FF9647"]
)
# The incoming blast is much weaker than its reflected peak. Keep the
# physical scale linear and allocate more colour contrast to the low end.
BLAST = LinearSegmentedColormap.from_list(
    "blast_pressure", [(0, "#304575"), (0.04, "#327BC2"), (0.10, "#40D7E8"),
                       (0.22, "#86EFC3"), (0.54, "#FFE97F"), (1, "#FF9647")]
)


def label(fig, x, top, text, size, color=TEXT, align="left"):
    height = fig.get_figheight() * DPI
    return fig.text(x / WIDTH, 1 - top / height, text, color=color, ha=align, va="center",
                    fontsize=size * 72 / DPI, fontweight="bold")


def key(fig, height, limit, cmap):
    """Use one fixed colour scale throughout each movie."""
    y = height - 53
    label(fig, 36, y, "Density" if cmap is DENSITY else "EOS pressure", 36)
    start = 245 if cmap is DENSITY else 328
    label(fig, start - 40, y, "0", 34, MUTED)
    bar = fig.add_axes((start / WIDTH, 1 - (y + 12) / height, 335 / WIDTH, 24 / height))
    bar.imshow([list(range(256))], aspect="auto", cmap=cmap)
    bar.axis("off")
    label(fig, start + 353, y, f"{limit}+", 34, MUTED)
    fig.add_artist(mpl.lines.Line2D([836 / WIDTH], [1 - y / height], transform=fig.transFigure,
                                    marker="o", ms=16, color=HOT, mec="white", mew=1.6))
    label(fig, 870, y, "Centre inside solid", 36)


def draw_panel(ax, rect, window, radius, *, outline=None):
    """Keep the physical outline visible between the gas and crossed centres."""
    ax.set_position(rect)
    ax.set_facecolor(GAS)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    left, bottom, width, height = window
    ax.set_xlim(left, left + width)
    ax.set_ylim(bottom, bottom + height)
    ax.set_aspect("equal", adjustable="box")
    fill = dict(fc=SOLID, ec="#394D64", hatch="//", lw=0, zorder=0)
    if outline is not None:
        ax.add_patch(Polygon(outline, **fill))
        ax.add_patch(Polygon(outline, fc="none", ec=TEXT, lw=1.5, zorder=3))
    elif radius:
        ax.add_patch(Circle((0, 0), radius, **fill))
        ax.add_patch(Circle((0, 0), radius, fc="none", ec=TEXT, lw=2, zorder=3))
    else:
        ax.add_patch(Rectangle((-1, -2), 2, 1, **fill))
        ax.axhline(-1, color=TEXT, lw=2, zorder=3)


class View:
    """An equal-aspect camera anchored to the cylinder or a box wall."""

    def __init__(self, shot, records):
        pair = len(records) == 2
        self.squeeze = shot == "squeeze"
        self.cmap = {"blast": BLAST, "disc": PRESSURE, "squeeze": PRESSURE}.get(shot, DENSITY)
        self.pressure = self.cmap is not DENSITY
        self.radius = radius = records[0].radius
        height = 1240 if pair else 1032
        ph = 418 if pair else 762
        if self.squeeze:
            self.wall_margin = 0.65 * radius
            left = -1.25 * radius
            right = records[0].end_wall - records[0].initial_disc_x + self.wall_margin
            width, centre = right - left, (right + left) / 2
        else:
            width = {"sedov": 0.36, "blast": 1.36, "nose": 0.114, "wake": 0.244, "disc": 0.405}[shot]
            centre = {"sedov": 0.075, "blast": 0, "nose": 0.118, "wake": -0.126, "disc": 0.012}[shot]
        h = width * ph / WIDTH
        self.window = (centre - width / 2, -h / 2 if radius else -1 - width * 0.05, width, h)
        self.backend = MatplotlibBackend()
        self.fig = self.backend.create_figure("A;B" if pair else "A", (WIDTH / DPI, height / DPI),
                                              False, False, None, dict(dpi=DPI, facecolor=PAPER, layout="none"))
        self.panels = []
        mach = f"Mach {records[0].mach:g}" if radius else ""
        title = {"sedov": "Sedov blast   /   Lower wall", "blast": "Sedov blast   /   Shock arrival",
                 "nose": f"{mach}   /   Disc nose", "wake": f"{mach}   /   Wake",
                 "disc": f"{mach}   /   Bow shock", "squeeze": f"{mach}   /   Cylinder squeeze"}[shot]
        label(self.fig, 36, 50, title, 51)
        self.clock = label(self.fig, WIDTH - 36, 50, "", 41, MUTED, "right")
        limit = {"sedov": 12, "blast": 3, "nose": 7, "wake": 7, "disc": 13, "squeeze": 6}[shot]
        key(self.fig, height, limit, self.cmap)
        size = {"sedov": 15, "blast": 19, "nose": 16, "wake": 19, "disc": 21, "squeeze": 10}[shot]
        self.options = PlottingOptions(vMin=0, vMax=limit, markerSize=(size * 72 / DPI)**2, showColorBar=False)
        for j, (ax, rec) in enumerate(zip(self.backend.get_axes().values(), records, strict=True)):
            top = 168 + j * 516
            draw_panel(ax, (0, 1 - (top + ph) / height, 1, ph / height), self.window, radius)
            name = "Disc frame   /   Flow ←" if radius else rec.wall.capitalize() + " wall"
            if self.squeeze:
                name = "Fixed end wall   /   Cylinder moves →"
            label(self.fig, 36, top - 38, name, 39, "#94D9FA")
            status = label(self.fig, WIDTH - 36, top - 38, "", 36, TEXT, "right")
            highlight, = ax.plot([], [], "o", ms=11 if shot == "blast" else 17,
                                 color=HOT, mec="white", mew=1.4, zorder=4)
            centre_dot, = ax.plot([], [], "o", ms=3.5, color="white", mew=0, zorder=5)
            panel = SimpleNamespace(ax=ax, status=status, scatter=None,
                                    highlight=highlight, centre_dot=centre_dot)
            if self.squeeze:
                panel.wall = ax.add_patch(Rectangle((0, -h / 2), 0, h, fc=SOLID, ec="#394D64",
                                                    hatch="//", lw=0, zorder=1))
                panel.face = ax.axvline(0, color=TEXT, lw=2, zorder=3)
                panel.gap_mark, = ax.plot([], [], color=TEXT, lw=1.4, zorder=4)
            self.panels.append(panel)

    def draw(self, records, indices, path):
        times = []
        initial_left, bottom, width, height = self.window
        for panel, record, index in zip(self.panels, records, indices, strict=True):
            time, positions, densities, pressures, gap, end_wall = record.frame(index)
            times.append(time)
            left = initial_left
            if self.squeeze:
                # The archive reader returns disc-centred positions. Anchoring
                # the camera to the fixed end wall gives a fixed lab-frame view.
                right = end_wall + self.wall_margin
                left = right - width
                panel.ax.set_xlim(left, right)
            x, y = positions.T
            visible = (x >= left) & (x <= left + width) & (y >= bottom) & (y <= bottom + height)
            xy = positions[visible]
            values = SimpleNamespace(positions=xy, quantities=(pressures if self.pressure else densities)[visible])
            panel.scatter = updateScatterVisualize(panel.scatter, self.fig, panel.ax, values, None, self.options)
            markers = panel.scatter[0]
            markers.set_cmap(self.cmap)
            markers.set_edgecolor(GAS)
            markers.set_linewidth(0.25 if self.pressure else 0.6)
            markers.set_zorder(2)
            local = gap[visible]
            inside = xy[local < 0]
            panel.highlight.set_data(*inside.T)
            panel.centre_dot.set_data(*inside.T)
            if self.squeeze:
                panel.wall.set_x(end_wall)
                panel.wall.set_width(self.wall_margin)
                panel.face.set_xdata([end_wall, end_wall])
                tick = 0.014 * height
                panel.gap_mark.set_data([self.radius, self.radius, self.radius, end_wall, end_wall, end_wall],
                                        [tick, -tick, 0, 0, tick, -tick])
                separation = (end_wall - self.radius) / record.dx
                panel.status.set_text(f"Cylinder–wall gap  {separation:.2f} Δx₀")
            else:
                minimum = float(local.min()) / record.dx
                name = "depth" if minimum < 0 else "gap"
                panel.status.set_text(f"Local {name}  {abs(minimum):.3f} Δx₀    /    {len(inside)} inside")
                panel.status.set_color("#FF9196" if minimum < 0 else TEXT)
        if len(set(times)) != 1:
            raise ValueError(f"Unmatched simulation times {times}")
        self.clock.set_text(f"t = {times[0]:.5f}")
        self.backend.export(path, dpi=DPI, pil_kwargs={"compress_level": 1})


def main(stack):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shot", choices=["sedov", "blast", "recovery", "contact", "disc", "squeeze"])
    p.add_argument("output", type=Path)
    p.add_argument("recordings", type=Path, nargs="+")
    args = p.parse_args()
    records = [Recording(path, stack) for path in args.recordings]
    if args.shot in ("sedov", "blast"):
        expected = [("sedovWalls", "sampled"), ("sedovWalls", "reflected")]
    elif args.shot == "recovery":
        expected = [("sedovWalls", "reflected")]
    else:
        expected = [("bowShock", "reflected")]
    if [(record.case, record.wall) for record in records] != expected:
        p.error(f"Expected {expected} in order")
    # Discard any final unscheduled frame that only one control retained.
    end = max(set.intersection(*(set(record.times) for record in records)))
    shots = {"sedov": [("sedov", 0.64, end, 432)],
             "blast": [("blast", 0.4, end, 432)],
             "recovery": [("sedov", 0.64, end, 480)],
             "contact": [("nose", 0, 0.05, 192), ("wake", 0.05, 0.20, 288)],
             "disc": [("disc", 0, end, 480)],
             "squeeze": [("squeeze", 0, end, 240)]}[args.shot]
    args.output.mkdir(parents=True, exist_ok=False)
    mpl.rcParams.update({"font.family": ["Lato", "DejaVu Sans"], "hatch.linewidth": 1.1})
    number = 0
    for shot, start, stop, count in shots:
        scene = View(shot, records)
        sequence = [record.indices(start, stop, count) for record in records]
        for indices in zip(*sequence, strict=True):
            scene.draw(records, indices, args.output / f"frame_{number:05d}.png")
            number += 1
            if number % 48 == 0:
                print(shot, number, records[0].times[indices[0]], flush=True)
        scene.backend.close()
    movie = encodeFrames(str(args.output.resolve()), framerate=24, bitrate="12M", gif=False)
    if not movie:
        raise RuntimeError("No movie was written. Check the saved frames and ffmpeg availability.")
    print(movie)


if __name__ == "__main__":
    with ExitStack() as stack:
        main(stack)
