"""Render side-by-side movies from the fixed-timestep SPHERIC rolling tank runs.

Use the DualSPHysics directory containing analysis/clearance.csv and
analysis/frames/, the measured-held warpSPH replay recorded with
tc10_record_movie_positions.patch at 99885b3, and the original measured-held run.
"""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon
import numpy as np
import torch

from warpSPH.runner.media import encodeFrames
from warpSPHPlotting import PlottingOptions
from warpSPHPlotting.colorMaps import SequentialColorMap
from warpSPHPlotting.scatter import updateScatterVisualize


CORNERS = np.array([[-.45, 0], [.45, 0], [.45, .508], [-.45, .508]])
FACES = ('left wall', 'right wall', 'floor', 'roof')
LABELS = ('DualSPHysics CPU', 'warpSPH FP64')
INK, RED, WATER = '#142e40', '#c12b32', '#15679c'


def nearest(times, value):
    i = np.searchsorted(times, value).clip(1, len(times)-1)
    return int(i-1 if value-times[i-1] < times[i]-value else i)


def distances(pos):
    x, z = pos.T
    return np.column_stack((.45+x, .45-x, z, .508-z))


def rotate(pos, angle):
    c, s = np.cos(angle), np.sin(angle)
    return pos @ np.array([[c, s], [-s, c]])


class Frames:
    def __init__(self, native, replay, archived):
        self.native = native
        t, self.native_gaps, self.native_counts = np.loadtxt(
            native/'analysis/clearance.csv', delimiter=',', skiprows=1).T
        self.roll = np.loadtxt(native/'TC10_Roll.dat').T
        self.history = json.loads((archived/'trajectory.json').read_text())
        observed = json.loads((replay/'trajectory.json').read_text())
        if observed != self.history:
            raise ValueError('The video replay differs from the recorded warpSPH trajectory')
        self.file = h5py.File(replay/'fluid-centres.h5', 'r')
        self.ids = self.file['native_ids'][:]
        self.times = [t, np.array([r['time_s'] for r in self.history])]
        if len(self.file)-1 != len(self.history) or len(self.ids) != 5175:
            raise ValueError('Missing replay frames or particle IDs')

    def read(self, solver, i):
        time = self.times[solver][i]
        if solver == 0:
            x, z, ids = np.loadtxt(self.native/'analysis/frames'/f'fluid_{i:04d}.csv',
                                   delimiter=';', skiprows=4, usecols=(0, 2, 3)).T
            angle = np.deg2rad(np.interp(time, *self.roll))
            pos = rotate(np.column_stack((x, z)), -angle)
            gap, count = self.native_gaps[i], self.native_counts[i]
        else:
            group = self.file[str(i)]
            pos = group['tank_position'][:]
            ids = self.ids[group['uid'][:].astype(int)]
            angle = group.attrs['angle_rad']
            if group.attrs['time_s'] != time:
                raise ValueError(f'Replay clock differs at frame {i}')
            gap, count = self.history[i]['min_clearance_m'], self.history[i]['outside_count']
        margins = distances(pos).min(axis=1)
        if (len(ids) != 5175 or np.count_nonzero(margins < 0) != count
                or abs(margins.min()-gap) > 2.e-8):
            raise ValueError(f'Clearance mismatch at {LABELS[solver]} frame {i}')
        return pos, ids.astype(int), angle, margins

    def events(self):
        events = []
        for solver, gaps in enumerate((self.native_gaps, [r['min_clearance_m'] for r in self.history])):
            i = int(np.argmin(gaps))
            pos, ids, _, margins = self.read(solver, i)
            k = int(margins.argmin())
            side = int(distances(pos[k:k+1]).argmin())
            events.append(dict(solver=solver, time=self.times[solver][i], side=side,
                               tangent=pos[k, 1 if side < 2 else 0], particle=ids[k]))
        return events


def in_wall_frame(pos, event):
    side = event['side']
    along = pos[:, 1 if side < 2 else 0] - event['tangent']
    return 1000*np.column_stack((along, distances(pos)[:, side]))


class Panel:
    def __init__(self, fig, rect, solver, detail, labels=LABELS):
        ax = self.ax = fig.add_axes(rect, aspect='equal')
        ax.set_facecolor('#f0f2f3')
        ax.tick_params(colors='#4b6372', labelsize=10, length=3)
        for spine in ax.spines.values():
            spine.set_color('#b7c2c9')
        ax.set_axisbelow(True)
        ax.set_title(labels[solver], loc='left', fontsize=18, fontweight='bold', color=INK, pad=12)
        self.status = ax.text(1, 1.025, '', ha='right', va='bottom', transform=ax.transAxes,
                              color=INK, fontsize=11)
        self.tank = Polygon(CORNERS, closed=True, facecolor='white', edgecolor=INK, lw=1.5, zorder=1)
        ax.add_patch(self.tank)
        self.blue = None
        self.red = ax.scatter([], [], s=37 if detail else 22, facecolor=RED, edgecolor='white', linewidth=.5, zorder=5)
        self.ring = ax.scatter([], [], s=130, facecolor='none', edgecolor='#a66300', linewidth=1.6, zorder=6)
        self.options = PlottingOptions(markerSize=20 if detail else 2.15, showColorBar=False,
                                       colorMap=SequentialColorMap.Blues)
        if detail:
            ax.set(xlim=(-21,21), ylim=(-6,18), xlabel='Along the wall from the crossing (mm)')
        else:
            ax.set(xlim=(-.50,.50), ylim=(-.059,.571), xlabel='Horizontal position (m)')
        if solver == 0:
            ax.set_ylabel('Distance inside selected face (mm)' if detail else 'Height (m)')

    def update(self, fig, state, solver, event):
        pos, ids, angle, gap = state
        if event is None:
            points, hull = rotate(pos, angle), rotate(CORNERS, angle)
        else:
            points, hull = in_wall_frame(pos, event), in_wall_frame(CORNERS, event)
        self.tank.set_xy(hull)
        inside_view = ((points[:,0] >= self.ax.get_xlim()[0]) & (points[:,0] <= self.ax.get_xlim()[1])
                       & (points[:,1] >= self.ax.get_ylim()[0]) & (points[:,1] <= self.ax.get_ylim()[1]))
        shown = points[inside_view]
        if len(shown):
            state = SimpleNamespace(positions=torch.from_numpy(shown), quantities=None)
            self.blue = updateScatterVisualize(self.blue, fig, self.ax, state, None, self.options,
                                               precomputedQs=np.full(len(shown), .78), precomputedNorm=Normalize(0, 1))
            self.blue[0].set_linewidth(0)
            self.blue[0].set_zorder(3)
        elif self.blue is not None:
            self.blue[0].set_offsets(np.empty((0, 2)))
        outside = gap < 0
        self.red.set_offsets(points[outside & inside_view])
        self.ring.set_offsets(points[(ids == event['particle']) & inside_view] if event is not None
                              and solver == event['solver'] else np.empty((0,2)))
        if event:
            outside &= inside_view
        n = np.count_nonzero(outside)
        label = f'{n} outside' + (' in view' if event else '')
        if n:
            label += f'  ·  {abs(gap[outside].min())*1000:.2f} mm'
        self.status.set_text(label)
        self.status.set_color(RED if n else INK)


def render(frames, output, detail, labels=LABELS,
           overview_caption='Laboratory view  ·  measured tank roll  ·  warpSPH uses the DualSPHysics scheme  ·  0.5× speed',
           overview_end=7.2):
    plt.rcParams.update({'font.family':'DejaVu Sans', 'axes.labelcolor':INK, 'font.size':11})
    fig = plt.figure(figsize=(14,6.2), dpi=100, facecolor='white')
    title = 'Wall crossings in slow motion' if detail else 'SPHERIC rolling tank'
    fig.text(.056,.94 if detail else .955,title,fontsize=26,color=INK,weight='bold',va='top')
    clock = fig.text(.951,.927,'',ha='right',va='top',fontsize=18,color=INK, family='DejaVu Sans Mono')
    subtitle = fig.text(.057,.85 if detail else .865,'',fontsize=13,color=INK)
    panels = [Panel(fig, [.062+.481*j,.18,.43,.61], j, detail, labels) for j in range(2)]
    fig.text(.061,.063,'●',color=WATER,fontsize=14)
    fig.text(.076,.066,'Fluid centre',fontsize=11,color=INK)
    fig.text(.185,.063,'●',color=RED,fontsize=14)
    fig.text(.200,.066,'Centre outside tank',fontsize=11,color=INK)
    if detail:
        fig.text(.37,.063,'○',color='#a66300',fontsize=16)
        fig.text(.386,.066,'Particle at the deepest crossing',fontsize=11,color=INK)
    fig.text(.948,.066,'4 mm spacing   ·   80 µs step',fontsize=11,color=INK,ha='right')
    if detail:
        sequence = [(e, e['time'] + dt*.002) for e in frames.events() for dt in range(-65,66)]
    else:
        sequence = [(None, t) for t in np.arange(0, overview_end + 1e-10, .02)]
    with TemporaryDirectory(dir=output) as temp:
        for n,(event, time) in enumerate(sequence):
            clock.set_text(f't = {time:.3f} s')
            if event:
                subtitle.set_text(f"{labels[event['solver']]} deepest crossing  ·  {FACES[event['side']]}  ·  particle {event['particle']}  ·  0.05× speed")
            else:
                subtitle.set_text(overview_caption)
            for j,panel in enumerate(panels):
                i=nearest(frames.times[j], time)
                panel.update(fig, frames.read(j,i),j,event)
            fig.savefig(Path(temp)/f'frame_{n:05d}.png', dpi=100, pil_kwargs={'compress_level':1})
        encoded = encodeFrames(temp, framerate=25, fps=25, bitrate='5M', gif=False)
        if not encoded:
            raise RuntimeError('No encoded video')
        path=output/('wall-crossings.mp4' if detail else 'rolling-tank.mp4')
        shutil.copyfile(encoded,path)
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('native','replay','archived','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('view',choices=('overview','detail'))
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    frames=Frames(args.native,args.replay,args.archived)
    try:
        render(frames,args.output,args.view=='detail')
    finally:
        frames.file.close()
