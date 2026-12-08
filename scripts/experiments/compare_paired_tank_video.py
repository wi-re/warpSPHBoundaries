"""Synchronize saved tank collections with fixed speed colours and physical views."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from matplotlib.patches import Rectangle
import numpy as np
import pyvista as pv
import torch

from warpSPH.runner.media import encodeFrames
from warpSPHPlotting import PlottingOptions, UniformColorMap
from warpSPHPlotting.scatter import updateScatterVisualize


def read_run(path):
    summary = json.loads((path / 'summary.json').read_text())
    initial = summary['initial']
    series = path / 'particles/tank.pvd'
    frames = [(float(e.get('timestep')), series.parent / e.get('file'))
              for e in ET.parse(series).findall('./Collection/DataSet')]
    history = json.loads((path / 'trajectory.json').read_text())
    sonic = next((r['t'] for r in history if r['maxVelocity'] >= initial['sound_speed']), None)
    if sonic is not None:
        end = np.searchsorted([t for t, _ in frames], sonic)
        frames = frames[:end + 1]
    crossing = next((r['t'] for r in history if r['inside_floor'] or r.get('inside_square', 0)), None)
    centre = 0.
    if crossing is not None:
        k = min(np.searchsorted([t for t, _ in frames], crossing), len(frames) - 1)
        points = pv.read(frames[k][1]).points
        i = points[:, 1].argmin()
        if points[i, 1] < initial['floor']:
            centre = points[i, 0] / initial['dx']
    zoom_bottom = -3.
    detail = 'Floor detail'
    if sonic is not None:
        onset = next(r['t'] for r in history if r['maxVelocity'] >= 5.)
        k = min(np.searchsorted([t for t, _ in frames], onset), len(frames)-1)
        for saved_time, filename in frames[k:]:
            mesh = pv.read(filename)
            speed = np.linalg.norm(mesh['velocity'], axis=1)
            if speed.max() >= 5.:
                break
        pos = mesh.points[speed.argmax()]
        centre = (pos[0]/initial['dx'] + 128) % 256 - 128
        z = (pos[1]-initial['floor'])/initial['dx']
        zoom_bottom = min(-3.,z-9.) if z < 10 else z-11.
        detail = (f'First saved peak ≥5 m/s · {saved_time:.3f} s' if speed.max() >= 5.
                  else f'Last saved peak · {saved_time:.3f} s')
    return initial, frames, centre, sonic, zoom_bottom, detail


def render(paths, labels, destination, until, spacing, start):
    rows = [read_run(p) for p in paths]
    count = len(rows)
    fig, axes = plt.subplots(count, 2, squeeze=False, figsize=(14, 3 * count + 1),
                             gridspec_kw={'width_ratios': [2.2, 1]})
    fig.subplots_adjust(left=.075, right=.955, bottom=.13, top=.91, hspace=.52, wspace=.18)
    norm = SymLogNorm(linthresh=.01, vmin=0., vmax=44.3, base=10)
    plots = [[None, None] for _ in rows]
    status = []
    for i, (init, _, centre, _, low, detail) in enumerate(rows):
        street = 4 / init['dx']
        for ax, left, right, bottom, top in ((axes[i, 0], -street/2, street/2, -6, 68),
                                              (axes[i, 1], centre-15, centre+15, low, low+23)):
            ax.set(xlim=(left, right), ylim=(bottom, top), aspect='equal', ylabel='Height (dx)')
            ax.axhspan(bottom, 0, color='#dfdbd3')
            ax.axhline(0, lw=.7, color='#554c41')
            side = init.get('floor_square_side', 0) / init['dx']
            for offset in [-street, 0, street]:
                if side:
                    ax.add_patch(Rectangle((offset-side/2, 0), side, side, color='#c8c2b7', zorder=.5))
            if i == count - 1:
                ax.set_xlabel('Horizontal position (dx)')
            ax.tick_params(labelsize=8)
        axes[i, 0].add_patch(Rectangle((centre-15,low),30,23, fill=False, edgecolor='#555', ls='--', lw=.85))
        status.append(axes[i, 0].set_title('', loc='left', fontsize=10))
        axes[i, 1].set_title(detail, loc='left', fontsize=10)
    fig.canvas.draw()
    options = [[PlottingOptions(markerSize=(.65*ax.bbox.width / np.diff(ax.get_xlim())[0]*72/fig.dpi)**2,
                                showColorBar=False, colorMap=UniformColorMap.plasma) for ax in pair] for pair in axes]
    top_label = fig.text(.075,.968,'',fontsize=15,weight='semibold',va='top')
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap='plasma'), cax=fig.add_axes([.41,.04,.35,.017]),
                       orientation='horizontal',ticks=[0,.01,.1,1,10,44.3])
    bar.set_ticklabels(['0','0.01','0.1','1','10','44.3'])
    fig.text(.29,.043,'Speed (m/s)',ha='center',fontsize=9)
    last = [-1]*count
    destination.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination) as temp:
        for n,t in enumerate(np.arange(start,until+spacing/2,spacing)):
            top_label.set_text(f'Hydrostatic tank     ·     {t:.3f} s')
            for i,(init,frames,centre,sonic,_,_) in enumerate(rows):
                times = np.array([v[0] for v in frames])
                k = int(np.abs(times-t).argmin())
                stop = t > times[-1] + .5*spacing
                if k != last[i]:
                    mesh = pv.read(frames[k][1])
                    xy = mesh.points[:,:2].copy()
                    xy[:,1] -= init['floor']
                    xy /= init['dx']
                    period = 4/init['dx']
                    v = np.linalg.norm(mesh['velocity'],axis=1)
                    order = np.argsort(v)
                    for j,ax in enumerate(axes[i]):
                        positions = xy[order].copy()
                        origin = centre if j else 0
                        positions[:,0] = origin+(positions[:,0]-origin+period/2)%period-period/2
                        mask = ((positions[:,0]>=ax.get_xlim()[0]) & (positions[:,0]<=ax.get_xlim()[1]) &
                                (positions[:,1]>=ax.get_ylim()[0]) & (positions[:,1]<=ax.get_ylim()[1]))
                        points = SimpleNamespace(positions=torch.from_numpy(positions[mask]), quantities=None)
                        if points.positions.shape[0]:
                            plots[i][j] = updateScatterVisualize(plots[i][j],fig,ax,points,None,options[i][j],
                                                                 precomputedQs=v[order][mask],precomputedNorm=norm)
                            plots[i][j][0].set_linewidth(0)
                        elif plots[i][j]:
                            plots[i][j][0].set_offsets(np.empty((0,2)))
                    last[i]=k
                    outside = ((xy[:,1] < -6) | (xy[:,1] > 68)).sum()
                    status[i].set_text(f'{labels[i]}  ·  {times[k]:.3f} s  ·  peak {v.max():.3g} m/s'
                                       + (f'  ·  {outside} offscreen' if outside else ''))
                if stop and 'held' not in status[i].get_text():
                    reason = 'sound speed reached' if sonic is not None else 'run ended'
                    status[i].set_text(status[i].get_text()+f'    |    held ({reason})')
            fig.savefig(Path(temp)/f'frame_{n:05d}.png',dpi=112,pil_kwargs={'compress_level':1})
        if not encodeFrames(temp,str(destination.resolve()),framerate=12,fps=24,bitrate='10M',gif=False):
            raise RuntimeError('Video encoding failed')
    plt.close(fig)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination',type=Path)
    p.add_argument('--run',type=Path,action='append',required=True)
    p.add_argument('--label',action='append',required=True)
    p.add_argument('--until',type=float,required=True)
    p.add_argument('--spacing',type=float,default=.025)
    p.add_argument('--from-time',type=float,default=0.)
    a=p.parse_args()
    if len(a.run)!=len(a.label):
        p.error('Each run needs a label')
    render(a.run,a.label,a.destination,a.until,a.spacing,a.from_time)
