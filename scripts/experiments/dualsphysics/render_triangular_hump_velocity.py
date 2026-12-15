"""Render matched dry-bed surge fields inside the flume and beyond its open outlet."""

import argparse
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import torch

from warpSPHCases.dualsphysics import frames
from render_dambreak_velocities import save_held_frame
from warpSPH.runner.media import encodeFrames
from warpSPHPlotting import PlottingOptions
from warpSPHPlotting.colorMaps import ColorMap
from warpSPHPlotting.scatter import updateScatterVisualize


def render(results, output):
    native = results/'native'
    spec = json.loads((native/'spec.json').read_text())
    width, height = spec['length'], spec['height']
    bed_x, bed_z = np.array(spec['bed']).T
    with (native/'run/RunPARTs.csv').open() as f:
        parts = [(int(row['Part']), float(row['TimeStep [s]'])) for row in csv.DictReader(f, delimiter=';')
                 if row['Part'].isdigit()]
    selected = sorted(set([*range(0, len(parts), 5), len(parts)-1]))
    warp_files = [sorted((results/arm).glob('part-*.npz')) for arm in ('matched', 'refit-floor')]
    for files in warp_files:
        if len(files) != len(parts):
            raise ValueError('Expected a saved particle field at each native output')
    snapshot_times = [parts[i][1] for i in selected]
    np.testing.assert_allclose(np.diff(snapshot_times), .10, rtol=0, atol=.0002)
    fields = []
    right, bottom = width, 0.
    part_numbers = {parts[i][0] for i in selected}
    for i, (time, native_particles, _) in zip(selected, frames(native, part_numbers), strict=True):
        current = [native_particles[:, [0, 1, 3, 4]]]
        for files in warp_files:
            with np.load(files[i]) as data:
                np.testing.assert_allclose(data['time'], time, rtol=0, atol=1e-12)
                current.append(data['fields'][:, :4].copy())
        for state in current:
            if not np.isfinite(state).all():
                raise ValueError(f'Nonfinite stored particle at {time} s')
            right = max(right, state[:, 0].max())
            bottom = min(bottom, state[:, 1].min())
        fields.append(current)

    fig = plt.figure(figsize=(16., 9.), dpi=100, facecolor='white')
    ink = '#1b3443'
    fig.text(.055,.947,'Dam break over a dry triangular hump',fontsize=24,weight='bold',color=ink)
    fig.text(.055,.903,'5 mm spacing  ·  Original mDBC walls (SlipMode 1)  ·  Shifting and no-penetration correction off',
             color=ink,fontsize=13)
    clock=fig.text(.95,.947,'',color=ink,fontsize=18,family='DejaVu Sans Mono',ha='right')
    fig.text(.95,.904,'Snapshots every 0.10 s  ·  0.5× speed',color=ink,fontsize=12,ha='right')
    fig.text(.055,.856,'Flume and hump',color=ink,fontsize=16,weight='bold')
    fig.text(.691,.856,'Discharge beyond the open outlet',color=ink,fontsize=15,weight='bold')
    fig.text(.055,.822,'Height enlarged for visibility. Rings mark centres below the bed.',fontsize=11,color=ink)
    fig.text(.691,.822,'Full falling distance · separate x and z scales',fontsize=11,color=ink)
    norm=Normalize(0.,3.)
    bar=fig.colorbar(ScalarMappable(norm=norm,cmap='viridis'),cax=fig.add_axes([.055,.047,.235,.014]),
                     orientation='horizontal',extend='max')
    bar.set_ticks([0, .5, 1, 1.5, 2, 2.5, 3]);bar.ax.tick_params(labelsize=9)
    fig.text(.055,.069,'Fluid speed (m/s)',fontsize=11,color=ink)
    fig.text(.32,.05,'Arrows show local velocity direction in the flume.',fontsize=11,color=ink)
    fig.text(.95,.05,'Midpoint addition uses refitted wall density with a rest-density floor.',
             fontsize=11,color=ink,ha='right')
    names=('DualSPHysics CPU','warpSPH · Padé density update','warpSPH · midpoint density addition')
    options=[PlottingOptions(markerSize=s,showColorBar=False,colorMap=ColorMap.viridis) for s in (.9,1.8)]
    columns=[]
    for row,name in enumerate(names):
        y=.615-row*.24
        fig.text(.055,y+.167,name,fontsize=13,weight='bold',color=ink)
        stats=fig.text(.317,y+.168,'',fontsize=10,color=ink)
        outlet_stats=fig.text(.691,y+.168,'',fontsize=10,color=ink)
        axes=[fig.add_axes([.055,y,.565,.15]), fig.add_axes([.691,y,.258,.15])]
        flume, outlet=axes
        flume.set(xlim=(-.06,width+.1),ylim=(-.025,.34))
        flume.plot(bed_x,bed_z,color=ink,lw=1.1,zorder=4)
        flume.plot([0,0],[0,height],color=ink,lw=1.1)
        flume.axvline(width,ls=':',lw=.7,color='#67848d')
        outlet.set(xlim=(width-.25,right+.5),ylim=(bottom*1.04,8.))
        outlet.axvline(width,ls=':',lw=.7,color='#67848d')
        outlet.axhline(0.,color='#67848d',lw=.6)
        views=[]
        for j,ax in enumerate(axes):
            ax.set_facecolor('#f3f7f8')
            ax.tick_params(labelsize=9,colors=ink,length=3,pad=2)
            ax.set_ylabel('z (m)',fontsize=10,color=ink,labelpad=2)
            if row==2:
                ax.set_xlabel('Distance along flume, x (m)' if j==0 else 'x (m)',fontsize=10,color=ink,labelpad=2)
            for sp in ax.spines.values():
                sp.set_color('#b7c6cb')
            views.append(dict(ax=ax, cloud=None))
        rings=flume.scatter([],[],s=12,linewidths=.8,facecolors='none',edgecolors='#c33e38',zorder=5)
        columns.append(dict(stats=stats,outlet=outlet_stats,views=views,rings=rings,arrows=None))

    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory() as temp:
        for index,(time,current) in enumerate(zip(snapshot_times,fields,strict=True)):
            clock.set_text(f't = {time:.3f} s')
            for panel,state in zip(columns,current,strict=True):
                x,z,u,w=state.T
                inside=(x>=0)&(x<width)
                downstream=x>=width
                clear=z[inside]-np.interp(x[inside],bed_x,bed_z)
                deep=max(0.,-clear.min())
                panel['stats'].set_text(f'{len(x):,} retained   ·   deepest bed crossing {1000*deep:.2f} mm')
                panel['outlet'].set_text(f'{downstream.sum():,} retained beyond the outlet')
                speed=np.hypot(u,w)
                for j,(view,mask) in enumerate(zip(panel['views'],[~downstream,downstream],strict=True)):
                    xy=state[mask,:2]
                    plotted=SimpleNamespace(positions=torch.from_numpy(xy),quantities=None)
                    view['cloud']=updateScatterVisualize(view['cloud'],fig,view['ax'],plotted,None,options[j],
                                                        precomputedQs=speed[mask],precomputedNorm=norm)
                    if view['cloud'][0] is not None:
                        view['cloud'][0].set_linewidth(0)
                panel['rings'].set_offsets(state[inside,:2][clear<0])
                if panel['arrows'] is not None:
                    panel['arrows'].remove()
                xy=state[inside,:2]
                _,select=np.unique(np.floor(xy/[.30,.06]),axis=0,return_index=True)
                select=np.flatnonzero(inside)[select]
                select=select[speed[select]>.15]
                panel['arrows']=None
                if len(select):
                    panel['arrows']=panel['views'][0]['ax'].quiver(x[select],z[select],.045*u[select],.045*w[select],
                        angles='xy',scale_units='xy',scale=1.,width=.0015,color=ink,zorder=4)
            save_held_frame(fig,temp,index,4)
        path=encodeFrames(temp,framerate=20,fps=20,bitrate='6M',gif=False)
        if path is None:
            raise RuntimeError('The video encoder produced no MP4')
        shutil.copyfile(path,output)
    plt.close(fig)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('results',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    render(args.results,args.output)
