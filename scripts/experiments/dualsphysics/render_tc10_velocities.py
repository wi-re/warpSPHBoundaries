"""Plot stored particle velocities for the common-checkpoint rolling tank ablations."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon
import numpy as np
import torch

from compare_tc10_right_wall import ARMS
from render_tc10_wall_videos import CORNERS, INK, distances, nearest, rotate
from warpSPH.runner.media import encodeFrames
from warpSPHPlotting import PlottingOptions
from warpSPHPlotting.colorMaps import ColorMap
from warpSPHPlotting.scatter import updateScatterVisualize


def render(root, detail):
    out = root/'substep-alternative/ablation-3p1'
    native = root/'dual-cpu-fixed80us'
    t_roll, deg = np.loadtxt(native/'TC10_Roll.dat').T
    radians = np.deg2rad(deg)
    slopes = np.diff(radians)/np.diff(t_roll)
    native_t = np.loadtxt(native/'analysis/stats_stats.csv', skiprows=4, delimiter=';', usecols=1)
    arms = (['control','refit-floor','predicted-unfloored','wall-density','native'] if detail else
            ['control','wall-position','wall-velocity','wall-density','fluid-density','native'])
    names = dict(ARMS, native='DualSPHysics CPU')
    names['wall-density'] = 'Predicted + floored wall density'
    if detail:
        names.update(control='Refit', **{'refit-floor':'Refit + floor','predicted-unfloored':'Predict',
                                        'wall-density':'Predict + floor'})
    times = np.linspace(3.34,3.76,211) if detail else np.linspace(3.10,4.30,201)
    cmap = ColorMap.RdBu if detail else ColorMap.viridis
    norm = Normalize(-.5,.5,clip=True) if detail else Normalize(0,2.,clip=True)
    options = PlottingOptions(markerSize=4.2 if detail else 1.8, showColorBar=False,
                              colorMap=cmap, flipColorMap=detail)
    with ExitStack() as stack, TemporaryDirectory(dir=out) as temp:
        files = {arm:stack.enter_context(h5py.File(out/arm/'fluid-centres.h5')) for arm in arms if arm != 'native'}
        stored = {arm:np.array([f[str(i)].attrs['time_s'] for i in range(len(f)-1)]) for arm,f in files.items()}
        fig, axes = plt.subplots(1 if detail else 2,5 if detail else 3,
                                 figsize=(14,6.6) if detail else (16,8.2),dpi=100)
        fig.subplots_adjust(left=.055,right=.977,bottom=.19,top=.81 if detail else .85,
                            wspace=.06 if detail else .10,hspace=.32)
        axes = axes.ravel()
        fig.text(.054,.956, 'Right wall · normal velocity' if detail else 'Rolling tank · fluid speed',
                 fontsize=24,weight='bold',color=INK,va='top')
        subtitle = ('Tank frame   ·   Red points move outward, blue inward   ·   Arrows show both velocity components'
                    if detail else 'Laboratory frame   ·   Five warpSPH runs restart at 3.100 s   ·   DualSPHysics ran from release')
        fig.text(.055,.884 if detail else .901,subtitle,fontsize=12,color=INK)
        clock=fig.text(.97,.945,'',va='top',ha='right',fontsize=17,color=INK,family='DejaVu Sans Mono')
        bar=fig.colorbar(ScalarMappable(norm=norm,cmap='RdBu_r' if detail else 'viridis'),
                         cax=fig.add_axes([.071,.073,.33,.022]),orientation='horizontal',
                         extend='both' if detail else 'max')
        bar.ax.tick_params(labelsize=9)
        bar.set_label('Wall-relative normal velocity (m/s)' if detail else 'Fluid speed (m/s)',fontsize=10)
        fig.text(.45,.071,'Rings mark centres outside the tank',fontsize=11,color=INK)
        fig.text(.97,.071,'1 m/s arrow = 16 mm   ·   0.05× speed' if detail else 'Fixed 80 µs step   ·   0.15× speed',
                 ha='right',fontsize=11,color=INK)
        scatters, rings, tanks, arrows = {}, {}, {}, {}
        for i,(ax,arm) in enumerate(zip(axes,arms,strict=True)):
            ax.set_title(names[arm],fontsize=14,weight='bold',color=INK,pad=7)
            ax.set_aspect('equal')
            ax.set_facecolor('#eaedf1')
            if detail:
                ax.set(xlim=(-167,33),ylim=(0,510),xticks=(-150,-75,0),xlabel='From right wall (mm)')
                ax.set_ylabel('Height in tank (mm)' if i==0 else '')
                if i: ax.tick_params(labelleft=False)
            else:
                ax.set(xlim=(-.50,.50),ylim=(-.06,.57),xticks=(-.4,0,.4))
                if i>=3: ax.set_xlabel('Horizontal position (m)')
                if i%3==0: ax.set_ylabel('Height (m)')
            ax.tick_params(labelsize=9)
            tanks[arm]=Polygon(CORNERS,closed=True,edgecolor=INK,facecolor='white',lw=1.2,zorder=1)
            ax.add_patch(tanks[arm])
            rings[arm]=ax.scatter([],[],s=22 if detail else 17,facecolor='none',
                                  edgecolor='#171717',linewidth=.85,zorder=5)
        for k,clock_t in enumerate(times):
            clock.set_text(f't = {clock_t:.3f} s')
            for ax,arm in zip(axes,arms,strict=True):
                if arm == 'native':
                    j=nearest(native_t,clock_t)
                    t=native_t[j]
                    x,z,vx,vz=np.loadtxt(out/'native-velocity'/f'fluid_{j:04d}.csv',delimiter=';',
                                          skiprows=4,usecols=(0,2,4,6)).T
                    theta=np.interp(t,t_roll,radians)
                    lab=np.column_stack((x,z))
                    pos=rotate(lab,-theta)
                    vel=np.column_stack((vx,vz))
                else:
                    j=nearest(stored[arm],clock_t)
                    g=files[arm][str(j)]
                    t,theta=g.attrs['time_s'],g.attrs['angle_rad']
                    pos,vel=g['tank_position'][:],g['world_velocity'][:]
                    lab=rotate(pos,theta)
                if abs(t-clock_t)>.000081:
                    raise ValueError(f'{arm}: no velocity frame at {clock_t}')
                hull=rotate(CORNERS,theta)
                show=lab
                field=np.linalg.norm(vel,axis=1)
                if detail:
                    omega=slopes[np.clip(np.searchsorted(t_roll,t,side='right')-1,0,len(slopes)-1)]
                    relative=rotate(vel,-theta)-omega*np.column_stack((-pos[:,1],pos[:,0]))
                    show=(pos-[.45,0])*1000
                    hull=(CORNERS-[.45,0])*1000
                    field=relative[:,0]
                tanks[arm].set_xy(hull)
                seen=((show[:,0]>=ax.get_xlim()[0]) & (show[:,0]<=ax.get_xlim()[1]) &
                      (show[:,1]>=ax.get_ylim()[0]) & (show[:,1]<=ax.get_ylim()[1]))
                points=show[seen]
                if len(points):
                    particle_state=SimpleNamespace(positions=torch.from_numpy(points),quantities=None)
                    scatters[arm]=updateScatterVisualize(scatters.get(arm),fig,ax,particle_state,None,options,
                                                         precomputedQs=field[seen],precomputedNorm=norm)
                    scatters[arm][0].set_linewidth(0)
                    scatters[arm][0].set_zorder(3)
                elif arm in scatters:
                    scatters[arm][0].set_offsets(np.empty((0,2)))
                outside=distances(pos).min(axis=1)<0
                rings[arm].set_offsets(show[seen & outside])
                if detail:
                    if arm in arrows: arrows[arm].remove()
                    # One measured particle vector per occupied 30 mm square.
                    _,idx=np.unique(np.floor(points/30),axis=0,return_index=True)
                    u=relative[seen][idx]*16
                    arrows[arm]=ax.quiver(*points[idx].T,*u.T,angles='xy',scale_units='xy',scale=1,
                                          width=.004,color='#25262a',alpha=.72,zorder=4)
            fig.savefig(Path(temp)/f'frame_{k:05d}.png',dpi=100,pil_kwargs={'compress_level':1})
        mp4=encodeFrames(temp,framerate=25,fps=25,bitrate='7M',gif=False)
        shutil.copyfile(mp4,out/('wall-normal-velocity.mp4' if detail else 'fluid-speed.mp4'))
        plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('alignment_results',type=Path)
    parser.add_argument('view',choices=('speed','normal'))
    args=parser.parse_args()
    render(args.alignment_results,args.view=='normal')
