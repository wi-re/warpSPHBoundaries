"""Compare the material surface row with the linear finite-depth standing gravity wave."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from warpSPH.runner.media import encodeFrames


def surface(run):
    summary = json.loads((run/'summary.json').read_text())
    steps = ET.parse(run/'particles/tank.pvd').findall('./Collection/DataSet')
    times, profiles, amplitudes = [], [], []
    for i, step in enumerate(steps):
        xy = pv.read(run/'particles'/step.get('file')).points[:, :2]
        if i == 0:
            top = xy[:, 1] > -.5 * summary['initial']['dx']
            initial = xy[top, 1].copy()
        x, y = xy[top].T
        delta = y - initial
        design = np.column_stack((np.ones_like(x), np.cos(np.pi*x/2), np.sin(np.pi*x/2)))
        _, amplitude, _ = np.linalg.lstsq(design, delta, rcond=None)[0]
        order = x.argsort()
        profiles.append((x[order], delta[order]))
        times.append(float(step.get('timestep')))
        amplitudes.append(amplitude)
    return summary, np.asarray(times), np.asarray(amplitudes), profiles


def compare(runs, out):
    data = [(r.name,*surface(r)) for r in runs]
    receipt=data[0][1]
    depth=-receipt['initial']['floor']
    k=np.pi/2
    omega=np.sqrt(receipt['initial']['gravity']*k*np.tanh(k*depth))
    period=2*np.pi/omega
    amp=receipt['wave_amplitude_m']
    out.mkdir(parents=True,exist_ok=True)
    metrics={}
    for name,s,t,a,_ in data:
        if s['wave_amplitude_m']!=amp or s['initial']['floor']!=-depth:
            raise ValueError('Wave comparisons require matched amplitude and depth')
        valid=t<=period
        metrics[name]=dict(reference_period_s=period,reference_amplitude_m=amp,end_s=float(t[-1]),
                           quarter_amplitudes_m=[float(np.interp(q,t,a)) if q <= t[-1] else None
                                                 for q in period*np.arange(1,5)/4],
                           relative_rms_error=float(np.sqrt(np.mean((a[valid]/amp-np.sin(omega*t[valid]))**2))),
                           max_absolute_amplitude_m=float(np.abs(a).max()))
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    fig,(ax,history)=plt.subplots(2,1,figsize=(10,6),dpi=120,layout='constrained')
    lines=[]
    x=np.linspace(-2,2,257)
    ref,=ax.plot(x,0*x,'k--',lw=1.5,label='Linear wave')
    for name,_,t,a,_ in data:
        line,=ax.plot([],[],lw=1.3,label=name)
        lines.append(line)
        history.plot(t,a*100,color=line.get_color(),label=name)
    u=np.linspace(0,period,200)
    history.plot(u,100*amp*np.sin(omega*u),'k--',label='Linear wave')
    limit=max(amp,max(abs(y).max() for *_,profiles in data for x0,y in profiles))*110
    ax.set(xlim=(-2,2),ylim=(-limit,limit),xlabel='Horizontal position (m)',ylabel='Surface displacement (cm)')
    history.set(xlim=(0,period),xlabel='Simulation time (s)',ylabel='First cosine mode (cm)')
    history.legend(ncol=3,fontsize=8)
    cursor=history.axvline(0,color='#666',lw=1)
    with TemporaryDirectory(dir=out) as temp:
        common_end = min(period, *(times[-1] for _,_,times,_,_ in data))
        for i,time in enumerate(np.arange(0,common_end+1.e-8,.025)):
            for line,(_,_,t,_,profiles) in zip(lines,data):
                j=np.abs(t-time).argmin()
                xp,yp=profiles[j]
                line.set_data(xp,yp*100)
            ref.set_ydata(amp*100*np.sin(omega*time)*np.cos(k*x))
            cursor.set_xdata([time,time])
            ax.set_title(f'Free surface at {time:.3f} s')
            fig.savefig(Path(temp)/f'frame_{i:05d}.png',pil_kwargs={'compress_level':1})
        if not encodeFrames(temp,str(out.resolve()),framerate=12,bitrate='6M',gif=False):
            raise RuntimeError('Wave comparison was not encoded')
    fig.savefig(out/'wave.png')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('runs',nargs='+',type=Path)
    a=p.parse_args()
    compare(a.runs,a.out)
