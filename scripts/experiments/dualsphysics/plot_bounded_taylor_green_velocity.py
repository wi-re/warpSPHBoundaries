"""Plot fluid speed and pointwise error against the stationary Euler solution."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import torch
from scipy.interpolate import LinearNDInterpolator

from compare_weir import frames
from compare_rotating_flows import green_velocity
from warpSPHPlotting import PlottingOptions
from warpSPHPlotting.colorMaps import ColorMap
from warpSPHPlotting.scatter import updateScatterVisualize


def render(root, target):
    native = root / 'native'
    with (native / 'run/RunPARTs.csv').open() as handle:
        rows = [r for r in csv.DictReader(handle, delimiter=';') if r['Part'].isdigit()]
    idx = min(range(len(rows)), key=lambda i: abs(float(rows[i]['TimeStep [s]']) - target))
    native_frame = next(state for i, state in enumerate(frames(native)) if i == idx)
    time, fields, _ = native_frame
    panels = [('DualSPHysics CPU', time, fields[:, :2], fields[:, 3:5])]
    for title, key in [('warpSPH · DualSPHysics', 'matched'), ('warpSPH · refit + floor', 'refit-floor')]:
        path = min((root / key).glob('part-*.npz'), key=lambda p: abs(float(p.stem[5:])-target))
        with np.load(path) as f:
            fields = f['fields']
            panels.append((title, float(f['time']), fields[:, :2], fields[:, 2:4]))
    spec = json.loads((native/'spec.json').read_text())
    assert all(abs(t-target) <= 1.01*spec['dt_s'] for _, t, _, _ in panels)
    fields = []
    for _, _, xy, velocity in panels:
        exact = np.column_stack(green_velocity(*xy.T))
        fields.append((np.linalg.norm(velocity, axis=1), np.linalg.norm(velocity-exact, axis=1)))
    # The same particle may advect to a different part of the vortex. Compare
    # the two velocity components at fixed spatial sites as well as by ID.
    dx = spec['spacing_m']
    centres = np.arange(round(1 / dx)) * dx - .5 + dx/2
    query = np.stack(np.meshgrid(centres, centres), axis=-1).reshape(-1, 2)
    velocities = np.stack([LinearNDInterpolator(xy, vel)(query) for _, _, xy, vel in panels])
    valid = np.isfinite(velocities).all(axis=(0, 2))
    exact = np.column_stack(green_velocity(*query[valid].T))
    on_grid = {'spacing_m': dx, 'sites': len(query), 'common_sites_in_convex_hulls': int(valid.sum()),
               'field': 'Piecewise linear interpolation of both velocity components at the release lattice.'}
    for i, (title, time, _, _) in enumerate(panels):
        v = velocities[i, valid]
        on_grid[title] = {'time_s': time,
            'velocity_vector_rms_vs_native_m_s': float(np.sqrt(np.mean(np.sum((v - velocities[0, valid])**2, axis=1)))),
            'velocity_vector_rms_vs_exact_m_s': float(np.sqrt(np.mean(np.sum((v - exact)**2, axis=1))))}
    (root / 'fixed-site-velocity.json').write_text(json.dumps(on_grid, indent=2)+'\n')
    law = {1: 'original mDBC', 3: 'free-slip mDBC'}[spec['slip_mode']]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.3), layout='constrained', sharex=True, sharey=True)
    fig.suptitle(f'Bounded Taylor–Green vortex at {target:g} s · {law}', fontsize=17, weight='bold')
    for row, (label, cmap) in enumerate([('Fluid speed (m/s)', ColorMap.viridis),
                                          ('Velocity error magnitude (m/s)', ColorMap.magma)]):
        norm = Normalize(0, max(pair[row].max() for pair in fields))
        options = PlottingOptions(markerSize=8, showColorBar=False, colorMap=cmap)
        for col, (title, time, xy, _) in enumerate(panels):
            ax=axes[row,col]
            state=SimpleNamespace(positions=torch.from_numpy(xy), quantities=None)
            artist=updateScatterVisualize(None,fig,ax,state,None,options,precomputedQs=fields[col][row],
                                          precomputedNorm=norm)[0]
            artist.set_linewidth(0)
            ax.add_patch(plt.Rectangle((-.5,-.5),1,1, fill=False, color='#45515d', lw=.7))
            ax.set(xlim=(-.52,.52), ylim=(-.52,.52), aspect='equal', xticks=[-.5,0,.5], yticks=[-.5,0,.5])
            if row==0:
                ax.set_title(f'{title}\n{time:.4f} s', fontsize=12)
            else:
                ax.set_xlabel('x (m)')
            if col==0:
                ax.set_ylabel('z (m)')
        fig.colorbar(artist, ax=axes[row,:], shrink=.83, label=label)
    fig.savefig(root/'velocity-fields.png', dpi=165)
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--time',type=float,default=5.)
    args=parser.parse_args()
    render(args.root,args.time)
