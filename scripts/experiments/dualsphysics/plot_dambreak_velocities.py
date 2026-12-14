"""Plot the measured particle-speed magnitudes on one common physical scale."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import torch

from run_dambreak import GEOMETRIES
from warpSPHPlotting import PlottingOptions
from warpSPHPlotting.colorMaps import ColorMap
from warpSPHPlotting.scatter import updateScatterVisualize


def render(case, native, output, times):
    runs = ('matched', 'refit-floor')
    histories = [np.genfromtxt(output/f'{arm}-velocities.csv', delimiter=',', names=True) for arm in runs]
    common = np.intersect1d(histories[0]['part'], histories[1]['part']).astype(int)
    if not len(common):
        raise ValueError('Both runs need at least one common saved frame')
    times_by_part = {int(row['part']): row['time_s'] for row in histories[0]}
    observed = np.array([times_by_part[part] for part in common])
    panels = []
    for target in times:
        index = np.argmin(abs(observed-target))
        if abs(observed[index]-target) > .026:
            raise ValueError(f'No common saved dam-break frame within 0.026 s of {target}')
        part = common[index]
        water = np.loadtxt(native/f'snapshots/fluid_{part:04d}.csv', delimiter=';', skiprows=4,
                           usecols=(0, 2, 4, 6))
        fields = [(water[:, :2], np.linalg.norm(water[:, 2:], axis=1))]
        for arm in runs:
            with np.load(output/arm/'velocity-snapshots'/f'{part:04d}.npz') as state:
                fields.append((state['position'], np.linalg.norm(state['velocity'], axis=1)))
        panels.append((observed[index], fields))
    width, height = GEOMETRIES[case][:2]
    names = {'marrone': 'Marrone–Buchner', 'martin-moyce': 'Martin–Moyce'}
    fig, axes = plt.subplots(len(times), 3, figsize=(11.7, .75+2.6*len(times)),
                             layout='constrained', squeeze=False, sharex=True, sharey=True)
    fig.suptitle(f'{names[case]} dam break · free-slip mDBC2 · shifting off', weight='bold', fontsize=15)
    # The highest-speed 1% is clipped only in colour to keep the bulk motion visible.
    limit = np.quantile(np.concatenate([speed for _, fields in panels for _, speed in fields]), .99)
    norm = Normalize(0, limit)
    plot = PlottingOptions(markerSize=3., showColorBar=False, colorMap=ColorMap.viridis)
    titles = ('DualSPHysics CPU', 'warpSPH · replica', 'warpSPH · additive corrector')
    for row, (time, fields) in enumerate(panels):
        for col, (position, speed) in enumerate(fields):
            ax = axes[row, col]
            state = SimpleNamespace(positions=torch.from_numpy(position), quantities=None)
            dots = updateScatterVisualize(None, fig, ax, state, None, plot,
                                          precomputedQs=speed, precomputedNorm=norm)[0]
            dots.set_linewidth(0)
            ax.plot([0., 0., width, width], [height, 0., 0., height], color='#334754', lw=.8)
            if case == 'martin-moyce':
                ax.plot([0., width], [height, height], color='#334754', lw=.8)
            xlim, ylim = (-.025*width, 1.025*width), (-.08*height, 1.08*height)
            hidden = ((position[:, 0] < xlim[0]) | (position[:, 0] > xlim[1]) |
                      (position[:, 1] < ylim[0]) | (position[:, 1] > ylim[1]))
            ax.set(aspect='equal', xlim=xlim, ylim=ylim)
            if row == 0:
                ax.set_title(titles[col])
            if hidden.any():
                ax.text(.02, .98, f'{hidden.sum()} fluid centres beyond view', transform=ax.transAxes,
                        va='top', fontsize=8)
            if col == 0:
                ax.set_ylabel(f'{time:.3f} s\nHeight (m)')
            if row == len(times)-1:
                ax.set_xlabel('Horizontal position (m)')
    fig.colorbar(dots, ax=axes, shrink=.72, extend='max', label='Fluid speed (m/s)')
    fig.savefig(output/'velocity-fields.png', dpi=165)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('marrone', 'martin-moyce'))
    parser.add_argument('native', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('times', type=float, nargs='+')
    args = parser.parse_args()
    render(args.case, args.native, args.output, args.times)
