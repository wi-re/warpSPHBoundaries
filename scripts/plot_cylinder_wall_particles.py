"""Plot the solid particle centres from a generic cylinder wake CaseSpec."""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import torch
from warpSPH.cases import importCase
from warpSPH.runner import CaseSpec, prepareContext
from warpSPHCore import ParticleType
from warpSPHPlotting.options import PlottingOptions
from warpSPHPlotting.scatter import scatterVisualize
from warpSPHPlotting.state import filterState


def plot_wall(spec, output):
    if spec.caseName != 'cylinderWake' or spec.scheme != 'deltaSPH':
        raise ValueError('Expected the generic cylinderWake case with deltaSPH')
    case = importCase(spec.caseName)
    ctx = prepareContext(case, spec)
    state = case.buildSystem(ctx).state
    wall = filterState(state, torch.ones_like(state.densities), kind=ParticleType.Boundary)
    dx = float(ctx.config.dx)
    centre = wall.positions.new_tensor(ctx.param('obstacleOffset'))
    radius = ctx.param('obstacleSize') / dx
    points = (wall.positions - centre) / dx
    if not points.shape[0] or not bool((points.norm(dim=1) < radius).all()):
        raise ValueError('Expected a nonempty solid particle set inside the disc')
    wall = replace(wall, positions=points)

    fig, ax = plt.subplots(figsize=(6.5, 6.5), layout='constrained')
    scatter, _, _ = scatterVisualize(fig, ax, wall, ctx.config.domain,
                                     PlottingOptions(markerSize=10, showColorBar=False, vMin=0, vMax=1))
    scatter.set_array(None)
    scatter.set_facecolor('#176b8a')
    scatter.set_edgecolor('none')
    contour = Circle((0, 0), radius, fill=False, color='#202a33', lw=1.4, zorder=3)
    ax.add_patch(contour)
    ax.set(xlim=(-radius - 2, radius + 2), ylim=(-radius - 2, radius + 2),
           xlabel=r'$(x-x_c)/\Delta x$', ylabel=r'$(y-y_c)/\Delta x$')
    ax.set_aspect('equal')
    ax.set_axisbelow(True)
    ax.grid(color='#e6eaed', lw=0.75)
    fig.suptitle('Generic δ-SPH cylinder boundary', fontweight='bold', fontsize=16)
    ax.set_title(f'{len(points):,} solid particle centres at setup · $n_x={ctx.spec.nx}$', fontsize=11, pad=9)
    ax.legend([contour], ['Disc surface'], loc='upper right', framealpha=1)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f'{len(points)} boundary particles, Δx={dx:g}, radius={radius:g} Δx. {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case_spec', type=Path)
    parser.add_argument('--output', type=Path, default=Path('results/step13-decaying-wake/generic-boundary-particles.png'))
    args = parser.parse_args()
    plot_wall(CaseSpec.load(str(args.case_spec)), args.output)
