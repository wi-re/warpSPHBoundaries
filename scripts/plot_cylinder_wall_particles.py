"""Plot the solid and mDBC ghost particle centres from a cylinder wake CaseSpec."""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
import torch
from warpSPH.cases import importCase
from warpSPH.runner import CaseSpec, prepareContext
from warpSPHCore import ParticleType
from warpSPHPlotting.options import PlottingOptions
from warpSPHPlotting.scatter import scatterVisualize
from warpSPHPlotting.state import filterState


CASE_LABELS = {'deltaSPH': ('Generic δ-SPH', 'generic'),
               'sun2017DeltaSPH': ('Sun 2017 δ⁺-SPH', 'sun2017')}


def draw_points(fig, ax, particles, domain, color, marker_size):
    scatter, _, _ = scatterVisualize(fig, ax, particles, domain,
                                     PlottingOptions(markerSize=marker_size, showColorBar=False, vMin=0, vMax=1))
    scatter.set_array(None)
    scatter.set_facecolor(color)
    scatter.set_edgecolor('none')
    return scatter


def plot_wall(spec, output=None, show_ghosts=False):
    if spec.caseName != 'cylinderWake' or spec.scheme not in CASE_LABELS:
        raise ValueError('Expected cylinderWake with deltaSPH or sun2017DeltaSPH')
    label, prefix = CASE_LABELS[spec.scheme]
    name = 'boundary-and-ghosts.png' if show_ghosts else 'boundary-particles.png'
    output = output or Path('results/step13-decaying-wake') / f'{prefix}-{name}'
    case = importCase(spec.caseName)
    ctx = prepareContext(case, spec)
    state = case.buildSystem(ctx).state
    quantity = torch.ones_like(state.densities)
    wall = filterState(state, quantity, kind=ParticleType.Boundary)
    dx = float(ctx.config.dx)
    centre = wall.positions.new_tensor(ctx.param('obstacleOffset'))
    radius = ctx.param('obstacleSize') / dx
    points = (wall.positions - centre) / dx
    if not points.shape[0] or not bool((points.norm(dim=1) < radius).all()):
        raise ValueError('Expected a nonempty solid particle set inside the disc')
    wall = replace(wall, positions=points)

    fig, ax = plt.subplots(figsize=(6.5, 7.1 if show_ghosts else 6.5), layout='constrained')
    wall_artist = draw_points(fig, ax, wall, ctx.config.domain, '#176b8a', 6 if show_ghosts else 10)
    wall_artist.set_label('Solid particle')
    title = f'{label} cylinder boundary'
    subtitle = f'{len(points):,} solid particle centres at setup · $n_x={ctx.spec.nx}$'
    summary = f'{len(points)} boundary particles, Δx={dx:g}, radius={radius:g} Δx.'
    extent = radius + 2
    legend = []
    if show_ghosts:
        ghost = filterState(state, quantity, kind=ParticleType.Ghost)
        ghost_points = (ghost.positions - centre) / dx
        parent = state.ghostIndices[state.kinds == ParticleType.Ghost.value]
        if (len(ghost_points) != len(points) or not bool(torch.isfinite(ghost_points).all())
                or not bool((state.kinds[parent] == ParticleType.Boundary.value).all())):
            raise ValueError('Expected one finite mDBC ghost per solid particle')
        ghost_radius = ghost_points.norm(dim=1)
        ghost_count = len(ghost_points)
        inside = int((ghost_radius < radius).sum())
        on_wall = int((ghost_radius == radius).sum())
        coincident = (state.positions[parent] == ghost.positions).all(dim=1)
        coincident_count = int(coincident.sum())
        unique_sites = ghost.positions.unique(dim=0).shape[0]
        ghost = replace(ghost, positions=ghost_points)
        ghost_color = '#c5501c'
        ghost_artist = draw_points(fig, ax, ghost, ctx.config.domain, ghost_color, 14)
        colors = np.broadcast_to(to_rgba(ghost_color), (ghost_count, 4)).copy()
        colors[coincident.cpu().numpy(), 3] = 0
        ghost_artist.set_facecolors(colors)
        ghost_artist.set_edgecolor(ghost_color)
        ghost_artist.set_linewidth(0.75)
        legend.extend((wall_artist, Line2D([], [], marker='o', ls='', color=ghost_color, ms=4, label='mDBC ghost')))
        if coincident_count:
            legend.append(Line2D([], [], marker='o', ls='', color=ghost_color, mfc='none', ms=4,
                                 label='Ghost at solid centre'))
        extent = max(radius + 2, float(ghost_radius.max()) + 1.5)
        title = f'{label} cylinder and mDBC ghosts'
        subtitle = f'{ghost_count:,} ghost points at setup · $n_x={ctx.spec.nx}$'
        summary += (f' {ghost_count} ghosts at {unique_sites} distinct coordinates, {inside} inside, '
                    f'{on_wall} on the surface, {coincident_count} coincident with their solid particle.'
                    f' Ghost radii span {float(ghost_radius.min()):g}–{float(ghost_radius.max()):g} Δx.')
    contour = Circle((0, 0), radius, fill=False, color='#202a33', lw=1.4, zorder=3)
    ax.add_patch(contour)
    ax.set(xlim=(-extent, extent), ylim=(-extent, extent),
           xlabel=r'$(x-x_c)/\Delta x$', ylabel=r'$(y-y_c)/\Delta x$')
    ax.set_aspect('equal')
    ax.set_axisbelow(True)
    ax.grid(color='#e6eaed', lw=0.75)
    fig.suptitle(title, fontweight='bold', fontsize=16)
    ax.set_title(subtitle, fontsize=11, pad=9)
    legend.append(Line2D([], [], color=contour.get_edgecolor(), lw=1.4, label='Disc surface'))
    if show_ghosts:
        fig.legend(handles=legend, loc='outside lower center', ncol=2, frameon=False)
    else:
        ax.legend(handles=legend, loc='upper right', framealpha=1)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f'{summary} {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case_spec', type=Path)
    parser.add_argument('--ghosts', action='store_true', help='Overlay the mDBC ghost points')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    plot_wall(CaseSpec.load(str(args.case_spec)), args.output, show_ghosts=args.ghosts)
