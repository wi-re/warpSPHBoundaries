'Historical corner geometry and plotting helpers; retired production audit is under legacy/.'
import argparse
import json
from pathlib import Path

from warpSPHBoundaries.validation.paths import evidence_path

import numpy as np

from .atlas import CHANNELS, _pyplot
from .sdf_stress import CASES, sampled_model, _axes

SUPPORTED = (0, 1, 2, 6, 7, 8, 9, 10, 11)
CORNER = next(case for case in CASES if case.name == 'sharp-corner')




def plot_audit(path, grid, target, raw, guarded, provider, refinement):
    from .error_colors import error_style, error_colorbar, BAND_LEGEND
    plt = _pyplot()
    fig, axes = plt.subplots(3, 3, figsize=(15, 12), constrained_layout=True)
    n = len(grid)
    fields = [target[:, 0], raw['values'][:, 0], guarded[:, 0],
              np.abs(raw['values'][:, 0]-target[:, 0]),
              np.abs(guarded[:, 0]-target[:, 0]),
              np.abs(provider[:, 0]-target[:, 0])]
    titles = ['Polygon reference $m_{00}$', 'FORCED T3 (invalid regions included)',
              'Actual guarded scene + polygon fallback',
              'Forced absolute error', 'Guarded scene absolute error',
              'Fused provider absolute error (polygon lowering)']
    for i, values in enumerate(fields):
        ax = axes.flat[i]
        if i < 3:
            im = ax.pcolormesh(grid, grid, values.reshape(n, n), shading='nearest',
                               cmap='viridis', vmin=0, vmax=1, rasterized=True)
        else:
            im = ax.pcolormesh(grid, grid, np.ma.masked_invalid(values).reshape(n, n),
                               shading='nearest', rasterized=True, **error_style())
        _axes(ax, CORNER, grid)
        ax.set_title(titles[i], fontsize=10)
        if i < 3:
            fig.colorbar(im, ax=ax, shrink=.7, extend='both')
        else:
            error_colorbar(fig, im, ax=ax, shrink=.7, detailed=True)
    ax = axes[2, 0]
    im = ax.pcolormesh(grid, grid, raw['fallback'].reshape(n, n), shading='nearest',
                       cmap='Purples', vmin=0, vmax=1, rasterized=True)
    _axes(ax, CORNER, grid)
    ax.set_title('Actual policy requests fallback (purple)', fontsize=10)
    fig.colorbar(im, ax=ax, shrink=.7, ticks=[0, 1])
    ax = axes[2, 1]
    for j, label in enumerate(('exterior (0.2, 0.2)', 'interior diagonal (-0.4, -0.4)')):
        ax.loglog(refinement['spacing'], refinement['error'][:, j], 'o-', label=label)
    ax.set(xlabel='SDF spacing / h', ylabel='forced absolute $m_{00}$ error',
           title='Refinement does not cure the curvature pole')
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    axes[2, 2].axis('off')
    axes[2, 2].text(0, .95,
        'Exterior x,y > 0:\n'
        r'$d=\sqrt{x^2+y^2},\quad\Delta d=1/d$'+'\n'
        r'$\kappa=\Delta d/(1-d\Delta d)$'+' has a pole.\n\n'
        'Interior x=y<0:\nclosest face is not unique;\nthe SDF has a medial-axis ridge.\n\n'
        'Both require a nonlocal geometry representation.\n'
        'The explicit polygon fallback integrates both faces.\n\n'
        'Top-row field colours clip at [0,1].\n'
        'Error colours share precision bands; >1 is unusable.\n'
        'Errors include numerical evaluation and model error;\n'
        'they are measured discrepancies, not bounds.', va='top', fontsize=10)
    fig.suptitle('Convex corner: forced model failure versus executed fallback\n'+BAND_LEGEND, fontsize=11)
    fig.savefig(path)
    plt.close(fig)
