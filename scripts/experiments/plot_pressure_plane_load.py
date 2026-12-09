"""Plot signed stage pressure loads and surface-fit coverage from the three physical checks."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(root, name):
    return json.loads((root/name/'loads.json').read_text())


def plot_wake(run, total=False):
    data = json.loads((run/'loads.json').read_text())
    rows = data['rows']
    time = [row['t'] for row in rows]
    if total and any(row.get('viscous') is None for row in rows):
        raise ValueError('Total cylinder force requires measured viscous loads at every stage')
    quantity = 'Total' if total else 'Pressure'
    fig, axes = plt.subplots(2, 1, figsize=(11 if total else 9, 5.4), sharex=True, layout='constrained')
    fit = ' (affine_fit)' if data['mode'] == 'affine_fit' else ''
    fig.suptitle(f'Cylinder wake at Re = 100{fit}  |  {quantity} force on the cylinder')
    labels = ('Total drag $C_D$', 'Total lift $C_L$') if total else ('Pressure drag $C_{D,p}$', 'Pressure lift $C_{L,p}$')
    for component, ax, ylabel in zip((0, 1), axes, labels):
        for key, color, label, style in [('pair', '#086f76', 'Applied wall reaction', '-'),
                                         ('trace', '#b5541a', 'Surface pressure integral', '--')]:
            if all(row[key] is None for row in rows):
                continue
            values = np.array([row[key][component] if row[key] is not None else np.nan
                               for row in rows], dtype=float)
            if total:
                values += [row['viscous'][component] for row in rows]
                label += ' + viscosity' if key == 'trace' else ' (pressure + viscosity)'
            ax.plot(time, values, style, color=color, label=label, lw=1.7)
        ax.set(ylabel=ylabel, xlim=(time[0], time[-1]))
        ax.grid(axis='y', alpha=.22)
        ax.spines[['top', 'right']].set_visible(False)
    if total:
        # Table 3, doi:10.1115/1.4053539 (20D wide, free-slip sides, open outlet).
        axes[0].axhline(1.48, ls=':', color='#484848', label='Yu et al. mean at 5% blockage')
    first_inside = next((r['t'] for r in rows if r['inside']), None)
    if first_inside is not None:
        for ax in axes:
            ax.axvline(first_inside, color='#777', ls=':', lw=1, label='First sampled penetration')
    axes[0].legend(ncol=1 if total else 2, loc='center left' if total else 'lower right',
                   bbox_to_anchor=(1.01, .5) if total else None, frameon=False)
    axes[1].axhline(0, color='#666', lw=.7, zorder=0)
    axes[1].set_xlabel('Simulation time (s)')
    fig.savefig(run/f'cylinder-{quantity.lower()}-loads.png', dpi=180)
    plt.close(fig)


def plot_affine_solids(root):
    tank, square, spin = [read(root, name) for name in ('tank-affine-faces', 'square-affine', 'spin-affine')]
    if any(run['mode'] != 'affine_fit' for run in (tank, square, spin)):
        raise ValueError('This comparison requires affine_fit for all three simulations')
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout='constrained')
    fig.suptitle('Read-only pressure loads from affine_fit')
    rows = tank['rows']
    t = [r['t'] for r in rows]
    ax = axes[0, 0]
    ax.plot(t, [-r['trace1'][1] for r in rows], color='#086f76', label='Floor surface integral')
    ax.axhline(rows[0]['weight'], color='#555', ls='--', label='Water weight')
    ax.set(ylabel='Downward load (N/m)', title='Hydrostatic floor')
    ax.legend(frameon=False)
    ax = axes[0, 1]
    for j, label in enumerate(('Left wall', 'Right wall')):
        ax.plot(t, [abs(r['side_force_x'][j]) if r['side_force_x'][j] is not None else np.nan for r in rows],
                ls='--' if j == 1 else '-', label=label)
    ax.set(ylabel='Outward load (N/m)', title='Wetted side walls')
    ax.legend(frameon=False)
    for ax, run, k, title, unit in [(axes[1, 0], square, 0, 'Oscillating square', 'Horizontal load (N/m)'),
                                     (axes[1, 1], spin, 2, 'Rotating square', 'Torque per unit depth (N)')]:
        rows = run['rows']
        t = np.array([r['t'] for r in rows])
        values = np.array([r['trace1'][k] for r in rows], dtype=float)
        ax.plot(t, values, 'o-', ms=4, color='#086f76', label='Surface integral')
        missing = ~np.isfinite(values)
        ax.plot(t[missing], np.full(missing.sum(), .05), '|',
                transform=ax.get_xaxis_transform(), color='#b5541a', ms=8, label='Incomplete face coverage')
        ax.set(title=title, ylabel=unit)
        ax.legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.set_xlabel('Simulation time (s)')
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(root/'affine-fit-solid-loads.png', dpi=180)
    plt.close(fig)


def plot_bulk_speed(root):
    fig, (spread, peak) = plt.subplots(2, 1, figsize=(9, 5.3), sharex=True, layout='constrained')
    fig.suptitle('Cylinder startup  |  Fluid speed away from the wake and return seam')
    spread.set_title('Within 8D along the stream and 4–8D either side of the cylinder centreline', fontsize=10)
    for run, label, color in [('wake-affine-panel-check', 'Affine fit', '#b5541a'),
                              ('wake-mirror-startup', 'Mirrored pressure', '#086f76')]:
        rows = read(root, run)['rows']
        t = [r['t'] for r in rows]
        q05, median, q95 = np.array([r['bulk_speed']['quantiles'] for r in rows]).T
        spread.fill_between(t, q05, q95, color=color, alpha=.23)
        spread.plot(t, median, color=color, label=label)
        peak.plot(t, [r['bulk_speed']['max'] for r in rows], color=color)
    spread.set_ylabel('Median and 5th–95th\npercentile speed (m/s)')
    spread.legend(frameon=False)
    peak.set(xlabel='Simulation time (s)', ylabel='Maximum speed (m/s)')
    for ax in (spread, peak):
        ax.axhline(1, lw=.8, color='#444', ls=':', zorder=0)
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(root/'cylinder-bulk-speed.png', dpi=180)
    plt.close(fig)


def plot_square(run):
    rows = json.loads((run/'loads.json').read_text())['rows']
    time = [row['t'] for row in rows]
    reaction, surface, refined = np.array([[row[k][0] for k in ('pair', 'trace1', 'trace2')]
                                            for row in rows]).T
    difference = surface - reaction
    relative_rms = np.linalg.norm(difference) / np.linalg.norm(reaction)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8.5, 5.2), layout='constrained')
    fig.suptitle('Oscillating square  |  Horizontal pressure force per unit depth')
    axes[0].plot(time, reaction, '.-', color='#086f76', label='Applied wall reaction')
    axes[0].plot(time, surface, '.--', color='#b5541a', label='Surface pressure integral')
    axes[0].set_ylabel('Force (N/m)')
    axes[1].plot(time, difference, '.-', color='#67458a', label=f'Surface − reaction ({relative_rms:.1%} relative RMS)')
    axes[1].plot(time, refined - surface, '.--', color='#777', label='Change from doubling panels per face')
    axes[1].set(xlabel='Simulation time (s)', ylabel='Force difference (N/m)')
    for ax in axes:
        ax.axhline(0, color='#666', lw=.7, zorder=0)
        ax.grid(axis='y', alpha=.2)
        ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0., 1.02))
        ax.spines[['top', 'right']].set_visible(False)
        ax.margins(y=.25)
    fig.savefig(run/'square-pressure-difference.png', dpi=180)
    plt.close(fig)


def plot_waterline(run):
    failure = json.loads((run/'loads.json').read_text())['failure']
    stencil, profile = failure['stencil'], failure['wall_profile']
    dx = stencil['dx']
    x, y = np.array(stencil['offsets']).T / dx
    used = np.array(stencil['in_support'])
    speed = np.array(stencil['speed'])
    radius = stencil['radius']/dx
    limit = radius * 1.4
    fig, (ax, scan) = plt.subplots(1, 2, figsize=(9, 4.8), layout='constrained')
    fig.suptitle(f'Hydrostatic tank at {failure["t"]:.5f} s  |  Side-wall pressure fit')
    # The diagnostic can record the first contact at either side of a symmetric tank.
    wall_side = np.sign(failure['first'][0])
    ax.axvspan(0, wall_side*limit, color='#e7e7e7', zorder=0)
    ax.axvline(0, color='#737373', lw=1)
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, ls='--', color='#535353', lw=1))
    ax.scatter(x[~used], y[~used], c='0.76', s=28)
    dots = ax.scatter(x[used], y[used], c=speed[used], s=54, cmap='viridis', vmin=0.)
    ax.plot(0, 0, marker='x', color='#b83d20', ms=9, mew=2.2)
    ax.text(wall_side*limit*.48, limit*.76, 'solid wall', ha='center', color='#555')
    ax.text(-wall_side*limit*.53, limit*.76, 'air', ha='center', color='#555')
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect='equal', xlabel='Horizontal offset / Δx',
           ylabel='Vertical offset / Δx', title=f'{used.sum()} fluid samples inside the kernel support')
    fig.colorbar(dots, ax=ax, location='bottom', label='Fluid speed of samples in the fit (m/s)', shrink=.8)
    height, det = profile['dy_dx'], profile['determinant']
    scan.semilogy(height, det, color='#a7a7a7', lw=1, zorder=0)
    for valid, color, marker, label in [(True, '#086f76', 'o', 'Accepted'), (False, '#b83d20', 'x', 'Rejected')]:
        take = np.array(profile['accepted']) == valid
        scan.scatter(np.array(height)[take], np.array(det)[take], color=color, marker=marker, label=label)
    scan.axhline(profile['threshold'], ls='--', color='#555', lw=1, label='C4 cutoff (0.0018)')
    scan.set(xlabel='Vertical offset along wall / Δx', ylabel='MLS matrix determinant',
             title='Same fluid, moving the query along the wall')
    scan.legend(loc='lower left', frameon=False)
    scan.grid(axis='y', alpha=.17)
    scan.spines[['top', 'right']].set_visible(False)
    fig.savefig(run/'waterline-fit.png', dpi=180)
    plt.close(fig)


def plot(root):
    fig, axes = plt.subplots(3, 2, figsize=(11, 10.2), constrained_layout=True)
    teal, orange, blue = '#007873', '#c05a1b', '#325990'
    ax = axes[0, 0]
    hydro = read(root, 'tank-mls')
    rows = hydro['rows']
    times = [r['t'] for r in rows]
    ax.plot(times, [-r['pair'][1] for r in rows], color=teal, label='MLS pair reaction')
    ax.plot(times, [-r['trace1'][1] for r in rows], color=orange, label='Surface integral')
    ax.axhline(rows[0]['weight'], color='#454545', ls='--', label='Water weight')
    if hydro.get('failure'):
        ax.axvline(hydro['failure']['t'], color='#777', ls=':', label='Waterline fit rejected')
    ax.set(xlabel='Time (s)', ylabel='Downward floor load (N/m)', title='Hydrostatic tank with side walls')
    ax.legend()

    ax = axes[0, 1]
    rows = read(root, 'wake-mls-12s')['rows']
    times = [r['t'] for r in rows]
    for key, color, label in [('pair', teal, 'MLS pair'), ('trace', orange, 'Surface integral')]:
        ax.plot(times, [r[key][0] for r in rows], color=color, label=label+' drag')
        ax.plot(times, [r[key][1] for r in rows], color=color, ls='--', label=label+' lift')
    ax.set(xlabel='Time from initial cylinder flow (s)', ylabel='Pressure coefficient',
           title='Developed cylinder wake at Re = 100')
    ax.legend(ncol=2)

    ax = axes[1, 0]
    rows = read(root, 'square-mls')['rows']
    times = [r['t'] for r in rows]
    ax.plot(times, [r['pair'][0] for r in rows], color=teal, marker='.', label='MLS pair reaction')
    ax.plot(times, [r['trace1'][0] for r in rows], color=orange, marker='.', label='Surface integral')
    ax.axhline(0, color='#aaa', lw=.7)
    ax.set(xlabel='Time (s)', ylabel='Horizontal force on square (N/m)', title='Oscillating square')
    ax.legend()

    ax = axes[1, 1]
    for name, color, label in [('affine', orange, 'Fluid gradient only'), ('mirror', blue, 'Mirrored wall'),
                               ('mls', teal, 'MLS contact pressure')]:
        rows = read(root, 'square-'+name)['rows']
        ax.plot([r['t'] for r in rows], [r['inside'] for r in rows], color=color, marker='.', label=label)
    ax.set(xlabel='Time (s)', ylabel='Fluid centres inside square', title='Containment on the same moving geometry')
    ax.legend()
    ax = axes[2, 0]
    rows = read(root, 'spin-mls')['rows']
    times = [r['t'] for r in rows]
    ax.plot(times, [r['pair'][2] for r in rows], color=teal, label='MLS pair reaction')
    ax.plot(times, [r['trace1'][2] for r in rows], color=orange, label='Surface integral')
    ax.axhline(0, color='#aaa', lw=.7)
    ax.set(xlabel='Time (s)', ylabel='Pressure torque per unit depth (N)',
           title='Rotating square at π/2 rad/s')
    ax.legend()

    ax = axes[2, 1]
    rows = read(root, 'floor-mls')['rows']
    times = [r['t'] for r in rows]
    ax.plot(times, [-r['pair'][1] for r in rows], color=teal, label='MLS pair reaction')
    ax.plot(times, [-r['trace1'][1] for r in rows], color=orange, label='Surface integral')
    ax.axhline(rows[0]['weight'], color='#454545', ls='--', label='Water weight')
    ax.set(xlabel='Time (s)', ylabel='Downward floor load (N/m)', title='Periodic hydrostatic tank')
    ax.legend()
    for ax in axes.flat:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
    fig.savefig(root/'pressure-load-comparison.png', dpi=165)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='Comparison root, or individual run directory for a detail plot')
    parser.add_argument('--detail', choices=('wake', 'wake-total', 'waterline', 'square', 'affine-solids', 'wake-bulk'))
    args = parser.parse_args()
    if args.detail == 'wake-total':
        plot_wake(args.results, total=True)
    else:
        {None: plot, 'wake': plot_wake, 'waterline': plot_waterline, 'square': plot_square,
         'affine-solids': plot_affine_solids, 'wake-bulk': plot_bulk_speed}[args.detail](args.results)
