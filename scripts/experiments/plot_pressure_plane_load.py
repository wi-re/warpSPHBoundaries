"""Plot signed stage pressure loads and surface-fit coverage from the three physical checks."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(root, name):
    return json.loads((root/name/'loads.json').read_text())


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
    parser.add_argument('results', type=Path)
    plot(parser.parse_args().results)
