"""Plot the first accepted wall crossing in the short matched cylinder controls."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot_controls(directory, output):
    rows = (
        ('Cartesian wall · generic operators', directory.parent / 'generic-symplectic'),
        ('Cartesian wall · rigid-wall continuity', directory / 'generic-wall-sun-continuity'),
        ('Sun rings · generic operators', directory / 'generic-sun-sampling'),
        ('Sun rings · rigid-wall continuity', directory / 'generic-sun-continuity'),
        ('Sun rings · Sun shifting', directory / 'generic-sun-shift'),
        ('Sun rings · Sun viscosity and density diffusion', directory / 'generic-sun-dissipation'),
        ('Sun rings · pressure sum', directory / 'generic-sun-pressure'),
        ('Sun rings · Wendland C2', directory / 'generic-sun-kernel'),
        ('Sun rings · pressure sum and Wendland C2', directory / 'generic-sun-pressure-kernel'),
    )
    crossed_color, contained_color = '#b94a21', '#136884'
    fig, ax = plt.subplots(figsize=(9.5, 4.8), layout='constrained')
    for index, (_, path) in enumerate(rows):
        report = json.loads((path / 'comparison.json').read_text())
        first = report['bodies'][0]['first_step_inside']
        if first is None and (report['diverged'] or report['observed_steps'] != 850):
            raise ValueError(f'Incomplete containment observation in {path}')
        time = first * report['dt'] if first is not None else report['time']
        color, marker = (crossed_color, 'o') if first is not None else (contained_color, '>')
        ax.plot([0, time], [index, index], color=color, lw=2, alpha=0.35, zorder=2)
        ax.plot(time, index, color=color, marker=marker, ms=7, zorder=3)

    ax.set_yticks(range(len(rows)), labels=[label for label, _ in rows])
    ax.invert_yaxis()
    ax.set(xlim=(0, 0.225), xlabel='Simulated time $t$')
    ax.axhline(1.5, color='#bfc6cb', lw=1)
    ax.axvline(0.2125, color='#78838a', ls='--', lw=1)
    ax.grid(axis='x', color='#e6eaed')
    ax.set_axisbelow(True)
    fig.suptitle('First wall crossing in the matched cylinder wake', fontsize=16, fontweight='bold')
    fig.legend(handles=[
        Line2D([], [], color=crossed_color, marker='o', ls='', label='First accepted step with penetration'),
        Line2D([], [], color=contained_color, marker='>', ls='', label='Contained through $t=0.2125$'),
    ], loc='outside lower center', ncol=2, frameon=False)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    plot_controls(args.directory, args.output or args.directory / 'first-wall-crossing.png')
