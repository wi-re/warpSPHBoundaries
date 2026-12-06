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


def plot_element_wake(directory, output):
    figure, axes = plt.subplots(4, 1, figsize=(9.5, 8), sharex=True, layout='constrained')
    histories = {}
    for variant, label, color in (
        ('elementDisc', 'Element disc', '#a93c32'),
        ('default', 'Sampled wall', '#286580'),
    ):
        recording = directory / variant
        rows = json.loads((recording / 'trajectory.json').read_text())
        histories[variant] = {row['step']: row['t'] for row in rows}
        time = [row['t'] for row in rows]
        for axis, values in zip(axes, (
            [row['inside'] for row in rows],
            [max(0, -row['gap_dx']) for row in rows],
            [100 * (row['rho_mean'] - 1) for row in rows],
            [row['maxVelocity'] for row in rows],
        ), strict=True):
            axis.plot(time, values, color=color, label=label, lw=1.25)
        first = next((row['t'] for row in rows if row['inside'] > 0), None)
        if first is not None:
            axes[0].axvline(first, color=color, alpha=.6, linestyle=':', linewidth=1)

    for axis, label in zip(axes, ('Fluid centres inside', 'Deepest entry / Δx',
                                  'Mean density change (%)', 'Peak speed / U∞'), strict=True):
        axis.set_ylabel(label)
        axis.grid(color='#e6eaed')
        axis.set_axisbelow(True)
    axes[-1].set_xlabel('Simulated time')
    axes[0].legend(loc='upper right', frameon=False)
    figure.suptitle('Cylinder wake with the no-penetration impulse off', fontweight='bold')
    figure.savefig(output, dpi=170)
    plt.close(figure)

    from compare_wake_closeups import compare_closeups

    element, sampled = histories['elementDisc'], histories['default']
    paired_times = {step: time for step, time in element.items() if sampled.get(step) == time}
    paired_times[0] = element[-1]  # The frame numbered zero is the startup state.
    compare_closeups(directory / 'elementDisc' / 'closeup-frames', directory / 'default' / 'closeup-frames',
                     directory / 'containment-comparison.mp4',
                     labels=('Element disc', 'Sampled wall'), heading='Freestream cylinder wake',
                     frame_times=paired_times, framerate=20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--element-wake', action='store_true', help='Plot the matched element and sampled trajectories')
    args = parser.parse_args()
    if args.element_wake:
        plot_element_wake(args.directory, args.output or args.directory / 'wake-stability.png')
    else:
        plot_controls(args.directory, args.output or args.directory / 'first-wall-crossing.png')
