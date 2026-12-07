"""Plot the periodic hydrostatic tank and compare the element-floor diagnostic."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch


def pressure_profile(state, edges):
    y = state['positions'][:, 1].numpy()
    p = state['pressures'].numpy()
    bins = np.clip(np.searchsorted(edges, y) - 1, 0, len(edges) - 2)
    counts = np.bincount(bins, minlength=len(edges) - 1)
    valid = counts > 0
    mean_y = np.bincount(bins, weights=y, minlength=len(counts))[valid] / counts[valid]
    mean_p = np.bincount(bins, weights=p, minlength=len(counts))[valid] / counts[valid]
    return mean_y, mean_p


def plot(directory, element=None):
    report = json.loads((directory / 'summary.json').read_text())
    initial = report['initial']
    floor, surface, dx = (initial[key] for key in ('floor', 'surface', 'dx'))
    pressure_scale = initial['reference_density'] * initial['gravity']
    edges = np.arange(floor, surface + dx, dx)
    datasets = [('Sampled wall', '#236c82', directory, 'sampled-final.pt')]
    if element is None:
        fig, (profile, speeds, height) = plt.subplots(1, 3, figsize=(12, 4.5), layout='constrained')
        fig.suptitle('Open hydrostatic tank with sampled walls and periodic x', fontweight='bold')
        output = directory / 'hydrostatic-response.png'
    else:
        fig, ((profile, speeds), (height, clearance)) = plt.subplots(2, 2, figsize=(11, 7.2),
                                                                     layout='constrained')
        fig.suptitle('Open hydrostatic tank · element diagnostic and sampled control', fontweight='bold')
        datasets.append(('Element floor', '#a93e33', element, 'element-final.pt'))
        output = element / 'hydrostatic-comparison.png'

    profile.plot(pressure_scale * (surface - edges), edges - floor, color='#455461',
                 linestyle='--', label='Initial hydrostatic profile')
    for label, color, path, state_name in datasets:
        rows = json.loads((path / 'trajectory.json').read_text())
        state = torch.load(path / state_name, weights_only=True)
        mean_y, mean_p = pressure_profile(state, edges)
        time = [row['t'] for row in rows]
        marker = 'D' if state_name == 'element-final.pt' else 'o'
        profile.plot(mean_p, mean_y - floor, linestyle='none', marker=marker, markersize=4.2,
                     markerfacecolor='white' if marker == 'D' else color, markeredgecolor=color,
                     label=label if element else f"At t = {time[-1]:.2f}")

        peak_color = '#a93e33' if element is None else color
        speeds.plot(time, [row['maxVelocity'] for row in rows], color=peak_color,
                    label='Peak' if element is None else label)
        speeds.plot(time, [row['rms_velocity'] for row in rows], color=color,
                    linestyle='-' if element is None else '--', label='RMS' if element is None else None)

        lower = [(row['surface_min'] - surface) / dx for row in rows]
        upper = [(row['surface_max'] - surface) / dx for row in rows]
        average = [(row['surface_mean'] - surface) / dx for row in rows]
        height.fill_between(time, lower, upper, color=color, alpha=.19,
                            label='Min to max' if element is None else None)
        height.plot(time, average, color=color, label='Mean' if element is None else label)
        if element is not None:
            clearance.plot(time, [row['floor_gap'] / dx for row in rows], color=color, label=label)

    profile.set(xlabel='Pressure', ylabel='Height above floor', title='Pressure by depth')
    speeds.set(xlabel='Simulated time', ylabel='Speed', title='Motion from rest')
    height.set(xlabel='Simulated time', ylabel='Top-row height change / Δx', title='Free-surface motion')
    height.axhline(0, color='#455461', linewidth=.7)
    if element is not None:
        profile.set_title('Final pressure by depth')
        speeds.set_title('Speed · solid peak, dashed RMS')
        height.set_title('Free-surface height · mean and range')
        clearance.set(xlabel='Simulated time', ylabel='Minimum signed gap / Δx', title='Floor clearance')
        clearance.axhline(0, color='#455461', linewidth=.7)
        handles, labels = profile.get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, fontsize=9, ncols=3, markerscale=1.4,
                   loc='outside lower center')
    else:
        for axis in fig.axes:
            axis.legend(loc='upper center', bbox_to_anchor=(.5, -.19), frameon=False,
                        fontsize=8, ncols=2, markerscale=1.35)

    for axis in fig.axes:
        axis.set_axisbelow(True)
        axis.grid(alpha=.22)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def plot_settling(directory, element, until=None):
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 7), sharex=True, layout='constrained')
    fig.suptitle('Hydrostatic tank from rest', fontweight='bold')
    for path, color in ((directory, '#236c82'), (element, '#a93e33')):
        rows = json.loads((path / 'trajectory.json').read_text())
        if until is not None:
            rows = [row for row in rows if row['t'] <= until]
        report = json.loads((path / 'summary.json').read_text())
        initial = report['initial']
        label = report.get('pressure_model') or ('Analytic floor' if report['element_diagnostic'] else 'Sampled floor')
        if initial.get('shifting') and report['element_diagnostic']:
            label += ' · ' + ('integrated shift' if report.get('integrated_shift') else 'projected shift')
        t = np.array([r['t'] for r in rows])
        speed2 = np.array([r['rms_velocity']**2 for r in rows])
        # Average kinetic motion over many acoustic crossings. Include only
        # complete windows so a single final turning point cannot imply rest.
        ends = np.arange(1, int(t[-1] / 0.5) + 1) * 0.5
        rms = []
        for end in ends:
            start = end - 0.5
            inside = (start < t) & (t < end)
            times = np.r_[start, t[inside], end]
            rms.append(np.sqrt(np.trapezoid(np.interp(times, t, speed2), times) / (end-start)))
        axes[0].plot(ends - 0.25, rms, '.-', label=label, color=color)
        axes[1].plot(t, [r['floor_gap'] / initial['dx'] for r in rows], color=color)
        scale = initial['reference_density'] * initial['gravity'] * initial['depth']
        axes[2].plot(t, [100*r['pressure_rmse'] / scale for r in rows], color=color, lw=1)
    axes[0].set(ylabel='RMS speed (m/s)', title='Fluid motion averaged over 0.5 s')
    axes[0].set_yscale('log')
    axes[0].legend()
    axes[1].axhline(0, color='#555555', lw=0.8)
    axes[1].set(ylabel='Minimum gap / Δx', title='Closest fluid particle to the floor')
    axes[2].set(xlabel='Simulated time (s)', ylabel='Pressure RMSE (% of ρgH)',
                title='Pressure error against the initial hydrostatic profile')
    for axis in axes:
        axis.grid(alpha=.22)
    fig.savefig(element / 'tank-settling.png', dpi=160)
    plt.close(fig)


def plot_first_kick(directory, element):
    stages = {}
    for name in ('sampled', 'element-diagnostic'):
        stages[name] = torch.load(directory / name / 'first-kick.pt', weights_only=True)[0]

    fluid = stages['element-diagnostic']
    initial = json.loads((element / 'summary.json').read_text())['initial']
    dx, floor, surface = (initial[key] for key in ('dx', 'floor', 'surface'))
    final = torch.load(element / 'element-final.pt', weights_only=True)['positions']
    start = fluid['positions']
    top = start[:, 1] == surface

    fig, axes = plt.subplot_mosaic(
        [['before', 'after'], ['surface_key', 'surface_key'],
         ['profile', 'balance'], ['force_key', 'force_key']],
        height_ratios=(1, .16, 1.65, .16), figsize=(11, 6.6), layout='constrained')
    before, after = axes['before'], axes['after']
    profile, balance = axes['profile'], axes['balance']
    fig.suptitle('Open hydrostatic tank', x=.02, ha='left', fontweight='bold')
    particle_style = (
        (~top, 'o', '#315b75', '#315b75', 27, 'Fluid below'),
        (top, 'D', 'none', '#af4c24', 49, 'Free-surface row'),
    )
    for axis, points, title in ((before, start, 'Free surface at startup'),
                                (after, final, 'Free surface at t = 2')):
        positions = points / dx
        visible = (positions[:, 0].abs() < 8.6) & (positions[:, 1] >= surface / dx - 3.1)
        for rows, marker, fill, edge, size, caption in particle_style:
            axis.scatter(*positions[visible & rows].T.numpy(), marker=marker, s=size,
                         facecolors=fill, edgecolors=edge, linewidths=1.25, label=caption)
        axis.set(title=title, xlabel='Horizontal offset / Δx', ylabel='Height / Δx',
                 xlim=(-9, 9), ylim=(surface / dx - 3.6, surface / dx + .65),
                 xticks=(-8, -4, 0, 4, 8), yticks=(-3, -2, -1, 0))

    force_style = (
        ('Sampled wall', '#315b75', 'o', '-', '#315b75', 'sampled'),
        ('Element floor', '#af4c24', 'D', '--', 'white', 'element-diagnostic'),
    )
    for label, color, marker, line, fill, name in force_style:
        stage = stages[name]
        y, rows = np.unique(stage['positions'][:, 1].numpy(), return_inverse=True)
        acceleration = stage['total_acceleration'][:, 1].numpy()
        mean = np.bincount(rows, weights=acceleration) / np.bincount(rows)
        gap = (y - floor) / dx
        near = gap <= 4.5
        profile.plot(gap[near], mean[near], color=color, label=label, linestyle=line, marker=marker,
                     markerfacecolor=fill, markeredgewidth=1.4, markersize=6, linewidth=1.4)
    profile.axhline(0, linewidth=.6, color='#566670')
    profile.axvline(4, linewidth=.7, color='#71808d', linestyle=':')
    profile.set(title='Initial acceleration near the floor', xlabel='Height above floor / Δx',
                ylabel='Vertical acceleration (m/s²)', xlim=(0., 4.8), xticks=(0, 1, 2, 3, 4))

    first = (fluid['positions'][:, 1] - floor) < dx
    total = float(fluid['total_acceleration'][first, 1].mean())
    constant = float((fluid['uniform_pressure_acceleration'][first, 1] * fluid['pressure'][first]).mean())
    reference = (directory / 'maple.log').read_text()
    affine = -float(next(line.split(' = ')[1] for line in reference.splitlines()
                         if line.startswith('vertical affine pressure acceleration = ')))
    titles = ('Constant-pressure residual', 'Missing affine pressure', 'Remaining residual')
    bars = balance.barh(titles, (constant, affine, total - constant - affine),
                        color=('#9d472f', '#c18148', '#677d89'))
    balance.bar_label(bars, fmt='%.2f', padding=3)
    balance.invert_yaxis()
    balance.set(title='Pressure imbalance in the first element-floor row',
                xlabel='Vertical acceleration contribution (m/s²)',
                xlim=(min(constant, affine) * 1.23, .25))
    for axis in (before, after, profile, balance):
        axis.set_axisbelow(True)
        axis.grid(alpha=.22)
        axis.spines[['top', 'right']].set_visible(False)
    for key, panel in (('surface_key', before), ('force_key', profile)):
        axes[key].axis('off')
        axes[key].legend(*panel.get_legend_handles_labels(), loc='center', ncols=2,
                         frameon=False, fontsize=9, markerscale=1.28)
    fig.savefig(directory / 'surface-and-first-kick.png', dpi=175)
    plt.close(fig)


def plot_floor_offset(directory):
    offset = directory / 'floor-offset'
    datasets = (
        ('Sampled wall', '#315b75', 'o', '-', directory / 'first-kick' / 'sampled',
         directory / 'open-top-sampled'),
        ('Analytic floor at original height', '#af4c24', 'D', '--', directory / 'first-kick' / 'element-diagnostic',
         directory / 'open-top-element'),
        ('Analytic floor lowered by 0.01984 Δx', '#24745e', 's', '-.', offset / 'inset-first-step',
         offset / 'inset-t2'),
    )
    initial = json.loads((offset / 'inset-t2' / 'summary.json').read_text())['initial']
    pressure_drop = initial['reference_density'] * initial['gravity'] * initial['depth']
    fig, (force, speed, pressure) = plt.subplots(1, 3, figsize=(12.6, 4.3), layout='constrained')
    fig.suptitle('Hydrostatic tank at two analytic floor heights', fontweight='bold')

    for label, color, marker, line, first_step, trajectory in datasets:
        stage = torch.load(first_step / 'first-kick.pt', weights_only=True)[0]
        y = stage['positions'][:, 1]
        levels = torch.unique(y)[:4]
        gaps = (levels - initial['authored_floor']) / initial['dx']
        acceleration = [stage['total_acceleration'][y == level, 1].double().mean().item() for level in levels]
        force.plot(gaps, acceleration, marker=marker, linestyle=line, color=color, label=label,
                   markersize=7, markerfacecolor='white', markeredgewidth=1.4)

        rows = json.loads((trajectory / 'trajectory.json').read_text())
        time = [row['t'] for row in rows]
        speed.plot(time, [row['rms_velocity'] for row in rows], linestyle=line, color=color)
        pressure.plot(time, [100 * row['pressure_rmse'] / pressure_drop for row in rows],
                      linestyle=line, color=color)

    force.set(title='Initial acceleration near the floor', xlabel='Height above original floor / Δx',
              ylabel='Vertical acceleration (m/s²)', xticks=(.5, 1.5, 2.5, 3.5))
    force.axhline(0., linewidth=.7, color='#455461')
    speed.set(title='Motion in the tank', xlabel='Time (s)', ylabel='RMS speed (m/s)', xlim=(0, 2))
    pressure.set(title='Error in hydrostatic pressure', xlabel='Time (s)',
                 ylabel='RMS error (% of hydrostatic pressure drop)', xlim=(0, 2))
    for axis in fig.axes:
        axis.set_axisbelow(True)
        axis.grid(alpha=.22)
    fig.legend(*force.get_legend_handles_labels(), loc='outside lower center', frameon=False, ncols=3)
    fig.savefig(offset / 'comparison.png', dpi=175)
    plt.close(fig)


def plot_floor_pressure(directory):
    element = torch.load(directory / 'element' / 'first-kick.pt', weights_only=True)[0]
    sampled = torch.load(directory / 'sampled' / 'first-kick.pt', weights_only=True)[0]
    initial = json.loads((directory / 'element' / 'summary.json').read_text())['initial']
    floor, dx, surface = (initial[key] for key in ('floor', 'dx', 'surface'))
    slope = -initial['reference_density'] * initial['gravity']
    reference = slope * (floor - surface)

    wall_response = element['unit_wall_pressure'][:, 1].double().numpy()
    active = wall_response != 0
    fluid_gap = (element['positions'][:, 1].double().numpy()[active] - floor) / dx
    fluid_pressure = element['pressure'].double().numpy()[active]
    # The original tank uses the positive-pressure Antuono sum. The unit
    # pressure replay gives the response to a pair pressure of two.
    wall_acceleration = element['wall_pressure'][:, 1].double().numpy()[active]
    contact = 2 * wall_acceleration / wall_response[active] - fluid_pressure
    distance = np.unique(fluid_gap)
    fluid_means = [fluid_pressure[fluid_gap == gap].mean() for gap in distance]
    by_row = [contact[fluid_gap == gap] for gap in distance]
    contact_means = np.array([values.mean() for values in by_row])
    contact_min = np.array([values.min() for values in by_row])
    contact_max = np.array([values.max() for values in by_row])

    wall_gap = (sampled['sampled_positions'][:, 1].double().numpy() - floor) / dx
    wall_pressure = sampled['sampled_pressure'].double().numpy()
    wall_distance = np.unique(wall_gap[wall_gap < 0])[-len(distance):]
    wall_means = [wall_pressure[wall_gap == gap].mean() for gap in wall_distance]
    sampled_gap = (sampled['positions'][:, 1].double().numpy() - floor) / dx
    adjacent_fluid = sampled['pressure'].double().numpy()[sampled_gap == distance[0]].mean()
    midpoint = np.interp(0, [wall_distance[-1], distance[0]], [wall_means[-1], adjacent_fluid])

    fig, (profile, error) = plt.subplots(1, 2, figsize=(11, 4.7), layout='constrained')
    fig.suptitle('Pressure at the floor at startup', fontweight='bold')
    span = np.array([wall_distance[0] - .25, distance[-1] + .25])
    profile.plot(span, reference + slope * dx * span, color='#596775', label='Initial hydrostatic profile')
    profile.plot(distance, fluid_means, 'o', color='#315b75', label='Fluid particles')
    profile.plot(wall_distance, wall_means, 's', color='#924d29', label='mDBC wall particles')
    profile.plot(0, contact_means[0], 'D', color='#24745e', markersize=8, label='Analytic floor estimate')
    profile.axvline(0, color='#8a949c', linewidth=.8, linestyle=':')
    profile.set(title='Pressure at each location', xlabel='Height relative to floor / Δx', ylabel='Pressure')
    profile.legend(loc='upper center', bbox_to_anchor=(.5, -.19), frameon=False, ncols=2)

    display_scale = 1e4
    intervals = np.stack((contact_means - contact_min, contact_max - contact_means)) * display_scale
    error.axhline(0, color='#596775', linewidth=.8)
    error.axhline((midpoint - reference) * display_scale, color='#924d29', linestyle='--',
                  label='Midpoint of adjacent particle pressures')
    error.errorbar(distance, (contact_means - reference) * display_scale, yerr=intervals, fmt='D',
                   color='#24745e', capsize=4, label='Extrapolated floor pressure by row')
    error.set(title='Error in pressure at the floor', xlabel='Extrapolation distance / Δx',
              ylabel='Pressure minus hydrostatic value (×10⁻⁴)', xticks=distance)
    error.legend(loc='upper center', bbox_to_anchor=(.5, -.19), frameon=False)
    for axis in (profile, error):
        axis.grid(alpha=.22)
        axis.set_axisbelow(True)
    fig.savefig(directory / 'comparison.png', dpi=175)
    plt.close(fig)


def plot_affine_pressure(directory):
    probe = directory / 'affine-pressure'
    element = torch.load(probe / 'element' / 'first-kick.pt', weights_only=True)[0]
    sampled = torch.load(directory / 'floor-pressure' / 'sampled' / 'first-kick.pt', weights_only=True)[0]
    initial = json.loads((probe / 'element' / 'summary.json').read_text())['initial']
    torch.testing.assert_close(element['positions'], sampled['positions'], rtol=0, atol=0)
    y, rows = np.unique(element['positions'][:, 1].numpy(), return_inverse=True)
    distance = (y[:4] - initial['floor']) / initial['dx']

    fig, axis = plt.subplots(figsize=(7.4, 4.4), layout='constrained')
    styles = (('Sampled mDBC wall', sampled['total_acceleration'], 'o', '#315b75', ':'),
              ('Analytic wall, pressure held at contact value', element['total_acceleration'], 's', '#af4c24', '--'),
              ('Analytic wall with affine pressure', element['affine_acceleration'], 'D', '#24745e', '-'))
    for label, acceleration, marker, color, line in styles:
        mean = np.bincount(rows, weights=acceleration[:, 1].numpy()) / np.bincount(rows)
        axis.plot(distance, mean[:4], marker=marker, markersize=7, color=color,
                  linestyle=line, label=label)
    axis.set(title='Vertical acceleration at startup', xlabel='Fluid row height above the floor / Δx',
             ylabel='Vertical acceleration (m/s²)', xticks=distance)
    axis.grid(alpha=.22)
    axis.set_axisbelow(True)
    axis.axhline(0, linewidth=.75, color='#596775')
    fig.legend(*axis.get_legend_handles_labels(), loc='outside lower center', frameon=False, ncols=1)
    fig.savefig(probe / 'comparison.png', dpi=175)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--element', type=Path, help='Overlay an element-floor diagnostic')
    parser.add_argument('--until', type=float, help='Last simulated time in a settling comparison')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--first-kick', type=Path, help='Plot first-kick records alongside the element run')
    mode.add_argument('--floor-offset', action='store_true', help='Compare both analytic floor positions with the sampled wall')
    mode.add_argument('--floor-pressure', action='store_true', help='Plot analytic and sampled floor pressures at startup')
    mode.add_argument('--settling', action='store_true', help='Compare time-averaged motion, floor clearance and pressure')
    mode.add_argument('--affine-pressure', action='store_true', help='Plot the startup force with affine wall pressure')
    args = parser.parse_args()
    if args.until is not None and (not args.settling or args.until <= 0):
        parser.error('--until requires --settling and a positive time')
    if args.settling:
        if args.element is None:
            parser.error('--settling requires --element')
        plot_settling(args.directory, args.element, args.until)
    elif args.floor_offset:
        plot_floor_offset(args.directory)
    elif args.floor_pressure:
        plot_floor_pressure(args.directory)
    elif args.affine_pressure:
        plot_affine_pressure(args.directory)
    elif args.first_kick is None:
        plot(args.directory, args.element)
    elif args.element is not None:
        plot_first_kick(args.first_kick, args.element)
    else:
        parser.error('--first-kick requires --element')
