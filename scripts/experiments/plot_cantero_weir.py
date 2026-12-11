"""Compare the recorded weir runs with the measured free-surface elevations."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_lobovsky_recording import fluid_area

LEE_REACH = (7.4, 9.0)
JET_REACH = (6.95, 7.25)


def fluid_snapshot(path, *, kinematics=False, origin=(7.5, .5)):
    piece = ET.parse(path).find('./PolyData/Piece')
    fields = {node.attrib['Name']: node.text for node in piece.findall('./PointData/DataArray')}
    fluid = np.fromstring(fields['kind'], dtype=int, sep=' ') == 0
    positions = np.fromstring(piece.find('./Points/DataArray').text, sep=' ').reshape(-1, 3)
    positions = positions[fluid, :2] + origin
    mass = np.fromstring(fields['mass'], sep=' ')[fluid]
    density = np.fromstring(fields['density'], sep=' ')[fluid]
    area = fluid_area(mass, density)
    if kinematics:
        velocity = np.fromstring(fields['velocity'], sep=' ').reshape(-1, 2)[fluid]
        return positions, velocity, mass / density
    return positions, area


def surface_at(positions, stations, spacing):
    """Top fluid centre within one spacing of each station, plus half a spacing."""
    x, y = positions.T
    near = abs(x[None, :] - stations[:, None]) <= spacing
    height = np.where(near, y[None, :], -np.inf).max(axis=1)
    height[~near.any(axis=1)] = np.nan
    return height + spacing / 2


def compare(root):
    names = ('analytic', 'sampled')
    colors = ('#205c85', '#b85238')
    summaries = {wall: json.loads((root/wall/'summary.json').read_text()) for wall in names}
    if summaries['analytic']['initial_fluid'] != summaries['sampled']['initial_fluid']:
        raise ValueError('The two wall treatments did not start from identical fluid fields')
    reference = json.loads((root/'analytic'/'reference.json').read_text())
    bed_x, bed_z = np.array(reference['bed']).T
    crest_x = bed_x[bed_z.argmax()]
    times = sorted(reference['profiles'], key=float)
    fig, axes = plt.subplots(4, 2, figsize=(11.6, 9.4), sharex=True, sharey=True,
                            layout='constrained')
    figures = axes.flat
    metrics = {}
    beginning_area = {}
    for stamp, ax in zip(times, figures):
        time = float(stamp)
        x, lab, _ = np.array(reference['profiles'][stamp]).T
        ax.fill_between(bed_x, min(bed_z) - .02, bed_z, color='#ddd8cb')
        ax.plot(x, lab, color='#2a2c31', lw=1.3, ls='--', label='Lab')
        ax.axvline(crest_x, color='#aaa59b', lw=.65)
        predictions = {}
        rows = metrics[stamp] = {}
        for wall, color in zip(names, colors, strict=True):
            summary = summaries[wall]
            snapshot = next((row for row in summary['snapshots'] if row['target_s'] == time), None)
            if snapshot is None:
                continue
            positions, area = fluid_snapshot(root/wall/snapshot['file'])
            spacing = summary['dx_m']
            predicted = surface_at(positions, x, spacing)
            predictions[wall] = predicted
            ax.plot(x, predicted, color=color, lw=1.05, label=wall.capitalize())
            local_bed = np.interp(positions[:, 0], bed_x, bed_z)
            gap = positions[:, 1] - local_bed
            beginning_area.setdefault(wall, area)
            rows[wall] = dict(actual_s=snapshot['actual_s'], covered_stations=int(np.isfinite(predicted).sum()),
                              area_m2=area, area_change_percent=100*(area / beginning_area[wall] - 1),
                              centres_below_bed=int((gap < 0).sum()), min_vertical_bed_clearance_m=float(gap.min()),
                              centres_outside_ends=int(((positions[:, 0] < 0) | (positions[:, 0] > 15)).sum()),
                              frontmost_centre_m=float(positions[:, 0].max()))
        if len(predictions) == 2:
            common = np.isfinite(predictions['analytic']) & np.isfinite(predictions['sampled'])
            over_weir = common & (abs(x - crest_x) <= .5)
            lee_reach = common & (LEE_REACH[0] <= x) & (x <= LEE_REACH[1])
            for wall, predicted in predictions.items():
                error = predicted - lab
                rows[wall].update(mae_m=float(np.abs(error[common]).mean()) if common.any() else None,
                                  weir_bias_m=float(error[over_weir].mean()) if over_weir.any() else None,
                                  lee_bias_m=float(error[lee_reach].mean()) if lee_reach.any() else None)
            rows['common_stations'] = int(common.sum())
        rows['measured_stations'] = len(x)
        rows['last_measured_station_m'] = float(x[-1])
        ax.set_title(f'{time:g} s', loc='left', fontsize=11)
        ax.set_xlim(0, 15)
        ax.grid(axis='y', alpha=.2)
        ax.label_outer()

    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[-1, -1].axis('off')
    axes[-1, -1].legend(handles, labels, loc='center', frameon=False)
    axes[-1, 0].set_xlabel('Distance along flume (m)')
    axes[-2, 1].tick_params(labelbottom=True)
    axes[-2, 1].set_xlabel('Distance along flume (m)')
    fig.supylabel('Water surface elevation (m)')
    fig.suptitle('Surge over the submerged weir · Cantero-Chinchilla et al. S1E2U')
    fig.savefig(root/'surface-comparison.png', dpi=170)
    plt.close(fig)
    (root/'comparison.json').write_text(json.dumps(dict(crest_x_m=float(crest_x), lee_reach_m=LEE_REACH, runs=summaries,
                                                        profiles=metrics), indent=2) + '\n')


def lee_detail(root, time):
    reference = json.loads((root/'analytic'/'reference.json').read_text())
    x, measured, _ = np.array(reference['profiles'][str(float(time))]).T
    bed_x, bed_z = np.array(reference['bed']).T
    stations = (LEE_REACH[0] <= x) & (x <= LEE_REACH[1])
    profile_view = (6.25, 10.6)
    runs = {}
    for wall in ('analytic', 'sampled'):
        directory = root/wall
        summary = json.loads((directory/'summary.json').read_text())
        snapshot, = (row for row in summary['snapshots'] if row['target_s'] == time)
        positions, velocity, area = fluid_snapshot(directory/snapshot['file'], kinematics=True)
        runs[wall] = (positions, velocity, area, summary['dx_m'], snapshot['actual_s'])

    figure, axes = plt.subplots(2, 2, figsize=(11.7, 6.9), layout='constrained')
    surface_axis, velocity_axis = axes[1]
    vmax = max(np.linalg.norm(velocity, axis=1).max() for _, velocity, *_ in runs.values())
    top = .39
    metrics = {'lee_reach_m': LEE_REACH, 'jet_reach_m': JET_REACH,
               'laboratory_mean_elevation_m': float(measured[stations].mean())}
    for ax, (wall, (positions, velocity, area, dx, actual_time)), color in zip(
            axes[0], runs.items(), ('#205c85', '#b85238'), strict=True):
        px, py = positions.T
        view = (profile_view[0] <= px) & (px <= profile_view[1])
        speed = np.linalg.norm(velocity[view], axis=1)
        points = ax.scatter(px[view], py[view], c=speed, s=2.5 * dx / .02, linewidths=0,
                            cmap='viridis', vmin=0., vmax=vmax)
        ax.plot(bed_x, bed_z, color='#54493f', lw=.9)
        ax.axvspan(*LEE_REACH, color='#788594', alpha=.13, zorder=-1)
        ax.set(xlim=profile_view, ylabel='Elevation (m)',
               xlabel='Distance along flume (m)', title=f'{wall.capitalize()} walls')

        elevation = surface_at(positions, x, dx)
        shown = (profile_view[0] <= x) & (x <= profile_view[1])
        top = max(top, float(py[view].max()) + dx, float(np.nanmax(elevation[shown])) + dx)
        surface_axis.plot(x, elevation, color=color, lw=1.45, label=wall.capitalize())
        height = py - np.interp(px, bed_x, bed_z)
        reach = (LEE_REACH[0] <= px) & (px <= LEE_REACH[1])
        bins = np.arange(0, 8 * dx, dx)
        bands = [(reach & (low <= height) & (height < low + dx)) for low in bins]
        speed_by_height = [float(np.average(velocity[band, 0], weights=area[band])) if band.any() else None
                           for band in bands]
        velocity_axis.stairs(np.asarray(speed_by_height, dtype=float), 100 * np.r_[bins, bins[-1] + dx],
                             orientation='horizontal', baseline=None, color=color, lw=1.45,
                             label=wall.capitalize())
        jet = (JET_REACH[0] <= px) & (px < JET_REACH[1])
        jet_top = np.zeros(len(px), dtype=bool)
        # Compare the highest layer in short strips so the slope does not weight
        # the upstream end of the jet more heavily than the downstream end.
        cuts = np.linspace(*JET_REACH, 7)
        for left, right in zip(cuts[:-1], cuts[1:], strict=True):
            strip = jet & (left <= px) & (px < right)
            if strip.any():
                jet_top |= strip & (height >= height[strip].max() - dx)
        jet_bottom = jet & (0 <= height) & (height < dx)
        jet_speed = np.linalg.norm(velocity, axis=1)
        metrics[wall] = dict(actual_s=actual_time, mean_elevation_m=float(elevation[stations].mean()),
                             station_elevation_range_m=float(np.ptp(elevation[stations])),
                             mean_streamwise_velocity_below_dx_m_s=speed_by_height[0],
                             mean_streamwise_velocity_m_s=float(np.average(velocity[reach, 0], weights=area[reach])),
                             velocity_bin_bottoms_m=bins.tolist(), velocity_bin_width_m=dx,
                             streamwise_velocity_by_bin_m_s=speed_by_height,
                             jet_depth_from_volume_m=float(area[jet].sum() / (JET_REACH[1] - JET_REACH[0])),
                             jet_unit_discharge_m2_s=float(np.dot(area[jet], velocity[jet, 0]) /
                                                           (JET_REACH[1] - JET_REACH[0])),
                             jet_top_speed_m_s=float(np.average(jet_speed[jet_top], weights=area[jet_top]))
                             if jet_top.any() else None,
                             jet_bottom_speed_m_s=float(np.average(jet_speed[jet_bottom], weights=area[jet_bottom]))
                             if jet_bottom.any() else None)

    figure.colorbar(points, ax=axes[0].tolist(), label='Particle speed (m/s)')
    for ax in axes[0]:
        ax.set_ylim(-.025, top)
    surface_axis.plot(x, measured, '--', color='#292529', lw=1.3, label='Lab')
    surface_axis.axvspan(*LEE_REACH, color='#788594', alpha=.13, zorder=-1)
    surface_axis.set(xlim=profile_view, ylim=(-.025, top), title='Free-surface profiles',
                     xlabel='Distance along flume (m)', ylabel='Elevation (m)')
    velocity_axis.set(title='Velocity in the shaded reach', xlabel='Mean streamwise velocity (m/s)',
                      ylabel='Height above bed (cm)')
    for ax in axes[1]:
        ax.grid(alpha=.22)
        ax.legend(frameon=False)
    figure.suptitle(f'Flow downstream of the weir at {time:g} s')
    figure.savefig(root/f'lee-detail-{time:g}s.png', dpi=175)
    plt.close(figure)
    (root/f'lee-detail-{time:g}s.json').write_text(json.dumps(metrics, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--detail-at', type=float, help='Compare lee-side velocities at a recorded profile time')
    args = parser.parse_args()
    if args.detail_at is None:
        compare(args.root)
    else:
        lee_detail(args.root, args.detail_at)
