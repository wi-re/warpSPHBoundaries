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


def fluid_snapshot(path):
    piece = ET.parse(path).find('./PolyData/Piece')
    fields = {node.attrib['Name']: node.text for node in piece.findall('./PointData/DataArray')}
    fluid = np.fromstring(fields['kind'], dtype=int, sep=' ') == 0
    positions = np.fromstring(piece.find('./Points/DataArray').text, sep=' ').reshape(-1, 3)
    area = fluid_area(np.fromstring(fields['mass'], sep=' ')[fluid],
                      np.fromstring(fields['density'], sep=' ')[fluid])
    return positions[fluid, :2] + [7.5, .5], area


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
            lee_reach = common & (7.4 <= x) & (x <= 9.0)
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
    (root/'comparison.json').write_text(json.dumps(dict(crest_x_m=float(crest_x), lee_reach_m=[7.4, 9.0], runs=summaries,
                                                        profiles=metrics), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    compare(parser.parse_args().root)
