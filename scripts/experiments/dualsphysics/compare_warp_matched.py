"""Compare stock DualSPHysics and both Warp branches on matched benchmark inputs."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import BadZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from compare_rotating_flows import A, B, couette_exact, modes, summarize_green, summarize_periodic
from compare_weir import (DAL_CALIBRATION, DAL_GAUGES, DAL_PIXELS, G, LAB, crossing,
                         triangular_profiles)
from warpSPHCases.dualsphysics import frames, save_csv
from warpSPHCases.flume import top_surface


def read_json(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def snapshots(root):
    for path in sorted(root.glob('part-*.npz')):
        try:
            with np.load(path) as data:
                time, fields = float(data['time']), data['fields']
        except (BadZipFile, EOFError, OSError, KeyError):
            # A still-running benchmark can be writing its last snapshot.
            if path != max(root.glob('part-*.npz')):
                raise
            break
        if not np.isfinite(fields).all():
            break
        yield time, fields.T


def rotating(root, spec):
    case = spec['case']
    dp = spec['spacing_m']
    spectrum = modes(35) if case == 'couette' else None
    rows = []
    for time, (x, z, u, w, rho, ids) in snapshots(root):
        if case == 'green':
            values = summarize_green(x, z, u, w, rho, dp, spec['sound_speed_m_s'])
        elif case == 'periodic':
            values = summarize_periodic(x, z, u, w, rho, time, spec)
        else:
            r = np.hypot(x, z)
            distance = np.minimum(r - A, B - r)
            inside = distance >= 0.
            radial = (x*u + z*w) / r
            tangent = (-z*u + x*w) / r
            exact = couette_exact(r[inside], time, spectrum)
            values = dict(tangential_mae_m_s=float(np.mean(np.abs(tangent[inside] - exact))),
                          rms_radial_m_s=float(np.sqrt(np.mean(radial**2))),
                          max_abs_radial_m_s=float(np.max(np.abs(radial))),
                          particles_outside=int(np.count_nonzero(~inside)),
                          maximum_penetration_m=float(max(0., -distance.min())))
        rows.append(dict(time_s=time, fluid_particles=len(ids), **values))
    return rows


def stock_snapshots(root):
    for time, particles, _ in frames(root):
        yield time, particles[:, [0, 1, 3, 4, 5, 2]].T


def weir(states, spec, profiles):
    dp = spec['spacing_m']
    bed_x, bed_z = np.asarray(spec['bed']).T
    stations = np.asarray(spec['gauges'])
    gauge_bed = np.interp(stations, bed_x, bed_z)
    targets = iter(sorted(profiles))
    target = next(targets, None)
    rows, profile_rows = [], []
    for time, (x, z, u, w, rho, ids) in states:
        inside = (x >= 0.) & (x < spec['length'])
        clearance = z[inside] - np.interp(x[inside], bed_x, bed_z)
        elevation = np.fmax(top_surface(x, z, stations, dp, dp/2), gauge_bed)
        row = dict(time_s=time, fluid_particles=len(ids), farthest_x_m=float(x.max()),
                   bed_below_one_spacing=int((clearance < -dp).sum()),
                   minimum_bed_clearance_m=float(clearance.min()),
                   beyond_left=int(np.sum(x < 0.)), beyond_right=int(np.sum(x >= spec['length'])),
                   density_min_kg_m3=float(rho.min()), density_max_kg_m3=float(rho.max()),
                   in_flume_area_m2=float(1000*dp**2*np.sum(1/rho[inside])))
        row.update({f'P{i+1}_m': value for i, value in enumerate(elevation)})
        rows.append(row)
        while target is not None and time >= target - 1e-10:
            lab_x, lab_stage = profiles[target].T
            bed = np.interp(lab_x, bed_x, bed_z)
            simulated = np.fmax(top_surface(x, z, lab_x, dp, dp/2), bed)
            fixed_width = np.fmax(top_surface(x, z, lab_x, .02, dp/2), bed)
            error = simulated - lab_stage
            profile_rows.append(dict(target_s=target, frame_s=time,
                mae_m=float(np.mean(np.abs(error))), rmse_m=float(np.sqrt(np.mean(error**2))),
                common_window_mae_m=float(np.mean(np.abs(fixed_width - lab_stage))),
                common_window_surface_m=fixed_width.tolist()))
            target = next(targets, None)
    return rows, profile_rows


def gauge_statistics(rows, native, spec):
    time = values(rows, 'time_s')
    native_time = values(native, 'time_s')
    dp, depth = spec['spacing_m'], spec['depth']
    scale = np.sqrt(depth/G)
    summary = []
    for i, station in enumerate(spec['gauges']):
        field = f'P{i+1}_m'
        wave = values(rows, field)
        lab_t, lab_z = np.asarray(LAB[i]).T
        lab_t, lab_z = lab_t * scale, lab_z * depth
        use = (time >= lab_t[0]) & (time <= lab_t[-1])
        error = wave[use] - np.interp(time[use], lab_t, lab_z)
        common = (time >= native_time[0]) & (time <= native_time[-1])
        native_error = wave[common] - np.interp(time[common], native_time, values(native, field))
        result = dict(gauge=f'P{i+1}', x_m=station,
                      lab_mae_m=float(np.mean(np.abs(error))) if error.size else None,
                      native_mae_m=float(np.mean(np.abs(native_error))), peak_m=float(wave.max()))
        if i == 5:
            x, z = np.asarray(spec['bed']).T
            result['crest_wetting_5mm_s'] = crossing(time, wave, 0., np.interp(station, x, z) + .005)
        if i in DAL_GAUGES and dp in DAL_PIXELS:
            panel = DAL_GAUGES.index(i)
            left, right, bottom, top = DAL_CALIBRATION[panel]
            px, py = np.asarray(DAL_PIXELS[dp][panel]).T
            published_t = 60 * scale * (px-left) / (right-left)
            published_z = depth * (bottom-py) / (bottom-top)
            shared = (published_t >= time[0]) & (published_t <= time[-1])
            if np.any(shared):
                result['published_dual_mae_m'] = float(np.mean(np.abs(
                    np.interp(published_t[shared], time, wave) - published_z[shared])))
        summary.append(result)
    return summary


def values(rows, field):
    return np.asarray([float(row[field]) for row in rows])


def plot(output, spec, histories, fields):
    figure, axes = plt.subplots(len(fields), 1, figsize=(8.2, 2.6*len(fields)), sharex=True, layout='constrained')
    for axis, (field, units) in zip(np.atleast_1d(axes), fields, strict=True):
        for label, rows in histories.items():
            axis.plot(values(rows, 'time_s'), values(rows, field), label=label, lw=1.1)
        if field.startswith('P') and field.endswith('_m'):
            depth = spec['depth']
            lab_t, lab_z = np.asarray(LAB[int(field[1]) - 1]).T
            axis.plot(lab_t * np.sqrt(depth/G), lab_z * depth, '.:', color='.35', ms=3, label='Lab')
        if spec['case'] == 'periodic' and field == 'kinetic_energy_per_span_J_m':
            time = values(histories['Stock DualSPHysics'], 'time_s')
            exact = spec['length_m']**2/4 * np.exp(-4*spec['kinematic_viscosity_m2_s']*time)
            axis.plot(time, exact, ':', color='.35', label='Analytic')
        axis.grid(alpha=.2)
        axis.set_ylabel(units)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    np.atleast_1d(axes)[-1].set_xlabel('Time (s)')
    figure.savefig(output / 'comparison.png', dpi=150)
    plt.close(figure)


def compare(output, native, variants, native_control, cantero_reference):
    spec = read_json(native / 'spec.json')
    case = spec['case']
    hydraulic = case in ('triangular', 'cantero')
    profiles = triangular_profiles(spec) if case == 'triangular' else (
        {float(t): np.asarray(arr)[:, :2] for t, arr in read_json(cantero_reference)['profiles'].items()}
        if case == 'cantero' else {})
    output.mkdir(parents=True, exist_ok=True)
    history = {'Stock DualSPHysics': csv_rows(native / ('gauges.csv' if case == 'triangular' else
                                                      'flow-history.csv' if hydraulic else 'accuracy-history.csv'))}
    report = {}
    control_profiles = {}
    if native_control:
        if hydraulic:
            rows, profile_rows = weir(stock_snapshots(native_control), spec, profiles)
            control_profiles = {row['target_s']: row for row in profile_rows}
            report['Stock DualSPHysics control'] = dict(final=rows[-1], profiles=profile_rows,
                deepest_bed_clearance_m=min(row['minimum_bed_clearance_m'] for row in rows))
            if case == 'triangular':
                report['Stock DualSPHysics control']['gauges'] = gauge_statistics(rows, history['Stock DualSPHysics'], spec)
            save_csv(output / 'native-control-history.csv', rows)
        else:
            rows = csv_rows(native_control / 'accuracy-history.csv')
        history['Stock DualSPHysics control'] = rows
    for root in variants:
        identity = root.name
        if hydraulic:
            rows, profile_rows = weir(snapshots(root), spec, profiles)
        else:
            rows = rotating(root, spec)
        if not rows:
            continue
        history[identity] = rows
        save_csv(output / f'{identity}-history.csv', rows)
        summary = dict(final=rows[-1], requested_end_s=spec['duration_s'],
                       run_status=read_json(root / 'summary.json') if (root / 'summary.json').exists() else None)
        if hydraulic:
            for row in profile_rows:
                matched = control_profiles.get(row['target_s'])
                if matched:
                    difference = np.asarray(row['common_window_surface_m']) - matched['common_window_surface_m']
                    row['native_mdbc_profile_mae_m'] = float(np.mean(np.abs(difference)))
            summary.update(profiles=profile_rows,
                           deepest_bed_clearance_m=min(row['minimum_bed_clearance_m'] for row in rows),
                           most_below_bed_one_spacing=max(row['bed_below_one_spacing'] for row in rows))
            if case == 'triangular':
                summary['gauges'] = gauge_statistics(rows, history['Stock DualSPHysics'], spec)
                if native_control:
                    pairs = gauge_statistics(rows, history['Stock DualSPHysics control'], spec)
                    summary['native_mdbc_gauge_mae_m'] = [entry['native_mae_m'] for entry in pairs]
        elif case == 'periodic':
            fit = [row for row in rows if row['time_s'] >= .25]
            if len(fit) >= 3:
                slope, _ = np.polyfit(values(fit, 'time_s'), np.log(values(fit, 'kinetic_energy_per_span_J_m')), 1)
                summary['fitted_kinematic_viscosity_m2_s'] = float(-slope/4)
        else:
            summary.update(deepest_penetration_m=max(row['maximum_penetration_m'] for row in rows),
                           most_outside=max(row['particles_outside'] for row in rows))
        report[identity] = summary
    fields = {
        'triangular': [('P1_m', 'P1 stage (m)'), ('P4_m', 'P4 stage (m)'), ('P6_m', 'Crest stage (m)')],
        'cantero': [('in_flume_area_m2', 'Fluid area in flume (m²)'), ('minimum_bed_clearance_m', 'Bed clearance (m)')],
        'couette': [('tangential_mae_m_s', 'Tangential MAE (m/s)'), ('rms_radial_m_s', 'Radial RMS (m/s)')],
        'green': [('wall_velocity_mae_m_s', 'Wall-band velocity MAE (m/s)'),
                  ('bulk_velocity_mae_m_s', 'Bulk velocity MAE (m/s)')],
        'periodic': [('velocity_mae_m_s', 'Velocity MAE (m/s)'), ('kinetic_energy_per_span_J_m', 'Kinetic energy (J/m)')],
    }
    shared_end = min(values(rows, 'time_s')[-1] for rows in history.values())
    (output / 'common-time.json').write_text(json.dumps({
        'time_s': shared_end, 'series': {
            label: {field: float(np.interp(shared_end, values(rows, 'time_s'), values(rows, field)))
                    for field, _ in fields[case]} for label, rows in history.items()
        },
    }, indent=2) + '\n')
    (output / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    plot(output, spec, history, fields[case])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('native', type=Path)
    parser.add_argument('variants', nargs='+', type=Path)
    parser.add_argument('--native-control', type=Path)
    parser.add_argument('--cantero-reference', type=Path,
                        default=Path('results/dual-case-survey/weir/cantero-reference.json'))
    args = parser.parse_args()
    compare(args.output, args.native, args.variants, args.native_control, args.cantero_reference)
