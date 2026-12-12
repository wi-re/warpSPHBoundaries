"""Audit DualSPHysics rest balance and compare the English wedge and Ferrand pipe."""

import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
from PIL import Image


def eos(rho, rho0, b, gamma):
    return b*((rho/rho0)**gamma-1)


def hydrostatic_pressure(z, level, g, rho0, b, gamma):
    """Evaluate the Maple-verified barotropic hydrostat on the observed heights."""
    heights, index = np.unique(z, return_inverse=True)
    with mp.workdps(35):
        surface, gravity, rest, bulk, exponent = map(mp.mpf, (level, g, rho0, b, gamma))
        coefficient = (exponent-1)*rest*gravity/(bulk*exponent)
        power = exponent/(exponent-1)
        pressure = [bulk*(mp.power(1+coefficient*(surface-mp.mpf(float(height))), power)-1)
                    for height in heights]
    return np.asarray(pressure, dtype=float)[index]


def constants(run):
    xml = ET.parse(run.parent/'Case.xml').getroot().find('execution/constants')
    keys = ('dp', 'rhop0', 'massfluid', 'b', 'gamma')
    return {key: float(xml.find(key).get('value')) for key in keys}


def read_frame(run, index):
    frame = np.loadtxt(run/'data'/f'PartCsv_{index:04d}.csv', delimiter=';',
                       usecols=(0, 2, 3, 4, 6, 7, 8), skiprows=1)
    rows = frame[frame[:, -1] == 3, :-1]
    return rows[np.argsort(rows[:, 2])]


def summarize(run, case):
    with (run/'RunPARTs.csv').open(newline='') as stream:
        frames = [row for row in csv.DictReader(stream, delimiter=';') if row['Part'].isdigit()]
    assert 'Finished execution (code=0)' in (run/'Run.out').read_text()
    props = constants(run)
    dp, rho0, mass, b, gamma = (props[k] for k in ('dp', 'rhop0', 'massfluid', 'b', 'gamma'))
    has_side_walls, is_pipe = case.startswith('english-'), case == 'ferrand-pipe'
    level = .5 if has_side_walls else 1.
    g = 9.81
    initial = read_frame(run, 0)
    comparisons = []
    for frame in frames:
        index = int(frame['Part'])
        time = float(frame['TimeStep [s]'])
        particles = read_frame(run, index)
        np.testing.assert_array_equal(particles[:, 2], initial[:, 2])
        x, z, _, vx, vz, rho = particles.T
        pressure = eos(rho, rho0, b, gamma)
        speed_sq = vx*vx + vz*vz
        if is_pipe:
            exact = np.full_like(rho, 25.)
            gap = np.minimum(z, .21-z)
        else:
            endpoint = frame is frames[0] or frame is frames[-1]
            exact = hydrostatic_pressure(z, level, g, rho0, b, gamma) if endpoint else None
            if has_side_walls:
                wedge_h = 0. if case == 'english-flat-archive' else .24
                slope = .24/.2773 if case == 'english-wedge-archive' else 1.
                bed = np.maximum(wedge_h-slope*np.abs(x), 0)
                bed_distance = np.where(bed > 0, (z-bed)/np.sqrt(1+slope**2), z)
                gap = np.minimum(bed_distance, 1.2-np.abs(x))
            else:
                gap = z
        stats = dict(time_s=time, fluid_count=len(rho), fill_per_span_m2=(mass/rho).sum(),
                     kinetic_energy=.5*mass*speed_sq.sum(), rms_speed_m_s=np.sqrt(speed_sq.mean()),
                     peak_speed_m_s=np.sqrt(speed_sq.max()), final_vertical_displacement_dp=np.max(abs(z-initial[:, 1]))/dp,
                     rms_pressure_error_pa=np.sqrt(np.mean((pressure-exact)**2)) if exact is not None else None,
                     min_clearance_m=float(gap.min()), count_outside=int(np.count_nonzero(gap < 0)))
        if has_side_walls:
            margin = 2*dp
            bulk = (z > margin) & (z < level-margin) & (np.abs(x) < 1.2-margin)
            stats['bulk_linear_hydrostatic_rms_over_head'] = None
            if exact is not None:
                with mp.workdps(35):
                    head = mp.mpf(rho0)*mp.mpf(g)
                    linear = np.asarray([head*(mp.mpf(level)-mp.mpf(float(height))) for height in z[bulk]], dtype=float)
                stats['bulk_linear_hydrostatic_rms_over_head'] = np.sqrt(
                    np.mean(((pressure[bulk]-linear)/(rho0*g*level))**2))
        comparisons.append(stats)
        if is_pipe and index == 1:
            assert int(frame['Steps']) == 1, 'Pipe first output must follow the first kick'
            first_kick_peak_accel = float(np.sqrt(speed_sq.max())/time)
    plot_pressure = (z, pressure, exact)
    checks = dict(initial_frames=comparisons[0], final=comparisons[-1],
                  first_kick_peak_accel_m_s2=first_kick_peak_accel if is_pipe else None,
                  peak_speed_m_s=max(c['peak_speed_m_s'] for c in comparisons),
                  peak_kinetic_energy=max(c['kinetic_energy'] for c in comparisons),
                  tail_mean_kinetic_energy=float(np.mean([c['kinetic_energy'] for c in comparisons
                                                         if c['time_s'] > .75*comparisons[-1]['time_s']])),
                  max_count_outside=max(c['count_outside'] for c in comparisons),
                  minimum_clearance_m=min(c['min_clearance_m'] for c in comparisons),
                  fill_change_percent=100*(comparisons[-1]['fill_per_span_m2']/comparisons[0]['fill_per_span_m2']-1))
    return props, checks, comparisons, plot_pressure


def published_wedge(path, dp):
    """Read the visible red mDBC marks in English et al. Fig. 4(b,d)."""
    matrix = np.asarray(Image.open(path).convert('RGB'), dtype=np.int16)
    if matrix.shape[:2] != (1400, 1054):
        raise ValueError('Expected page 6 rasterized at height 1400 px')
    top, bottom = (469, 685) if dp == .02 else (765, 981)
    left, right = (597, 899)
    window = matrix[top:bottom+1, left:right+1]
    red = (window[:, :, 0]-window[:, :, 1] > 75) & (window[:, :, 0]-window[:, :, 2] > 75)
    y, x = np.nonzero(red)
    return x/(right-left), 1-y/(bottom-top)


def published_wedge_energy(path, dp):
    """Read the end of the red mDBC kinetic-energy curve in English et al. Fig. 5."""
    matrix = np.asarray(Image.open(path).convert('RGB'), dtype=np.int16)
    if matrix.shape[:2] != (1400, 1054):
        raise ValueError('Expected page 7 rasterized at height 1400 px')
    right = 292 if dp == .02 else 498
    window = matrix[134:416, right:right+1]
    red = (window[:, :, 0]-window[:, :, 1] > 70) & (window[:, :, 0]-window[:, :, 2] > 70)
    y, _ = np.nonzero(red)
    if not len(y):
        raise ValueError('No visible mDBC energy curve at 4 s')
    # The y-axis is logarithmic, with 74.4 pixels per decade.
    return float(np.median(10**(-y/74.4)))


def compare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = {}
    fig, (ax, time_ax) = plt.subplots(1, 2, figsize=(10, 4.1), layout='constrained')
    for run in args.runs:
        label = run.parent.name
        props, summary, history, (z, pressure, expected) = summarize(run, args.case)
        summaries[label] = summary
        with (args.output/f'{label}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=history[0])
            writer.writeheader()
            writer.writerows(history)
        if args.case.startswith('english-'):
            hydro_head = props['rhop0']*9.81*.5
            p, height, exact = pressure/hydro_head, z/.5, expected/hydro_head
            if args.english_page and args.case == 'english-wedge' and label.startswith('mdbc'):
                paper_p, paper_z = published_wedge(args.english_page, props['dp'])
                ax.scatter(paper_p, paper_z, s=1.8, alpha=.35, label=f'Fig. 4, {1000*props["dp"]:.0f} mm')
                summary['published_fig4_visible_normalized_rms_offset_from_linear'] = float(np.sqrt(
                    np.mean((paper_p+paper_z-1)**2)))
                if args.english_energy:
                    summary['published_fig5_t4_visible_kinetic_energy_j'] = published_wedge_energy(
                        args.english_energy, props['dp'])
            ax.set(xlabel='Pressure / (ρ₀gH)', ylabel='z / H')
        else:
            p, height, exact = pressure, z, expected
            ax.set(xlabel='Pressure (Pa)', ylabel='Height above floor (m)')
        ax.scatter(p, height, s=2, alpha=.45, label=label)
        order = np.argsort(height)
        ax.plot(exact[order], height[order], color='0.19', lw=.6,
                label='Physical equilibrium' if run == args.runs[0] else None)
        time_ax.plot([r['time_s'] for r in history], [r['kinetic_energy'] for r in history], label=label)
    time_ax.set(xlabel='Time (s)', ylabel='Fluid kinetic energy (J per m span)', yscale='log')
    for axis in (ax, time_ax):
        axis.legend(frameon=False)
        axis.grid(alpha=.2)
    fig.savefig(args.output/'rest-balance.png', dpi=170)
    plt.close(fig)
    (args.output/'comparison.json').write_text(json.dumps(summaries, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('ferrand-pipe', 'periodic-hydrostatic', 'english-wedge',
                                         'english-wedge-archive', 'english-flat-archive'))
    parser.add_argument('output', type=Path)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--english-page', type=Path, help='English et al. PDF page 6 at height 1400 px')
    parser.add_argument('--english-energy', type=Path, help='English et al. PDF page 7 at height 1400 px')
    compare(parser.parse_args())
