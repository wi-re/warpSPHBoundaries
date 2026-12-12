"""Localize the two measured channel trajectories by instantaneous distance from the physical seam."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from compare_channel_pressure import dual_trace, sorted_sites
from compare_channel_work import load_json, write_csv


def bands(x, dx, support, period):
    x = x % period
    distance = np.minimum(x, period-x)
    return {'all': np.ones_like(x, dtype=bool), 'first spacing': distance < dx,
            'rest of support': (distance >= dx) & (distance < support), 'interior': distance >= support}


def rms(values):
    return np.sqrt(np.mean(values**2))


def compare(output, observed, prior, first_step):
    run = load_json(observed/'summary.json')
    dx, support, period = (run[k] for k in ('dx','support','period'))
    dt = float(np.float32(run['initial_dt']))
    order, sites = sorted_sites(np.load(observed/'pressure-sites.npz')['sites'], dx)
    ref_sites, dual = dual_trace(prior, run, run['steps'])
    np.testing.assert_array_equal(sites, ref_sites)
    warp = np.load(observed/'pressure-kicks.npy', mmap_mode='r')
    assert first_step + len(warp) == run['steps']
    with (prior/'pressure-windows.csv').open() as stream:
        windows = [r for r in csv.DictReader(stream) if r['solver'] == 'DualSPHysics']
    results, paired = [], []
    for window in windows:
        first, stop = int(window['first_step']), int(window['stop_step'])
        if first < first_step:
            continue
        key = dict(first_step=first, stop_step=stop, start_s=window['start_s'], stop_s=window['stop_s'])
        by_solver = {}
        for name, block in [('DualSPHysics', dual[first:stop]), ('warpSPH', warp[first-first_step:stop-first_step, order])]:
            fields = block.reshape(stop-first, 8, 25, -1)
            x, p = fields[..., 5], fields[..., 4]
            v = .5*(fields[..., 0]+fields[..., 1])
            a = fields[..., 7] if name == 'warpSPH' else fields[..., 2]+fields[..., 3]
            p_fluct = p - p.mean(axis=2, keepdims=True)
            spacing = np.roll(x, -1, axis=2)-x
            spacing -= period*np.rint(spacing/period)
            by_solver[name] = (x, p_fluct, v, spacing)
            masks = bands(x, dx, support, period)
            assert np.all(sum(masks[b] for b in list(masks)[1:]) == 1)
            for label, mask in masks.items():
                work = (v[mask]*a[mask]).mean()*dt*(stop-first)*1e6
                results.append(dict(**key, region=label, solver=name, samples=int(mask.sum()),
                                    occupancy=mask.mean(), work_uJ_kg=work,
                                    p_fluct_rms_mPa=1e3*rms(p_fluct[mask]), v_rms_mm_s=1e3*rms(v[mask]),
                                    spacing_rms_um=1e6*rms(spacing[mask]-dx)))
                if name == 'DualSPHysics' and label == 'all':
                    np.testing.assert_allclose(work, float(window['pressure_J_kg'])*1e6)
        ref_x, ref_p, ref_v, ref_spacing = by_solver['DualSPHysics']
        _, warp_p, warp_v, warp_spacing = by_solver['warpSPH']
        for label, mask in bands(ref_x, dx, support, period).items():
            paired.append(dict(**key, region=label, samples=int(mask.sum()),
                               p_fluct_difference_rms_mPa=1e3*rms((warp_p-ref_p)[mask]),
                               transverse_difference_rms_mm_s=1e3*rms((warp_v-ref_v)[mask]),
                               spacing_difference_rms_um=1e6*rms((warp_spacing-ref_spacing)[mask])))
    # Preserve both sides of the seam separately at one particle spacing per bin.
    columns = int(round(period / dx))
    times = []
    profiles = []
    for first in range(first_step, len(dual), 64):
        stop = min(first+64, len(dual))
        ref = dual[first:stop]
        trial = warp[first-first_step:stop-first_step, order]
        cells = np.floor((ref[..., 5] % period) / period * columns).astype(int).ravel()
        count = np.bincount(cells, minlength=columns)
        assert np.all(count > 0)
        velocity_error = .5*((trial[..., 0]-ref[..., 0]) + (trial[..., 1]-ref[..., 1]))
        summed = np.bincount(cells, weights=velocity_error.ravel()**2, minlength=columns)
        profiles.append(1e3*np.sqrt(summed/count))
        times.append(first*dt)
    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    mesh = ax.pcolormesh(np.linspace(0, period, columns+1), times+[len(dual)*dt], profiles,
                         norm=LogNorm(vmin=.001, vmax=1.), cmap='viridis', shading='flat')
    for edge in (support, period-support):
        ax.axvline(edge, color='white', linestyle=':', linewidth=1)
    ax.set(xlabel='Streamwise position (m)', ylabel='Time (s)', title='Near-wall transverse velocity difference')
    fig.colorbar(mesh, ax=ax, label='Paired particle RMS (mm/s)', extend='both')
    fig.savefig(output/'transverse-error-by-position.png', dpi=170)
    plt.close(fig)
    write_csv(output/'work-by-distance.csv', results)
    write_csv(output/'paired-by-distance.csv', paired)


def compare_frames(audit, prior):
    """Match all 1,250 fluids by initial lattice site, then follow their persistent IDs."""
    run = load_json(audit/'summary.json')
    dx, support, period = (run[k] for k in ('dx', 'support', 'period'))
    frames = sorted(audit.glob('fluid-*.npz'))
    dual_frames = sorted((prior/'dual/data').glob('PartCsv_*.csv'))
    assert len(frames) == len(dual_frames) == 21
    results = []
    for i, (path, ref) in enumerate(zip(frames, dual_frames, strict=True)):
        with ref.open() as stream:
            particles = [r for r in csv.DictReader(stream, delimiter=';') if int(r['Type']) == 3]
        data = np.array([[float(r[k]) for k in ('Idp', 'Pos.x [m]', 'Pos.z [m]', 'Vel.x [m/s]',
                                                'Vel.z [m/s]', 'Rho [kg/m^3]')] for r in particles])
        data = data[np.argsort(data[:, 0])]
        with np.load(path) as frame:
            if i == 0:
                order, sites = sorted_sites(frame['positions'] + [period/2, run['gap']/2], dx)
                ref_order, ref_sites = sorted_sites(data[:, 1:3], dx)
                np.testing.assert_array_equal(sites, ref_sites)
                ids, ref_ids = frame['ids'], data[:, 0]
            np.testing.assert_array_equal(frame['ids'], ids)
            np.testing.assert_array_equal(data[:, 0], ref_ids)
            assert len(ids) == 1250
            data = data[ref_order]
            difference = frame['velocities'][order] - data[:, 3:5]
            density = frame['densities'][order] - data[:, 5]
            for name, mask in bands(data[:, 1], dx, support, period).items():
                results.append(dict(step=int(path.stem.split('-')[1]), region=name, particles=int(mask.sum()),
                                    streamwise_difference_rms_mm_s=rms(difference[mask, 0])*1e3,
                                    transverse_difference_rms_mm_s=rms(difference[mask, 1])*1e3,
                                    density_difference_rms_kg_m3=rms(density[mask])))
    write_csv(audit/'fluid-by-distance.csv', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('output', 'observed', 'prior'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--first-step', type=int, default=0)
    parser.add_argument('--frames', type=Path, help='Completed audit directory with all-fluid snapshots')
    args = parser.parse_args()
    compare(args.output, args.observed, args.prior, args.first_step)
    if args.frames:
        compare_frames(args.frames, args.prior)
