"""Compare native-precision channel trajectories at the same accepted steps."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from compare_channel_ddt1 import trajectory_metrics
from compare_channel_pressure import sorted_sites
from compare_channel_seams import compare_frames, rms
from compare_channel_work import load_json, write_csv
from compare_dualsphysics_poiseuille import dual_profiles
from plot_poiseuille import startup


def analytic_errors(label, run, time, z, u, w):
    """Particle RMS against the startup solution at the recorded heights and time."""
    assert len(z) == len(u) == len(w) == run['fluid_count']
    exact_u, _, _ = startup(run, time, z)
    return dict(solver=label, time_s=time, streamwise_rms_mm_s=1000*rms(u-exact_u),
                transverse_rms_mm_s=1000*rms(w))


def compare(fp32, fp64, reference):
    directories = {'warpSPH FP32': fp32, 'warpSPH FP64': fp64}
    root = fp64.parent
    rowset = []
    analytic = []
    histories = {}
    configs = []
    initial = []
    fields = ('wall_pressure_work_8_to_10_uJ_kg', 'wall_rms_transverse_mm_s',
              'rms_transverse_mm_s', 'rms_streamwise_error_mm_s')
    with (reference/'dual/RunPARTs.csv').open() as stream:
        steps = np.cumsum([int(row['Steps'].replace(',', '')) for row in csv.DictReader(stream, delimiter=';')
                           if row['Part'].isdigit()])
    assert len(steps) == 21 and steps[0] == 0 and steps[-1] == 7906
    for label, directory in directories.items():
        manifest = load_json(next(directory.rglob('resolvedConfiguration.json')))
        scalar = 'float64' if directory == fp64 else 'float32'
        assert manifest['spec']['precision'] == scalar
        assert manifest['simulationConfig']['dtype'] == 'torch.' + scalar
        run = load_json(directory/'summary.json')
        assert not run['diverged'] and run['steps'] == steps[-1]
        assert run['shifting'] is False and run['contact'] == 'off'
        spec, solver = manifest['spec'].copy(), manifest['solverConfig'].copy()
        for region in solver['regions']:
            region.pop('sdf', None)  # serialized Python function includes precision-dependent tensors
        for key in ('precision', 'exportRoot'):
            del spec[key]
        configs.append((spec, solver))
        with np.load(directory/'fluid-0000.npz') as state:
            assert state['densities'].dtype == np.dtype(scalar)
            positions = state['positions'] + [run['period']/2, run['gap']/2]
            order, cells = sorted_sites(positions, run['dx'])
            initial.append((cells, positions[order]))
        profile = trajectory_metrics(directory)
        rowset.append(dict(solver=label, time_s=profile['time_s'], **{k:profile[k] for k in fields}))
        trajectory = load_json(directory/'trajectory.json')
        for step in steps[1:]:
            with np.load(directory/f'fluid-{step:04d}.npz') as frame:
                z = frame['positions'][:, 1] + run['gap']/2
                u, w = frame['velocities'].T
                analytic.append(analytic_errors(label, run, trajectory[step]['t'], z, u, w))
        histories[label] = [(trajectory[i]['t'], 1000*trajectory[i]['rms_crossflow_wall_band']) for i in steps]
    assert configs[0] == configs[1]
    np.testing.assert_array_equal(initial[0][0], initial[1][0])
    print('Maximum initial fluid coordinate difference (m):', np.abs(initial[1][1]-initial[0][1]).max())

    # Use the measured native pressure force on each accepted kick and its saved velocity fields.
    with (reference/'pressure-windows.csv').open() as stream:
        window, = [r for r in csv.DictReader(stream) if r['solver'] == 'DualSPHysics'
                   and int(r['first_step']) == 6325 and int(r['stop_step']) == steps[-1]]
    history = []
    for t, particles in dual_profiles(reference/'dual'):
        z, u, w = particles.T
        wall = np.minimum(z, run['gap']-z) <= run['support']
        assert len(z) == 1250 and wall.sum() == 200
        history.append((t, 1000*rms(w[wall])))
        if t > 0:
            analytic.append(analytic_errors('DualSPHysics', run, t, z, u, w))
    histories['DualSPHysics'] = history
    rowset.append(dict(solver='DualSPHysics', time_s=t,
                       wall_pressure_work_8_to_10_uJ_kg=1e6*float(window['pressure_J_kg']),
                       wall_rms_transverse_mm_s=history[-1][1], rms_transverse_mm_s=1000*rms(w),
                       rms_streamwise_error_mm_s=1000*rms(u-startup(run, t, z)[0])))
    write_csv(root/'comparison.csv', rowset)
    write_csv(root/'analytic-by-frame.csv', analytic)
    analytic_summary = []
    for endpoint in rowset:
        frames = [row for row in analytic if row['solver'] == endpoint['solver']]
        assert len(frames) == len(steps)-1
        np.testing.assert_allclose(frames[-1]['streamwise_rms_mm_s'], endpoint['rms_streamwise_error_mm_s'])
        np.testing.assert_allclose(frames[-1]['transverse_rms_mm_s'], endpoint['rms_transverse_mm_s'], rtol=1e-6)
        errors = {k: rms(np.array([row[k] for row in frames])) for k in ('streamwise_rms_mm_s', 'transverse_rms_mm_s')}
        analytic_summary.append(dict(solver=endpoint['solver'], frames=len(frames), **errors))
    write_csv(root/'analytic-rms.csv', analytic_summary)
    pooled = []
    for label, directory in directories.items():
        compare_frames(directory, reference)
        with (directory/'fluid-by-distance.csv').open() as stream:
            frames = [r for r in csv.DictReader(stream) if r['region'] == 'all' and int(r['step']) > 0]
        np.testing.assert_array_equal([int(r['step']) for r in frames], steps[1:])
        # Every frame has the same 1,250 fluids. Equal frame weights give a direct space-time RMS.
        paired = {field: rms(np.array([float(r[field]) for r in frames])) for field in
                  ('streamwise_difference_rms_mm_s', 'transverse_difference_rms_mm_s', 'density_difference_rms_kg_m3')}
        pooled.append(dict(solver=label, frames=len(frames), **paired))
    write_csv(root/'paired-velocities-and-density.csv', pooled)
    fig, ax = plt.subplots(figsize=(7, 3.8), layout='constrained')
    for label, history in histories.items():
        t, v = np.asarray(history[1:]).T
        ax.semilogy(t, v, marker='o', markersize=3, label=label)
    ax.set(xlabel='Time (s)', ylabel='Near-wall RMS transverse speed (mm/s)')
    ax.grid(axis='y', alpha=.25)
    ax.legend()
    fig.savefig(root/'transverse-speed.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('fp32', 'fp64', 'reference'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    compare(args.fp32, args.fp64, args.reference)
