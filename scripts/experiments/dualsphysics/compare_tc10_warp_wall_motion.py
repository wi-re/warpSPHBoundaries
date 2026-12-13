"""Check the moving wall consumed by the two force evaluations and compare tank outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np
from analyze_spheric_sloshing import impacts
from compare_tank_containment import crossing_summary
from warpSPHCases.reference import TC10Reference, gaussianSmooth


def read(path):
    return json.loads(path.read_text())


def rotate(points, angles):
    x, z = points.T
    c, s = np.cos(angles), np.sin(angles)
    return np.column_stack((c*x - s*z, s*x + c*z))


def max_norm(vectors):
    return float(np.linalg.norm(vectors, axis=-1).max())


def check_stages(history, mode, dt, roll, forcing=None):
    # Per-stage observation: time, integrated angle and angular rate, wall position,
    # ghost position, both velocities, wall-to-ghost offset, both local coordinates.
    accepted = np.array([row['time_s'] for row in history[1:]])
    stages = [np.array([row[f'motion_stage_{i}'] for row in history[1:]]) for i in (0, 1)]
    start = stages[0][:, 0]
    time_error = float(max(np.abs(start + dt - accepted).max(),
                           np.abs(stages[1][:, 0] + dt/2 - accepted).max()))
    errors = {'wall_position_m': 0., 'ghost_position_m': 0., 'ghost_offset_m': 0.,
              'wall_velocity_m_s': 0., 'ghost_velocity_m_s': 0.}
    for a in stages:
        if mode == 'integrated-carried':
            # Reverse the angular integration of one accepted step to recover
            # the previous orientation without using the wall displacement.
            angle, omega = stages[0][:, 1], stages[0][:, 2]
            alpha = np.deg2rad(np.interp(start-dt/2, forcing[:, 0], forcing[:, 2]))
            prior = np.where(start == 0., angle, angle - dt*(omega - 0.5*dt*alpha))
            velocity = (rotate(a[:, 13:15], angle) - rotate(a[:, 13:15], prior))/dt
        elif mode == 'measured-held':
            angle = np.deg2rad(np.interp(start, *roll.T))
            prior = np.deg2rad(np.interp(np.maximum(0., start-dt), *roll.T))
            velocity = (rotate(a[:, 13:15], angle) - rotate(a[:, 13:15], prior))/dt
        else:
            angle = stages[0][:, 1] if mode == 'held-position' else a[:, 1]
            tangent = rotate(a[:, 13:15], a[:, 1])
            velocity = np.column_stack((-tangent[:, 1], tangent[:, 0])) * a[:, 2:3]
        wall, ghost = rotate(a[:, 13:15], angle), rotate(a[:, 15:17], angle)
        for key, diff in [('wall_position_m', a[:, 3:5] - wall),
                          ('ghost_position_m', a[:, 5:7] - ghost),
                          ('wall_velocity_m_s', a[:, 7:9] - velocity),
                          ('ghost_velocity_m_s', a[:, 9:11] - velocity),
                          ('ghost_offset_m', a[:, 11:13] - (wall-ghost))]:
            errors[key] = max(errors[key], max_norm(diff))
    assert time_error < 2e-12
    for field, residual in errors.items():
        assert residual < (2e-11 if field.endswith('m_s') else 1e-13), (mode, field, residual)
    return dict(observations_per_stage=len(start), max_stage_time_error_s=time_error,
                max_residuals=errors,
                max_wall_displacement_between_stages_m=max_norm(stages[1][:, 3:5]-stages[0][:, 3:5]),
                max_wall_velocity_difference_between_stages_m_s=max_norm(stages[1][:, 7:9]-stages[0][:, 7:9]))


def outcome(history, reference):
    t, p, g, n = np.array([[h[key] for h in history] for key in
                            ('time_s', 'gauge93_pa', 'min_clearance_m', 'outside_count')])
    grid, smooth = gaussianSmooth(t, p, reference.sigma)
    rows = impacts(reference, reference.impactTimes[reference.impactTimes+reference.window <= t[-1]],
                   t, p, grid, smooth)
    return dict(**crossing_summary(t, g, n, .016), filtered_peaks_kpa=[r['filtered_peak_pa']/1000 for r in rows],
                end_time_s=float(t[-1]), end_signed_clearance_m=float(g[-1]))


def compare(folder, original, rollfile, reference_dir):
    reference = TC10Reference(reference_dir)
    roll = np.loadtxt(rollfile)
    original_meta = read(original/'summary.json')
    original_history = read(original/'trajectory.json')
    meta = read(folder/'warp-baseline'/'summary.json')
    short = read(folder/'warp-baseline'/'trajectory.json')
    # The short observed baseline adds a final extra frame at its stop time.
    for row, other in zip(short[:-1], original_history):
        for key in ('time_s', 'theta_rad', 'min_clearance_m', 'outside_count', 'gauge93_pa', 'tracked_x_m'):
            assert row[key] == other[key], (key, row[key], other[key])
    out = dict(baseline=outcome(original_history, reference), stage_observations={})
    out['stage_observations']['baseline'] = check_stages(short, 'baseline', meta['dt_s'], roll)
    dt = meta['dt_s']
    spec = read(original/'caseSpec.json')
    forcing = np.loadtxt(spec['params']['rollDataFile'], skiprows=1, usecols=(0, 2, 4))
    np.testing.assert_array_equal(forcing[:, :2], roll)
    for mode in ('held-position', 'integrated-carried', 'measured-held'):
        directory = folder/f'warp-{mode}'
        history = read(directory/'trajectory.json')
        meta = read(directory/'summary.json')
        assert not meta['diverged'] and meta['end_time_s'] >= 7.2 and meta['precision'] == 'float64'
        assert meta['steps'] == original_meta['steps'] and meta['initial_sha256'] == original_meta['initial_sha256']
        out['stage_observations'][mode] = check_stages(history, mode, dt, roll, forcing)
        out[mode] = outcome(history, reference)
        t = np.array([h['time_s'] for h in history])
        angle = np.array([h['theta_rad'] for h in history])
        expected = (np.deg2rad(np.interp(t,*roll.T)) if mode=='measured-held' else
                    np.array([h['theta_rad'] for h in original_history]))
        out[mode]['max_accepted_angle_error_rad'] = float(np.max(abs(angle-expected)))
        assert out[mode]['max_accepted_angle_error_rad'] < 1e-13
        with np.load(directory/'endpoint.npz') as f:
            assert len(np.unique(f['native_id']))==meta['fluid_count']==5175
            xpos, zpos = f['x'], f['z']
            gap = np.minimum.reduce((.45-np.abs(xpos),zpos,.508-zpos))
            assert int((gap<0).sum())==out[mode]['last_outside']
            assert gap.min()==out[mode]['end_signed_clearance_m']
    held = read(folder/'warp-held-position'/'trajectory.json')
    bridge = read(folder/'warp-integrated-carried'/'trajectory.json')
    geometry = []
    for i in (0, 1):
        fields = f'motion_stage_{i}'
        first, second = (np.array([r[fields] for r in h[1:]]) for h in (held, bridge))
        geometry.append(max(max_norm(first[:, 3:5]-second[:, 3:5]),
                            max_norm(first[:, 5:7]-second[:, 5:7]),
                            max_norm(first[:, 11:13]-second[:, 11:13])))
    pose_delta = np.array([r['theta_rad'] for r in held])-np.array([r['theta_rad'] for r in bridge])
    assert max(geometry) == 0. and not pose_delta.any()
    # This independent check uses the wall positions actually seen on consecutive
    # steps. The first loaded state is from the original solver, so the first
    # newly committed displacement is available on the second observed step.
    probe = read(folder/'warp-bridge-stepwise'/'trajectory.json')[1:]
    predictor, corrector = (np.array([r[f'motion_stage_{i}'] for r in probe]) for i in (0, 1))
    np.testing.assert_allclose(np.diff(predictor[:, 0]), dt, atol=1e-15, rtol=0.)
    measured_velocity = np.diff(predictor[:, 3:5], axis=0)/dt
    err = max(max_norm(measured_velocity - values[1:, 7:9]) for values in (predictor, corrector))
    assert err < 1e-12, err
    out['velocity_control'] = dict(
        max_accepted_pose_difference_rad=float(np.max(abs(pose_delta))),
        max_stage_geometry_difference_m=geometry,
        consecutive_steps_compared=len(measured_velocity),
        max_velocity_error_from_observed_position_difference_m_s=err)
    replay = []
    for mode in ('baseline','held-position'):
        directory = folder/f'warp-replay-{mode}'
        assert read(directory/'summary.json')['steps']==1
        h = read(directory/'trajectory.json')
        out['stage_observations']['common_state_'+mode] = check_stages(h,mode,dt,roll)
        with np.load(directory/'endpoint.npz') as f:
            replay.append((h[-1],f['native_id'].copy(),f['velocity_m_s'].copy()))
    first, second = replay
    np.testing.assert_array_equal(first[1],second[1])
    np.testing.assert_array_equal(first[0]['motion_stage_0'],second[0]['motion_stage_0'])
    s1, h1 = (np.asarray(v[0]['motion_stage_1']) for v in replay)
    np.testing.assert_array_equal(s1[7:11],h1[7:11])
    acceleration = (second[2]-first[2])/dt
    magnitudes = np.linalg.norm(acceleration,axis=1)
    out['common_state'] = dict(t_start_s=first[0]['motion_stage_0'][0], dt_s=dt,
        observed_corrector_wall_position_change_m=float(np.linalg.norm(h1[3:5]-s1[3:5])),
        observed_corrector_wall_velocity_change_m_s=float(np.linalg.norm(h1[7:9]-s1[7:9])),
        velocity_increment_over_dt_component_rms_m_s2=float(np.sqrt(np.mean(acceleration**2))),
        velocity_increment_over_dt_max_norm_m_s2=float(np.max(magnitudes)),
        maximum_particle_id=int(first[1][magnitudes.argmax()]))
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('folder','original','roll','reference'):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    print(json.dumps(compare(args.folder,args.original,args.roll,args.reference),indent=2, allow_nan=False))
