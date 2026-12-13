"""Measure the rolling-tank ablations from the shared 3.1 s checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from compare_tc10_warp_wall_motion import max_norm, rotate
from render_tc10_wall_videos import distances, nearest


ARMS = {
    'control': 'Unchanged alternative',
    'wall-density': 'Predicted wall density',
    'wall-position': 'Held wall positions',
    'wall-velocity': 'Carried wall velocities',
    'fluid-density': 'Padé fluid update',
    'refit-floor': 'Refitted, floored',
    'predicted-unfloored': 'Predicted, unfloored',
}
SHORT_WINDOW = (3.5, 3.7)


def load(path):
    return json.loads(path.read_text())


def check_stages(rows, arm, roll, dt):
    """Check the motion seen by the force kernels independently of placement."""
    slopes = np.diff(np.deg2rad(roll[:, 1])) / np.diff(roll[:, 0])
    accepted = np.array([r['time_s'] for r in rows[1:]])
    errors = []
    for stage in (0, 1):
        data = np.array([r[f'motion_stage_{stage}'] for r in rows[1:]])
        t = data[:, 0]
        start = t if stage == 0 else t - dt/2
        now = np.deg2rad(np.interp(t, *roll.T))
        angle = np.deg2rad(np.interp(start, *roll.T)) if arm == 'wall-position' else now
        wall = rotate(data[:,13:15], angle)
        ghost = rotate(data[:,15:17], angle)
        if arm == 'wall-velocity':
            last = np.deg2rad(np.interp(start - dt, *roll.T))
            current = np.deg2rad(np.interp(start, *roll.T))
            vel = (rotate(data[:,13:15], current) - rotate(data[:,13:15], last)) / dt
        else:
            vwall = rotate(data[:,13:15], now)
            i = (roll[:,0].searchsorted(t, side='right') - 1).clip(0, len(slopes)-1)
            vel = slopes[i,None] * np.column_stack((-vwall[:,1], vwall[:,0]))
        e = dict(clock_s=np.max(abs(t + dt*(1-stage/2) - accepted)),
                 geometry_m=max(max_norm(data[:,3:5]-wall), max_norm(data[:,5:7]-ghost),
                                max_norm(data[:,11:13]-(wall-ghost))),
                 velocity_m_s=max(max_norm(data[:,7:9]-vel), max_norm(data[:,9:11]-vel)),
                 force_input_density_residual=np.max(data[:,18]))
        if max(e.values()) > 1e-9:
            raise ValueError(f'{arm} stage {stage} mismatch: {e}')
        e['max_wall_density_change_kg_m3'] = np.max(data[:,17])
        errors.append(e)
    refitted = errors[1]['max_wall_density_change_kg_m3'] > 0
    fluid = np.array([r['integration_errors'] for r in rows[1:]]).max(axis=0)
    if refitted != (arm not in ('wall-density','predicted-unfloored')) or np.any(fluid[:3] > 1e-9):
        raise ValueError(f'{arm}: unexpected wall reconstruction or predictor')
    if (fluid[-1] > 1e-9) != (arm == 'fluid-density'):
        raise ValueError(f'{arm}: unexpected fluid density update')
    return dict(stages=errors, max_additive_fluid_residual_kg_m3=fluid[-1])


def score(path, reference, root, checkpoint):
    arm = path.name
    rows = load(path/'trajectory.json')
    meta = load(path/'summary.json')
    if meta['diverged'] or meta['stop_reason'] or Path(meta['resumed_from']).resolve() != checkpoint.resolve():
        raise ValueError(f'Failed restart: {arm}')
    ref_times = np.array([r['time_s'] for r in reference])
    roll = np.loadtxt(root/'dual-cpu-fixed80us/TC10_Roll.dat')
    checks = check_stages(rows, arm, roll, meta['dt_s'])
    counts, depths, min_gaps, all_counts, speeds, times = [], [], [], [], [], []
    comparisons = []
    window_ids = set()
    with h5py.File(path/'fluid-centres.h5') as f, h5py.File(root/'substep-alternative/run/fluid-centres.h5') as archived:
        ids = f['native_ids'][:]
        for i, row in enumerate(rows):
            g = f[str(i)]
            t = g.attrs['time_s']
            p, v, uid = g['tank_position'][:], g['world_velocity'][:], g['uid'][:]
            if t != row['time_s'] or len(p) != 5175 or not np.isfinite(v).all():
                raise ValueError(f'{arm}, invalid frame at {t}')
            gap = distances(p).min(axis=1)
            right = (p[:,0] > .45) & (p[:,1] >= 0) & (p[:,1] <= .508)
            if SHORT_WINDOW[0]-1e-8 <= t <= SHORT_WINDOW[1]+1e-8:
                window_ids.update(ids[uid[right]].tolist())
            speed = np.linalg.norm(v, axis=1).max()
            if abs(speed-row['maxVelocity']) > 1e-9 or abs(gap.min()-row['min_clearance_m']) > 1e-10:
                raise ValueError(f'{arm}, velocity or clearance differs from observer')
            if i == 0:
                initial = hashlib.sha256(p.tobytes()+v.tobytes()+uid.tobytes()).hexdigest()
            if arm == 'control':
                j = nearest(ref_times,t)
                old = archived[str(j)]
                if abs(ref_times[j]-t) <= 1e-8:
                    diff = p[np.argsort(uid)]-old['tank_position'][:][np.argsort(old['uid'][:])]
                    comparisons.append(float(np.sqrt(np.mean(np.sum(diff**2,axis=1)))))
                elif i == len(rows)-1:
                    comparisons.append(None)  # extra final step after the last common 2 ms output
                else:
                    raise ValueError('Archived replay clock differs')
            times.append(t)
            counts.append(right.sum())
            depths.append(np.max(p[right,0]-.45,initial=0))
            min_gaps.append(gap.min())
            all_counts.append((gap<0).sum())
            speeds.append(speed)
    t,c,d,g,n,speed = map(np.array,(times,counts,depths,min_gaps,all_counts,speeds))
    mask = (t >= SHORT_WINDOW[0]-1e-8) & (t <= SHORT_WINDOW[1]+1e-8)
    passed = np.flatnonzero(g < -.016)
    metrics = dict(steps=meta['steps'], initial_particles_sha256=initial, start_s=t[0], end_s=t[-1],
                   right_wall_3p5_to_3p7=dict(distinct_centres=len(window_ids), peak_simultaneous=int(c[mask].max()),
                       peak_depth_mm=1000*d[mask].max(), particle_seconds=np.trapezoid(c[mask],t[mask])),
                   full_window=dict(max_right_depth_mm=1000*d.max(), max_outside_any_face_mm=1000*max(0., -g.min()),
                       first_beyond_support_s=t[passed[0]] if len(passed) else None,
                       peak_outside=int(n.max()), end_outside=int(n[-1]), max_speed_m_s=speed.max()),
                   stage_checks=checks)
    if comparisons:
        metrics['position_rms_vs_uninterrupted_m'] = {
            str(v):comparisons[nearest(t,v)] for v in (3.1,3.5,3.7,4.3)}
    return metrics


def pressure_at_impact(out):
    """Compare one real force evaluation with exactly the same entering fluid state."""
    names = ('control','refit-floor','predicted-unfloored','wall-density')
    result = {}
    first_predictor, midpoint = None, None
    for name in names:
        with h5py.File(out/f'impact-{name}/stages.h5') as f:
            predictor = {k:v[:] for k,v in f['0'].items() if k != 'angle'}
            if first_predictor is None:
                first_predictor = predictor
            elif any(not np.array_equal(first_predictor[k],v) for k,v in predictor.items()):
                raise ValueError('Unequal predictor states or forces in the one-step comparison')
            mid = f['1']
            kinds = mid['kind'][:]
            fluid, wall = kinds==0, kinds==1
            v = mid['velocity'][:]
            x = mid['position'][:]
            rho = mid['density'][:]
            theta = float(mid['angle'][()])
            xz = rotate(x, -np.full(len(x),theta))
            # Interior right-wall fluid, within one 16 mm support, excluding the corners.
            zone = fluid & (xz[:,0] >= .434) & (xz[:,0] <= .45) & (xz[:,1] > .016) & (xz[:,1] < .492)
            face = wall & (xz[:,0] >= .45 - 1e-8) & (xz[:,1] > .016) & (xz[:,1] < .492)
            right_pressure = mid['pressure'][:][face]
            acc = (mid['wall_acceleration'][:] @ np.array([np.cos(theta),np.sin(theta)]))[zone]
            if midpoint is None:
                midpoint = x,v,rho[fluid],acc
            elif any(not np.array_equal(l,r) for l,r in zip(midpoint[:3],(x,v,rho[fluid]),strict=True)):
                raise ValueError('Unequal entering midpoint geometry, velocities or fluid density')
            k = np.argmax(abs(acc-midpoint[3]))
            result[name] = dict(right_wall_rows=int(face.sum()), negative_pressure_wall_rows=int((right_pressure<0).sum()),
                min_right_wall_pressure_kpa=float(right_pressure.min()/1000),
                near_wall_fluid_rows=int(zone.sum()), outward_accelerations=int((acc>0).sum()),
                peak_outward_acceleration_m_s2=float(acc.max()), max_abs_change_particle_uid=int(mid['uid'][:][zone][k]),
                same_particle_before_m_s2=float(midpoint[3][k]), same_particle_after_m_s2=float(acc[k]),
                outward_to_inward=int(((midpoint[3]>0) & (acc<0)).sum()))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('alignment_results', type=Path)
    args = parser.parse_args()
    root = args.alignment_results
    alt = root/'substep-alternative'
    out = alt/'ablation-3p1'
    checkpoint = out/'checkpoint/trajectory/step_38750.h5'
    reference = load(alt/'run/trajectory.json')
    results = {arm:score(out/arm,reference,root,checkpoint) for arm in ARMS}
    if len({row['initial_particles_sha256'] for row in results.values()}) != 1:
        raise ValueError('Initial particle state differs between branches')
    (out/'comparison.json').write_text(json.dumps(dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                                          runs=results, impact_pressure=pressure_at_impact(out)),indent=2)+'\n')
