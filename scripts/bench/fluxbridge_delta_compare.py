"""Explicit offline trajectory comparison; never imported by simulation runtime."""
import argparse
import json
from pathlib import Path
import torch


def compare(canonical, reference):
    a, b = (json.loads(p.read_text()) for p in (canonical, reference))
    if (a['steps'],a['nx'],a['precision']) != (b['steps'],b['nx'],b['precision']):
        raise ValueError('Trajectory workload/type mismatch')
    if (a.get('scheme','deltaSPH'),a.get('dt',.0005)) != (b.get('scheme','deltaSPH'),b.get('dt',.0005)):
        raise ValueError('Trajectory scheme/timestep mismatch')
    checks = dict(completed=not a['diverged'] and not b['diverged'],same_particles=a['metrics']['n']==b['metrics']['n'],
        no_penetration=a['metrics']['maxPenetration']==b['metrics']['maxPenetration']==0)
    deltas = {}
    for key in ('vmax','kinetic_energy','rho_min','rho_max','front','height'):
        av,bv=a['metrics'][key],b['metrics'][key]
        deltas[key]=dict(absolute=abs(av-bv),relative=abs(av-bv)/(abs(bv) or 1))
    # Existing downstream test_analyticDambreak.py comparison gates. These are
    # simulation criteria, separate from the unchanged per-operator budgets.
    checks.update(vmax=deltas['vmax']['relative']<.05,kinetic_energy=deltas['kinetic_energy']['relative']<.08,
        density_bounds=max(deltas[k]['absolute'] for k in ('rho_min','rho_max'))<.01)
    af,bf=(torch.load(p.with_suffix('.frames.pt'),weights_only=True) for p in (canonical,reference))
    checks['identical_initial_positions']=torch.equal(af[0]['x'],bf[0]['x'])
    checks['identical_initial_masses']=torch.equal(af[0]['m'],bf[0]['m'])
    checkpoints=[]
    dx=2/a['nx']
    for aa,bb in zip(af,bf):
        if aa['step']!=bb['step']:raise ValueError('Frame step mismatch')
        distance=(aa['x']-bb['x']).double().norm(dim=1)
        velocity=(aa['v']-bb['v']).double().norm(dim=1)
        checkpoints.append(dict(step=aa['step'],time=aa['step']*a.get('dt',.0005),
            position_max=float(distance.max()),position_rms=float(distance.square().mean().sqrt()),
            particles_over_one_spacing=int((distance>dx).sum()),velocity_max=float(velocity.max()),
            density_max=float((aa['rho']-bb['rho']).abs().max())))
    return dict(canonical=str(canonical),reference=str(reference),checks=checks,aggregate_gates_passed=all(checks.values()),
        final_deltas=deltas,checkpoints=checkpoints,canonical_timing=a['timing'],reference_timing=b['timing'],
        full_density_range=dict(canonical=[min(r['minDensity'] for r in a['trajectory']),max(r['maxDensity'] for r in a['trajectory'])],
            reference=[min(r['minDensity'] for r in b['trajectory']),max(r['maxDensity'] for r in b['trajectory'])]),
        interpretation='Aggregate gates do not assert particlewise identity; all measured particlewise differences are retained.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('canonical',type=Path);p.add_argument('reference',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();r=compare(args.canonical,args.reference)
    args.output.write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(dict(aggregate_gates_passed=r['aggregate_gates_passed'],final_deltas=r['final_deltas'],final_particles=r['checkpoints'][-1]),indent=2))
    if not r['aggregate_gates_passed']:raise SystemExit(1)
