"""Explicit spatial/pseudo-time diagnostics for the ACSPH comparison driver.

Pass the same arguments as fluxbridge_delta_simulation.py. This observer reads
back selected iterations and saves external JSON/PT files; it is not a runtime
execution or timing qualification. It never changes the iteration or stopping law.
"""
import json
import os
from pathlib import Path
import runpy
import sys

output = Path(sys.argv[sys.argv.index('--output') + 1])
# Core fixes its type at import; the delegated driver parses these flags later.
precision = sys.argv[sys.argv.index('--precision') + 1] if '--precision' in sys.argv else 'float32'
os.environ.update(warpSPHCore_PRECISION=precision, WARPSPH_FRONTEND_OPERATORS='warp',
                  WARPSPHCORE_OPERATORS='warp', WARPSPHCORE_BACKEND='warp')
import torch
import warpSPH.modules.artificialCompressible.dualTime as dual

original_iterate = dual.iterate
original_slopes = dual.stageSlopes
records, snapshots = [], []
step, iteration, state = 0, 0, None


def observe(problem, x, v, p, epsilon=None):
    coordinates = dual.positionCoordinates(problem, x)
    # Explicit diagnostic readback; none of these arrays returns to the solve.
    host = dict(x=coordinates.detach().cpu().clone(),
                v=v.detach().cpu().clone(), p=p.detach().cpu().clone())
    residual = dual.bounceVelocities(problem.bounce,coordinates,v)-dual.bdfSource(problem,x,v)[0]
    host['position_residual']=residual.detach().cpu().clone()
    imax, imin = int(host['p'].argmax()), int(host['p'].argmin())
    row = dict(step=step, iteration=iteration, pmin=float(host['p'][imin]),
               pmax=float(host['p'][imax]), pmin_x=host['x'][imin].tolist(),
               pmax_x=host['x'][imax].tolist(),
               vmax=float(host['v'].norm(dim=1).max()))
    if epsilon is not None:
        row['epsilon_v'] = float(epsilon)
        worst=int(host['position_residual'].norm(dim=1).argmax())
        row.update(residual_particle=worst,residual_x=host['x'][worst].tolist(),
                   position_residual_max=float(host['position_residual'][worst].norm()))
    records.append(row)
    snapshots.append(dict(**row, **host))
    print(json.dumps(row), flush=True)


def slopes(problem, stage_index, stage0, prior, diffusion, flags, bdf_rates):
    result = original_slopes(problem, stage_index, stage0, prior, diffusion, flags, bdf_rates)
    if iteration == 0 and stage_index == 0:
        snapshots[-1].update(
            initial_acceleration=result[1].detach().cpu().clone(),
            initial_pressure_rate=result[2].detach().cpu().clone(),
            initial_diffusion=diffusion.detach().cpu().clone(),
            raw_edge=flags.rawEdge.detach().cpu().clone(),
            surface=flags.dilated.detach().cpu().clone(),
            lambdas=flags.lambdas.detach().cpu().clone(),
            h=problem.state.supports.detach().cpu().clone(),
            mass=problem.state.masses.detach().cpu().clone(),
            rho=problem.state.densities.detach().cpu().clone(),
            dtau=problem.dtau, dx=problem.config.dx,
            wall_lo=problem.schemeConfig.fluxbridgeDomain[0].detach().cpu().clone(),
            wall_hi=problem.schemeConfig.fluxbridgeDomain[1].detach().cpu().clone())
    return result


def iterate(problem, x, v, p):
    global state, step, iteration
    if problem.state is not state:
        state, step, iteration = problem.state, step + 1, 0
        observe(problem, x, v, p)
    result = original_iterate(problem, x, v, p)
    iteration += 1
    if iteration in (1, 2, 5, 10, 20, 40, 80, 160, 300, 400) or iteration>=problem.schemeConfig.acParams.maxPseudoIterations-8:
        observe(problem, *result[:3], result[3])
    return result


dual.iterate, dual.stageSlopes = iterate, slopes
try:
    runpy.run_path(str(Path(__file__).with_name('fluxbridge_delta_simulation.py')), run_name='__main__')
finally:
    output.with_suffix('.startup.json').write_text(json.dumps(records, indent=2) + '\n')
    torch.save(snapshots, output.with_suffix('.startup.pt'))
