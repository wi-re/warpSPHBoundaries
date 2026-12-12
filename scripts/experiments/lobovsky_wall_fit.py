"""Join native and warpSPH mDBC intermediate values on the sampled wall sites."""
import csv
from dataclasses import replace
import sys
import numpy as np
import torch

from warpSPHCore import SupportScheme, buildVerletList
from warpSPH.configurations.compute import neighborSearchOptions
from warpSPH.modules.eos.weaklyCompressible import weaklyCompressibleEOS
from warpSPH.modules.mdbc.english2025 import computeMdbcDensityEnglish2025


def capture_fit(frame, event, observed, origin, wall_indices):
    if event != 'return' or frame.f_code is not computeMdbcDensityEnglish2025.__code__:
        return
    loc = frame.f_locals
    ghost = loc['ghostRows']
    state = loc['currentState']
    target = state.ghostIndices[ghost].cpu().numpy()
    lookup = dict(zip(target, range(len(target)), strict=True))
    assert len(lookup) == len(target)
    order = [lookup[i] for i in wall_indices.cpu().numpy()]
    def take(value):
        return value.detach().cpu().numpy()[order]
    observed['extension'] = take((loc['P_b'][ghost]-loc['P_g'][ghost])/loc['c0']**2)
    observed['warp_ghost_indices'] = take(ghost)
    observed['ghost_xz'] = take(state.positions[ghost]) - origin
    observed['count'] = take(loc['nNbGhost'])
    observed['sum'] = take(loc['M'][ghost])
    observed['det'] = take(torch.linalg.det(loc['matrix']))
    observed['cond'] = take(loc['condition'])
    observed['fit'] = take(loc['matrixFit'][2])
    observed['shepard'] = take(loc['Sdelta'][ghost] / (loc['M'][ghost] + 1e-30)) + loc['rho0']


def compare_wall_fit(root, native, wall, warp, state, indices):
    # Native observations omit sites without a normal. The solver marks
    # those sites separately. Keep the explicit omission visible in the join.
    lookup = {int(row[0]):row for row in native}
    assert len(lookup) == len(native)
    wall_pressure = state.pressures[indices].detach().cpu().numpy()
    wall_density = state.densities[indices].detach().cpu().numpy()
    with (root/'wall-fit.csv').open('w', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(('id','x_m','z_m','dual_gx_m','dual_gz_m','warp_gx_m','warp_gz_m',
                         'dual_sum','warp_sum','dual_det','warp_det','dual_cond','warp_cond',
                         'warp_count','dual_branch','warp_branch','dual_shepard_kg_m3',
                         'warp_shepard_kg_m3','dual_density_kg_m3','warp_density_kg_m3',
                         'dual_pressure_Pa','warp_pressure_Pa','group'))
        for k, w in enumerate(wall):
            row = lookup.get(int(w[2]))
            gx, gz = warp['ghost_xz'][k]
            branch = ('dry' if warp['count'][k] == 0 else 'linear' if warp['fit'][k] else
                      'rest fallback' if warp['count'][k] <= 4 else 'Shepard')
            if row is None:
                stock, group = 'no normal', 'no stock normal'
                sx, sz, weight, det, cond, shep = (np.nan,)*6
            else:
                _, x, z, sx, sz, weight, det, cond, submerged, shep = row
                np.testing.assert_allclose([x,z], w[3:5], rtol=0, atol=1e-12)
                stock = ('dry' if submerged <= 0 else 'clamped Shepard' if weight < .1 else
                         'linear' if abs(det) >= .001 and cond <= 50 else 'Shepard')
                if np.hypot(sx-gx,sz-gz) > 1e-6:
                    group = 'different ghost position'
                elif stock != branch:
                    group = 'same ghost, different branch'
                else:
                    group = 'same ghost and branch'
            writer.writerow((int(w[2]),*w[3:5],sx,sz,gx,gz,weight,warp['sum'][k],det,warp['det'][k],
                             cond,warp['cond'][k],warp['count'][k],stock,branch,shep,warp['shepard'][k],
                             w[5],wall_density[k],w[6],wall_pressure[k],group))


def wall_controls(state, config, scheme, adj, indices, origin, native, wall, observed):
    """Replay the two reference choices separately on the recorded fluid state."""
    native = native[native[:,0].argsort()]
    np.testing.assert_array_equal(native[:,0], wall[:,2])
    lookup = torch.as_tensor(observed['warp_ghost_indices'], device=indices.device)
    delta = state.positions[lookup] - state.positions[indices]
    torch.testing.assert_close(delta, state.ghostOffsets[lookup])
    moved = replace(state, positions=state.positions.clone(), ghostOffsets=state.ghostOffsets.clone())
    moved.positions[lookup] = state.positions.new_tensor(native[:,3:5]+origin)
    offset = moved.positions[lookup] - moved.positions[indices]
    moved.ghostOffsets[lookup] = offset
    moved.ghostOffsets[indices] = -offset
    neighbors = buildVerletList(moved, config.domain, verletScale=config.verletScale,
                                supportMode=SupportScheme.SuperSymmetric, **neighborSearchOptions(config))
    relocated = {}
    old = sys.getprofile()
    try:
        sys.setprofile(lambda f,e,r: capture_fit(f,e,relocated,origin,indices))
        moved.densities, delta_rho = computeMdbcDensityEnglish2025(moved,config,scheme,neighbors,
                                                                   returnPerturbation=True)
    finally:
        sys.setprofile(old)
    moved.pressures = weaklyCompressibleEOS(moved,scheme,densityPerturbation=delta_rho)
    yield 'stock ghost positions only', moved, neighbors
    for case, fields, neighborhood, fit in [('warp ghosts',state,adj,observed),
                                             ('stock ghosts',moved,neighbors,relocated)]:
        positive = fit['sum'] > 0
        low = positive & (fit['sum'] < 0.1)
        fallback = positive & ~low & ((np.abs(fit['det']) < .001) | (fit['cond'] > 50)
                                     | ~np.isfinite(fit['cond']))
        rho0 = scheme.fluid.restDensity
        for label, small_sum, rejected_fit in [('stock low-volume rule',low,np.zeros_like(low)),
                                              ('stock fit rejection above threshold',np.zeros_like(low),fallback),
                                              ('both stock fallback rules',low,fallback)]:
            mask = small_sum | rejected_fit
            sites = indices[mask]
            ghost_rho = np.where(small_sum, np.maximum(fit['shepard'],rho0), fit['shepard'])
            rho = fields.densities.clone()
            rho[sites] = rho.new_tensor((ghost_rho + fit['extension'])[mask])
            control = replace(fields, densities=rho, pressures=fields.pressures.clone())
            control.pressures[sites] = weaklyCompressibleEOS(control, scheme)[sites]
            yield case + ' with ' + label, control, neighborhood


def install_stock_ghosts(state, origin, spacing, path):
    """Set the static benchmark geometry once, using only coordinates from the observer."""
    rows = np.genfromtxt(path, delimiter=',', names=True,
                         usecols=('x_m', 'z_m', 'dual_gx_m', 'dual_gz_m'))
    native_wall = np.column_stack((rows['x_m'], rows['z_m']))
    native_ghost = np.column_stack((rows['dual_gx_m'], rows['dual_gz_m']))
    assert np.isfinite(native_ghost).all()
    assert not getattr(state, 'rigidBodies', ())
    walls = torch.nonzero(state.kinds == 1).flatten()
    positions = (state.positions[walls] - origin).cpu().numpy()
    def cells(points):
        return np.rint(points / spacing - 0.5).astype(int)

    lookup = {tuple(site): i for i, site in enumerate(cells(positions))}
    assert len(lookup) == len(walls)
    order = [lookup[tuple(site)] for site in cells(native_wall)]
    assert len(set(order)) == len(native_wall) == 4520
    np.testing.assert_allclose(positions[order], native_wall, atol=2e-7, rtol=0)
    target = walls[order]
    ghost = state.ghostIndices[target]
    assert torch.all(state.kinds[ghost] == 2) and torch.equal(state.ghostIndices[ghost], target)
    points = state.positions.new_tensor(native_ghost) + origin
    changed = int(torch.count_nonzero((state.positions[ghost] - points).norm(dim=1) > 1e-6))
    assert changed == 140
    state.positions[ghost] = points
    offset = points - state.positions[target]
    state.ghostOffsets[ghost] = offset
    state.ghostOffsets[target] = -offset
    return dict(matched=len(target), moved_over_one_micrometre=changed)
