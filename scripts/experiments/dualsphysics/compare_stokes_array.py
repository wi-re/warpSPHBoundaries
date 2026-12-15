"""Measure periodic-array drag and momentum against Sangani–Acrivos."""

import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np

from warpSPHCases.dualsphysics import part_rows, save_csv
from run_stokes_array import FORCE, LENGTH, RADIUS, VISCOSITY


def compare(root):
    dp = float(ET.parse(root/'Stokes_Def.xml').find('casedef/geometry/definition').get('dp'))
    rows = part_rows(root)
    time, fluid_mass, x_impulse, u_volume, v_volume, gap, crossings = ([] for _ in range(7))
    for frame in rows:
        with (root/'run/data'/f"PartCsv_{int(frame['Part']):04d}.csv").open() as stream:
            particles = [p for p in csv.DictReader(stream, delimiter=';') if int(p['Type']) == 3]
        fields = ('Pos.x [m]', 'Pos.z [m]', 'Vel.x [m/s]', 'Vel.z [m/s]', 'Rho [kg/m^3]')
        x, z, u, v, rho = np.array([[float(p[k]) for k in fields] for p in particles]).T
        ids = {int(p['Idp']) for p in particles}
        if not time:
            initial_ids = ids
        assert len(ids) == len(particles) and ids == initial_ids and np.all(rho > 0)
        time.append(float(frame['TimeStep [s]']))
        fluid_mass.append(dp**2*len(x))
        x_impulse.append(dp**2*np.sum(u))
        u_volume.append(np.sum(dp**2*u/rho)/LENGTH**2)
        v_volume.append(np.sum(dp**2*v/rho)/LENGTH**2)
        clearance = np.hypot(x-.5, z-.5)-RADIUS
        gap.append(clearance.min())
        crossings.append(np.count_nonzero(clearance < 0))
    t, m, impulse, u, v, gap, crossings = map(np.array, (time, fluid_mass, x_impulse, u_volume, v_volume, gap, crossings))
    assert abs(t[-1]-40.) < .002
    ddt = np.gradient(impulse, t)
    reaction = m*FORCE-ddt
    pressure = np.loadtxt(root/'run/GaugesForce_DiscPressure.csv', skiprows=1, delimiter=';', usecols=(0, 2))
    pressure = np.interp(t, pressure[:, 0], pressure[:, 1])
    drag = reaction/(VISCOSITY*np.where(u != 0, u, np.nan))
    pressure_drag = pressure/(VISCOSITY*np.where(u != 0, u, np.nan))
    solid_fraction = np.pi*RADIUS**2/LENGTH**2
    coefficient = 4*np.pi/(-.5*np.log(solid_fraction)-.738+solid_fraction
                          -.887*solid_fraction**2+2.038*solid_fraction**3)
    # The published resistance uses a pressure gradient over the full cell.
    # The archive quotes the equivalent resistance for fluid-only forcing.
    reference = (1-solid_fraction)*coefficient
    history = [dict(t_s=ti, fluid_mass_per_span=mass, superficial_u_m_s=ux, superficial_v_m_s=uz,
                    momentum_rate_N_m=rate, reaction_from_momentum_N_m=force, pressure_gauge_N_m=p,
                    drag=K, pressure_drag=Kp, min_clearance_m=clear, centres_in_disc=int(n))
               for ti, mass, ux, uz, rate, force, p, K, Kp, clear, n in zip(
                   t, m, u, v, ddt, reaction, pressure, drag, pressure_drag, gap, crossings, strict=True)]
    save_csv(root/'history.csv', history)
    late = t >= 35
    prior = (t >= 30) & (t < 35)
    result = dict(
        fluid_particles=len(initial_ids), min_clearance_m=gap.min(), max_centres_in_disc=int(max(crossings)),
        mean_superficial_u_m_s=np.mean(u[late]), mean_superficial_v_m_s=np.mean(v[late]),
        mean_fluid_reynolds_number=2*RADIUS*np.mean(u[late])/(VISCOSITY*(1-solid_fraction)),
        mean_pressure_gauge_N_m=np.mean(pressure[late]), mean_total_reaction_N_m=np.mean(reaction[late]),
        mean_drive_N_m=np.mean((m*FORCE)[late]), mean_drag_30_35=np.mean(drag[prior]),
        mean_drag_35_40=np.mean(drag[late]), reference_drag=reference,
        relative_drag_error_percent=100*(np.mean(drag[late])/reference-1))
    (root/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
    axes[0].plot(t, u)
    axes[0].axhline(m[0]*FORCE/(VISCOSITY*reference), ls='--', color='.3', label='Sangani–Acrivos')
    axes[0].set(xlabel='Time (s)', ylabel='Superficial streamwise velocity (m/s)')
    axes[0].legend(frameon=False)
    axes[1].plot(t, drag, label='Total from momentum balance')
    axes[1].plot(t, pressure_drag, label='Pressure gauge')
    axes[1].axhline(reference, ls='--', color='.3', label='Sangani–Acrivos')
    axes[1].set(xlabel='Time (s)', ylabel='Resistance coefficient', xlim=(5, 40), ylim=(0, 90))
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(root/'stokes-drag.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    compare(parser.parse_args().output)
