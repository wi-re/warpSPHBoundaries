"""Measure the first P1 impact in saved Lobovský sensitivity runs."""

import argparse
import json
from pathlib import Path

import numpy as np

from plot_lobovsky_impact import PA_PER_KPA, WATER_PRESSURE_SCALE, impulse, read_run, smooth_trace


IMPACT_S = (0.40, 0.52)


def measure(path):
    summary, rows, times = read_run(path.parent, path.name)
    spec = json.loads((path / 'caseSpec.json').read_text())
    if times[-1] < IMPACT_S[1]:
        raise ValueError(f'{path} ended before the initial impact window closed')
    first_impact = (times >= IMPACT_S[0]) & (times <= IMPACT_S[1])
    units = WATER_PRESSURE_SCALE / PA_PER_KPA
    probe = {}
    for name, field in (('wall', 'pProbe0Star'), ('shepard', 'pProbe0ShepStar'),
                        ('one_dx_inside', 'pProbe0In1Star')):
        values = np.array([row[field] for row in rows]) * units
        if name != 'one_dx_inside':
            wet = np.array([row['pProbe0Nnbr'] > 1 for row in rows])
            values = np.where(wet, values, 0.)
        grid, filtered = smooth_trace(times, values, 10.)
        points = np.flatnonzero((grid >= IMPACT_S[0]) & (grid <= IMPACT_S[1]))
        peak = points[np.nanargmax(filtered[points])]
        probe[name] = dict(
            raw_peak_kpa=float(values[first_impact].max()),
            filtered_peak_kpa=float(filtered[peak]), filtered_peak_time_s=float(grid[peak]),
            filtered_impulse_kpa_s=impulse(grid, filtered),
        )
    return dict(
        dx_m=summary['dx_m'], walls=summary['walls'], sound_speed_m_s=summary['sound_speed_m_s'],
        kernel=spec['kernel'], wall_bc=spec['params']['wallBC'], shifting=summary['shifting'],
        wall_impulse=summary['wall_impulse'], integration_scheme=spec['integrationScheme'],
        scheme_overrides=spec['schemeOverrides'], end_time_s=summary['end_time_s'],
        max_penetrating=summary['max_penetrating'],
        maximum_penetration_dx=max(row.get('maxPenetrationDx', 0.) for row in rows),
        first_penetration_time_s=next((row['t'] for row in rows if row.get('nPenetrating', 0) > 0), None),
        diverged=summary['diverged'], p1=probe,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('runs', type=Path, nargs='+')
    args = parser.parse_args()
    report = {str(path): measure(path) for path in args.runs}
    args.output.write_text(json.dumps(dict(first_impact_window_s=IMPACT_S, gaussian_fwhm_ms=10.,
                                           runs=report), indent=2) + '\n')


if __name__ == '__main__':
    main()
