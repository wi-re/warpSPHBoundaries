"""Compare the free-slip velocity repair on the two English hydrostatic tanks."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from compare_refit_rest import score_rest
from compare_static_cases import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--prior', type=Path, default=Path('results/dual-refit-survey'))
    parser.add_argument('--archive', type=Path, default=Path('results/dual-case-survey'))
    args = parser.parse_args()
    labels = {'english-flat-archive': 'Flat floor', 'english-wedge-archive': 'Wedge'}
    cases = [(case, 'mdbc-dp20') for case in labels]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout='constrained')
    measurements = []
    for ax, (case, tag) in zip(axes, cases):
        native = args.prior/'rest'/case/tag/'native-fixed/run'
        _, checks, history, _ = summarize(native, case)
        times = np.array([row['time_s'] for row in history])
        ax.plot(times, [1000*r['rms_speed_m_s'] for r in history],
                color='black', label='DualSPHysics CPU', linewidth=1.4)
        for when, trajectories in [('before', args.prior/'rest-trajectories'), ('after', args.output/'rest')]:
            rows = score_rest(args.prior, args.archive, [(case, tag)], trajectories=trajectories)['endpoints']
            if when == 'before':
                measurements.append(dict(**rows[0], max_outside=checks['max_count_outside'],
                                         min_clearance_m=checks['minimum_clearance_m']))
            for row in rows[1:]:
                arm = row['arm']
                run = trajectories/case/tag/arm
                baseline = args.prior/'rest-trajectories'/case/tag/arm/'setup.json'
                if json.loads(baseline.read_text()) != json.loads((run/'setup.json').read_text()):
                    raise ValueError(f'The release or numerical settings changed for {case}, {arm}')
                history = json.loads((run/'trajectory.json').read_text())
                measurements.append(dict(**row, correction=when,
                                         max_outside=int(max(r['outside_count'] for r in history)),
                                         min_clearance_m=min(r['min_clearance_m'] for r in history)))
                if arm == 'replica':
                    ax.plot([r['time_s'] for r in history], [1000*r['rms_speed_m_s'] for r in history],
                            color={'before': '#bc5323', 'after': '#007478'}[when], alpha=.9,
                            linewidth=1.0, label=f'warpSPH {when} correction')
        ax.set(ylabel='RMS speed (mm/s)', title=labels[case], xlim=(0, 4))
    axes[0].legend(frameon=False)
    axes[-1].set_xlabel('Time (s)')
    fig.savefig(args.output/'hydrostatic-speed.png', dpi=170)
    plt.close(fig)
    (args.output/'hydrostatic.json').write_text(json.dumps(measurements, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
