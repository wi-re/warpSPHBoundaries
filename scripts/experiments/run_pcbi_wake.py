"""Run the wall-local affine pressure reconstruction on the registered element-disc wake."""

import argparse
import json
from pathlib import Path

from run_pcbi_tank import experiment_solver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--until', type=float, default=0.6)
    args = parser.parse_args()
    with experiment_solver():
        from check_cylinder_element_wake import measure

        measure('elementDisc', args.output.resolve(), args.until, local_only=True)
    path = args.output / 'summary.json'
    receipt = json.loads(path.read_text())
    receipt['pressure_model'] = 'Affine stage pressure integrated along the disc arc for wall-overlapping supports'
    path.write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
