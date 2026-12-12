"""Read and prepare the published S1E2U free-surface transects and bed."""

import argparse
import json
from pathlib import Path
from statistics import median


LENGTH, HEIGHT, GATE = 15.0, 1.0, 9.275


def read_experiment(path):
    """Read the authors' Setup1/Exp2 workbook in its original station coordinates."""
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        labels, columns, *rows = list(book.active.values)
    finally:
        book.close()
    profiles = {}
    for index in range(0, len(labels), 3):
        if columns[index:index + 3] != ('x (m)', 'zs (m)', 'zb (m)'):
            raise ValueError('Expected streamwise, surface and bed coordinates in metres')
        time = float(labels[index].split()[2])
        profiles[time] = sorted(row[index:index + 3] for row in rows
                                if all(isinstance(x, (float, int)) for x in row[index:index + 3]))
    return profiles


def prepare_reference(workbook):
    profiles = read_experiment(workbook)
    surface = median(z for _, z, _ in profiles[0.0])
    bed = [(x, zb) for x, _, zb in profiles[2.0]]
    # Extend the first and last measured bed segments to the end walls.
    for x, (a, b), index in ((0.0, bed[:2], 0), (LENGTH, bed[-2:], len(bed) + 1)):
        bed.insert(index, (x, a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])))
    return dict(profiles=profiles, bed=bed, surface_m=surface)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workbook', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(prepare_reference(args.workbook)) + '\n')
