"""Measure the visible fluid-marker area in the same trailing annulus in wake close-ups."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


def rear_strip(initial_frame):
    # Calibrate the disc from the rendered wall outline on the containment panel.
    # Pixel coordinates refer to pixel centres throughout.
    pixels = np.asarray(initial_frame.convert('RGB'))
    right = pixels[:, initial_frame.width//2:]
    y, x = np.nonzero(np.all(right == (23, 36, 59), axis=-1))
    x = x + initial_frame.width//2
    centre_x, centre_y, constant = np.linalg.lstsq(
        np.column_stack((2*x, 2*y, np.ones_like(x))), x*x+y*y, rcond=None)[0]
    radius = np.sqrt(constant + centre_x**2 + centre_y**2)
    # The registered case has R/dx=16. One spacing of clearance also
    # keeps the red containment overlays off the measurement strip.
    dx = radius/16
    y, x = np.ogrid[:initial_frame.height, :initial_frame.width]
    axial, transverse = x-centre_x, y-centre_y
    distance = np.hypot(axial, transverse)
    return np.nonzero((distance >= radius+dx) & (distance <= radius+3*dx)
                      & (axial >= np.abs(transverse)))


def coverage(directory):
    frames = sorted(directory.glob('frame_*.png'))
    with Image.open(frames[0]) as initial:
        strip = rear_strip(initial)
    for path in frames:
        with Image.open(path) as frame:
            pixels = np.asarray(frame.convert('RGB'))[strip]
        fraction = np.all(pixels == (191, 191, 191), axis=-1).mean()
        yield int(path.stem.split('_')[-1]), fraction


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('runs', type=Path, nargs='+')
    args = parser.parse_args()
    with args.output.open('w') as stream:
        rows = csv.writer(stream)
        rows.writerow(('run', 'frame', 'grey_marker_area_fraction'))
        for directory in args.runs:
            rows.writerows((directory.name, frame, fraction)
                           for frame, fraction in coverage(directory/'closeup-frames'))
