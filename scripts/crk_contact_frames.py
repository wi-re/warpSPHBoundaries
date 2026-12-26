"""Select and verify accepted frames from the registered CRK wall probes."""

import csv
import json
from bisect import bisect_left
from contextlib import ExitStack
from math import isfinite
from pathlib import Path

import torch
from warpSPH.cases.compressibleWalls.common import circleSDF
from warpSPH.io.importIO import loadTrajectory, loadTrajectoryFrame


class Recording:
    """Read a completed Sedov or reflected bow-shock contact recording."""

    def __init__(self, folder: Path, stack: ExitStack):
        runs = list(folder.glob('*/trajectory.h5'))
        if len(runs) != 1:
            raise ValueError(f'{folder} must contain exactly one run with trajectory.h5')
        resolved = json.loads((folder / 'resolved.json').read_text())
        spec = resolved['spec']
        params = spec['params']
        self.case = resolved['case']
        self.wall = params['wallRepresentation']
        if spec['scheme'] != 'CRKSPH' or spec['dim'] != 2 or (self.case, self.wall) not in (
            ('sedovWalls', 'sampled'), ('sedovWalls', 'reflected'), ('bowShock', 'reflected')
        ):
            raise ValueError(f'Unsupported contact replay for {self.case}, {self.wall}')
        self.dx = float(resolved['simulationConfig']['dx'])
        self.radius = float(params['radius']) if self.case == 'bowShock' else None
        self.mach = float(params['mach']) if self.radius else None
        if self.radius is not None:
            self.end_wall = float(spec['L'])  # The registered box spans x = 0 to L.
            self.initial_disc_x = float(params['startX'])
        self._gamma = float(resolved['solverConfig']['gamma'])

        archive, self._meta = loadTrajectory(runs[0].parent, 'cpu', extraFields=('internalEnergies', 'supports'))
        self._archive = stack.enter_context(archive)
        self.times = [float(archive['times'][key][0]) for key in self._meta['frameKeys']]
        if (not self.times or self.times[0] <= 0
                or not all(isfinite(t) for t in self.times)
                or any(b <= a for a, b in zip(self.times, self.times[1:]))):
            raise ValueError(f'{runs[0]} must contain chronological accepted-time frames')
        if archive.attrs.get('initialCompletedStep', 0) != 0:
            raise ValueError(f'{runs[0]} must start from the initial state')
        with (folder / 'contact.csv').open(newline='') as stream:
            self._contact = list(csv.DictReader(stream))
        if not self._contact or float(self._contact[0]['t']) != 0:
            raise ValueError(f'{folder}/contact.csv must begin with initial diagnostics')

    def indices(self, start: float, stop: float, count: int) -> list[int]:
        """Select the nearest saved frame per target time. Ties go to the earlier frame."""
        if not (isfinite(start) and isfinite(stop) and 0 <= start <= stop <= self.times[-1]):
            raise ValueError('Replay interval is outside the recording')
        if 0 < start < self.times[0] or 0 < stop < self.times[0]:
            raise ValueError('Replay interval precedes the first accepted frame')
        if count < 1 or (count == 1 and start != stop):
            raise ValueError('Select at least two frames for a time interval')
        indices = []
        for i in range(count):
            target = stop if i == count - 1 else start + (stop - start) * i / (count - 1)
            right = bisect_left(self.times, target)
            nearby = range(max(0, right - 1), min(right + 1, len(self.times)))
            indices.append(min(nearby, key=lambda i: abs(self.times[i] - target)))
        return indices

    def frame(self, index: int) -> tuple[float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float | None]:
        """Return gas fields and clearance at the accepted time, with end-wall x in the disc frame."""
        if not 0 <= index < len(self.times):
            raise IndexError('Frame index is out of range')
        system, t = loadTrajectoryFrame(self._archive, self._meta, index, gamma=self._gamma)
        key = self._meta['frameKeys'][index]
        prefix, _, step = key.partition('_')
        if prefix != 'frame' or not step.isdecimal() or int(step) + 1 >= len(self._contact):
            raise ValueError(f'{key} has no matching accepted contact row')
        # Row zero is the initial observation, before the trajectory starts.
        contact = self._contact[int(step) + 1]
        if t != self.times[index] or t != float(contact['t']):
            raise ValueError(f'{key} time {t} disagrees with contact time {contact["t"]}')

        state = system.state
        gas = state.kinds == 0  # Only fluid, as in the registered probe.
        positions = state.positions[gas]
        if (positions.ndim != 2 or positions.shape[1] != 2 or not len(positions)
                or not torch.isfinite(positions).all()):
            raise ValueError(f'{key} must contain finite 2D gas positions')
        densities = state.densities[gas]
        if state.pressures is None:
            raise ValueError(f'{key} lacks internal energies for the registered equation of state')
        pressures = state.pressures[gas]
        if not torch.isfinite(densities).all() or not torch.isfinite(pressures).all():
            raise ValueError(f'{key} must contain finite gas densities and pressures')
        end_wall = None
        if self.radius is None:
            # The probe reports the nearest face, including at a corner.
            # The Euclidean distance from the box would differ there.
            gap = 1 - positions.abs().amax(dim=1)
            scale = 1.0
        else:
            # The registered bow-shock roster places the disc after the container.
            pose = self._archive[f'rigidBodyTrajectories/{key}']
            centre = positions.new_tensor(pose.attrs['rigidBody_01_centerOfMass'])
            if centre.shape != (2,) or not torch.isfinite(centre).all():
                raise ValueError(f'{key} does not have a finite accepted disc centre')
            gap = circleSDF(positions, centre, self.radius)
            positions = positions - centre
            end_wall = self.end_wall - float(centre[0])
            scale = self.radius

        # The probe evaluated its clearance in the archive's scalar precision.
        tolerance = 4 * torch.finfo(positions.dtype).eps * scale
        minimum = float(gap.min())
        count = int((gap < 0).sum())
        expected_minimum = float(contact['gap'])
        if (not isfinite(expected_minimum) or abs(minimum - expected_minimum) > tolerance
                or count != int(contact['n'])):
            raise ValueError(f'{key} clearance ({minimum}, {count}) disagrees with '
                             f'contact ({contact["gap"]}, {contact["n"]})')
        return t, positions, densities, pressures, gap, end_wall
