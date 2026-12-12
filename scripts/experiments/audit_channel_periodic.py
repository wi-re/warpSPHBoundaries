"""Check periodic drifts and live neighbour lists on the unshifted Poiseuille trajectory."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from compare_channel_work import write_csv
from run_channel_drag import run_channel
from warpSPHCore.math.periodic import periodic_positions


def host(value):
    return value.detach().cpu().numpy()


def check_list(state, adjacency, lower, period):
    # Independent enumeration in the physical cell and its two adjacent images.
    points = host(state.positions).astype(float)
    points[:, 0] = (points[:, 0] - lower) % period
    support = host(state.supports)
    assert np.all(support == support[0]) and support[0] < period / 2
    copies = np.concatenate([points - [period, 0], points, points + [period, 0]])
    neighbors = cKDTree(copies).query_ball_point(points, float(support[0]))
    offsets, counts, js = map(host, (adjacency.edgeOffsets, adjacency.numNeighbors, adjacency.paddedJ))
    expected = missing = duplicate = across = 0
    for i, row in enumerate(neighbors):
        ids = np.asarray(row) % len(points)
        live = js[offsets[i]:offsets[i]+counts[i]]
        expected += len(ids)
        across += np.count_nonzero(np.abs(points[i, 0] - points[ids, 0]) > period / 2)
        overlap = live[np.isin(live, ids)]
        unique = np.unique(overlap)
        missing += len(ids) - len(unique)
        duplicate += len(overlap) - len(unique)
    return dict(expected=expected, cross_image=across, missing=missing, duplicated=duplicate)


class DriftAudit:
    def __init__(self, output, dual, wrap):
        self.output = output
        self.wrap = wrap
        with (dual/'RunPARTs.csv').open() as stream:
            self.frames = set(np.cumsum([int(r['Steps'].replace(',', ''))
                                         for r in csv.DictReader(stream, delimiter=';') if r['Part'].isdigit()]))
        self.drifts = []
        self.neighbors = []

    def wrap_state(self, state):
        if self.wrap:
            state.positions = periodic_positions(state.positions, self.domain.periodic, self.domain.min, self.domain.max)

    def drift(self, actual, delta, stage):
        proposed = self.start + delta
        def image_index(points):
            return np.floor((points[:, 0] - self.lower) / self.period).astype(int)

        crossed = image_index(proposed) != image_index(self.start)
        error = actual - proposed
        error[:, 0] -= self.period * np.rint(error[:, 0] / self.period)
        self.drifts.append(dict(step=self.step, stage=stage, particles=len(actual),
                                crossed=np.count_nonzero(crossed), outside=np.count_nonzero(image_index(actual)),
                                max_x_error_m=np.max(np.abs(error[:, 0])),
                                crossing_max_x_error_m=np.max(np.abs(error[crossed, 0]), initial=0.),
                                max_z_error_m=np.max(np.abs(error[:, 1]))))

    def __call__(self, ctx, system, step):
        state = system.state
        if step == 0:
            self.domain = ctx.config.domain
            assert host(self.domain.periodic).tolist() == [True, False]
            self.lower = float(self.domain.min[0])
            self.period = float(self.domain.max[0]) - self.lower
            self.fluid = host(state.kinds) == 0
            self.ids = host(state.UIDs).copy()
            self.step = self.calls = 0
            original = ctx.stepFunction

            def rhs(system, dt, config, schemeConfig, verbose=False, stageIndex=None):
                self.wrap_state(system.state)
                assert self.calls in (0, 1)
                if self.calls == 0:
                    self.half_dt = float(dt)
                result = original(system, dt, config, schemeConfig, verbose, stageIndex)
                if self.calls == 1:
                    self.drift(host(result[2].positions)[self.fluid].astype(float),
                               self.half_dt * self.velocity, 'predictor')
                if self.step in self.frames or self.step in (124, 125, 200):
                    self.neighbors.append(dict(step=self.step, stage=self.calls,
                                               **check_list(result[2], result[1], self.lower, self.period)))
                self.calls += 1
                return result

            ctx.bundle = replace(ctx.bundle, stepFunction=rhs)
        else:
            assert self.calls == 2 and step == self.step + 1
            self.wrap_state(state)
            self.drift(host(state.positions)[self.fluid].astype(float),
                       self.half_dt * (self.velocity + host(state.velocities)[self.fluid]), 'accepted')
        self.step, self.calls = step, 0
        np.testing.assert_array_equal(host(state.UIDs), self.ids)
        self.start = host(state.positions)[self.fluid].astype(float)
        self.velocity = host(state.velocities)[self.fluid].astype(float)
        if step in self.frames:
            np.savez(self.output/f'fluid-{step:04d}.npz', positions=self.start, velocities=self.velocity,
                     densities=host(state.densities)[self.fluid], ids=self.ids[self.fluid])
            if step:
                write_csv(self.output/'drifts.csv', self.drifts)
                write_csv(self.output/'neighbors.csv', self.neighbors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('dual', type=Path)
    parser.add_argument('--wrap', action='store_true', help='Use the primary image at each force stage and acceptance')
    args = parser.parse_args()
    audit = DriftAudit(args.output, args.dual, args.wrap)
    run_channel(args.output, 'sampled', 50, 10.001, 7906, True, shifting=False, poiseuille=True,
                contact='off', scheme='DualSPHysics', accepted_observer=audit, work_steps=(6325, 7906))
    assert len(audit.drifts) == 2 * 7906
    assert all(row['missing'] == row['duplicated'] == 0 for row in audit.neighbors)
    if args.wrap:
        assert all(row['outside'] == 0 for row in audit.drifts)
