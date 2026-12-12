"""Test streamwise spacing, transverse positions and volume weights on accepted channel states."""
import argparse
import csv
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import torch

from compare_channel_work import write_csv
from run_channel_drag import run_channel
from warpSPH.configurations.compute import neighborSearchOptions
from warpSPH.modules.momentum import computeMomentum
from warpSPHCore import SupportScheme, buildVerletList


def particle_frame(path):
    with path.open() as stream:
        rows = sorted(csv.DictReader(stream, delimiter=';'), key=lambda r: int(r['Idp']))
    return np.array([[float(r[k]) for k in ('Idp', 'Type', 'Pos.x [m]', 'Pos.z [m]', 'Vel.x [m/s]', 'Rho [kg/m^3]')]
                     for r in rows])


class ShearReplay:
    def __init__(self, output, dual):
        self.output = output
        self.dual = dual
        with (dual/'RunPARTs.csv').open() as stream:
            rows = [r for r in csv.DictReader(stream, delimiter=';') if r['Part'].isdigit()]
        steps = np.cumsum([int(r['Steps'].replace(',', '')) for r in rows])
        self.frames = dict(zip(steps, range(len(rows)), strict=True))
        self.times = [float(r['TimeStep [s]']) for r in rows]
        self.results = []
        self.crossed = []

    def __call__(self, ctx, system, step):
        if step not in self.frames:
            return
        part = self.frames[step]
        data = particle_frame(self.dual/'data'/f'PartCsv_{part:04d}.csv')
        state = system.state
        period = .5
        dx = ctx.config.dx
        if step == 0:
            self.ids = state.UIDs.clone()
            self.ref_ids = data[:, 0]
            self.origin = state.positions.clone()
            # Map fluid and physical wall centres by their original coordinates.
            kinds = state.kinds.cpu().numpy()
            cells = np.rint((self.origin.double().cpu().numpy()+[.25, .5])/dx-.5).astype(int)
            lookup = {(k, *xy):i for i, (k, xy) in enumerate(zip(kinds, cells)) if k in (0, 1)}
            sites = np.rint(data[:, 2:4]/dx-.5).astype(int)
            self.mapping = np.array([lookup[(0 if k == 3 else 1, *xy)] for k, xy in zip(data[:, 1], sites)])
            assert len(np.unique(self.mapping)) == len(data)
            assert np.sum(kinds == 0) == np.sum(data[:, 1] == 3) == 1250
            extra = np.setdiff1d(np.flatnonzero(kinds == 1), self.mapping)
            assert np.all(abs(self.origin[extra, 1].cpu().numpy()) > .5+4*dx)
            rows = torch.round((self.origin[:, 1]+.5)/dx-.5).long()
            _, self.groups, self.counts = torch.unique(torch.stack((state.kinds, rows), dim=1), dim=0,
                                                       return_inverse=True, return_counts=True)
            self.anchors = torch.stack([torch.where(self.groups == g)[0][0] for g in range(len(self.counts))])
            self.band = (state.kinds == 0) & (.5-self.origin[:, 1].abs() < 4*dx)
            assert int(self.band.sum()) == 200
        np.testing.assert_array_equal(data[:, 0], self.ref_ids)
        assert torch.equal(state.UIDs, self.ids)
        assert abs(float(system.t)-self.times[part]) < .001
        profiles = {}
        for label in ('warpSPH', 'DualSPHysics'):
            velocity = torch.zeros_like(state.velocities)
            velocity[:, 0] = state.velocities[:, 0]
            if label == 'DualSPHysics':
                velocity[self.mapping, 0] = velocity.new_tensor(data[:, 4])
            # Both sampled wall sets are stationary in the continuity equation.
            velocity[state.kinds != 0] = 0
            velocity[:, 0] = self.mean(velocity[:, 0])
            profiles[label] = velocity
        for solver in profiles:
            positions, rho = state.positions.clone(), state.densities.clone()
            origin = self.origin
            if solver == 'DualSPHysics':
                positions[self.mapping] = positions.new_tensor(data[:, 2:4]-[.25, .5])
                rho[self.mapping] = rho.new_tensor(data[:, 5])
                if step == 0:
                    self.dual_origin = positions.clone()
                origin = self.dual_origin
            velocity = profiles[solver]
            # Unwrap displacement around one particle per row before taking its mean.
            row_drift = (positions[:, 0] - origin[:, 0]).double()
            anchor = row_drift[self.anchors][self.groups]
            displacement = row_drift - anchor
            displacement -= period*torch.round(displacement/period)
            average = self.mean(displacement)+anchor
            x_projected = origin[:, 0].double()+average
            x_projected -= period*torch.floor((x_projected+.25)/period)
            z_projected = self.mean(positions[:, 1])
            rho_projected = self.mean(rho)
            fluid = state.kinds == 0
            sx = displacement-self.mean(displacement)
            sz = positions[:, 1].double()-z_projected.double()
            base = dict(solver=solver, step=step, time_s=self.times[part],
                        x_disorder_rms_m=float(sx[self.band].square().mean().sqrt()),
                        z_disorder_rms_m=float(sz[self.band].square().mean().sqrt()))
            for flat_x, flat_z in product((False, True), repeat=2):
                pos = positions.clone()
                if flat_x:
                    pos[fluid, 0] = x_projected[fluid].to(pos.dtype)
                if flat_z:
                    pos[fluid, 1] = z_projected[fluid]
                trial = replace(state, positions=pos, velocities=velocity, densities=rho)
                adjacency = buildVerletList(trial, ctx.config.domain, verletScale=ctx.config.verletScale,
                                          supportMode=SupportScheme.SuperSymmetric, **neighborSearchOptions(ctx.config))
                if not flat_x and not flat_z:
                    for source, profile in profiles.items():
                        rate = computeMomentum(replace(trial, velocities=profile), ctx.config,
                                               ctx.schemeConfig, adjacency).double()
                        variation = (rate-self.mean(rate))[self.band]
                        self.crossed.append(dict(**base, velocity_profile=source,
                                                 shear_rate_fluctuation_rms=float(variation.square().mean().sqrt())))
                for flat_rho in (False, True):
                    rate = computeMomentum(replace(trial, densities=rho_projected if flat_rho else rho),
                                         ctx.config, ctx.schemeConfig, adjacency)
                    variation = (rate.double()-self.mean(rate.double()))[self.band]
                    self.results.append(dict(**base, uniform_x=flat_x, uniform_z=flat_z, uniform_rho=flat_rho,
                                             shear_rate_fluctuation_rms=float(variation.square().mean().sqrt())))
        write_csv(self.output/'shear-replay.csv', self.results)
        write_csv(self.output/'crossed-states.csv', self.crossed)

    def mean(self, value):
        sums = torch.zeros_like(self.counts, dtype=torch.float64).index_add_(0, self.groups, value.double())
        return (sums/self.counts)[self.groups].to(value.dtype)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('dual', type=Path)
    args = parser.parse_args()
    observer = ShearReplay(args.output, args.dual)
    run_channel(args.output, 'sampled', 50, 10.001, 7906, True, shifting=False, poiseuille=True,
                contact='off', scheme='DualSPHysics', accepted_observer=observer)
    assert len(observer.results) == len(observer.frames) * 2 * 8
    assert len(observer.crossed) == len(observer.frames) * 2 * 2
