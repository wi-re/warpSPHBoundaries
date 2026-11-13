"""Current analytic Scene component probe; suitable for installed-stack checks."""
import argparse
import importlib.abc
import os
import sys

p = argparse.ArgumentParser()
p.add_argument('--output', required=True)
p.add_argument('--device', default='cpu')
p.add_argument('--frontend', choices=('legacy', 'fluxbridge'), default='legacy')
a = p.parse_args()
if os.environ.get('WARPSPHCORE_BACKEND') == 'native':
    class NoWarp(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split('.')[0] == 'warp':
                raise AssertionError('Native Scene attempted Warp import: ' + name)
    sys.meta_path.insert(0, NoWarp())
else:
    import warp as wp
    def reject(*args, **kwargs):
        raise AssertionError('Native Scene attempted Warp execution')
    wp.launch = wp.capture_launch = reject
    wp.Launch.launch = reject

import torch
from warpSPHCore import ParticleState, KernelFunctions
from warpSPHBoundaries.scene import AnalyticBoundary, Body, BoxRep, Scene, SurfaceRep
if a.frontend == 'fluxbridge':
    from warpSPHBoundaries.fluxbridge import SceneBoundary as AnalyticBoundary
from warpSPHBoundaries.scene.fused import WallOutput
from warpSPHBoundaries.scene.periodic import Periodic
from warpSPHBoundaries.edge.fused_group import FusedGroup

x = torch.tensor([[.04, .02], [.2, .1], [.5, .2], [1.2, -.1]],
                 device=a.device, dtype=torch.float64)
h = torch.full((len(x),), .45, device=a.device, dtype=x.dtype)
ps = ParticleState(positions=x, supports=h, masses=torch.ones_like(h),
    densities=torch.ones_like(h), kinds=torch.zeros(len(x), device=a.device, dtype=torch.int32))
tri = SurfaceRep.polygon([(-.08, -.04), (.08, -.04), (0., .1)])
scene = Scene([Body(bodyId=0, reps=[BoxRep((-1., -.6), (1., .6), 'outside')]),
               Body(bodyId=1, center=(.4, -.1), angle=.3, reps=[tri])], a.device)
scene.setPeriodic(Periodic((-2., -2.), (2., 2.), (True, True)), .5)
provider = AnalyticBoundary(scene, box_mode='polygon')
values = {}
for kernel in (KernelFunctions.Wendland2, KernelFunctions.Wendland4):
    wall = provider.aggregate(ps, .5, kernel, laplacian=True)
    assert wall.items and any(item['rep']._triangle is not None for item in wall.items)
    for name, tensor in wall.out.items():
        assert tensor.isfinite().all()
        values[kernel.name + '.' + name] = tensor.detach().cpu().clone()
    axes = torch.tensor([[1., 0.]] * len(x), device=a.device, dtype=x.dtype)
    values[kernel.name + '.cone'] = wall.cone_area(axes, .7).detach().cpu().clone()
    values[kernel.name + '.direction'] = wall.dir_extreme(axes[None].expand(2, -1, -1).contiguous()).detach().cpu().clone()
    extra = wall.evaluate((WallOutput('m1', 0, 'm1'),))
    values.update({kernel.name + '.' + k: v.detach().cpu().clone() for k, v in extra.items()})
    try:
        wall.evaluate((WallOutput('m2', 0, 'm2'),))
    except NotImplementedError as error:
        assert 'explicit SurfaceRep' in str(error)
    else:
        raise AssertionError('implicit BoxRep m2 restriction changed')
    explicit = AnalyticBoundary(Scene([Body(bodyId=0, reps=[tri])], a.device), box_mode='polygon')
    second = explicit.aggregate(ps, .5, kernel).evaluate((WallOutput('m2', 0, 'm2'),))
    values[kernel.name + '.m2'] = second['m2'].detach().cpu().clone()
    copied = provider.aggregate(ps, .5, kernel, laplacian=True)
    copied.copy_from(wall)
    for name in wall.out:
        torch.testing.assert_close(copied.out[name], wall.out[name], rtol=0, atol=0)
    group = FusedGroup(kernel.name.replace('Wendland', 'w') + 'p5').resolved()
    assert (group.route, group.nodes, group.panels) == ('cheb', 16, 8)
    values[kernel.name + '.route'] = (group.route, group.nodes, group.panels)
if a.device.startswith('cuda'):
    provider.aggregate(ps, .5, KernelFunctions.Wendland4, laplacian=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = provider.aggregate(ps, .5, KernelFunctions.Wendland4, laplacian=True)
    x.add_(.013)
    provider.bodies[0].center.add_(.02)
    graph.replay()
    saved = {key: value.clone() for key, value in captured.out.items()}
    expected = provider.aggregate(ps, .5, KernelFunctions.Wendland4, laplacian=True)
    for key in saved:
        torch.testing.assert_close(saved[key], expected.out[key], rtol=0, atol=0)
        values['replay.' + key] = saved[key].detach().cpu().clone()
torch.save(values, a.output)
if os.environ.get('WARPSPHCORE_BACKEND') == 'native':
    assert not any(name.split('.')[0] == 'warp' for name in sys.modules)
print('Native Scene: periodic box/conditioned triangle, moments, contact and copy passed', flush=True)
