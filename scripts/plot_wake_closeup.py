"""Near-wall rendering for the sampled cylinder-wake diagnostic."""

from pathlib import Path

import torch
from vispy.scene import visuals
from warpSPH.cases.common.weaklyCompressible import paramShapeSdf
from warpSPHCore import DomainDescription, ParticleState
from warpSPHPlotting import DivergingColorMap, PlottingOptions, VisualizeOptions, visualize


def wake_closeup(step_window=None):
    lower, upper = (-0.9, -1.0), (1.6, 1.0)
    view = DomainDescription(torch.tensor(lower), torch.tensor(upper), torch.zeros(2, dtype=torch.bool), 2)
    options = {
        "A": PlottingOptions(plotTitle="Fluid density", colorMap=DivergingColorMap.coolwarm,
                             vMin=0.90, midPoint=1.0, vMax=1.10, plotDomain=False),
        "B": PlottingOptions(plotTitle="Red markers · fluid inside the disc", showColorBar=False,
                             fluidVisualization=VisualizeOptions.Passive, plotDomain=False),
    }
    gap = None
    markers = None

    def frame(ctx, system):
        state = system.state
        radius = ctx.param("obstacleSize")
        diameter = 2 * radius
        centre = state.positions.new_tensor(ctx.param("obstacleOffset"))
        local = (state.positions - centre) / diameter
        visible = ((local >= local.new_tensor(lower)) & (local <= local.new_tensor(upper))).all(dim=1)
        rows = visible & (state.kinds == 0)
        particle_view = ParticleState(positions=local[rows], supports=state.supports[rows] / diameter,
                                      masses=state.masses[rows] / diameter**2, kinds=state.kinds[rows],
                                      densities=state.densities[rows])
        with torch.enable_grad():
            inside = gap(state.positions[rows])[0] < 0
        crossed = particle_view.positions[inside].detach().cpu().numpy()
        impulse = "on" if ctx.schemeConfig.mdbcNoPenShiftMode == "impulse" else "off"
        title = (f"Cylinder wake · t = {ctx.readTime(system):.4f} · {len(crossed)} fluid particles inside\n"
                 f"Disc-centred coordinates in diameters · no-penetration impulse {impulse}")
        return particle_view, {"A": particle_view.densities, "B": particle_view.densities}, crossed, title

    def export(ctx, plotter, step, crossed):
        markers.visible = len(crossed) > 0
        if markers.visible:
            markers.set_data(crossed, face_color="#d92045", edge_color="white", size=9, edge_width=1)
        if ctx.imagePath:
            plotter.export(str(Path(ctx.imagePath) / f"frame_{step:07d}.png"), compress_level=1)

    def setup(ctx, system):
        nonlocal gap, markers
        gap = paramShapeSdf(ctx)
        particles, quantities, crossed, title = frame(ctx, system)
        plotter = visualize(particles, view, quantities, options, mosaic="AB", figsize=(13, 6),
                            figTitle=title, backend="vispy", backendOptions=ctx.spec.plotBackendOptions)
        theta = torch.linspace(0, 2 * torch.pi, 361)
        circle = (0.5 * torch.stack((theta.cos(), theta.sin()), dim=1)).numpy()
        for panel in plotter.plotStates.values():
            outline = visuals.Line(circle, color="#17243b", width=2, method="agg", parent=panel.view.scene)
            outline.order = 10
        markers = visuals.Markers(parent=plotter.plotStates["B"].view.scene)
        markers.order = 11
        if step_window is None:
            export(ctx, plotter, 0, crossed)
        return plotter

    def update(ctx, system, plotter, step):
        completed_step = step + 1
        if step_window is not None and not step_window[0] <= completed_step <= step_window[1]:
            return
        particles, quantities, crossed, title = frame(ctx, system)
        plotter.updateQuantities(quantities, newParticleState=particles, redraw=False)
        plotter.updateTitle(f"Step {completed_step} · {title}")
        export(ctx, plotter, completed_step if step_window is not None else step, crossed)

    return setup, update
