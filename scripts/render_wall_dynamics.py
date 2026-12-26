"""Compare four obstacle runs at nearest accepted times on a common clock.

Use the same run directories as report_sod_cylinder_impact or report_crk_squeeze.
Each panel labels its actual sample time. Colour shows lab-frame axial velocity.
For polygons give two sampled/reflected CRKSPH pairs, one per shape.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from render_crk_contact import (DPI, GAS, MUTED, PAPER, TEXT, WIDTH, MatplotlibBackend, PlottingOptions,
                                draw_panel, encodeFrames, label, mpl, updateScatterVisualize)
from report_crk_squeeze import check_match, comparison_label, load_run, nearest_frame, snapshot
from report_reflected_sod_cylinder import MATCH, MESHLESS_INTEGRATORS, cylinder_input, geometry
from report_sod_cylinder_impact import polygon_outline, read_states


def shock_series(folders, times, *, polygons=False):
    baseline = initial = None
    for i, folder in enumerate(folders):
        config, accepted = cylinder_input(folder, include_polygons=polygons)
        spec = config['spec']
        scheme = spec['scheme']
        controls = {k: spec[k] for k in MATCH}
        if polygons:
            params = spec['params']
            wall = ('sampled', 'reflected')[i % 2]
            if (scheme != 'CRKSPH' or params.get('obstacleShape') != 'polygon'
                    or params['wallRepresentation'] != wall):
                raise ValueError('Supply sampled then reflected CRKSPH polygon runs in each row')
            if i % 2 == 0:
                baseline = initial = None
            controls['params'] = {k: v for k, v in params.items() if k != 'wallRepresentation'}
            controls['solver'] = {k: v for k, v in config['solverConfig'].items() if k != 'crkReflectGas'}
        states, start = read_states(folder, config, accepted, times)
        if baseline is not None and (controls != baseline or any(
                not np.array_equal(a, b) for a, b in zip(start, initial, strict=True))):
            raise ValueError(f'{folder}: mismatched initial gas or controls')
        baseline, initial = controls, start
        _, _, _, centre, radius, _ = geometry(spec)
        name = f'{scheme} O{config["solverConfig"]["order"]}' if scheme in MESHLESS_INTEGRATORS else scheme
        obstacle = radius
        if polygons:
            obstacle = polygon_outline(spec) - (centre, 0.)
            name = f'{len(obstacle)} sides   /   {wall}'
        yield name, obstacle, [(row['time'], row['x'] - (centre, 0.), row['v'][:, 0], None) for row in states]


def disc_series(folders, times):
    runs = [load_run(root) for root in folders]
    for run in runs[1:]:
        check_match(runs[0], run)
    for run in runs:
        if run.g.wall != 'reflected' or run.frames[-1]['t'] < times[-1]:
            raise ValueError(f'{run.root}: expected a complete reflected squeeze')
        rows = []
        for target in times:
            i = nearest_frame(run, target)
            pos, vel, _, centre = snapshot(run, i)
            rows.append((run.frames[i]['t'], pos - centre, vel[:, 0], centre[0]))
        yield comparison_label(run), run.g.radius, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=('shock', 'squeeze', 'polygons'))
    parser.add_argument('runs', nargs=4, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    moving = args.case == 'squeeze'
    times = np.linspace(.005, 1.08, 216) if moving else np.linspace(.003, .45, 150)
    polygons = args.case == 'polygons'
    if polygons:
        times = np.linspace(.18, .45, 91)
    series = list(disc_series(args.runs, times) if moving else shock_series(args.runs, times, polygons=polygons))
    if len({row[0] for row in series}) != 4:
        raise ValueError('Supply four distinct method labels')
    args.output.mkdir(parents=True, exist_ok=False)
    height, w, h = 1100, 692, 424
    backend = MatplotlibBackend()
    fig = backend.create_figure('AB;CD', (WIDTH/DPI, height/DPI), False, False, None,
                                dict(dpi=DPI, facecolor=PAPER, layout='none'))
    title = 'Moving disc   /   Camera follows disc' if moving else 'Sod shock   /   Fixed cylinder'
    if polygons:
        title = 'CRKSPH   /   Shock on fixed polygons'
    label(fig, 22, 39, title, 40)
    label(fig, WIDTH - 22, 39, 'Disc →' if moving else 'Flow →', 36, MUTED, 'right')
    # Keep all saved speeds in range and zero at the same colour in both movies.
    low = min(-.2, np.floor(10 * min(float(v.min()) for _, _, rows in series for _, _, v, _ in rows)) / 10)
    high = np.ceil(10 * max(float(v.max()) for _, _, rows in series for _, _, v, _ in rows)) / 10
    zero = -low / (high-low)
    cmap = mpl.colors.LinearSegmentedColormap.from_list('axial', [
        (0., '#ffd0b4'), (.6*zero, '#f26086'), (zero, '#32558d'),
        (zero+.36*(1-zero), '#35bad9'), (zero+.72*(1-zero), '#8be6b5'), (1., '#ffda5c')])
    label(fig, 24, 1057, 'Axial velocity in the lab frame', 31)
    bar = fig.add_axes((.435, .035, .47, .019))
    bar.imshow([list(range(256))], aspect='auto', cmap=cmap, extent=(low, high, 0, 1))
    bar.axis('off')
    for tick in (low, 0, high):
        label(fig, WIDTH*(.435+.47*(tick-low)/(high-low)), 1079, f'{tick:g}', 25, TEXT, 'center')
    left, width = (-.48, .96) if moving else (-.72, 1.08)
    if polygons:
        left, width = -.48, .82
    half = width*h/(2*w)
    opts = PlottingOptions(vMin=low, vMax=high, markerSize=(7.2*72/DPI)**2, showColorBar=False)
    panels = []
    if moving:
        end = json.loads((args.runs[0]/'resolved.json').read_text())['spec']['L']
    for j, (ax, (name, radius, _)) in enumerate(zip(backend.get_axes().values(), series, strict=True)):
        x0, top = 20 + (j % 2)*708, 128 + (j // 2)*484
        draw_panel(ax, (x0/WIDTH, 1-(top+h)/height, w/WIDTH, h/height), (left, -half, width, 2*half),
                   None if polygons else radius, outline=radius if polygons else None)
        label(fig, x0, top-26, name, 32, '#94D9FA')
        clock = label(fig, x0+w, top-26, '', 28, MUTED, 'right')
        sides = [ax.axvline(0, color=TEXT, lw=2) for _ in range(2)] if moving else []
        panels.append(SimpleNamespace(ax=ax, clock=clock, scatter=None, sides=sides))
    manifest = []
    for i, target in enumerate(times):
        observed = {}
        for (name, _, rows), panel in zip(series, panels, strict=True):
            t, xy, vx, centre = rows[i]
            observed[name] = t
            panel.clock.set_text(f't = {t:.4f}')
            visible = (xy[:, 0] >= left) & (xy[:, 0] <= left+width) & (abs(xy[:, 1]) <= half)
            state = SimpleNamespace(positions=torch.as_tensor(xy[visible]), quantities=torch.as_tensor(vx[visible]))
            panel.scatter = updateScatterVisualize(panel.scatter, fig, panel.ax, state, None, opts)
            points = panel.scatter[0]
            points.set_cmap(cmap)
            points.set_edgecolor(GAS)
            points.set_linewidth(.22)
            points.set_zorder(2)
            if moving:
                for line, x in zip(panel.sides, (-centre, end-centre), strict=True):
                    line.set_xdata([x, x])
        manifest.append(dict(target=target, saved=observed))
        backend.export(args.output / f'frame_{i:05d}.png', dpi=DPI, pil_kwargs={'compress_level': 1})
        if i % 24 == 0:
            print(i, observed, flush=True)
    backend.close()
    (args.output / 'times.json').write_text(json.dumps(manifest, indent=2) + '\n')
    if not encodeFrames(str(args.output.resolve()), framerate=16, bitrate='12M', gif=False):
        raise RuntimeError('No movie written')


if __name__ == '__main__':
    main()
