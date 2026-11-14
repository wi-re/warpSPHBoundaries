"""Matched foundation-buffer measurements, not sparse-search qualification.

Run unchanged against the checkpoint and repaired source (PYTHONPATH selects
the package). Overlapping triangles ensure every counted candidate interacts;
preparation, update, action, storage and launch costs are reported separately.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

import numpy as np
import warp as wp
import warpSPHBoundaries
from warpSPHBoundaries.fluxbridge import (
    Geometry, Evaluator, Request, PolynomialField, FieldEvaluator,
    ResistanceMaterial, AffineResistanceMaterial,
)
from fluxbridge_primal import timed, audit, kernel_stages


def main(args):
    device = wp.get_device(args.device)
    root = Path(warpSPHBoundaries.__file__).resolve().parents[1]
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    report = dict(label=args.label, package_path=str(root), revision=args.revision,
                  source_files=hashes, source_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                  command=sys.argv, warp=wp.__version__, device=str(device), device_name=device.name, rows=[],
                  scope='Explicit dense nonperiodic candidate lifetime; every overlapping triangle interacts. No sparse-search or whole-path acceptance claim. Numerical input/model construction is still host code.')
    e = args.elements
    geo = Geometry([[[0., 0.], [2., 0.], [0., 2.]]] * e, 2)
    opts = dict(precision=args.precision, device=device)
    if args.family == 'occupancy':
        owner = Evaluator(geo, [Request((0, 0))], **opts)
        ev = owner
    elif args.family == 'field':
        owner = FieldEvaluator(PolynomialField(geo, [{(0, 0): [1., 2.], (3, 0): [.3, -.2]}] * e), **opts)
        ev = owner.evaluator
    else:
        kind = AffineResistanceMaterial if args.family == 'affine' else ResistanceMaterial
        owner = kind(geo, [[np.diag([2., 3.])]] * e,
                     np.tile([[[.1, .2], [.3, .4], [.2, .1]]], (e, 1, 1))).compile(**opts)
        ev = owner.evaluator.evaluator
    real, vec = ev.api.real, ev.api.vec
    for n in args.counts:
        x = wp.array([[.2 + .02 * (i % 17) / 17, .3, 0.] for i in range(n)], dtype=vec, device=device)
        h = wp.full(n, 1., dtype=real, device=device)
        u = wp.full((n, 2), .4, dtype=real, device=device)
        m = wp.full(n, .7, dtype=real, device=device)
        L = wp.full((n, 2, 2), .1, dtype=real, device=device)
        make = lambda: owner.prepare_device(x, h, pair_capacity=n * e)
        b = make()
        fb = b if args.family in ('occupancy', 'field') else b.batch
        if args.family == 'affine': action = lambda: b.apply_device(u, m, L)
        elif args.family == 'point': action = lambda: b.apply_device(u, m)
        else: action = b.launch
        update = lambda: b.update_device(x, h)
        def complete():
            update(); action()
        for _ in range(5): complete()
        wp.synchronize_device(device)
        # Measured preparation includes allocation, index generation and input
        # snapshots, with compilation warmed; completion fence is in the harness.
        start = perf_counter()
        prepared = make()
        wp.synchronize_device(device)
        preparation_ms = (perf_counter() - start) * 1e3
        del prepared
        row = dict(precision=args.precision, family=args.family, queries=n, elements=e, interactions=n*e,
                   preparation_wall_ms=preparation_ms, batch_bytes=b.bytes, static_bytes=ev.static_bytes,
                   update=timed(update, device, args.repeats), action=timed(action, device, args.repeats),
                   update_action=timed(complete, device, args.repeats), action_audit=audit(action, device),
                   update_audit=audit(update, device), kernel_stages=kernel_stages(action, device, args.repeats))
        for stage in ('update', 'action', 'update_action'):
            timing = row[stage]
            ms = statistics.median(timing['device_event_ms']) if device.is_cuda else timing['median_ms']
            timing['million_interactions_s'] = n * e / (ms * 1000)
        outputs = [fb.values] if args.family in ('occupancy', 'field') else [b.force, b.reaction, b.power] + ([b.gradient_load] if args.family == 'affine' else [])
        row['outputs'] = [dict(shape=a.shape, values=a.numpy().tolist()) for a in outputs] if args.save_outputs else [dict(shape=a.shape, finite=bool(np.isfinite(a.numpy()).all())) for a in outputs]
        report['rows'].append(row)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({k: row[k] for k in ('family', 'precision', 'queries', 'elements', 'preparation_wall_ms', 'batch_bytes', 'update_action')}, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--device', required=True); p.add_argument('--precision', choices=['float32', 'float64'], required=True)
    p.add_argument('--family', choices=['occupancy', 'field', 'point', 'affine'], default='occupancy')
    p.add_argument('--elements', type=int, default=16); p.add_argument('--counts', type=int, nargs='+', required=True)
    p.add_argument('--repeats', type=int, default=21); p.add_argument('--save-outputs', action='store_true')
    p.add_argument('--label', required=True); p.add_argument('--revision', required=True); p.add_argument('--output', type=Path, required=True)
    main(p.parse_args())
