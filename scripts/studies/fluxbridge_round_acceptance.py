"""Accuracy and end-to-end costs for ordinary-fluid circle/cylinder baselines."""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import warp as wp

from warpSPHBoundaries.fluxbridge import baseline
from warpSPHBoundaries.fluxbridge import round as round_module
from warpSPHBoundaries.fluxbridge.disk import DiskQuadratureEvaluator
from warpSPHBoundaries.fluxbridge.round import CircleEvaluator, CylinderEvaluator
from fluxbridge_radial_acceptance import timed

ROOT = Path(__file__).resolve().parents[2]
PRECISIONS = ('float32', 'float64', 'float32_compensated')


def sources():
    names = ['src/warpSPHBoundaries/fluxbridge/'+n+'.py' for n in
             ('round', '_round_code', '_cylinder_profiles', 'cylinder_reference', 'disk', '_disk_code')]
    names += ['tests/fluxbridge/test_round.py', 'tests/fixtures/fluxbridge-cylinder-v1.json',
              'scripts/make_fluxbridge_cylinder_fixtures.py', str(Path(__file__).relative_to(ROOT))]
    return {n: hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in names}


def accuracy(device, precisions):
    disks = json.loads((ROOT/'tests/fixtures/fluxbridge-diskbox-v1.json').read_text())['cases']
    cylinders = json.loads((ROOT/'tests/fixtures/fluxbridge-cylinder-v1.json').read_text())['cases']
    rows = []
    for precision in precisions:
        for cls, cases in ((CircleEvaluator, [c for c in disks if c['kind'] == 'disk']),
                           (CylinderEvaluator, cylinders)):
            for kernel in ('w2', 'w4', 'w6', 'cubic'):
                selected = [c for c in cases if c['kernel'] == kernel]
                ev = cls(kernel=kernel, precision=precision, device=device)
                n, kw = ([.6, .8], {}) if cls == CircleEvaluator else ([1, 0, 0], {'axes': [0, 0, 1]})
                b = ev.prepare([c['distance'] for c in selected], n, 1.,
                               radii=[c['radius'] for c in selected], **kw)
                b.launch()
                value = b.numpy() if cls == CircleEvaluator else b.work.numpy()
                ref = np.array([c['values' if cls == CircleEvaluator else 'invariants'] for c in selected], float)
                error = abs(value-ref)/(1+abs(ref))
                budget = 1e-10 if precision == 'float64' else 1e-5
                rows.append(dict(kind=ev.kind, kernel=kernel, precision=precision,
                    cases=len(selected), checked_channels=error.size, nodes=ev.nodes,
                    budget=budget, worst_mixed_error=float(error.max()),
                    failing_channels=int(np.sum(~np.isfinite(error) | (error > budget))),
                    rejected_cases=0, fallback_count=0))
    return rows


def runtime(device, precisions, counts):
    rows = []
    for precision in precisions:
        for kernel in ('w2', 'cubic'):
            for cls in (CircleEvaluator, CylinderEvaluator):
                ev, setup = timed(lambda: cls(kernel=kernel, precision=precision, device=device), device, 3)
                # Accuracy runs first: profile and JIT caches may be warm.
                for count in counts:
                    for placement in ('mixed', 'near_surface'):
                        d = np.linspace(-.4, .9, count) if placement == 'mixed' else np.full(count, 1e-8)
                        n, kw = ([1, 0], {}) if cls == CircleEvaluator else ([1, 0, 0], {'axes': [0, 0, 1]})
                        b, allocation = timed(lambda: ev.prepare(d, n, 1., radii=.5, **kw), device, 3)
                        _, first = timed(b.launch, device, 1)
                        _, warm = timed(b.launch, device, 7)
                        _, readback = timed(b.numpy, device, 3)
                        _, complete = timed(lambda: ev.evaluate(d, n, 1., radii=.5, **kw), device, 3)
                        row = dict(kind=ev.kind, kernel=kernel, precision=precision, queries=count,
                            outputs=len(baseline(ev.dimension)), placement=placement, nodes=ev.nodes,
                            accepted_batch_bytes=b.bytes, setup=setup, allocation_upload=allocation,
                            first_prepared_launch=first, warm=warm, readback=readback, complete=complete)
                        if cls == CircleEvaluator:
                            old = DiskQuadratureEvaluator(kernel=kernel, precision=precision, device=device)
                            previous = old.prepare(d, n, 1., radii=.5)
                            previous.launch()
                            _, old_cost = timed(previous.launch, device, 7)
                            row['previous_circle_warm'] = old_cost
                            row['warm_speedup_vs_previous_circle'] = old_cost['median_ms']/warm['median_ms']
                            row['mixed_difference_vs_previous_circle'] = float(np.max(
                                abs(b.numpy()-previous.numpy())/(1+abs(previous.numpy()))))
                        row['graph_replay'] = None
                        if device.is_cuda:
                            with wp.ScopedCapture(device=device) as capture:
                                b.launch()
                            _, row['graph_replay'] = timed(lambda: wp.capture_launch(capture.graph), device, 7)
                        rows.append(row)
    return rows


def compile_only(precision, output, arch):
    import warp._src.build as build
    for cls in (CircleEvaluator, CylinderEvaluator):
        for solid in ('inside', 'outside'):
            cls(precision=precision, solid=solid)
    module = wp.get_module(round_module.__name__)
    options = dict(module.options, block_dim=256)
    source, extension, _, ltoirs, fatbins = module._run_codegen(options, is_cpu=False)
    path = output/f'round-{precision}.{extension}'
    path.write_text(source)
    ptx = output/f'round-{precision}.ptx'
    build.build_cuda(str(path), arch, str(ptx), pch_dir=None, use_precompiled_headers=False,
                     fast_math=False, fuse_fp=False, ltoirs=ltoirs, fatbins=fatbins)
    instructions = [s.strip() for s in ptx.read_text().splitlines()
                    if '.f64' in s and not s.strip().startswith(('.', '//'))]
    report = dict(precision=precision, arch=arch, compile_passed=True,
                  gpu_execution_tested=False, fp64_instructions=len(instructions),
                  ptx_bytes=ptx.stat().st_size, source_sha256=sources())
    (output/f'compile-{precision}.json').write_text(json.dumps(report, indent=2)+'\n')
    if precision != 'float64' and instructions:
        raise RuntimeError('unexpected fp64 instructions in the fp32 round evaluator')
    print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--precision', choices=PRECISIONS, action='append')
    parser.add_argument('--counts', type=int, nargs='+', default=[1, 128, 4096])
    parser.add_argument('--compile-only', choices=PRECISIONS)
    parser.add_argument('--arch', type=int, default=80)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.compile_only:
        compile_only(args.compile_only, args.output, args.arch)
        return
    device = wp.get_device(args.device)
    with (open('/tmp/fluxbridge-gpu.lock', 'w') if device.is_cuda else nullcontext(None)) as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        precisions = args.precision or PRECISIONS
        checks = accuracy(device, precisions)
        cpu = platform.processor()
        if Path('/proc/cpuinfo').exists():
            cpu = next((s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                        if s.startswith('model name')), cpu)
        report = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), device=str(device),
            cpu=cpu, warp=wp.__version__, gpu_execution_tested=device.is_cuda,
            source_sha256=sources(), accuracy=checks, runtime=runtime(device, precisions, args.counts),
            limitations=['fixed-order numerical circle flux, not closed-form completed integrals',
                'cylinder profiles are host-fp64 Chebyshev approximations of projected 3D kernels',
                'finite checks and order refinement are not universal accuracy bounds',
                'setup/first prepared launch may reuse profile/JIT caches warmed by accuracy checks',
                'timings start with supplied reduced geometry; no search/projection or fluid solve',
                'accepted arrays exclude static plans, allocator reservation and host temporaries'])
        (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        print(args.output/'report.json')
        if any(r['failing_channels'] for r in checks):
            raise SystemExit('accuracy gate failed')


if __name__ == '__main__':
    main()
