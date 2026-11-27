"""Profile local-memory traffic separately from complete-action throughput.

Run on a CUDA host with Nsight Compute. The companion JSON records exact
loaded source hashes; CSV contains registers, achieved occupancy, local sectors
and kernel duration. Only the first integration/material tile is profiled.
The summary normalizes traffic by that tile's live interactions, which can be
smaller than the requested count. Instrumented durations are not throughput receipts.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def compiler_resources(args):
    """Static chart-kernel resources; no GPU performance counters required.

    Spill byte counts are compiler properties, not executed traffic or measured
    occupancy. Keep the full PTX and ptxas report alongside the JSON receipt.
    """
    import warp as wp
    from fluxbridge_precision_audit import compile_rows
    from fluxbridge_primal import provenance
    from warpSPHBoundaries.fluxbridge._device_material_integration import kernels
    wp.init()
    degree=3+args.degree if args.family=='integrals' else 3+2*args.degree
    from warpSPHBoundaries.fluxbridge._device_material_direct import kernels as material_kernels,prepare_forcing
    if args.family=='integrals':
        from warpSPHBoundaries.fluxbridge._device_material_integrals import kernels as integral_kernels
        api=kernels(args.precision,degree,args.kernel)
        selected=[(api.reference_integrate,api.reference_block_dim),(api.exterior_integrate,api.reference_block_dim),
                  (integral_kernels(args.precision,3,args.degree,args.expanded).contract,256)]
    else:
        api=material_kernels(args.precision,3,args.degree,args.family=='affine',args.degree>=2,kernel=args.kernel,prepared=args.expanded)
        selected=[(api.reference_integrate,api.reference_block_dim),(api.exterior_integrate,api.reference_block_dim),(api.action,128)]
        if args.expanded:selected.append((prepare_forcing(args.precision,3,args.degree),256))
    modules={k.module.name:k.module for k,block in selected if k is not None}
    block_dims={k.module.name:block for k,block in selected if k is not None}
    if not modules:raise ValueError('this operator has no separate chart producer')
    rows=compile_rows(SimpleNamespace(output=args.output,arch=args.arch),args.precision,
                      modules,block_dims)
    for row in rows:
        ptx=Path(row['ptx'])
        # NVRTC emits a terminating NUL, which standalone ptxas rejects.
        standalone=ptx.with_suffix('.standalone.ptx')
        standalone.write_bytes(ptx.read_bytes().rstrip(b'\0'))
        command=[args.ptxas,'-arch=sm_'+str(args.arch),'-v',str(standalone),
                 '-o',str(ptx.with_suffix('.cubin'))]
        result=subprocess.run(command,capture_output=True,text=True,check=True)
        row['ptxas_command']=command
        row['static_resource_report']=result.stdout+result.stderr
        ptx.with_suffix('.resources.txt').write_text(row['static_resource_report'])
    report=dict(scope='Static actual material chart/action/preparation kernels; no achieved occupancy or measured local-memory traffic',
                source=provenance(),warp=wp.__version__,precision=args.precision,
                kernel=args.kernel,degree=args.degree,family=args.family,expanded=args.expanded,arch=args.arch,modules=rows)
    (args.output/'compiler-resources.json').write_text(json.dumps(report,indent=2)+'\n')
    if any(row['unexpected_float_instructions'] for row in rows):
        raise RuntimeError('opposite precision in emitted chart producer')
    print(json.dumps(dict(modules=len(rows),output=str(args.output)),indent=2))


def summarize(stem):
    receipt = json.loads(stem.with_suffix('.json').read_text())
    row = receipt['rows'][0]
    interactions = min(row['interactions'], row['storage']['direct']['workspace_rows'])
    lines = stem.with_suffix('.csv').read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('"ID"'))
    stages = {}
    for metric in csv.DictReader(lines[start:]):
        if not metric.get('Kernel Name'):
            continue
        name=metric['Kernel Name']
        stage = ('exterior_moments' if 'exterior_integrate' in name else 'reference_moments' if 'reference_integrate' in name else 'finite_moments' if 'finite_integrate' in name else 'general_moments' if 'integrate' in name else 'interval' if 'correct' in name or 'interval' in name
                 else 'arcs' if 'arcs' in name else 'profile_interval' if '__full_' in name else 'material')
        stages.setdefault(stage, {})[metric['Metric Name']] = float(metric['Metric Value'].replace(',', ''))
    result = dict(profiled_interactions=interactions, requested_interactions=row['interactions'], stages={})
    for stage, metrics in stages.items():
        result['stages'][stage] = dict(
            threads_per_block=metrics.get('launch__block_size'),
            registers_per_thread=int(metrics['launch__registers_per_thread']),
            achieved_occupancy_percent=metrics['sm__warps_active.avg.pct_of_peak_sustained_active'],
            local_traffic_KiB_per_interaction=32 * (
                metrics['l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum'] +
                metrics['l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum']) / interactions / 1024,
            profiled_duration_ms=metrics['gpu__time_duration.sum'] / 1e6,
            static_shared_bytes_per_block=metrics.get('launch__shared_mem_per_block_static'),
            shared_load_bank_conflicts=metrics.get('l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum'),
            shared_store_bank_conflicts=metrics.get('l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum'),
            shared_load_wavefronts=metrics.get('l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum'),
            shared_store_wavefronts=metrics.get('l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum'),
            configured_stack_size=metrics['launch__stack_size'],
        )
    stem.with_name(stem.name + '-summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main(args):
    if args.count % 32:
        raise ValueError('count must be a multiple of 32')
    if args.degree == 0 and args.family == 'affine':
        raise ValueError('P0 affine material action is unsupported')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.compiler_only:
        compiler_resources(args)
        return
    if args.expanded:raise ValueError('--expanded currently selects compiler-only resource inspection')
    stem = args.output / f'{args.kernel}-{args.precision}-p{args.degree}-{args.family}'
    command = [
        args.ncu, '--kernel-name', args.kernel_regex,
        '--launch-count', str(args.launch_count if args.launch_count is not None else (4 if args.kernel in ('cubic','w6') else 2 if args.degree == 0 else 3)), '--metrics', ','.join((
            'launch__registers_per_thread',
            'launch__block_size',
            'launch__stack_size',
            'launch__shared_mem_per_block_static',
            'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum',
            'l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum',
            'l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum',
            'l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum',
            'sm__warps_active.avg.pct_of_peak_sustained_active',
            'l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum',
            'l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum',
            'gpu__time_duration.sum')),
        '--csv', '--log-file', str(stem.with_suffix('.csv')),
        sys.executable, str(Path(__file__).with_name('fluxbridge_direct_material.py')),
        '--device', 'cuda:0', '--precision', args.precision,
        '--kernel', args.kernel, '--geometry', args.geometry, '--counts', str(args.count),
        '--degrees', str(args.degree), '--families', args.family,
        '--variants', 'direct', '--repeats', '1',
        '--output', str(stem.with_suffix('.json')),
    ]
    with stem.with_suffix('.log').open('w') as log:
        subprocess.run(command, env=os.environ.copy(), stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    print(json.dumps(summarize(stem), indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ncu', default='/usr/local/NVIDIA-Nsight-Compute/ncu')
    p.add_argument('--compiler-only',action='store_true',help='Compile chart producers and report static resources without GPU counters; does not measure occupancy/traffic')
    p.add_argument('--expanded',action='store_true',help='Inspect precompute=True material preparation and actual chart/action kernels with --compiler-only')
    p.add_argument('--ptxas',default=str(Path(sys.executable).with_name('ptxas')))
    p.add_argument('--arch',type=int,default=120)
    p.add_argument('--precision', choices=['float32', 'float64'], required=True)
    p.add_argument('--kernel', choices=['w2', 'w4', 'w6', 'cubic'], default='w2')
    p.add_argument('--geometry', choices=['regular', 'small', 'thin'], default='regular')
    p.add_argument('--degree', type=int, choices=range(4), default=3)
    p.add_argument('--family', choices=['point', 'affine', 'integrals'], default='affine')
    p.add_argument('--count', type=int, default=65536)
    p.add_argument('--kernel-regex', default='regex:.*(integrate|action|contract).*', help='Profile the first analytic tile and its contraction; override count for experiments')
    p.add_argument('--launch-count', type=int)
    p.add_argument('--output', type=Path, required=True)
    main(p.parse_args())
