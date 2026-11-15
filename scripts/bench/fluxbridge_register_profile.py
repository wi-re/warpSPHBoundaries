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
        stage = 'moments' if 'integrate' in metric['Kernel Name'] else 'material'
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
    stem = args.output / f'{args.kernel}-{args.precision}-p{args.degree}-{args.family}'
    command = [
        args.ncu, '--kernel-name', 'regex:.*(integrate|action).*',
        '--launch-count', '2', '--metrics', ','.join((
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
        '--kernel', args.kernel, '--counts', str(args.count),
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
    p.add_argument('--precision', choices=['float32', 'float64'], required=True)
    p.add_argument('--kernel', choices=['w2', 'w4', 'w6', 'cubic'], default='w2')
    p.add_argument('--degree', type=int, choices=range(4), default=3)
    p.add_argument('--family', choices=['point', 'affine'], default='affine')
    p.add_argument('--count', type=int, default=65536)
    p.add_argument('--output', type=Path, required=True)
    main(p.parse_args())
