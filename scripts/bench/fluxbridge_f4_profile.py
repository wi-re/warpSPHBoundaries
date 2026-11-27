"""Resource counters for a single full differential physical transpose."""
import argparse,csv,json,os,re,subprocess,sys
from pathlib import Path


def main(args):
    args.output.mkdir(parents=True,exist_ok=True)
    if args.compiler_only:
        import warp as wp
        from fluxbridge_primal import provenance
        from fluxbridge_precision_audit import compile_rows
        from warpSPHBoundaries.fluxbridge.triangle_func import functions
        from warpSPHBoundaries.fluxbridge.fields import inplace_weights
        from warpSPHBoundaries.fluxbridge._device_differential import kernels as value_kernels
        from warpSPHBoundaries.fluxbridge._device_triangle_channels import kernels as channel_kernels
        wp.init();block=256
        if args.family=='raw':kernel=functions(args.precision).batch_resident
        elif args.family=='values':kernel=value_kernels(args.precision,2,1,False).contract
        elif args.family=='cached':kernel=inplace_weights(args.precision,args.degree)
        else:
            block=32 if args.degree==9 else 256;ns=channel_kernels(args.precision,args.degree,block)
            kernel=ns.combined if args.family=='joint' else ns.transpose
        rows=compile_rows(args,args.precision,{kernel.module.name:kernel.module},{kernel.module.name:block})
        assembly=Path(rows[0]['ptx']);standalone=assembly.with_suffix('.standalone.ptx')
        # Same NVRTC terminating-NUL handling as fluxbridge_register_profile.
        standalone.write_bytes(assembly.read_bytes().rstrip(b'\0'))
        command=[args.ptxas,'-arch=sm_'+str(args.arch),'-v',str(standalone),'-o',str(assembly.with_suffix('.cubin'))]
        run=subprocess.run(command,capture_output=True,text=True,check=True)
        log=run.stdout+run.stderr;assembly.with_suffix('.ptxas.txt').write_text(log)
        entry=kernel.get_mangled_name()+'_cuda_kernel_forward'
        entries=re.split(r"ptxas info\s*: Compiling entry function '([^']+)'[^\n]*\n",log)
        selected=[entries[i+1] for i in range(1,len(entries),2) if entries[i]==entry]
        if len(selected)!=1:raise RuntimeError('missing or ambiguous selected-kernel resource record: '+entry)
        resource_log=selected[0]
        def number(pattern):
            found=re.search(pattern,resource_log);return int(found.group(1)) if found else None
        result=dict(source=provenance(),scope='Static compiler resources only; no achieved occupancy or executed memory traffic.',
            precision=args.precision,degree=args.degree,family=args.family,block=block,module=rows[0],command=command,entry=entry,
            registers=number(r'Used (\d+) registers'),stack_bytes=number(r'(\d+) bytes stack frame'),
            spill_store_bytes=number(r'(\d+) bytes spill stores'),spill_load_bytes=number(r'(\d+) bytes spill loads'),
            shared_bytes=number(r'(\d+) bytes smem') or 0)
        (args.output/'compiler-resources.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:result[k] for k in ('precision','degree','family','registers','stack_bytes','spill_store_bytes','spill_load_bytes','shared_bytes')}))
        return
    stem=args.output/f'transpose{args.degree}-{args.precision}'
    metrics=['launch__registers_per_thread','launch__block_size','launch__stack_size','launch__shared_mem_per_block_static','launch__shared_mem_per_block_dynamic','sm__warps_active.avg.pct_of_peak_sustained_active',
             'l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum','l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum','gpu__time_duration.sum','smsp__inst_executed.sum','dram__bytes_read.sum','dram__bytes_write.sum','l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum','l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum']
    pattern='regex:.*grouped_kernels__locals__combined.*' if args.grouped_block else 'regex:.*combined_kernels__locals__combined.*' if args.joint else 'regex:.*transpose_kernels__locals__transpose.*'
    if args.moment_storage in ('baseline','channel') and not args.atomic_joint:pattern='regex:.*kernels__locals__combined.*'
    if args.moment_storage=='retained':pattern='regex:.*grouped_kernels__locals__combined.*'
    command=[args.ncu,'--kernel-name',pattern,'--launch-count','1','--metrics',','.join(metrics),'--csv','--log-file',str(stem.with_suffix('.csv')),
        sys.executable,str(Path(__file__).with_name('fluxbridge_f4.py')),'--device','cuda:0','--precision',args.precision,'--counts',str(args.count),
        '--operators',f'transpose{args.degree}','--window','65536','--stages','--profile','full','--output',str(stem.with_suffix('.json'))]
    if args.joint:command.append('--joint-profile')
    if args.atomic_joint:command.append('--atomic-joint')
    if args.grouped_block:command.extend(['--grouped-block',str(args.grouped_block)])
    if args.moment_storage!='baseline':command.extend(['--moment-storage',args.moment_storage])
    if args.worker_multiplier!=1.:command.extend(['--worker-multiplier',str(args.worker_multiplier)])
    stem.with_name(stem.name+'-command.json').write_text(json.dumps(command,indent=2)+'\n')
    if not args.parse_only:
        with stem.with_suffix('.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy(),check=True)
    lines=stem.with_suffix('.csv').read_text().splitlines();start=next(i for i,line in enumerate(lines) if line.startswith('"ID"'))
    values={r['Metric Name']:float(r['Metric Value'].replace(',','')) for r in csv.DictReader(lines[start:]) if r.get('Kernel Name') and r['Metric Value']!='n/a'}
    result=json.loads(stem.with_suffix('.json').read_text())
    result.update(registers=int(values['launch__registers_per_thread']),block_dim=int(values['launch__block_size']),occupancy_percent=values['sm__warps_active.avg.pct_of_peak_sustained_active'],
        local_bytes_per_interaction=32*(values['l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum']+values['l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum'])/args.count,
        stack_bytes=values['launch__stack_size'],static_shared_bytes_per_block=values['launch__shared_mem_per_block_static'],dynamic_shared_bytes_per_block=values['launch__shared_mem_per_block_dynamic'],profiled_ms=values['gpu__time_duration.sum']/1e6)
    result.update(instructions_per_interaction=values['smsp__inst_executed.sum']/args.count,dram_bytes_per_interaction=(values['dram__bytes_read.sum']+values['dram__bytes_write.sum'])/args.count if all(k in values for k in ('dram__bytes_read.sum','dram__bytes_write.sum')) else None,unavailable_metrics=[k for k in metrics if k not in values],global_load_sector_bytes_per_interaction=32*values['l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum']/args.count,global_store_sector_bytes_per_interaction=32*values['l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum']/args.count)
    stem.with_name(stem.name+'-summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('precision','operator','interactions','workspace_rows','registers','block_dim','occupancy_percent','local_bytes_per_interaction','stack_bytes','profiled_ms')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--ncu',default='/usr/local/NVIDIA-Nsight-Compute/ncu');p.add_argument('--precision',choices=['float32','float64'],required=True)
    p.add_argument('--compiler-only',action='store_true',help='Inspect actual selected kernels without GPU performance counters')
    p.add_argument('--family',choices=['raw','values','cached','joint','transpose'],default='joint')
    p.add_argument('--ptxas',default=str(Path(sys.executable).with_name('ptxas')))
    p.add_argument('--arch',type=int,default=120)
    p.add_argument('--parse-only',action='store_true',help='Parse retained profiler CSV without launching CUDA again')
    p.add_argument('--grouped-block',type=int,choices=[32,128,256])
    p.add_argument('--moment-storage',choices=['baseline','stream','local','shared','channel','retained'],default='baseline')
    p.add_argument('--worker-multiplier',type=float,default=1.)
    p.add_argument('--atomic-joint',action='store_true',help='Profile the trial COO atomic joint action')
    p.add_argument('--joint',action='store_true',help='Profile the shared forward/physical-transpose kernel')
    p.add_argument('--degree',choices=[0,3,9],type=int,required=True);p.add_argument('--count',type=int,default=4194304);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
