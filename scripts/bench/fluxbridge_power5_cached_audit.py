"""Audit exact cached CUDA code from a numerical receipt's log.

CPU-only compiler diagnostics. Does not execute or qualify numerical operators.
Keep output outside the checkout; log/cache hashes pin the code actually run.
"""
import argparse
import concurrent.futures
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path


def precision_audit(assembly,precision):
    other='.f64' if precision=='float32' else '.f32'
    opposite=[s.strip() for s in assembly.splitlines() if other in s and not s.strip().startswith(('.', '//'))]
    conversions=[s.strip() for s in assembly.splitlines() if 'cvt.' in s and ('.f32.f64' in s or '.f64.f32' in s)]
    highwords={reg:arg for reg,arg in re.findall(r'mov\.b64\s+\{[^{};]*?,\s*(%r\d+)\},\s*(%fd\d+);',assembly)}
    words={dst:highwords[src] for dst,src in re.findall(r'mov\.b32\s+(%f\d+),\s*(%r\d+);',assembly) if src in highwords}
    classified=[];remaining=[];proof={}
    for instruction in opposite:
        absolute=re.match(r'abs\.f32\s+(%f\d+),\s*(%f\d+);',instruction)
        compare=re.match(r'setp\.(?:lt|geu)\.f32\s+%p\d+,\s*(%f\d+),\s*0f[0-9A-Fa-f]+;',instruction)
        if precision=='float64' and absolute and absolute[2] in words:
            words[absolute[1]]=words[absolute[2]];classified.append(instruction);proof[instruction]=words[absolute[2]]
        elif precision=='float64' and compare and compare[1] in words:
            classified.append(instruction);proof[instruction]=words[compare[1]]
        else:remaining.append(instruction)
    return dict(numeric_conversions=conversions,opposite_type_instructions=opposite,
                ieee_word_classification=classified,word_source_double_registers=proof,
                unclassified_instructions=remaining,passed=not(conversions or remaining))


def modules(log,all_polygon_kernels=False):
    pending=[];rows=[]
    for line in log.read_text().splitlines():
        pattern=r"functions__locals__(?:batch_resident|make_extra__locals__extra)_[0-9a-f]+"
        if all_polygon_kernels:pattern+=r"|kernels__locals__(?:prepare|sector|contact|gate_sector)_[0-9a-f]+|reduction__locals__reduce_[0-9a-f]+"
        m=re.match(r"Module ("+pattern+r") ([0-9a-f]+) load on device 'cuda:0'",line)
        if m:pending.append(m.groups())
        group=re.match(r'cuda:0 (w2|w4|w6|cubic) (float32|float64) ',line)
        if group and pending:
            for stage,(module,digest) in enumerate(pending):
                rows.append(dict(kernel=group[1],precision=group[2],stage=stage,module=module,cache_hash=digest))
            pending=[]
    if pending:raise ValueError('log ends before pending kernels have a labelled numerical case')
    if not rows:raise ValueError('no labelled CUDA integration modules in log')
    return rows


def main(args):
    args.output.mkdir(parents=True,exist_ok=True);rows=[]
    for run,log in enumerate(args.logs):
        for row in modules(log,args.all_polygon_kernels):row.update(run=run,log=str(log),log_sha256=hashlib.sha256(log.read_bytes()).hexdigest());rows.append(row)
    if args.expect_modules is not None and len(rows)!=args.expect_modules:raise ValueError(f'expected {args.expect_modules} modules, found {len(rows)}')
    def inspect(row):
        stem='wp_'+row['module']+'_'+row['cache_hash'];base=args.cache/stem/stem
        original=base.with_suffix(f'.sm{args.arch}.ptx');source=base.with_suffix('.cu')
        directory=args.output/f"run{row['run']:02d}"/row['kernel']/row['precision'];directory.mkdir(parents=True,exist_ok=True)
        ptx=directory/f"stage-{row['stage']:02d}.ptx";ptx.write_bytes(original.read_bytes().rstrip(b'\0'));ptx.with_suffix('.cu').write_bytes(source.read_bytes())
        row.update(cached_ptx_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),ptx=str(ptx),type_audit=precision_audit(ptx.read_text(),row['precision']))
        if not args.no_assemble:
            command=[str(args.ptxas),f'-arch=sm_{args.arch}','-v',str(ptx),'-o',str(ptx.with_suffix('.cubin'))]
            result=subprocess.run(command,capture_output=True,text=True,check=True);report=result.stdout+result.stderr;entry=report[report.index('Compiling entry function'):]
            stack,stores,loads=map(int,re.search(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads',entry).groups())
            frames=[tuple(map(int,x)) for x in re.findall(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads',report)]
            row.update(command=command,report=report,registers=int(re.search(r'Used (\d+) registers',entry)[1]),entry_stack_bytes=stack,entry_spill_store_bytes=stores,entry_spill_load_bytes=loads,has_spill=any(any(x) for x in frames))
        print(row['kernel'],row['precision'],row['stage'],'stack',row.get('entry_stack_bytes'),'type_pass',row['type_audit']['passed'],flush=True)
        return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:rows=list(pool.map(inspect,rows))
    report=dict(scope='Actual numerical-run cached code; static diagnostics only, no throughput/traffic/occupancy qualification',command=[sys.executable,*sys.argv],arch=args.arch,
                selected_type_passed=all(row['type_audit']['passed'] for row in rows),
                no_spills_passed=None if args.no_assemble else not any(row['has_spill'] for row in rows),rows=rows)
    (args.output/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['selected_type_passed']:raise SystemExit('selected-type arithmetic audit failed; see recorded instructions')
    if report['no_spills_passed'] is False:raise SystemExit('compiler storage gate failed; spills are recorded, not accepted')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--logs',nargs='+',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arch',type=int,default=120);p.add_argument('--workers',type=int,default=4);p.add_argument('--expect-modules',type=int);p.add_argument('--no-assemble',action='store_true')
    p.add_argument('--all-polygon-kernels',action='store_true',help='Also audit polygon preparation, winding/reduction, sector and closest-contact kernels from the canonical wall driver')
    p.add_argument('--ptxas',type=Path,default=Path(sys.executable).with_name('ptxas'));main(p.parse_args())
