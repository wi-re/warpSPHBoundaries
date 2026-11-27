"""Conservative PTX type inspection, including double high-word classifiers.

CUDA's double exp range check can unpack an f64 register with mov.b64, move
its high *bits* to an f32 register with mov.b32, then use abs/setp on that
encoding. No cvt or rounded FP32 physical value exists in that sequence.
Only that locally proven, exclusively predicate-producing pattern is classified
as bit inspection. FP32 arithmetic and actual conversions still fail.
PTX mov semantics: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-mov
"""
import re


def primal_regions(lines):
    """Reachability from forward entries, including any derivative helpers they call.

    Names such as adj_* are not an exclusion rule: requested kernel derivatives
    can use those helpers as primals. Only unreachable bodies are excluded.
    """
    text='\n'.join(lines)
    header=re.compile(r'(?m)^\s*(?:(?:\.visible|\.weak|\.extern)\s+)?\.(entry|func)\s+(?:\([^)]*\)\s*)?([\w$@.]+)\s*\(')
    bodies={};roots=set()
    for match in header.finditer(text):
        depth=1;end=match.end()
        while end<len(text) and depth:
            depth+=(text[end]=='(')-(text[end]==')');end+=1
        opening=text.find('{',end);semicolon=text.find(';',end)
        if opening<0 or 0<=semicolon<opening:continue  # declaration only
        depth=1;stop=opening+1
        while stop<len(text) and depth:
            depth+=(text[stop]=='{')-(text[stop]=='}');stop+=1
        name=match[2];body=text[opening:stop]
        calls=set(re.findall(r'\bcall(?:\.\w+)*\s+(?:\([^)]*\)\s*,\s*)?([\w$@.]+)\s*,',body))
        indirect=bool(re.search(r'\bcall(?:\.\w+)*\s+(?:\([^)]*\)\s*,\s*)?%',body))
        bodies[name]=(text.count('\n',0,match.start()),text.count('\n',0,stop)+1,calls,indirect)
        if match[1]=='entry' and name.endswith('_forward'):roots.add(name)
    if not roots:return set(range(len(lines))),[],[]  # fail conservatively
    reached=set();pending=list(roots)
    while pending:
        name=pending.pop()
        if name in reached or name not in bodies:continue
        reached.add(name);first,last,calls,indirect=bodies[name]
        if indirect:return set(range(len(lines))),sorted(roots),sorted(bodies)
        pending.extend(calls-reached)
    active={i for name in reached for i in range(bodies[name][0],bodies[name][1])}
    return active,sorted(roots),sorted(reached)


def inspect_float_instructions(assembly,precision):
    lines=assembly.splitlines();wrong='.f64' if precision=='float32' else '.f32'
    raw={i:line.strip() for i,line in enumerate(lines) if wrong in line and not line.strip().startswith(('.', '//'))}
    allowed=set();proofs=[]
    if precision=='float64':
        starts=[i for i,line in enumerate(lines) if re.match(r'\s*(?:\.visible\s+)?\.(?:entry|func)\b',line)]
        if not starts:starts=[0]
        for start,stop in zip(starts,starts[1:]+[len(lines)]):
            def uses(register):
                pattern=re.compile(re.escape(register)+r'(?![\w])')
                return {i for i in range(start,stop) if pattern.search(lines[i]) and not lines[i].lstrip().startswith(('.', '//'))}
            for i in range(start,stop):
                match=re.fullmatch(r'\s*abs\.f32\s+(%f\d+),\s*(%f\d+);\s*',lines[i])
                if not match or i==start:continue
                absolute,word=match.groups()
                move=re.fullmatch(r'\s*mov\.b32\s+'+re.escape(word)+r',\s*(%r\d+);\s*',lines[i-1])
                if not move:continue
                high=move[1];origin=None
                for j in range(max(start,i-8),i-1):
                    split=re.fullmatch(r'\s*mov\.b64\s+\{\s*(?:%[\w]+|_),\s*'+re.escape(high)+r'\s*\},\s*(%fd\d+);\s*',lines[j])
                    if split:origin=(j,split[1])
                if origin is None or uses(high)!={origin[0],i-1} or uses(word)!={i-1,i}:continue
                comparisons={};operations=set()
                for j in uses(absolute)-{i}:
                    cmp=re.fullmatch(r'\s*setp\.(lt|geu)\.f32\s+%p\d+,\s*'+re.escape(absolute)+r',\s*0f[\da-fA-F]{8};\s*',lines[j])
                    if cmp:comparisons[j]=lines[j].strip();operations.add(cmp[1])
                if len(comparisons)!=2 or operations!={'lt','geu'} or uses(absolute)!={i,*comparisons}:continue
                accepted={i,*comparisons};allowed.update(accepted)
                last=max(accepted)
                proofs.append(dict(kind='double_high_word_range_classification',double_register=origin[1],high_word=high,
                    first_line=origin[0]+1,last_line=last+1,source='\n'.join(lines[origin[0]:last+1]),
                    instructions=[raw[j] for j in sorted(accepted)]))
    active,roots,reached=primal_regions(lines)
    return dict(raw_opposite_precision_instructions=list(raw.values()),
        unexpected_float_instructions=[line for i,line in raw.items() if i in active and i not in allowed],
        unreachable_nonprimal_instructions=[line for i,line in raw.items() if i not in active],
        primal_entrypoints=roots,primal_reachable_functions=reached,
        bit_classification_instructions=[line for i,line in raw.items() if i in allowed and i in active],
        bit_classification_proofs=proofs)
