"""Build/install a wheel and execute it in an isolated no-Warp venv.

Offline dependencies are explicitly allowlisted from the invoking interpreter's
installed dependency graph. Symlinks share existing Torch/CUDA files; neither
system site-packages nor source PYTHONPATH is enabled. Installation uses the normal
pip resolver and pip check, without import hooks or dependency bypasses.
"""
import argparse,hashlib,importlib.metadata as metadata,json,os,shutil,subprocess,sys,sysconfig,venv
from collections import deque
from pathlib import Path
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu');p.add_argument('--gpu-lock',type=Path);p.add_argument('--gpu-lock-wait',type=int,default=60);p.add_argument('--suite',choices=('all','baseline','weighted','shell','disks','planar','conditioned','boxes','tet','panels','polygon','persistent','general','solid_vjp','field_transpose','quad_transpose','material_vjp','material_autograd','density_autograd','field_parallel','field_parallel_material','pair_transpose','material_coefficient','material_controls','solid_pointer','frontend','polygon_precision'),default='all');args=p.parse_args()
if args.gpu_lock_wait<0:p.error('--gpu-lock-wait must be nonnegative')
root=Path(__file__).resolve().parents[2];out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
staging=out/'source';staging.mkdir()
for name in ('pyproject.toml','README.md','LICENSE'):
    if (root/name).exists():shutil.copy2(root/name,staging/name)
shutil.copytree(root/'src'/'warpSPHBoundaries',staging/'src'/'warpSPHBoundaries',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
env=os.environ.copy();env.update(PYTHONPATH='',PYTHONNOUSERSITE='1',PIP_NO_INDEX='1',PIP_DISABLE_PIP_VERSION_CHECK='1')
def run(command,label,**options):
    with (out/(label+'.log')).open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,env=env,**options)
run([sys.executable,'-m','pip','wheel','--no-build-isolation','--no-deps','--wheel-dir',str(out/'wheels'),str(staging)],'build')
wheel=next((out/'wheels').glob('*.whl'));prefix=out/'environment';venv.EnvBuilder(with_pip=False,symlinks=True).create(prefix);python=prefix/'bin'/'python'
site=Path(subprocess.check_output([str(python),'-I','-c','import sysconfig;print(sysconfig.get_paths()["purelib"])'],text=True).strip())
queue=deque((name,set()) for name in ('numpy','scipy','mpmath','torch','pip','setuptools','wheel','packaging'));selected={};extras={}
while queue:
    name,wanted=queue.popleft();key=canonicalize_name(name)
    if key in ('warp-lang','warpsphcore','warpsphboundaries'):raise RuntimeError('Forbidden dependency '+name)
    old=extras.get(key);merged=(old or set())|set(wanted)
    if old is not None and merged==old:continue
    distribution=metadata.distribution(name);selected[key]=distribution;extras[key]=merged
    for value in distribution.requires or ():
        requirement=Requirement(value)
        if requirement.marker is None or any(requirement.marker.evaluate({'extra':extra}) for extra in ('',*merged)):
            dependency=metadata.distribution(requirement.name)
            if requirement.specifier and not requirement.specifier.contains(dependency.version,prereleases=True):raise RuntimeError('Unsatisfied invoking-environment dependency '+value)
            queue.append((requirement.name,set(requirement.extras)))
links={}
for key,distribution in selected.items():
    if not distribution.files:raise RuntimeError('Dependency has no file manifest: '+key)
    # Egg-info SOURCES manifests may omit their own metadata directory.
    entries=(*distribution.files,Path(distribution._path).name)
    for entry in entries:
        parts=Path(entry).parts
        if not parts or parts[0] in ('.','..') or Path(entry).is_absolute():continue
        name=parts[0]
        if name.lower().startswith(('warp','_warpsph')):raise RuntimeError('Forbidden top-level dependency file '+name)
        source=Path(distribution.locate_file(name))
        if not source.exists():continue
        destination=site/name
        if destination.exists() or destination.is_symlink():
            if destination.resolve()!=source.resolve():raise RuntimeError('Dependency link collision '+name)
        else:destination.symlink_to(source,target_is_directory=source.is_dir())
        links[name]=str(source)
(out/'dependencies.json').write_text(json.dumps(dict(distributions={k:d.version for k,d in sorted(selected.items())},extras={k:sorted(v) for k,v in extras.items()},links=links),indent=2)+'\n')
run([str(python),'-I','-m','pip','install','--no-index',str(wheel)],'install',cwd=out)
run([str(python),'-I','-m','pip','check'],'pip-check',cwd=out)
env.update(TORCH_EXTENSIONS_DIR=str(out/'extensions'),WARPSPHBOUNDARIES_NATIVE_BUILD='cuda' if args.device.startswith('cuda') else 'cpu',MAX_JOBS='2',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
if not args.device.startswith('cuda'):env['CUDA_VISIBLE_DEVICES']=''
execution=[str(python),'-I',str(root/'scripts'/'validation'/'native_installed_smoke.py'),'--device',args.device,'--prefix',str(prefix),'--output',str(out/'execution.json'),'--suite',args.suite]
if args.gpu_lock is not None:execution=['flock','-w',str(args.gpu_lock_wait),str(args.gpu_lock),*execution]
run(execution,'execution',cwd=out)
receipt=dict(gpu_lock_wait=args.gpu_lock_wait,suite=args.suite,wheel=wheel.name,wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),environment=str(prefix),source_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),dependencies=len(selected),device=args.device,pip_check=(out/'pip-check.log').read_text().strip(),execution=json.loads((out/'execution.json').read_text()))
(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(dict(output=str(out),device=args.device,cases=len(receipt['execution']['cases']),pip_check=receipt['pip_check'])))
