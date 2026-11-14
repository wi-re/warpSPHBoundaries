"""Install a clean wheel and evaluate without checkout or legacy dependencies."""
import json
import shutil
import subprocess
import sys
import textwrap
import zipfile
from email import message_from_bytes
from pathlib import Path

import numpy as np
import pytest
from warpSPHBoundaries import fluxbridge as fb, paths

pytestmark = [pytest.mark.slow, pytest.mark.skipif(paths.REPO_ROOT is None, reason='requires source checkout')]

PROBE = textwrap.dedent('''
    import importlib.abc, json, sys
    class BlockLegacy(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            forbidden=('torch','scipy','warpSPHCore','warpSPHCore_config',
                       'warpSPHBoundaries.scene','warpSPHBoundaries.native',
                       'warpSPHBoundaries.curvbound.oracle')
            if any(fullname==x or fullname.startswith(x+'.') for x in forbidden):
                raise ImportError('removed dependency: '+fullname)
    sys.meta_path.insert(0,BlockLegacy())
    import numpy as np, warpSPHBoundaries
    from warpSPHBoundaries import fluxbridge as fb, paths
    g=fb.Geometry([[[0.,0.],[2.,0.],[0.,2.]]],2)
    ev=fb.Evaluator(g,fb.baseline(2),precision='float64',device='cpu')
    values=ev.evaluate([[.2,.2]],1.)
    field=fb.PolynomialField(g,[{(0,0):1.}])
    field_values=fb.FieldEvaluator(field).evaluate([[.2,.2]],1.)
    material=fb.ResistanceMaterial(g,[[np.eye(2)]],np.zeros((1,3,2)))
    loads=material.prepare([[.2,.2]],1.).apply([[1.,0.]],[1.])
    assert np.isfinite(values).all() and np.isfinite(loads.fluid_force).all()
    assert 'SceneBoundary' not in fb.__all__
    print(json.dumps(dict(file=warpSPHBoundaries.__file__, root=paths.REPO_ROOT,
                         values=values.tolist(),field=field_values.tolist(),force=loads.fluid_force.tolist())))
''')


def test_wheel_evaluates_analytic_consumers_without_legacy_dependencies(tmp_path):
    src = tmp_path/'source'
    src.mkdir()
    for name in ('pyproject.toml','README.md','LICENSE'):
        shutil.copy(paths.REPO_ROOT/name,src/name)
    shutil.copytree(paths.REPO_ROOT/'src',src/'src',ignore=shutil.ignore_patterns('__pycache__','*.egg-info','*.pyc'))
    wheels = tmp_path/'wheels'
    subprocess.run([sys.executable,'-m','pip','wheel','--no-deps','--no-build-isolation','-q','-w',str(wheels),str(src)],check=True,capture_output=True,text=True)
    (wheel,) = wheels.glob('*.whl')
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        for module in ('warpsph','disk','weighted_disk','disks','round','sphere_shell',
                       'conditioned2d','tet_quadrature','quadrature_plan','planar_shell'):
            assert 'warpSPHBoundaries/fluxbridge/'+module+'.py' not in names
        assert not any(name.startswith('legacy/') or '/tests/' in name for name in names)
        metadata = message_from_bytes(archive.read(next(n for n in names if n.endswith('.dist-info/METADATA'))))
        base_requirements = [r for r in metadata.get_all('Requires-Dist',[]) if ';' not in r]
        assert not any(r.startswith(('torch','scipy','warpSPHCore')) for r in base_requirements)
        assert any(r.startswith('warp-lang') for r in base_requirements)
    venv = tmp_path/'venv'
    subprocess.run([sys.executable,'-m','venv','--system-site-packages',str(venv)],check=True,capture_output=True,text=True)
    python = venv/'bin/python'
    subprocess.run([str(python),'-m','pip','install','--no-deps','--ignore-installed','-q',str(wheel)],check=True,capture_output=True,text=True)
    empty = tmp_path/'empty'
    empty.mkdir()
    probe = tmp_path/'probe.py'
    probe.write_text(PROBE)
    env = dict(PATH='/usr/bin:/bin',HOME=str(tmp_path),WARP_CACHE_PATH=str(tmp_path/'warp-cache'))
    result = subprocess.run([str(python),str(probe)],cwd=empty,env=env,capture_output=True,text=True)
    assert result.returncode == 0,result.stdout+result.stderr
    got = json.loads(result.stdout.strip().splitlines()[-1])
    assert str(venv) in got['file'] and got['root'] is None
    geometry = fb.Geometry([[[0.,0.],[2.,0.],[0.,2.]]],2)
    reference = fb.Evaluator(geometry,fb.baseline(2)).evaluate([[.2,.2]],1.)
    np.testing.assert_allclose(got['values'],reference,rtol=0,atol=0)
    np.testing.assert_allclose(np.asarray(got['field']).reshape(-1),reference[:,0],rtol=1e-12,atol=1e-12)
    assert np.linalg.norm(got['force']) > 0
