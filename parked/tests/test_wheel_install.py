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

REPO_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.slow

CASE = textwrap.dedent('''
    def evaluate_case():
        """Typed device occupancy, field value and material force at one query."""
        from types import SimpleNamespace
        import numpy as np, warp as wp
        from warpSPHCore.radiusSearch.compactHash import makeHashMapSlots
        from warpSPHBoundaries import Body, BodySet, Evaluator
        from warpSPHBoundaries import fluxbridge as fb
        from warpSPHBoundaries.fluxbridge.device_search import DeviceSearch
        device, real = 'cpu', wp.float64
        geometry = fb.Geometry(wp.array([[[0., 0.], [2., 0.], [0., 2.]]], dtype=real, device=device), dimension=2)
        positions = wp.array([[0.2, 0.2]], dtype=real, device=device)
        supports = wp.ones(1, dtype=real, device=device)
        domain = SimpleNamespace(dim=2, min=wp.array([-2., -2.], dtype=real, device=device),
                                 max=wp.array([4., 4.], dtype=real, device=device),
                                 periodic=wp.zeros(2, dtype=bool, device=device))
        slots = makeHashMapSlots(1, domain, supports, device=device)
        grid = slots.update_device(positions, supports)
        bodies = BodySet([Body(geometry)], domain_min=domain.min, domain_max=domain.max)
        values = Evaluator(bodies, ('occupancy', 'gradient'), particle_grid=grid, cell_width=slots.hCell,
                           support_bound=slots.radius).update_device(positions, supports).launch().check().values.numpy()
        search = DeviceSearch(geometry, particle_grid=grid, cell_width=slots.hCell, support_bound=slots.radius)
        queries = wp.array([[0.2, 0.2, 0.]], dtype=wp.vec3d, device=device)
        field = fb.PolynomialField.constant(geometry, wp.ones(1, dtype=real, device=device))
        field_values = fb.FieldEvaluator(field, search=search).prepare_device(
            queries, supports, pair_capacity=1).launch().numpy()
        material = fb.ResistanceMaterial(geometry, wp.array([[[[1., 0.], [0., 1.]]]], dtype=real, device=device),
                                         wp.zeros((1, 3, 2), dtype=real, device=device))
        batch = material.compile(search=search).prepare_device(queries, supports, pair_capacity=1)
        batch.apply_device(wp.array([[1., 0.]], dtype=real, device=device), wp.ones(1, dtype=real, device=device))
        batch.check()
        force = batch.force.numpy()
        assert np.isfinite(values).all() and np.isfinite(field_values).all() and np.isfinite(force).all()
        return dict(values=values.tolist(), field=field_values.tolist(), force=force.tolist())
''')

PROBE = CASE + textwrap.dedent('''
    import importlib.abc, json, sys
    class BlockLegacy(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            forbidden=('scipy','warpSPHBoundaries.scene','warpSPHBoundaries.native')
            if any(fullname==x or fullname.startswith(x+'.') for x in forbidden):
                raise ImportError('removed dependency: '+fullname)
    sys.meta_path.insert(0,BlockLegacy())
    import warpSPHBoundaries
    from warpSPHBoundaries import fluxbridge as fb
    assert 'SceneBoundary' not in fb.__all__
    print(json.dumps(dict(file=warpSPHBoundaries.__file__, **evaluate_case())))
''')


def test_wheel_evaluates_analytic_consumers_without_legacy_dependencies(tmp_path):
    src = tmp_path/'source'
    src.mkdir()
    for name in ('pyproject.toml','README.md','LICENSE'):
        shutil.copy(REPO_ROOT/name,src/name)
    shutil.copytree(REPO_ROOT/'src',src/'src',ignore=shutil.ignore_patterns('__pycache__','*.egg-info','*.pyc'))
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
        assert not any(r.startswith(('torch','scipy')) for r in base_requirements)
        assert any(r.startswith('warp-lang') for r in base_requirements)
        assert any(r.startswith('warpSPHCore') for r in base_requirements)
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
    assert str(venv) in got['file']
    scope = {}
    exec(CASE, scope)
    reference = scope['evaluate_case']()
    np.testing.assert_allclose(got['values'], reference['values'], rtol=0, atol=0)
    np.testing.assert_allclose(got['field'], reference['field'], rtol=0, atol=0)
    np.testing.assert_allclose(got['force'], reference['force'], rtol=0, atol=0)
    assert np.linalg.norm(got['force']) > 0
