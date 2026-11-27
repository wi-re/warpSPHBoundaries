"""Retired engines cannot be discovered or imported from an installation."""
import ast
import importlib
from pathlib import Path
import tomllib

import pytest
import warpSPHBoundaries


RETIRED = (
    'native', 'native.backend',
    'fluxbridge.paired', 'fluxbridge._paired_code', 'fluxbridge.solid',
    'fluxbridge.solid_evaluate', 'fluxbridge.solid_step', 'fluxbridge.planar',
    'fluxbridge.polygon', 'fluxbridge.radial', 'fluxbridge.box',
    'fluxbridge.domain', 'fluxbridge.disk_geometry',
    'fluxbridge._radial_code', 'fluxbridge._solid_code', 'fluxbridge._solid_pair',
    'fluxbridge.box_plan', 'fluxbridge.planar_plan', 'fluxbridge.polygon_plan',
    'fluxbridge.polygon_search', 'fluxbridge.radial_plan', 'fluxbridge.reduced_geometry',
    'fluxbridge.solid_plan',
    'scene.provider', 'scene.fused', 'scene.fixedadj', 'scene.boundaryOps',
    'scene.particles', 'scene.box', 'scene.sdf_warp',
    'scene.cover', 'scene.tensile', 'scene.viscosity', 'scene.cone_area',
    'scene._warp_fixedadj', 'scene._warp_fused', 'scene.curvature',
    'edge.warp2d', 'edge.warpbc', 'edge.warpfused', 'edge.warptriangle',
    'edge.warpdisk', 'edge.fused_group', 'edge.triangle_plan',
    'edge.tier_select', 'edge.precision', 'edge._precision_policy',
    'edge.box_plan', 'edge.channel_plan', 'edge.disktables',
    'visualizer.wall',
)


@pytest.mark.parametrize('name', RETIRED)
def test_retired_module_is_not_importable(name):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module('warpSPHBoundaries.' + name)


def test_no_installed_source_imports_a_retired_engine():
    root = Path(warpSPHBoundaries.__file__).parent
    forbidden = tuple('warpSPHBoundaries.' + n for n in RETIRED)
    bad = []
    for p in root.rglob('*.py'):
        package = 'warpSPHBoundaries.' + '.'.join(p.relative_to(root).parts[:-1])
        package = package.rstrip('.')
        for n in ast.walk(ast.parse(p.read_text())):
            names = []
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom):
                base = importlib.util.resolve_name('.' * n.level + (n.module or ''), package) if n.level else n.module
                if base:
                    names = [base] + [base + '.' + a.name for a in n.names]
            for name in names:
                if any(name == f or name.startswith(f + '.') for f in forbidden):
                    bad.append((str(p.relative_to(root)), n.lineno, name))
    assert not bad, bad


def test_packaging_has_current_dependency_and_no_retired_backend_extras():
    root = Path(__file__).resolve().parents[1]
    meta = tomllib.loads((root / 'pyproject.toml').read_text())
    assert 'warpSPHCore>=0.7.1' in meta['project']['dependencies']
    assert not {'native', 'legacy'} & meta['project']['optional-dependencies'].keys()
    assets = meta['tool']['setuptools']['package-data']['warpSPHBoundaries']
    assert not any('native' in p or 'legacy' in p for p in assets)
    assert 'data/tables/*.npz' in assets and 'data/symbolic/*.txt' in assets
