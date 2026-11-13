"""Consumer-level backend selection, shared models and the warpSPH bridge."""
import copy
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from warpSPHBoundaries import fluxbridge as fb


def geometry(d):
    return fb.Geometry([np.vstack([np.zeros(d), 2 * np.eye(d)])], d)


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_same_request_and_field_contract_across_backends(dimension, precision):
    g = geometry(dimension)
    method = "conditioned_boundary" if dimension == 2 else "tet_quadrature"
    options = dict(method=method, precision=precision, device="cpu", compact=True)
    q = [[.2] * dimension, [3.] * dimension]
    observed = {}
    field = fb.PolynomialField.basis(g, degree=1)
    for backend in fb.BACKENDS:
        evaluator = fb.Evaluator(g, fb.baseline(dimension), backend=backend, **options)
        assert evaluator.backend == backend
        values = evaluator.evaluate(q, 1.)
        compiled = fb.FieldEvaluator(field, backend=backend, **options)
        batch = compiled.prepare(q, 1.)
        batch.launch()
        transpose = batch.transpose(np.ones((2,) + field.shape), [1., 1.])
        observed[backend] = (values, batch.numpy(), transpose)
    for native, warp in zip(observed["native"], observed["warp"]):
        np.testing.assert_allclose(native, warp, atol=2e-5 if precision == "float32" else 1e-9,
                                   rtol=2e-5 if precision == "float32" else 1e-9)


@pytest.mark.parametrize("affine", [False, True])
def test_one_material_model_can_compile_both_backends_and_native_ad(affine):
    factory = fb.AffineResistanceMaterial if affine else fb.ResistanceMaterial
    model = factory(geometry(2), [[np.diag([2., 3.])]], np.zeros((1, 3, 2)))
    assert model.backend == "native"
    options = dict(method="conditioned_boundary", precision="float64")
    results = {}
    for backend in fb.BACKENDS:
        compiled = model.compile(backend=backend, **options)
        assert compiled.backend == backend
        batch = compiled.prepare([[.2, .2]], 1.)
        args = ([[1., 2.]], [1.], [[[.1, 0.], [0., .2]]]) if affine else ([[1., 2.]], [1.])
        results[backend] = batch.apply(*args)
        if backend == "native":
            u = torch.tensor([[1., 2.]], dtype=torch.float64, requires_grad=True)
            m = torch.ones(1, dtype=torch.float64, requires_grad=True)
            inputs = (u, m, torch.zeros((1, 2, 2), dtype=torch.float64, requires_grad=True)) if affine else (u, m)
            outputs = batch.apply_autograd(*inputs)
            gradients = torch.autograd.grad(sum(output.sum() for output in outputs), inputs)
            assert all(torch.isfinite(gradient).all() for gradient in gradients)
    for name in ("fluid_force", "reaction", "dissipation", "resistance", "skeleton_product"):
        np.testing.assert_allclose(getattr(results["native"], name), getattr(results["warp"], name),
                                   atol=1e-9, rtol=1e-9)
    direct = model.prepare([[.2, .2]], 1., **options)
    assert direct.batch.evaluator.method == "conditioned_boundary"


def test_native_default_is_independent_of_legacy_environment_and_never_falls_back(monkeypatch):
    monkeypatch.setenv("WARPSPHBOUNDARIES_BACKEND", "warp")
    evaluator = fb.Evaluator(geometry(2), fb.baseline(2))
    assert evaluator.backend == "native"
    assert type(evaluator).__module__ == "warpSPHBoundaries.native.general"
    with pytest.raises(NotImplementedError, match="float64|paired"):
        fb.Evaluator(geometry(2), fb.baseline(2), precision="float32")
    with pytest.raises(ValueError, match="backend"):
        fb.Evaluator(geometry(2), fb.baseline(2), backend="auto")
    with pytest.raises(ValueError, match="backend"):
        fb.ResistanceMaterial(geometry(2), [[np.eye(2)]], np.zeros((1, 3, 2)), backend="auto")


def test_polygon_workspaces_and_explicit_workspace_backend_mismatch():
    evaluator = fb.PolygonEvaluator.box([0., 0.], [2., 2.], bundle="lean")
    assert evaluator.backend == "native"
    step = fb.PolygonStep(evaluator, 2, 8)
    step.update(torch.tensor([[.2, .2], [4., 4.]], dtype=torch.float64),
                torch.ones(2, dtype=torch.float64))
    step.check()
    assert step.backend == "native" and torch.isfinite(step.aggregate).all()
    with pytest.raises(ValueError, match="match"):
        fb.PolygonStep(evaluator, 2, 8, backend="warp")


def test_planar_shell_method_uses_the_same_frontend_on_both_backends():
    values = []
    for backend in fb.BACKENDS:
        evaluator = fb.PlanarEvaluator("plane", 3, method="shell_quadrature", backend=backend)
        assert evaluator.backend == backend
        values.append(evaluator.evaluate([.2], [[0., 0., 1.]], 1.))
    np.testing.assert_allclose(*values, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("factory,dimension", [(fb.CircleEvaluator, 2), (fb.CylinderEvaluator, 3)])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_round_primitives_share_frontend_requests_and_backend_selection(factory, dimension, precision):
    values = []
    requests = fb.baseline(dimension)
    for backend in fb.BACKENDS:
        evaluator = factory(requests, backend=backend, precision=precision)
        assert evaluator.backend == backend
        options = dict(radii=.4)
        if dimension == 3:
            options["axes"] = [0., 0., 1.]
        batch = evaluator.prepare([-.1, .2, 1.2], [1.] + [0.] * (dimension - 1), .6, **options)
        batch.launch()
        values.append(batch.numpy())
        assert values[-1].shape == (3, 15 if dimension == 2 else 28)
    tolerance = 1e-5 if precision == "float32" else 1e-10
    np.testing.assert_allclose(*values, atol=tolerance, rtol=tolerance)


def test_scene_bridge_preserves_provider_identity_and_wall_outputs(monkeypatch):
    from warpSPHCore import ParticleState, KernelFunctions
    from warpSPHBoundaries.scene import AnalyticBoundary, Body, BoxRep, Scene, WallOutput
    monkeypatch.setenv("WARPSPHBOUNDARIES_BACKEND", "native")
    scene = Scene([Body(bodyId=0, reps=[BoxRep((-1., -1.), (1., 1.), "outside")])], "cpu")
    provider = fb.SceneBoundary(scene)
    assert isinstance(provider, AnalyticBoundary) and isinstance(provider, fb.SceneBoundary)
    assert type(provider) is fb.SceneBoundary.provider_type()
    assert type(copy.copy(provider)) is fb.SceneBoundary.provider_type()
    from warpSPHCore.type_config import get_torch_precision
    assert provider.execution_dtype == get_torch_precision()
    assert provider.box_mode == "polygon" and provider.bodies is scene.bodies
    assert copy.copy(provider).scene is scene
    x = torch.tensor([[.8, .2], [0., 0.]], dtype=torch.float64)
    h = torch.full((2,), .5, dtype=torch.float64)
    ps = ParticleState(positions=x, supports=h, masses=torch.ones_like(h), densities=torch.ones_like(h),
                       kinds=torch.zeros(2, dtype=torch.int32))
    old = AnalyticBoundary(scene, box_mode="polygon")
    actual = provider.aggregate(ps, .5, KernelFunctions.Wendland2, laplacian=True)
    expected = old.aggregate(ps, .5, KernelFunctions.Wendland2, laplacian=True)
    for key in expected.out:
        torch.testing.assert_close(actual.out[key], expected.out[key], rtol=0, atol=0)
    torch.testing.assert_close(actual.evaluate((WallOutput("m1", 0, "m1"),))["m1"],
                               expected.evaluate((WallOutput("m1", 0, "m1"),))["m1"], rtol=0, atol=0)
    for a, b in zip(provider.signed_distance(x), old.signed_distance(x)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    monkeypatch.setenv("WARPSPHBOUNDARIES_BACKEND", "warp")
    with pytest.raises(RuntimeError, match="changed"):
        provider.signed_distance(x)
    with pytest.raises(RuntimeError, match="changed"):
        _ = provider.execution_dtype
    with pytest.raises(ValueError, match="configure"):
        fb.SceneBoundary(scene)
    reference = fb.SceneBoundary(scene, backend="warp")
    assert reference.backend == "warp" and reference.execution_dtype == get_torch_precision()


def test_native_frontend_runs_without_warp_or_core_imports():
    code = """
import importlib.abc, sys
class RejectReference(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('warp', 'warpSPHCore'):
            raise AssertionError('Unexpected runtime import: ' + name)
sys.meta_path.insert(0, RejectReference())
import numpy as np
from warpSPHBoundaries import fluxbridge as fb
g = fb.Geometry([[[0,0],[2,0],[0,2]]], 2)
e = fb.Evaluator(g, fb.baseline(2), method='conditioned_boundary', precision='float32')
assert e.backend == 'native' and np.isfinite(e.evaluate([[.2,.2]], 1.)).all()
model = fb.ResistanceMaterial(g, [[np.eye(2)]], np.zeros((1,3,2)))
b = model.prepare([[.2,.2]], 1., method='conditioned_boundary', precision='float32')
r = b.apply([[1.,0.]], [1.])
assert r.dissipation > 0
assert not any(n.split('.')[0] in ('warp','warpSPHCore') for n in sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True,
                            env=os.environ, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr


def test_native_core_scene_bridge_matches_periodic_legacy_probe_without_warp(tmp_path):
    probe = Path(__file__).parent / "native" / "scene_import_probe.py"
    states = []
    env = os.environ | dict(WARPSPHCORE_BACKEND="native", WARPSPHCORE_OPERATORS="native",
                            WARPSPHBOUNDARIES_BACKEND="native", warpSPHCore_PRECISION="float64")
    for frontend in ("legacy", "fluxbridge"):
        output = tmp_path / (frontend + ".pt")
        result = subprocess.run([sys.executable, str(probe), "--frontend", frontend,
                                 "--output", str(output)], env=env, text=True,
                                capture_output=True, timeout=180)
        assert result.returncode == 0, result.stdout + result.stderr
        states.append(torch.load(output, weights_only=True))
    assert states[0].keys() == states[1].keys()
    for key, value in states[0].items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, states[1][key], rtol=0, atol=0)
        else:
            assert value == states[1][key]


def test_deprecated_root_alias_retains_reference_result():
    import warpSPHBoundaries as package
    from warpSPHBoundaries import reference
    # Clear any alias cached by other reference tests before checking its warning.
    package.__dict__.pop("value", None)
    with pytest.warns(DeprecationWarning, match="reference"):
        value = package.value
    assert value is reference.value
