"""Setup rejection of term requests a roster's discretizations cannot evaluate.

The runner declares the delta-SPH continuity request (`G`) for the roster
before the first step. A request outside a discretization's terms, kernels,
dimension or support domain fails there, and no step runs.
"""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.discs.terms import RHO_MIN, disc_kernel_gradient
from warpSPHBoundaries.fluxbridge.types.geometry import vec2
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from test_registered_geometry import _channel_bodies, _run_probe

G, L_0 = fb.Term.kernel_gradient, fb.Term.kernel_laplacian


@pytest.mark.registered_case
def test_openflow_disc_outside_the_gradient_domain_fails_at_setup(tensor, monkeypatch):
    from warpSPH.cases import importCase

    delta = import_module("warpSPH.schemes.weaklyCompressible.deltaSPH")
    search = delta.buildBoundaryAdjacency
    searches = []

    def observe(*args, **kwargs):
        searches.append(True)
        return search(*args, **kwargs)

    monkeypatch.setattr(delta, "buildBoundaryAdjacency", observe)
    probed = {}

    def make_bodies(ctx, state):
        bodies = _channel_bodies(ctx, "polygons")
        disc = bodies[-1][0].discretization
        probed.update(row=len(state.rigidBodies) + len(bodies) - 1,
                      radius=float(wp.to_torch(disc.radii)[0]),
                      support=float(state.supports.max()))
        return bodies

    with pytest.raises(NotImplementedError, match="outside the evaluated domain") as failure:
        _run_probe(importCase("openFlow"), tensor, monkeypatch, make_bodies, steps=1, params={})
    # The registered obstacle is one support across, below the model's domain.
    assert probed["radius"] < RHO_MIN * probed["support"]
    assert str(failure.value).endswith(f"discs of body {probed['row']}.")
    assert not searches


def _bodies(*descriptors):
    return [SimpleNamespace(discretization=descriptor) for descriptor in descriptors]


def _disc(tensor, radius):
    return fb.Discretization("discs", tensor([[[0.0, 0.0]]]), radius.reshape(1))


@wp.kernel(enable_backward=False)
def _disc_gradient(radius: wp.array(dtype=scalar_t), support: scalar_t, kernel: wp.int32,
                   out: wp.array(dtype=vec2)):
    # A query half a support outside the disc, in its support.
    r = radius[0]
    zero = scalar_t(0)
    out[0] = disc_kernel_gradient(vec2(r + scalar_t(0.5) * support, zero), support,
                                  vec2(zero, zero), r, kernel)


def test_require_terms_rejects_what_the_discretizations_do_not_evaluate(tensor):
    triangle = fb.Discretization("triangles", tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]))
    edge = fb.Discretization("polygons", tensor([[[0.0, 0.0], [1.0, 0.0]]]))
    supports = tensor([0.25, 0.125])
    kernel = KernelFunctions.Wendland2
    straight = _bodies(None, triangle, edge)

    fb.require_terms(straight, (G, L_0), kernel, 2, supports)
    fb.require_terms(_bodies(None), (G, L_0), KernelFunctions.Gaussian, 3, supports)
    with pytest.raises(NotImplementedError, match="L_0 integral for discs"):
        fb.require_terms([*straight, *_bodies(_disc(tensor, tensor(1.0)))], (L_0,),
                         kernel, 2, supports)
    with pytest.raises(NotImplementedError, match="2D elements; the domain is 3D"):
        fb.require_terms(straight, (G,), kernel, 3, supports)
    with pytest.raises(NotImplementedError, match="Gaussian"):
        fb.require_terms(straight, (G,), KernelFunctions.Gaussian, 2, supports)
    with pytest.raises(TypeError):
        fb.require_terms(straight, ("G",), kernel, 2, supports)


def test_disc_gradient_domain_matches_the_evaluator(tensor):
    """Setup accepts a disc exactly where the evaluator returns a finite G."""
    supports = tensor([0.25, 0.125])
    smallest = RHO_MIN * supports.max()
    below = torch.nextafter(smallest, smallest.new_zeros(()))
    kernel = KernelFunctions.Wendland2
    bodies = _bodies(None, _disc(tensor, smallest.clone()), _disc(tensor, tensor(1.0)))
    fb.require_terms(bodies, (G,), kernel, 2, supports)
    rejected = _bodies(None, _disc(tensor, tensor(1.0)), _disc(tensor, below.clone()))
    with pytest.raises(NotImplementedError, match=r"G request .*: discs of body 2\.$"):
        fb.require_terms(rejected, (G,), kernel, 2, supports)

    gradients = []
    for radius in (smallest, below):
        out = wp.zeros(1, dtype=vec2, device=str(supports.device))
        wp.launch(_disc_gradient, 1, inputs=[wp.from_torch(radius.reshape(1).clone()),
                                             scalar_t(float(supports.max())), int(kernel.value)],
                  outputs=[out], device=str(supports.device))
        gradients.append(wp.to_torch(out)[0])
    accepted, rejected = gradients
    assert torch.isfinite(accepted).all() and accepted.abs().max() > 0
    assert torch.isnan(rejected).all()
