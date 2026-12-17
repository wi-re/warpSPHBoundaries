"""Setup rejection of term requests a roster's discretizations cannot evaluate.

The runner declares the delta-SPH continuity request (`G`) for the roster
before the first step. A request outside a discretization's terms, kernels
or dimension fails there, and no step runs.
"""

from dataclasses import replace
import re
from types import SimpleNamespace

import pytest
import torch

from warpSPHBoundaries import fluxbridge as fb
from warpSPHCore import DomainDescription
from warpSPHCore.enumTypes import KernelFunctions

from test_registered_geometry import _attach_probes, _channel_bodies

G, L_0 = fb.Term.kernel_gradient, fb.Term.kernel_laplacian


@pytest.mark.registered_case
def test_openflow_rejects_element_bodies_attached_during_dfsph_restore(tensor, tmp_path):
    from warpSPH.cases import importCase
    from warpSPH.io.export import exportSimulationSystem
    from warpSPH.runner import run

    case = importCase("openFlow")
    state_type = tensor(0)
    options = dict(scheme="dfsph", device=str(state_type.device),
                   precision=str(state_type.dtype).rsplit(".", 1)[-1], nSteps=1,
                   cudaGraph=False, plot=False, video=False, store=False,
                   show=False, progress=False, quiet=True)

    class SavedInitialState(Exception):
        pass

    def save_initial_state(ctx, system):
        case.initialConditions(ctx, system)
        exportSimulationSystem(tmp_path, "initial", ctx.scheme, system)
        raise SavedInitialState

    with pytest.raises(SavedInitialState):
        run(replace(case, initialConditions=save_initial_state), **options)

    def restore_elements(ctx, system, _checkpoint):
        channel_walls = _channel_bodies(ctx, "polygons")[:-1]
        system.state, _ = _attach_probes(system.state, channel_walls, ctx.schemeConfig.regions)

    checkpoint = tmp_path / "trajectory" / "initial.h5"
    with pytest.raises(NotImplementedError, match="Non-particle body discretizations.*dfsph"):
        run(replace(case, restoreCheckpoint=restore_elements), resumeFrom=str(checkpoint), **options)


def _roster(*descriptors):
    """A roster with one sampled body first."""
    return [SimpleNamespace(discretization=None),
            *(SimpleNamespace(discretization=descriptor) for descriptor in descriptors)]


def _domain(tensor, dim):
    return DomainDescription(tensor([0.0] * dim), tensor([4.0] * dim),
                             torch.zeros(dim, dtype=torch.bool, device=tensor(0).device), dim)


def _disc(tensor, radius):
    return fb.Discretization("discs", tensor([[[0.0, 0.0]]]), radius.reshape(1))


def test_require_terms_rejects_what_the_discretizations_do_not_evaluate(tensor):
    triangle = fb.Discretization("triangles", tensor([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]))
    edge = fb.Discretization("polygons", tensor([[[0.0, 0.0], [1.0, 0.0]]]))
    kernel = KernelFunctions.Wendland2
    plane = _domain(tensor, 2)
    straight = _roster(triangle, edge)

    fb.require_terms(straight, (G, L_0), kernel, plane)
    disc = _roster(triangle, _disc(tensor, tensor(0.25)))
    fb.require_terms(disc, (G, L_0, fb.Term.affine_gradient_trace), kernel, plane)
    # Discs have the exact tensile gradient for Wendland C2 and C4 only.
    term = fb.Term.kernel_tensile_gradient
    fb.require_terms(disc, (term,), KernelFunctions.Wendland4, plane)
    with pytest.raises(NotImplementedError, match=re.escape(f"No {term.value} integral for discs with Wendland6")):
        fb.require_terms(disc, (term,), KernelFunctions.Wendland6, plane)
    with pytest.raises(NotImplementedError, match="2D elements; the domain is 3D"):
        fb.require_terms(straight, (G,), kernel, _domain(tensor, 3))
    with pytest.raises(NotImplementedError, match="Gaussian"):
        fb.require_terms(straight, (G,), KernelFunctions.Gaussian, plane)
    with pytest.raises(TypeError):
        fb.require_terms(straight, ("G",), kernel, plane)
