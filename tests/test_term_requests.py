"""Setup rejection of term requests a roster's discretizations cannot evaluate.

The runner declares the delta-SPH continuity request (`G`) for the roster
before the first step. A request outside a discretization's terms, kernels,
dimension or support domain fails there, and no step runs.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import warp as wp

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.discs.terms import disc_kernel_gradient
from warpSPHBoundaries.fluxbridge.types.geometry import vec2
from warpSPHCore import DomainDescription, callAudit
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from test_registered_geometry import _attach_probes, _channel_bodies

G, L_0 = fb.Term.kernel_gradient, fb.Term.kernel_laplacian
# The approved tube-map gradient is defined for disc radii of at least two
# supports (docs/derivations/circle-boundary.md).
APPROVED_RHO = 2
BOUNDARY_SEARCH = "[warpSPH] - [deltaSPH - 01] boundary adjacency"


def _run_openflow(tensor, with_disc):
    """One registered openFlow step with element channel walls.

    Returns the sections Core's call audit saw, the obstacle disc's radius
    and the largest support, and the setup error if the run raised one.
    """
    from warpSPH.cases import importCase
    from warpSPH.runner import run

    case = importCase("openFlow")
    probed = {}

    def initial_conditions(ctx, system):
        case.initialConditions(ctx, system)
        bodies = _channel_bodies(ctx, "polygons")
        disc = bodies[-1][0].discretization
        assert disc.kind == "discs"
        probed.update(radius=float(wp.to_torch(disc.radii)[0]),
                      support=float(system.state.supports.max()))
        system.state, _ = _attach_probes(system.state, bodies if with_disc else bodies[:-1])

    state_type = tensor(0)
    error = None
    callAudit.reset()
    callAudit.enable(torchOps=False, syncs=False, launches=False)
    try:
        run(replace(case, initialConditions=initial_conditions), device=str(state_type.device),
            precision=str(state_type.dtype).rsplit(".", 1)[-1], nSteps=1, cudaGraph=False,
            plot=False, video=False, store=False, show=False, progress=False, quiet=True)
    except NotImplementedError as raised:
        error = raised
    finally:
        sections = set(callAudit._sections)
        callAudit.disable()
        callAudit.reset()
    return sections, probed, error


@pytest.mark.registered_case
def test_openflow_disc_outside_the_gradient_domain_fails_at_setup(tensor):
    # Control: without the disc the same run reaches the boundary search.
    sections, _, error = _run_openflow(tensor, with_disc=False)
    assert error is None and BOUNDARY_SEARCH in sections

    sections, probed, error = _run_openflow(tensor, with_disc=True)
    # The registered obstacle's radius is one support, below the approved domain.
    assert probed["radius"] < APPROVED_RHO * probed["support"]
    assert error is not None and "outside the evaluated domain of discs" in str(error)
    assert not any("deltaSPH" in name for name in sections), sorted(sections)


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
        system.state, _ = _attach_probes(system.state, channel_walls)

    checkpoint = tmp_path / "trajectory" / "initial.h5"
    with pytest.raises(NotImplementedError, match="Non-particle body discretizations.*dfsph"):
        run(replace(case, restoreCheckpoint=restore_elements), resumeFrom=str(checkpoint), **options)


def _roster(*descriptors):
    """A roster with one sampled body first."""
    return [SimpleNamespace(discretization=None),
            *(SimpleNamespace(discretization=descriptor) for descriptor in descriptors)]


def _groups(tensor, *descriptors):
    """Placed element groups of `_roster(*descriptors)`."""
    bodies = _roster(*descriptors)
    groups = fb.ElementGroups(bodies, device=str(tensor(0).device))
    poses = torch.eye(3, dtype=tensor(0).dtype, device=tensor(0).device)
    groups.update(poses.expand(len(bodies), 3, 3).contiguous())
    return groups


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
    with pytest.raises(NotImplementedError, match="L_0 integral for discs"):
        fb.require_terms(_roster(triangle, _disc(tensor, tensor(1.0))), (L_0,), kernel, plane)
    with pytest.raises(NotImplementedError, match="2D elements; the domain is 3D"):
        fb.require_terms(straight, (G,), kernel, _domain(tensor, 3))
    with pytest.raises(NotImplementedError, match="Gaussian"):
        fb.require_terms(straight, (G,), KernelFunctions.Gaussian, plane)
    with pytest.raises(TypeError):
        fb.require_terms(straight, ("G",), kernel, plane)


@wp.kernel(enable_backward=False)
def _disc_gradient(radius: wp.array(dtype=scalar_t), support: scalar_t, kernel: wp.int32,
                   out: wp.array(dtype=vec2)):
    # A query half a support outside the disc, in its support.
    r = radius[0]
    zero = scalar_t(0)
    out[0] = disc_kernel_gradient(vec2(r + scalar_t(0.5) * support, zero), support,
                                  vec2(zero, zero), r, kernel)


def test_disc_gradient_domain_is_the_approved_radius_at_the_largest_support(tensor):
    """Setup accepts a disc from two supports up, where the evaluator returns a finite G."""
    # The largest support follows a smaller one.
    supports = tensor([0.125, 0.25, 0.0625])
    cutoff = APPROVED_RHO * tensor(0.25)
    below = torch.nextafter(cutoff, cutoff.new_zeros(()))
    kernel = KernelFunctions.Wendland2

    fb.require_term_domains(_groups(tensor, _disc(tensor, cutoff.clone()), _disc(tensor, tensor(1.0))),
                            (G,), supports)
    for radius in (below, tensor(0.375)):
        rejected = _groups(tensor, _disc(tensor, tensor(1.0)), _disc(tensor, radius.clone()))
        with pytest.raises(NotImplementedError, match="G request is outside the evaluated domain "
                                                      "of discs"):
            fb.require_term_domains(rejected, (G,), supports)

    gradients = []
    for radius in (cutoff, below):
        out = wp.zeros(1, dtype=vec2, device=str(supports.device))
        wp.launch(_disc_gradient, 1, inputs=[wp.from_torch(radius.reshape(1).clone()),
                                             scalar_t(0.25), int(kernel.value)],
                  outputs=[out], device=str(supports.device))
        gradients.append(wp.to_torch(out)[0])
    accepted, rejected = gradients
    assert torch.isfinite(accepted).all() and accepted.abs().max() > 0
    assert torch.isnan(rejected).all()
