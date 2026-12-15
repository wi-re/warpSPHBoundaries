"""Check the Taylor–Couette outer wall against Maple at the live inputs."""

from pathlib import Path
import subprocess
from types import SimpleNamespace

import torch
import warp as wp
from warpSPHCore._models import DomainDescription
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from warpSPHBoundaries import fluxbridge as fb
from warpSPHBoundaries.fluxbridge.types.geometry import vec2
from test_registered_geometry import _maple_literal, maple


@wp.kernel(enable_backward=False)
def _evaluate_cavity(rows: fb.InteractionRows, kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    for j in range(fb.interaction_count(rows, i)):
        hit = fb.element_interaction(rows, i, j)
        if hit.active:
            h = rows.supports[i]
            trace = fb.kernel_affine_trace(rows, i, hit, kernel)
            out[i, 0] = fb.kernel_occupancy(rows, i, hit, kernel)
            out[i, 1] = h*h*fb.morris_weight(rows, i, hit, kernel)
            out[i, 2] = h*fb.kernel_gradient(rows, i, hit, kernel)[0]
            out[i, 3] = h*h*fb.kernel_laplacian(rows, i, hit, kernel)
            out[i, 4] = fb.kernel_first_moment(rows, i, hit, kernel)[0]/h
            out[i, 5] = h*fb.laplacian_first_moment(rows, i, hit, kernel)[0]
            out[i, 6] = trace[0, 0]
            out[i, 7] = trace[1, 1]
            contact = fb.body_surface_contact(rows, i, j)
            if contact.active:
                out[i, 8] = contact.gap/h
                out[i, 9] = contact.normal[0]
            out[i, 10] = fb.body_contact(rows, i, j).offset[0]/h
            mass, cover, area = fb.support_integrals(rows, i, hit, kernel)
            out[i, 11] = mass
            out[i, 12] = cover[0]/(h*h)
            out[i, 13] = area/(h*h)
            up = vec2(scalar_t(0), scalar_t(1))
            out[i, 14] = fb.sector_area(rows, i, hit, up, scalar_t(1), scalar_t(0))/(h*h)


def test_couette_cavity_terms(tensor, maple):
    radius = .5
    x = tensor([.2, .5 - 1/12, .421875, .45, .49, .5, .54, -.48, .6, 1.25])
    positions = torch.stack((x, torch.zeros_like(x)), dim=1)
    supports = x.new_full(x.shape, 1/12)
    domain = DomainDescription(tensor([-2, -2]), tensor([2, 2]),
                               torch.tensor([False, False], device=x.device), 2)
    geometry = fb.Discretization("discs", tensor([[[0, 0]]]), tensor([-radius]))
    bodies = [SimpleNamespace(discretization=geometry)]
    groups = fb.ElementGroups(bodies, device=str(x.device))
    groups.update(tensor([[[1, 0, 0], [0, 1, 0], [0, 0, 1]]]))
    kernel = KernelFunctions.Wendland2
    terms = (fb.Term.kernel_occupancy, fb.Term.morris_weight, fb.Term.kernel_gradient,
             fb.Term.kernel_laplacian, fb.Term.kernel_first_moment, fb.Term.laplacian_first_moment,
             fb.Term.affine_gradient_trace, fb.Term.cover_vector, fb.Term.sector_area)
    fb.require_terms(bodies, terms, kernel, domain)
    fb.require_term_domains(groups, terms, supports)
    adjacency = fb.build_adjacency(groups['discs'], positions, supports, domain)
    actual = x.new_zeros((len(x), 15))
    fb.evaluate({'discs': adjacency}, positions, supports, domain, operation={'discs': _evaluate_cavity},
                status=adjacency.status, inputs=(kernel.value,), outputs=(wp.from_torch(actual),))
    assert wp.to_torch(adjacency.status).item() == 0

    # Compare in support units, preserving the exact representable case inputs.
    source = rf'''read "maple/moment_reference.mpl":
Digits := 38:
disc := ["disc", [0,0], 1/2]:
K := "Wendland2":
h := {_maple_literal(float(supports[0]))}:
for x in {_maple_literal(x.tolist())} do
    q := [x,0]:
    m := (profile, alpha) -> MomentReference:-Moment(disc,q,h,K,profile,alpha):
    lap := alpha -> MomentReference:-Laplacian(disc,q,h,K,alpha):
    mass := m("W",[0,0]):
    outside := Pi-m("unit",[0,0])/h^2:
    gap := 1/2-abs(x):
    contact := [`if`(abs(gap)<h,gap/h,0), `if`(abs(gap)<h,-signum(x),0),
                `if`(gap<h,signum(x)*max(0,gap)/h,0)]:
    row := [1-mass, 14-h^2*m("K1",[0,0]), -h*m("K1",[1,0]), -h^2*lap([0,0]),
            -m("W",[1,0])/h, -h*lap([1,0]), mass-m("K1",[2,0]), mass-m("K1",[0,2]),
            op(contact), 1-mass, Pi*h/3*m("coneK1",[1,0]), outside, outside/2]:
    printf("ROW %s\n", StringTools:-Join(map(v -> sprintf("%.22e",evalf(v)), row)," ")):
end do:
quit:
'''
    root = Path(__file__).resolve().parents[1]
    reference = subprocess.run([maple, '-q'], input=source, cwd=root, text=True,
                               capture_output=True, check=True, timeout=180)
    assert not reference.stderr and 'Error' not in reference.stdout, reference.stdout + reference.stderr
    expected = torch.tensor([[float(v) for v in row.split()[1:]] for row in reference.stdout.splitlines()
                             if row.startswith('ROW ')], dtype=torch.float64)
    actual = actual.cpu().double()
    # The inherited tube approximation applies only to G and C - λI.
    tube = [2, 6, 7]
    exact = [0, 1, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14]
    tolerance = 2e-5 if x.dtype == torch.float32 else 2e-11
    torch.testing.assert_close(actual[:, exact], expected[:, exact], rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(actual[:, tube], expected[:, tube], rtol=2e-4, atol=tolerance)
    assert actual[0, 0] == 0 and (actual[-2:, 0] == 1).all()
    assert 0 < actual[4, 0] < 1 and actual[4, 2] > 0
