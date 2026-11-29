"""Case-side FluxBridge wall bodies: fixed walls declared as Body objects."""
from contextlib import nullcontext

import torch



def torchStream(device):
    """The current Torch stream as a Warp scope, for device-side construction."""
    import warp as wp
    device = torch.device(device)
    if device.type == 'cuda':
        return wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device)))
    return nullcontext()


def rectangleCorners(lower, upper):
    """Counterclockwise corners of an axis-aligned rectangle, on the bounds' device."""
    return torch.stack((torch.stack((lower[0], lower[1])), torch.stack((upper[0], lower[1])),
                        torch.stack((upper[0], upper[1])), torch.stack((lower[0], upper[1]))))


def rectangleContainer(lower, upper):
    """A fixed rectangular tank: fluid inside the directed edge cycle, solid outside.

    ``lower`` and ``upper`` are the interior bounds as (2,) tensors on the
    particle device and dtype; the edges are built there.
    """
    import warp as wp
    from warpSPHBoundaries import Body
    from warpSPHBoundaries.fluxbridge import Geometry
    corners = rectangleCorners(lower, upper)
    edges = torch.stack((corners, corners.roll(-1, 0)), dim=1).contiguous()
    with torchStream(lower.device):
        return Body(Geometry.polygon(wp.from_torch(edges), solid='outside'))
