"""Owned selected-type device geometry; host numerical preparation is removed."""
import warp as wp


class Geometry:
    """Owned geometry snapshot in the input Warp array's dtype and device.

    Construct/upload the array explicitly before this call. Source writes do not
    change this snapshot. Explicit same-layout updates advance device generations;
    topology/layout changes require new dependent objects. Preparation supports
    2D area triangles, 3D tetrahedra and 3D surface triangles. Missing geometry
    construction rejects before allocation; no host fallback exists.
    """
    def __init__(self,elements,dimension,measure='volume'):
        if not isinstance(elements,wp.array):
            raise ValueError('Geometry requires a typed Warp array; explicitly upload same-type vertices before construction')
        from ._device_geometry import initialize
        initialize(self,elements,dimension,measure)

    def check(self):
        """Explicit synchronizing diagnostic, excluded from resident execution."""
        if int(self.status.numpy()[0]):
            raise ValueError('nonfinite, degenerate or ill-conditioned device geometry')
        return self

    def update_device(self,elements):
        """Rebuild same-layout geometry in place; dependent search/fields go stale.

        Coordinates are supplied in their current physical frame. Rebuild search
        explicitly, and refresh geometry-dependent coefficients before consumers.
        """
        from ._device_geometry import update
        update(self,elements)
        return self

    def update_pose_device(self,reference,rotation,translation):
        """Apply per-element rigid poses to typed reference vertices on device.

        Rotation is (E,D,D), translation (E,D). No body state is packed on host.
        Invalid/nonrigid poses invalidate geometry through its device status.
        """
        from ._device_geometry import update_pose
        update_pose(self,reference,rotation,translation)
        return self

    @classmethod
    def closed_surface(cls,vertices,faces):
        raise NotImplementedError('typed closed-surface geometry preparation is not implemented; no host fallback')


def require_geometry(geometry):
    if not isinstance(geometry,Geometry) or not getattr(geometry,'device_resident',False):
        raise ValueError('requires a typed device Geometry snapshot')
    return geometry


# Retired host preparation entry points reject explicitly. Kept only so the
# still-unaccepted host streaming module can import and report its missing path;
# none creates geometry, queries or adjacency through host numerical arithmetic.
class Adjacency:
    def __init__(self,*args,**kwargs):
        raise ValueError('host Adjacency construction is removed; use DeviceAdjacency with a prepared device search')


def adjacency(*args,**kwargs):
    raise ValueError('host adjacency construction is removed; use DeviceAdjacency with typed queries/supports')


def queries_and_supports(*args,**kwargs):
    raise ValueError('host query preparation is removed; use prepare_device with typed queries/supports')


def fingerprint(*args,**kwargs):
    raise ValueError('host data fingerprints are removed; use explicit device update lifetimes')
