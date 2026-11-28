"""Owned selected-type device geometry; host numerical preparation is removed."""
import warp as wp


class Geometry:
    """Owned geometry snapshot in the input Warp array's dtype and device.

    Construct/upload the array explicitly before this call. Source writes do not
    change this snapshot. Explicit same-layout updates advance device generations;
    topology/layout changes require new dependent objects. Preparation supports
    2D area triangles (optional boundary_sides int32 array of exterior input
    sides encoded as 3*triangle + local side, AB=0, BC=1, CA=2), polygon domains via ``polygon()``, discs via ``discs()``, 3D tetrahedra and 3D surface triangles. Missing geometry
    construction rejects before allocation; no host fallback exists.
    """
    def __init__(self,elements,dimension,measure='volume',*,boundary_sides=None,periodic_seams=None):
        """An optional int32 (pair_count, 2) table pairs boundary_sides rows at the tile cut."""
        if not isinstance(elements,wp.array):
            raise ValueError('Geometry requires a typed Warp array; explicitly upload same-type vertices before construction')
        from ._device_geometry import initialize
        initialize(self,elements,dimension,measure,boundary_sides,periodic_seams)

    def check(self):
        """Explicit synchronizing diagnostic, excluded from resident execution."""
        if int(self.status.numpy()[0]):
            raise ValueError('nonfinite, degenerate or ill-conditioned device geometry')
        return self

    def update_device(self,elements,radii=None):
        """Rebuild same-layout geometry in place; dependent search/fields go stale.

        Coordinates are supplied in their current physical frame. Rebuild search
        explicitly, and refresh geometry-dependent coefficients before consumers.
        For discs, supply the new centers and radii.
        """
        if getattr(self,'is_discs',False):
            from ._device_disc_geometry import update
            update(self,elements,radii)
            return self
        if radii is not None:
            raise ValueError('radii apply only to disc geometry')
        if getattr(self,'boundary_edges',False):
            from ._device_polygon import update
            update(self,elements)
            return self
        from ._device_geometry import update
        update(self,elements)
        return self

    @classmethod
    def polygon(cls,edges,*,solid='inside',periodic_seams=None):
        """Snapshot directed closed boundary edges, shape (E,2,2).

        Outer loops are counterclockwise, holes clockwise. Loops must be
        simple, disjoint and consistently nested; topology is a caller contract.
        ``outside`` takes the complement of that bounded domain. No host
        orientation repair, triangulation or dtype conversion is performed.
        On a spanning tile, ``periodic_seams`` pairs the directed edge rows
        forming the two translated cut faces.
        """
        from ._device_polygon import initialize
        result=cls.__new__(cls)
        initialize(result,edges,solid,periodic_seams)
        return result

    @classmethod
    def discs(cls,centers,radii,*,solid='inside'):
        """Snapshot discs from contiguous Warp centers (E,2) and radii (E,).

        Both arrays use the same scalar FP32 or FP64 dtype and device. Each disc
        retains its input row as its element identity for ``solid='inside'``.
        ``solid='outside'`` occupies the complement of one circular cavity.
        """
        from ._device_disc_geometry import initialize
        result=cls.__new__(cls)
        initialize(result,centers,radii,solid)
        return result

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
