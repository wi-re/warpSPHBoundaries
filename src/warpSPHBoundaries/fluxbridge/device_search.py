"""Canonical device search construction; no wider host/BVH fallback."""
from .geometry import require_geometry


class DeviceSearch:
    def __new__(cls,geometry,**options):
        require_geometry(geometry)
        from ._resident_search import PreparedSearch
        return PreparedSearch(geometry,**options)
