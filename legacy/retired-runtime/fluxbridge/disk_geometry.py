"""Immutable disk geometry and conservative outward-rounded bounds."""
import numpy as np
from .geometry import Geometry,fingerprint

class DiskGeometry:
    dimension=2
    _tree=Geometry._tree
    nearby=Geometry.nearby

    def __init__(self,centres,radii):
        c=np.array(centres,dtype=float,copy=True)
        if c.shape==(0,):c=c.reshape(0,2)
        if c.ndim==1:c=c.reshape(1,-1)
        if c.shape!=(len(c),2):raise ValueError("disk centres must have shape (E,2)")
        r=np.broadcast_to(np.asarray(radii,dtype=float),(len(c),)).copy()
        if not np.isfinite(c).all() or not np.isfinite(r).all() or np.any(r<=0):
            raise ValueError("finite disk centres and positive radii required")
        self.centres,self.radii=c,r
        # Round outward: small radii at large world offsets must not collapse
        # the AABB to the centre and incorrectly reject near-tangent support.
        with np.errstate(over='ignore',invalid='ignore'):
            self.bounds=np.stack([np.nextafter(c-r[:,None],-np.inf),np.nextafter(c+r[:,None],np.inf)],axis=1)
        if not np.isfinite(self.bounds).all():raise ValueError("disk bounds exceed finite geometry range")
        # Generic adjacency needs only a stable element count, bounds and tree.
        self.elements=tuple(range(len(c)))
        self.revision=fingerprint(c,r)
        for a in (c,r,self.bounds):a.flags.writeable=False
        self.tree=self._tree(np.arange(len(c))) if len(c) else None
