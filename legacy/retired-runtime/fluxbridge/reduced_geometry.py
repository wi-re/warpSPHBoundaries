"""Unchanged reduced-geometry input policies, independent of execution backend."""
import numpy as np

def radial_inputs(self,distances,normals,supports,*,radii=None):
    d=np.atleast_1d(np.asarray(distances,dtype=float))
    if d.ndim!=1:
        raise ValueError("distances must be a scalar or vector")
    count=len(d)
    try:
        h=np.broadcast_to(np.asarray(supports,dtype=float),(count,)).copy()
        n=np.broadcast_to(np.asarray(normals,dtype=float),(count,3)).copy()
        r=np.zeros(count) if radii is None else np.broadcast_to(np.asarray(radii,dtype=float),(count,)).copy()
    except ValueError as exc:
        raise ValueError("incompatible radial batch shapes") from exc
    if not all(np.isfinite(a).all() for a in (d,n,h,r)) or np.any(h<=0):
        raise ValueError("radial inputs must be finite with positive support")
    if not np.allclose(np.linalg.norm(n,axis=1),1.,rtol=0.,atol=1e-12):
        raise ValueError("normals must be unit outward vectors")
    if self.kind=="sphere":
        if radii is None or np.any(r<=0) or np.any(d < -r):
            raise ValueError("sphere needs positive radii and distance >= -radius")
        # Conservative finite acceptance domain; no hidden approximation.
        lower=1e-2 if self.precision.startswith("float32") else 1e-4
        if np.any(r/h<lower) or np.any(r/h>1e4):
            raise ValueError("radius/support outside the tested radial conditioning domain")
    elif radii is not None:
        raise ValueError("plane does not accept sphere radii")
    dtype=np.float32 if self.precision.startswith("float32") else np.float64
    with np.errstate(over="ignore",under="ignore",divide="ignore",invalid="ignore"):
        dd,nn,hh,rr=[a.astype(dtype) for a in (d,n,h,r)]
        square=hh*hh
        representable=(all(np.isfinite(a).all() for a in (dd,nn,hh,rr,dd/hh,rr/hh,square,1/square))
                       and np.all(square>0))
    if not representable:
        name="fp32" if dtype==np.float32 else "fp64"
        raise ValueError(f"radial inputs or support scaling exceed finite {name} storage")
    return d,n,h,r


def round_inputs(self, distances, normals, supports, *, radii, axes=None):
    """Freeze reduced geometry, allocating reusable device arrays.

    distances = centre/axis distance minus radius, positive outside.
    normals point from the centre/axis to the query. Cylinders additionally
    require unit axes perpendicular to normals. At the axis any such normal
    is equivalent. Scalars and directions broadcast over queries.
    """
    d = np.atleast_1d(np.asarray(distances, dtype=float))
    if d.ndim != 1:
        raise ValueError('distances must be a scalar or vector')
    count = len(d)
    try:
        n = np.broadcast_to(np.asarray(normals, dtype=float), (count, self.dimension)).copy()
        h = np.broadcast_to(np.asarray(supports, dtype=float), (count,)).copy()
        r = np.broadcast_to(np.asarray(radii, dtype=float), (count,)).copy()
        if self.kind == 'cylinder':
            if axes is None:
                raise ValueError('cylinders require unit axes')
            a = np.broadcast_to(np.asarray(axes, dtype=float), (count, 3)).copy()
        else:
            if axes is not None:
                raise ValueError('circles do not take cylinder axes')
            a = np.zeros((count, 3))
            n = np.pad(n, ((0, 0), (0, 1)))
    except ValueError as exc:
        raise ValueError('incompatible round geometry or missing/unexpected axes') from exc
    if (not all(np.isfinite(v).all() for v in (d, n, a, h, r)) or
            np.any(h <= 0) or np.any(r <= 0) or np.any(d < -r)):
        raise ValueError('finite inputs, positive radius/support and distance >= -radius required')
    tol = 1e-6 if self.precision.startswith('float32') else 1e-12
    if not np.allclose(np.linalg.norm(n, axis=1), 1., rtol=0., atol=tol):
        raise ValueError('normals must be unit outward vectors')
    n /= np.linalg.norm(n, axis=1)[:, None]
    if self.kind == 'cylinder':
        if (not np.allclose(np.linalg.norm(a, axis=1), 1., rtol=0., atol=tol) or
                np.any(abs(np.sum(a*n, axis=1)) > tol)):
            raise ValueError('cylinder axes must be unit and perpendicular to normals')
        a /= np.linalg.norm(a, axis=1)[:, None]
        n -= np.sum(a*n, axis=1)[:, None]*a
        n /= np.linalg.norm(n, axis=1)[:, None]
    dtype = np.float32 if self.precision.startswith('float32') else np.float64
    lower = 1e-2 if dtype == np.float32 else 1e-4
    with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
        if np.any(r/h < lower) or np.any(r/h > 1e4):
            raise ValueError('radius/support outside round conditioning policy')
        dd, hh, rr = [v.astype(dtype) for v in (d, h, r)]
        square = hh*hh
        finite = (all(np.isfinite(v).all() for v in (dd, hh, rr, dd/hh, rr/hh, square, 1/square))
                  and np.all(square > 0))
    if not finite:
        raise ValueError('round inputs/support scaling exceed finite storage precision')
    return d,n,a,h,r


def disk_inputs(self,distances,normals,supports,*,radii):
    d=np.atleast_1d(np.asarray(distances,dtype=float))
    if d.ndim!=1:raise ValueError("distances must be scalar or vector")
    count=len(d)
    try:
        n=np.broadcast_to(np.asarray(normals,dtype=float),(count,2)).copy()
        h=np.broadcast_to(np.asarray(supports,dtype=float),(count,)).copy()
        r=np.broadcast_to(np.asarray(radii,dtype=float),(count,)).copy()
    except ValueError as exc:raise ValueError("incompatible disk batch shapes") from exc
    if not all(np.isfinite(a).all() for a in (d,n,h,r)) or np.any(h<=0) or np.any(r<=0) or np.any(d < -r):
        raise ValueError("finite disk inputs, positive support/radius and distance >= -radius required")
    if not np.allclose(np.linalg.norm(n,axis=1),1.,rtol=0.,atol=1e-12):
        raise ValueError("disk normals must be unit outward vectors")
    lower=1e-2 if self.precision.startswith('float32') else 1e-4
    with np.errstate(over='ignore',divide='ignore',under='ignore',invalid='ignore'):
        if np.any(r/h<lower) or np.any(r/h>1e4):
            raise ValueError("radius/support outside disk conditioning policy")
        dtype=np.float32 if self.precision.startswith('float32') else np.float64
        dd,hh,rr=[a.astype(dtype) for a in (d,h,r)];square=hh*hh
        finite=all(np.isfinite(a).all() for a in (dd,hh,rr,dd/hh,rr/hh,square,1/square)) and np.all(square>0)
    if not finite:raise ValueError("disk inputs/support scaling exceed finite storage precision")
    return d,np.pad(n,((0,0),(0,1))),np.zeros((count,3)),h,r

