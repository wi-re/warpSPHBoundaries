"""Pure immutable polygon loop and classification-table preparation."""
import numpy as np

def _loop(points, ccw, precision):
    p = np.array(points, dtype=np.float64, copy=True)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError('finite polygon loop [V,2] with at least three vertices required')
    if precision == 'float32':
        with np.errstate(over='ignore'):p = p.astype(np.float32).astype(np.float64)
    if not np.isfinite(p).all() or np.any(np.abs(p-p[0]) > 1e37):
        raise ValueError('polygon coordinates exceed finite local BVH range')
    d = np.roll(p, -1, axis=0)-p
    if np.any(np.linalg.norm(d, axis=1) == 0):
        raise ValueError('unrepresentable coordinates or zero-length polygon edge')
    local = p.astype(np.longdouble)-p[0].astype(np.longdouble)
    area = np.sum(local[:, 0]*np.roll(local[:, 1], -1)-local[:, 1]*np.roll(local[:, 0], -1))
    if area == 0:raise ValueError('degenerate polygon loop')
    if (area > 0) != ccw:p = p[::-1].copy()
    return p


def classification_tables(endpoints, background, cells):
    """Support-independent cell occupancy and y-bin crossings; construction only."""
    low = endpoints.min(axis=(0, 1)); high = endpoints.max(axis=(0, 1))
    scaled = (endpoints-low)/(high-low)*cells
    first = np.floor(np.nextafter(scaled.min(axis=1), -np.inf)).astype(int).clip(0, cells-1)
    last = np.floor(np.nextafter(scaled.max(axis=1), np.inf)).astype(int).clip(0, cells-1)
    occupied = np.zeros((cells, cells), np.int32)
    bins = [[] for _ in range(cells)]
    for e, (a, b) in enumerate(zip(first, last)):
        occupied[a[0]:b[0]+1, a[1]:b[1]+1] = 1
        for y in range(a[1], b[1]+1):bins[y].append(e)
    cached = np.full((cells, cells), float(background))
    for y, ids in enumerate(bins):
        xs = np.flatnonzero(occupied[:, y] == 0)
        if not len(xs) or not ids:continue
        p = low+(np.stack([xs+.5, np.full(len(xs), y+.5)], axis=1)/cells)*(high-low)
        a = endpoints[ids, 0];b = endpoints[ids, 1]
        ax = a[None, :, 0]-p[:, None, 0];ay = a[None, :, 1]-p[:, None, 1]
        bx = b[None, :, 0]-p[:, None, 0];by = b[None, :, 1]-p[:, None, 1]
        cross = ax*by-ay*bx
        up = (a[None, :, 1] <= p[:, None, 1]) & (p[:, None, 1] < b[None, :, 1]) & (cross > 0)
        down = (b[None, :, 1] <= p[:, None, 1]) & (p[:, None, 1] < a[None, :, 1]) & (cross < 0)
        cached[xs, y] += (up.astype(int)-down).sum(axis=1)
    starts = np.concatenate([[0], np.cumsum([len(b) for b in bins])]).astype(np.int32)
    return low, high, occupied.ravel(), cached.ravel(), starts, np.array(sum(bins, []), np.int32)

