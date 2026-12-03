"""Isolate rounding of the clipped W2 gradient around a supplied shifted Appell value.

The special-function evaluation is offline. No timing from this experiment
represents a complete query-cylinder gradient.
"""
import argparse
import csv

import mpmath as mp
import numpy as np
import warp as wp
from warpSPHCore.wp_type_config import scalar_t

from check_disc_moments import GAPS, RADII
from cylinder_gradient_reference import OUT, clipped_factor, clipped_value
from cylinder_moments.surface import side_margin


@wp.kernel(enable_backward=False)
def coordinates(points: wp.array2d(dtype=scalar_t), shape: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    radius, distance = points[i,0], points[i,1]
    delta = side_margin(radius,distance)*(scalar_t(1)+wp.abs(distance-radius))
    x, scale = scalar_t(0), scalar_t(0)
    if delta>scalar_t(0) and radius>scalar_t(0) and distance>scalar_t(0):
        x = ((delta/wp.min(radius,distance))*scalar_t(.25))/wp.max(radius,distance)
        scale = (scalar_t(21)/scalar_t(32))*(delta*wp.sqrt(radius))/wp.sqrt(distance)
        square = delta*delta
        scale *= square*square
    shape[i,0] = x
    shape[i,1] = delta
    shape[i,2] = scale


@wp.kernel(enable_backward=False)
def assemble(shape: wp.array2d(dtype=scalar_t), factor: wp.array(dtype=scalar_t),
             out: wp.array(dtype=scalar_t)):
    i = wp.tid()
    out[i] = shape[i,2]*factor[i]


def measure(device):
    mp.mp.dps = 40
    precision = scalar_t.__name__
    dtype = np.dtype(precision)
    folder = OUT/"clipped"/device.replace(":","-")/precision
    folder.mkdir(parents=True,exist_ok=True)
    rr,gg = np.meshgrid(RADII,GAPS,indexing="ij")
    dd = rr+gg
    mask = (dd>=0)&(rr+dd>=1)
    stress = [(r,r+g) for r in (2.,16.,128.,512.,2048.) for g in (-.75,0.,.75)]
    points = np.concatenate((np.column_stack((rr[mask],dd[mask])),np.asarray(stress))).astype(dtype)
    with wp.ScopedDevice(device):
        shape = wp.empty((len(points),3),dtype=scalar_t)
        wp.launch(coordinates,len(points),[wp.array(points,dtype=scalar_t),shape])
        geometry = shape.numpy()
        if not np.all((geometry[:,:2]>=0)&(geometry[:,:2]<=1)):
            raise ValueError("rounded coordinates outside the clipped Appell square")
        # Reuse the offline factors only on exactly matching rounded inputs.
        cache = OUT/f"shifted-arguments-{precision}.npz"
        factors = None
        if cache.exists():
            with np.load(cache) as data:
                if np.array_equal(data["arguments"],geometry[:,:2]):
                    factors = data["factors"]
        if factors is None:
            factors = np.array([float(clipped_factor(mp.mpf(float(x)),mp.mpf(float(delta))))
                                for x,delta in geometry[:,:2]],dtype=dtype)
            np.savez_compressed(cache,arguments=geometry[:,:2],factors=factors)
        result = wp.empty(len(points),dtype=scalar_t)
        wp.launch(assemble,len(points),[shape,wp.array(factors,dtype=scalar_t),result])
        values = result.numpy()
    field = np.full(rr.shape,np.nan,dtype=dtype)
    field[mask] = values[:mask.sum()]
    np.save(folder/"field.npy",field)
    with np.load(OUT/"clipped-reference.npz") as data:
        reference = data["gradient"]
    if not np.isfinite(values).all() or not np.array_equal(np.isfinite(reference),mask):
        raise ValueError("invalid field or reference coverage")
    maximum = float(np.nanmax(abs(field-reference)))
    print(device, precision, mask.sum(), "clipped inputs; max absolute error",maximum,
          "percent of planar peak",100*maximum/1.5)
    with (folder/"large-radius.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(("radius","distance","reference","supplied_factor","assembled","percent_of_planar_peak"))
        for (r,d),factor,v in zip(stress,factors[mask.sum():],values[mask.sum():],strict=True):
            exact = float(clipped_value(r,d)[1])
            writer.writerow((r,d,exact,float(factor),float(v),100*abs(float(v)-exact)/1.5))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cpu")
    measure(parser.parse_args().device)
