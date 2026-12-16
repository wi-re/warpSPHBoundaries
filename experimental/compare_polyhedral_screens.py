"""Compare two solid inventories on the union of their measured Maple probes."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from plot_polyhedral_face import KERNELS, MOMENTS, PREFIX, VOLUME


def matched_rows(baseline, results, size):
    for geometry,kernel,device in product(VOLUME,KERNELS,("cpu","cuda-0")):
        stem = f"{PREFIX[geometry]}{kernel}-{device}"
        with np.load(baseline/f"{stem}-float64-n{size}-z0.25.npz") as ordinary:
            coords = ordinary["coords"]
            peaks = np.max(np.abs(ordinary["grid"]),axis=(0,1))
        for height in (0,.25,.875):
            suffix = f"n{size}-z{height:g}"
            refs = {}
            revisions = (("before",baseline),("after",results))
            for _,folder in revisions:
                probes = json.loads((folder/f"slice-{stem}-{suffix}.json").read_text())["probes"]
                for probe in probes:
                    xy = tuple(probe["xy"])
                    if xy in refs and probe["maple"] != refs[xy]:
                        raise ValueError(f"Different Maple references for {stem}, {height}, {xy}")
                    refs[xy] = probe["maple"]
            locations = np.asarray(list(refs))
            reference = np.asarray(list(refs.values()))
            i,j = np.searchsorted(coords,locations).T
            if not np.array_equal(coords[i],locations[:,0]) or not np.array_equal(coords[j],locations[:,1]):
                raise ValueError(f"Reference is off the grid for {stem}, {height}")
            for label,folder in revisions:
                with np.load(folder/f"{stem}-float32-{suffix}.npz") as saved:
                    if not np.array_equal(coords,saved["coords"]):
                        raise ValueError(f"Unmatched grids for {stem}, {height}")
                    actual = saved["grid"][j,i].astype(float)
                error = np.abs(actual-reference)
                for k,idx in enumerate(error.argmax(axis=0)):
                    yield (geometry,kernel,device,label,height,MOMENTS[k],*locations[idx],
                           reference[idx,k],actual[idx,k],100*error[idx,k]/peaks[k] if peaks[k] else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--size",type=int,default=129)
    args = parser.parse_args()
    with (args.results/"matched-screen.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("geometry","kernel","device","revision","height","term","x","y","maple","fp32",
                         "error_percent_ordinary_peak"))
        writer.writerows(matched_rows(args.baseline,args.results,args.size))
