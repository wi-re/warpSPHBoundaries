"""Clipped physical gradient, measured contraction error, and fixed-gap radius sweep."""
import csv

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm

from check_disc_moments import GAPS, RADII
from cylinder_gradient_reference import OUT


def figure():
    with np.load(OUT/"clipped-reference.npz") as reference:
        field = reference["gradient"]
    source = OUT/"clipped/cuda-0/float32"
    measured = np.load(source/"field.npy")
    errors = 100*abs(measured.astype(float)-field)/1.5
    with (source/"large-radius.csv").open() as f:
        new = {float(r["radius"]):float(r["percent_of_planar_peak"]) for r in csv.DictReader(f)
               if float(r["distance"])-float(r["radius"])==.75}
    older = (OUT.parent/"cylinder-wendland2-gradient/cuda-float32.log").read_text().splitlines()
    start = next(i for i,l in enumerate(older) if l.startswith("case,reference"))
    old = {float(r["case"].removeprefix("radius-")):100*float(r["appell_abs_error_over_peak"])
           for r in csv.DictReader(older[start:]) if r["case"].startswith("radius-")}
    fig, ax = plt.subplots(1,3,figsize=(14,4.2),layout="constrained")
    for a,title,image,norm,cmap in (
        (ax[0],"Reference gradient hG",field,None,"viridis"),
        (ax[1],"FP32 error with shifted F₃ supplied",np.ma.masked_less_equal(errors,0),LogNorm(1e-10,1e-4),"magma"),
    ):
        if norm is not None:
            a.set_facecolor("white")
        mesh = a.pcolormesh(GAPS,RADII,image,cmap=cmap,norm=norm,shading="nearest",rasterized=True)
        a.fill_between(GAPS,0,(1-GAPS)/2,color="#ccd2d5")
        a.set(xlim=(-1,1),ylim=(RADII[0],RADII[-1]),xlabel="Signed gap (d − R)/h",ylabel="Cylinder radius R/h",title=title)
        fig.colorbar(mesh,ax=a,label="hG" if norm is None else "% of planar peak")
    ax[2].loglog(list(old),list(old.values()),"o-",label="Log endpoint split")
    ax[2].loglog(list(new),list(new.values()),"s-",label="Shifted F₃ supplied")
    ax[2].axhline(.1,color="#585858",linestyle="--",label="0.1% of planar peak")
    ax[2].set(xlabel="Cylinder radius R/h",ylabel="% of planar peak",title="GPU FP32 at signed gap +0.75h")
    ax[2].legend(fontsize=8)
    fig.suptitle("Support-clipped Wendland2 gradient · gray lies outside the clipped-arc chart",fontsize=14)
    fig.savefig(OUT/"clipped-gradient.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    figure()
