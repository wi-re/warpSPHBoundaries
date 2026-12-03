"""Evaluate and time solid-cylinder support, axial cones and axis-parallel pressure planes."""
import argparse
import csv

import numpy as np
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from benchmark_special_functions import time_evaluations
from check_cylinder_axis import KERNELS
from check_straight_moments import ROOT
from cylinder_moments.capped_plane import parallel_plane_gradient
from cylinder_moments.capped_volume import capped_axial_cone_volume, capped_support_volume
from straight_moments.edge_resources import capture

OUT = ROOT / "results/capped-cylinder-cuts"


@wp.kernel(enable_backward=False)
def volume(inputs: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = capped_support_volume(inputs[i,0],inputs[i,1],inputs[i,2],inputs[i,3])


@wp.kernel(enable_backward=False)
def cone(inputs: wp.array2d(dtype=scalar_t), out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = capped_axial_cone_volume(inputs[i,0],inputs[i,1],inputs[i,2],inputs[i,3],inputs[i,4])


@wp.kernel(enable_backward=False)
def plane(inputs: wp.array2d(dtype=scalar_t), j: int, kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = parallel_plane_gradient(inputs[i,0],inputs[i,1],inputs[i,2],inputs[i,3],
                                       inputs[i,4],inputs[i,5],j,kernel)


def rows(log, kind):
    return [line.split()[1:] for line in log.splitlines() if line.startswith(kind+" ")]


def run(device, bench):
    log = (OUT/"maple.log").read_text()
    if "PASS capped solid geometry cuts" not in log or "Error," in log:
        raise ValueError("Incomplete Maple reference")
    folder = OUT/str(device).replace(":","-")/scalar_t.__name__
    folder.mkdir(exist_ok=True,parents=True)
    grid = np.array(rows(log,"FIELD"),dtype=float)
    i,j = grid[:,:2].T
    coordinates = np.column_stack((np.full(len(i),.75),i/16,-.625-j/16,.625-j/16,np.full(len(i),.5)))
    extra = np.array(rows(log,"VOLUME"),dtype=float)
    indices = [(int(a),int(b)) for a,b in grid[:,:2]]
    if indices != [(a,b) for a in range(33) for b in range(-20,21)] or len(extra)!=12:
        raise ValueError("Incomplete volume grid or controls")
    plane_controls = rows(log,"PLANE")
    groups = [(label,"geometry",entry,(),np.vstack((coordinates,extra[:,:5])),
               np.concatenate((grid[:,2+k],extra[:,5+k])))
              for k,(label,entry) in enumerate((("volume",volume),("axial-cone",cone)))]
    for name in KERNELS:
        dataset = np.array([row[1:] for row in plane_controls if row[0]==name],dtype=float)
        if dataset.shape!=(5,9):
            raise ValueError(f"Incomplete plane controls for {name}")
        for k,suffix in enumerate(("normal","tangent","axial")):
            groups.append(("plane-"+suffix,name,plane,(k,KernelFunctions[name].value),dataset[:,:6],dataset[:,6+k]))
    sizes = [4096,65536,1048576] if device.is_cuda else [512,2048,8192]
    rng = np.random.default_rng(2920)
    with (folder/"comparisons.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("kernel","term","sample","reference","value"))
        for term,name,entry,args,coords,reference in groups:
            inputs = wp.array(coords,dtype=scalar_t,device=device)
            out = wp.empty((len(coords),1),dtype=scalar_t,device=device)
            wp.launch(entry,len(coords),inputs=[inputs,*args],outputs=[out],device=device)
            measured = out.numpy()[:,0]
            if not np.isfinite(measured).all():
                raise ArithmeticError(f"{term} nonfinite at {coords[~np.isfinite(measured)]}")
            for n,(exact,actual) in enumerate(zip(reference,measured,strict=True)):
                writer.writerow((name,term,n,exact,float(actual)))
            if name=="geometry":
                np.save(folder/(term+".npy"),measured[:len(i)].reshape(33,41))
            error = np.abs(measured-reference)
            print(name,term,"peak %",100*error.max()/max(abs(reference)),"worst",coords[error.argmax()])
            if bench:
                # Random ordinary, intersecting caps. Plane inputs include both signs.
                batch = rng.uniform(size=(max(sizes),coords.shape[1]))
                batch[:,0] = .375+.625*batch[:,0]
                if name=="geometry":
                    batch[:,1] = batch[:,0]+.875*(batch[:,1]-.5)
                    batch[:,2] = -.75*batch[:,2]
                    batch[:,3] = .125+.625*batch[:,3]
                    batch[:,4] = .25+.5*batch[:,4]
                else:
                    batch[:,5] -= .5
                    batch[:,1] = batch[:,5]+batch[:,0]*(batch[:,1]-.5)
                    batch[:,2] -= .5
                    batch[:,3] *= -.75
                    batch[:,4] *= .75
                values = wp.array(batch,dtype=scalar_t,device=device)
                target = folder/name/term
                target.mkdir(parents=True,exist_ok=True)
                time_evaluations(values,device,sizes,3,target,[(term,entry,1)],args)
    if bench and device.is_cuda:
        for entry in (volume,cone,plane):
            target = folder/entry.key
            target.mkdir(exist_ok=True)
            capture(entry,device,256,target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--bench",action="store_true")
    args = parser.parse_args()
    run(wp.get_device(args.device),args.bench)
