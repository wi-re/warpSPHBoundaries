"""Measure finite-cylinder axial gradients on a meridional slice through both cap rims."""
import argparse
import csv
import numpy as np
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from benchmark_special_functions import time_evaluations
from check_capped_cylinder import HALF_LENGTH, KERNELS, ROOT
from cylinder_moments.cap_trace import cap_trace, capped_gradient_z
from straight_moments.edge_resources import capture

OUT = ROOT / "results/capped-cylinder-rim"
OFFSETS = np.arange(49) / 32
POSITIONS = np.arange(-52,53) / 32
RADIUS = 0.75


@wp.kernel(enable_backward=False)
def upper_cap(inputs: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = cap_trace(inputs[i,0],inputs[i,1],inputs[i,3],kernel)


@wp.kernel(enable_backward=False)
def axial_gradient(inputs: wp.array2d(dtype=scalar_t), kernel: int, out: wp.array2d(dtype=scalar_t)):
    i = wp.tid()
    out[i,0] = capped_gradient_z(inputs[i,0],inputs[i,1],inputs[i,2],inputs[i,3],kernel)


TERMS = {"upper-cap": upper_cap, "axial-gradient": axial_gradient}


def cpu_path_check(device):
    """Separate elementary full-footprint slices from clipped arcs on matched upper-cap heights."""
    size = 4096
    heights = (1 + np.arange(size)%31)/64
    for case, distance in (("contained",0.25),("rim",2.0)):
        folder = OUT / "cpu-paths" / scalar_t.__name__ / case
        folder.mkdir(parents=True,exist_ok=True)
        points = np.column_stack((np.full(size,2.),np.full(size,distance),np.full(size,-2.),heights))
        inputs = wp.array(points,dtype=scalar_t,device=device)
        time_evaluations(inputs,device,[size],5,folder,[("upper-cap",upper_cap,1)],
                         (KernelFunctions.B7.value,))


def measure(device_name, bench):
    device = wp.get_device(device_name)
    directory = OUT/device_name.replace(":", "-")/scalar_t.__name__
    d, z = np.meshgrid(OFFSETS, POSITIONS, indexing="ij")
    points = np.column_stack((np.full(d.size,RADIUS),d.ravel(),(-HALF_LENGTH-z).ravel(),(HALF_LENGTH-z).ravel()))
    inputs = wp.array(points,dtype=scalar_t,device=device)
    values = wp.empty((len(points),1),dtype=scalar_t,device=device)
    sizes = [4096,65536,1048576] if device.is_cuda else [256,1024,4096]
    if bench:
        # Both operations use the same interacting geometry pool. Every upper cap
        # intersects the support and every assembled gradient is off the symmetry plane.
        intersects = np.maximum(0,points[:,1]-RADIUS)**2 + points[:,3]**2 < 1
        pool = points[intersects & (z.ravel()!=0)]
        ids = np.random.default_rng(180).integers(len(pool),size=max(sizes))
        batch = wp.array(pool[ids],dtype=scalar_t,device=device)
    receipt = (OUT/"trace-controls.log").read_text()
    if "PASS planar trace" not in receipt or "Error," in receipt:
        raise ValueError("Maple radius controls are incomplete")
    controls = [line.split()[1:] for line in receipt.splitlines() if line.startswith("CONTROL ")]
    for name in KERNELS:
        folder = directory/name
        folder.mkdir(parents=True,exist_ok=True)
        selected = getattr(KernelFunctions,name).value
        cases = [row for row in controls if row[0]==name]
        if len(cases)!=11:
            raise ValueError(f"Missing independent controls for {name}")
        test = wp.array([[float(v) for v in row[2:6]] for row in cases],dtype=scalar_t,device=device)
        out = wp.empty((len(cases),1),dtype=scalar_t,device=device)
        with (folder/"controls.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["term","case","radius","distance","lower","upper","maple","value"])
            for index,(term,entry) in enumerate(TERMS.items()):
                wp.launch(entry,len(points),inputs=[inputs,selected],outputs=[values],device=device)
                np.save(folder/(term+".npy"),values.numpy().reshape(d.shape))
                wp.launch(entry,len(cases),inputs=[test,selected],outputs=[out],device=device)
                for row,actual in zip(cases,out.numpy()[:,0],strict=True):
                    writer.writerow([term,*row[1:6],row[6+index],float(actual)])
        if bench:
            time_evaluations(batch,device,sizes,3,folder,[(t,k,1) for t,k in TERMS.items()],(selected,))
    if bench and device.is_cpu:
        cpu_path_check(device)
    if bench and device.is_cuda:
        for term,entry in TERMS.items():
            folder = directory/term
            folder.mkdir(exist_ok=True)
            capture(entry,device,256,folder)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--bench",action="store_true")
    args = parser.parse_args()
    measure(args.device,args.bench)
