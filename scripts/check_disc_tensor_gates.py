"""Check arbitrarily oriented disc tensor cuts on typed inputs against Maple."""

import argparse
import csv
from fractions import Fraction
from pathlib import Path
import struct
import subprocess

import warp as wp

from disc_moments.tensor import measurement_kernel
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

ROOT = Path(__file__).resolve().parents[1]
ANGLES = ((3/5,4/5),(-3/5,-4/5),(-5/13,12/13),
          (0,1),(0,-1),(1,0),(-1,0),(0,0),(3,4))


def scalar(value):
    if scalar_t == wp.float32:
        return struct.unpack("f",struct.pack("f",value))[0]
    return float(value)


def reference(rows, maple, folder, kernel):
    source = ['read "maple/disc_inventory_reference.mpl":', "Digits:=80:"]
    for index,(rho,d,nx,ny) in enumerate(rows):
        r,d,x,y = (str(Fraction(v)) for v in (rho,d,nx,ny))
        args = f'{r},{d},"{kernel}","Wr/r^3"'
        source.append(f'printf("ROW {index}"):')
        for i,j in ((2,0),(0,2),(1,1)):
            source.append(f'printf(" %.24e",evalf(DiscInventoryReference:-Bulk({args},{i},{j}))):')
        for i,j in ((2,0),(0,2),(1,1)):
            expression = "0" if nx==ny==0 else f'DiscInventoryReference:-Bulk({args},{i},{j},[{x},{y}])'
            source.append(f'printf(" %.24e",evalf({expression})):')
        source.append('printf("\\n"):')
    script = folder/"maple.mpl"
    script.write_text("\n".join([*source,"quit:",""]))
    result = subprocess.run([maple,"-q",str(script)],cwd=ROOT,
                            capture_output=True,text=True,check=True)
    combined = result.stdout+result.stderr
    (folder/"maple.log").write_text(combined)
    if "Error," in combined:
        raise RuntimeError(combined)
    values = []
    for line in result.stdout.splitlines():
        if line.startswith("ROW "):
            _,index,*components = line.split()
            assert int(index)==len(values) and len(components)==6
            values.append(tuple(map(float,components)))
    assert len(values)==len(rows)
    return values


def compare(rows, expected, device, folder, kernel):
    code = KernelFunctions[kernel].value
    chart = wp.array([[r,d,code,nx,ny] for r,d,nx,ny in rows],dtype=scalar_t,device=device)
    out = wp.empty((len(rows),9),dtype=scalar_t,device=device)
    wp.launch(measurement_kernel(kernel),len(rows),inputs=[chart],outputs=[out],device=device)
    values = out.list()
    actual = [tuple(values[i+j] for j in (0,1,2,6,7,8)) for i in range(0,len(values),9)]
    # Diagnostic checks on a signal of order one detect a swapped gate or sign.
    # Solver acceptance requires the physical output of a registered consumer.
    tolerance = 3e-5 if scalar_t==wp.float32 else 3e-13
    worst = 0.0
    with (folder/"comparison.csv").open("w",newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("rho","d","normal_x","normal_y","component","actual","maple","abs_error"))
        for row,gpu,oracle in zip(rows,actual,expected,strict=True):
            for j,(got,want) in enumerate(zip(gpu,oracle,strict=True)):
                error = abs(got-want)
                assert error<tolerance, (row,j,got,want)
                worst = max(worst,error)
                writer.writerow((*row,j,got,want,error))
    # Complementary half-planes partition the known uncut physical result.
    for index in (0,len(ANGLES)):
        positive = actual[index]
        negative = actual[index+1]
        assert max(abs(positive[j+3]+negative[j+3]-positive[j]) for j in range(3)) < tolerance
    # This exterior disc has no point with x>0. A zero normal retains no point.
    assert all(v==0 for v in actual[5][3:]+actual[7][3:])
    assert abs(expected[0][5])>0.1, "The tilted cut needs a resolved mixed component"
    print(f"{len(rows)} oriented disc controls, max absolute error {worst:.3e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--kernel",choices=("Wendland2","Wendland4","Wendland6"),default="Wendland2")
    parser.add_argument("--maple",default=str(Path.home()/"maple2026/bin/maple"))
    args = parser.parse_args()
    device = wp.get_device(args.device)
    folder = ROOT/"results/disc-inventory/gates"/f"{str(device).replace(':','-')}-{scalar_t.__name__}"
    if args.kernel != "Wendland2":
        folder /= args.kernel
    folder.mkdir(parents=True,exist_ok=True)
    rows = [tuple(scalar(x) for x in (r,d,nx,ny))
            for r,d in ((3/4,7/8),(1/2,0)) for nx,ny in ANGLES]
    expected = reference(rows,args.maple,folder,args.kernel)
    compare(rows,expected,device,folder,args.kernel)
