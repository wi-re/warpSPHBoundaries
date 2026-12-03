"""Check support-only mesh rows against independently integrated spherical sectors."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.wp_type_config import scalar_t

from plot_polyhedral_face import KERNELS, MOMENTS, OUT, maple_values
from polyhedral.face_traces import moment_values, oriented_faces_grid, vec3
from polyhedral.tetrahedron import tetrahedron_grid


REFERENCE = Path(__file__).resolve().parents[1] / "results/closed-moment-controls/final-reference.csv"
CARTESIAN = ("occupancy", *(f"G{j}" for j in range(3)), *(f"m{j}" for j in range(3)),
             *(f"C{j}{k}" for j,k in product(range(3),repeat=2)), "L0",
             *(f"L1_{j}" for j in range(3)), *(f"L2_{j}{k}" for j in range(3) for k in range(j,3)), "trace")
AXES = ((), (0,),(1,),(2,), (0,),(1,),(2,), *product(range(3),repeat=2), (),
        (0,),(1,),(2,), *((j,k) for j in range(3) for k in range(j,3)), ())
OCTANTS = tuple(product((-1,1),repeat=3))


def sectors(reference, allowed):
    # The independent Cartesian control is x<0, y>0, z>0.
    # Reflection multiplies each moment by the parity of its spatial weight.
    return np.array([reference[label]*sum(np.prod([sign[j]*(-1 if j==0 else 1)
                                                    for j in axes],dtype=int)
                                          for sign in allowed)
                     for label,axes in zip(CARTESIAN,AXES,strict=True)])


def reentrant_skin():
    rim = [(-2,-2),(0,-2),(2,-2),(2,0),(0,0),(0,2),(-2,2),(-2,0)]
    # Every top and notch-wall triangle meeting the origin uses it as a
    # represented vertex. The two layers differ only in the vertical chart.
    squares = [[(0,0),(-2,0),(-2,-2),(0,-2)],
               [(0,0),(0,2),(-2,2),(-2,0)],
               [(0,0),(0,-2),(2,-2),(2,0)]]
    points = np.array([(x,y,z) for z in (-3,0) for x,y in rim])
    points = np.unique(points,axis=0)
    index = {tuple(p):i for i,p in enumerate(points)}
    top,bottom,notch,sides = [],[],[],[]
    for square in squares:
        for a,b,c in ((0,1,2),(0,2,3)):
            top.append([index[(*square[j],0)] for j in (a,b,c)])
            bottom.append([index[(*square[j],-3)] for j in (a,c,b)])
    for a,b in zip(rim,rim[1:]+rim[:1],strict=True):
        low_a,low_b = index[(*a,-3)],index[(*b,-3)]
        high_a,high_b = index[(*a,0)],index[(*b,0)]
        if a==(0,0):
            triangles = [[low_a,low_b,high_a],[low_b,high_b,high_a]]
        else:
            triangles = [[low_a,low_b,high_b],[low_a,high_b,high_a]]
        (notch if (0,0) in (a,b) else sides).extend(triangles)
    return points,np.asarray(top+notch+bottom+sides,dtype=np.int32),len(top),len(notch)


def measure(entry, points, cells, query, name):
    dtype = wp.vec4i if entry is tetrahedron_grid else wp.vec3i
    vertices = wp.array(points,dtype=vec3)
    connectivity = wp.array(cells,dtype=dtype)
    queries = wp.array([query],dtype=vec3)
    out = wp.empty(1,dtype=moment_values)
    wp.launch(entry,1,inputs=[vertices,connectivity,queries,KernelFunctions[name].value,out])
    return out.numpy()[0].astype(float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--reference",type=Path,default=REFERENCE)
    parser.add_argument("--build-reference",action="store_true")
    args = parser.parse_args()
    points,skin,top,notch = reentrant_skin()
    edge_query = (0,0,-1.5)
    inner_query = (-.125,-.125,-1.5)
    reference_path = OUT / "support-local-reentrant-interior-reference.json"
    if args.build_reference:
        args.geometry = "closed mesh"
        values = {}
        for kernel in KERNELS:
            args.kernel = kernel
            values[kernel] = maple_values(args,points,{(0,0):inner_query},1,skin)[0,0]
        reference_path.write_text(json.dumps(values,indent=2)+"\n")
        print(reference_path)
        return

    near_values = json.loads(reference_path.read_text())
    by_kernel = {}
    with args.reference.open() as stream:
        for shape,kernel,label,value in csv.reader(stream):
            if shape=="octant":
                by_kernel.setdefault(kernel,{})[label] = float(value)
    material = [s for s in OCTANTS if s[:2]!=(1,1)]
    top_material = [s for s in material if s[2]==-1]
    cube_tet = np.array([[0,0,0],[8,0,0],[0,8,0],[0,0,8]])
    tangent = np.array([[0,-2,-2],[0,2,-2],[0,0,2]])
    distant = tangent+[0,4,0]
    exact_cases = ("full support in tet","empty surface row","interior tangency",
                   "exterior tangency","laterally distant face on the tangent plane")
    cases = []
    with wp.ScopedDevice(args.device):
        for kernel in KERNELS:
            raw = by_kernel[kernel]
            for label,query,start,end,expected in (
                ("reentrant vertex",(0,0,0),0,top+notch,sectors(raw,top_material)),
                ("reentrant edge",edge_query,top,top+notch,sectors(raw,material)),
                ("interior nearest reentrant edge",inner_query,top,top+notch,np.asarray(near_values[kernel])),
            ):
                # Only the explicitly selected support-intersecting triangles
                # are supplied, both with shared and with distinct point IDs.
                local = skin[start:end]
                soup = points[local].reshape(-1,3)
                for storage in ("indexed","soup"):
                    p,f = (points,local) if storage=="indexed" else (soup,np.arange(len(soup)).reshape(-1,3))
                    value = measure(oriented_faces_grid,p,f,query,kernel)
                    cases.append((label,storage,kernel,value,expected))
            expected = sectors(raw,OCTANTS)
            value = measure(tetrahedron_grid,cube_tet,[[0,1,2,3]],(2,2,2),kernel)
            cases.append(("full support in tet","tet",kernel,value,expected))
            value = measure(oriented_faces_grid,cube_tet,np.empty((0,3),dtype=int),(2,2,2),kernel)
            cases.append(("empty surface row","empty",kernel,value,np.zeros(len(MOMENTS))))
            for label,vertices,query,reference in (
                ("interior tangency",tangent,(-1,0,0),expected),
                ("exterior tangency",tangent,(1,0,0),np.zeros(len(MOMENTS))),
                ("laterally distant face on the tangent plane",distant,(-1,0,0),np.zeros(len(MOMENTS))),
            ):
                value = measure(oriented_faces_grid,vertices,[[0,1,2]],query,kernel)
                cases.append((label,"soup",kernel,value,reference))

    out = OUT / f"support-local-controls-{args.device.replace(':','-')}-{scalar_t.__name__}.csv"
    with out.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case","storage","kernel","term","measured","maple","absolute_error"))
        for label,storage,kernel,value,expected in cases:
            for term,v,e in zip(MOMENTS,value,expected,strict=True):
                writer.writerow((label,storage,kernel,term,v,e,abs(v-e)))
    if any(not np.isfinite(value).all() or abs(value[0]-expected[0])>=.001
           for _,_,_,value,expected in cases):
        raise RuntimeError(f"Incorrect support-local occupancy in {out}")
    if any(not np.array_equal(value,expected)
           for label,_,_,value,expected in cases if label in exact_cases):
        raise RuntimeError(f"An exact containment or tangency result disagrees with Maple in {out}")
    print(out)


if __name__=="__main__":
    main()
