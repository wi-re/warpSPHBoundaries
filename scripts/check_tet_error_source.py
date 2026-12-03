"""Attribute a mixed quadratic Laplacian error to oriented edges on the partition grid."""
import argparse
import csv
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import warp as wp
from warpSPHCore.enumTypes import KernelFunctions
from warpSPHCore.kernels.properties import eval_C_d
from warpSPHCore.wp_type_config import scalar_t
from warpSPHBoundaries.fluxbridge.math.kernel_layers import kernel_layers

from plot_polyhedral_face import MOMENTS, PARTITION, PARTITION_POINTS, TERMS
from polyhedral.contact import triangle_contact
from polyhedral.edge import edge_moments, edge_values, vec3
from polyhedral.face_traces import face_moments, moment_values
from polyhedral.tetrahedron import tetrahedron_grid


@wp.kernel(enable_backward=False, module="unique")
def chart_probe(points: wp.array(dtype=vec3), faces: wp.array(dtype=wp.vec3i), q: vec3,
                profile: int, component: int, chart: wp.array2d(dtype=scalar_t),
                primitive: wp.array(dtype=edge_values)):
    i = wp.tid()
    f = faces[i // 3]
    side = i % 3
    contact = triangle_contact(points[f[0]], points[f[1]], points[f[2]], q, f)
    if contact.distance2 < scalar_t(1):
        p = points[f[side]]
        end = points[f[(side + 1) % 3]]
        t = wp.normalize(end - p)
        n = contact.normal
        m = wp.cross(t, n)
        a = contact.height
        w = wp.dot(p - q, m)
        lo = wp.dot(p - q, t)
        hi = wp.dot(end - q, t)
        chart[i,0] = a
        chart[i,1] = w
        chart[i,2] = lo
        chart[i,3] = hi
        for j in range(3):
            chart[i,4+j] = n[j]
            chart[i,7+j] = m[j]
            chart[i,10+j] = t[j]
        layers = kernel_layers(profile)
        v = edge_values(scalar_t(0))
        for layer in range(layers.count):
            v += edge_moments(a, w, lo, hi, layers, layer, True)
        primitive[i] = eval_C_d(3, profile) * v
        if side == 0:
            chart[i,13] = face_moments(points[f[0]], points[f[1]], points[f[2]],
                                        q, profile, True, contact)[component]


def oriented_faces():
    faces = []
    for ids in PARTITION:
        p, b, c, d = PARTITION_POINTS[ids]
        reversed_cell = np.dot(d-p, np.cross(b-p,c-p)) < 0
        for opposite in range(4):
            x, y, z = (ids[(opposite+j)%4] for j in (1,2,3))
            if bool(opposite%2) != reversed_cell:
                y,z = z,y
            faces.append((x,y,z))
    return np.array(faces)


def maple_edges(chart, kernel):
    source = ['read "maple/polyhedral_reference.mpl":']
    for i, row in enumerate(chart):
        a,w,lo,hi = (Fraction(float(v)) for v in row[:4])
        if hi == lo:
            continue
        source.append(f'v := PolyhedralReference:-EdgeInventory([{ -lo},{w},{-a}],{hi-lo},"{kernel}"):')
        source.append(f'printf("EDGE {i} ' + ' '.join(['%.32e']*7) + r'\n",op(evalf[70](v))):')
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp)/"edges.mpl"
        script.write_text("\n".join(source+["quit:"]))
        maple = os.environ.get("MAPLE") or shutil.which("maple") or Path.home()/"maple2026/bin/maple"
        result = subprocess.run([maple, "-q", script], text=True, capture_output=True, check=True)
    rows = {int(i):np.array(v, dtype=float) for line in result.stdout.splitlines()
            if line.startswith("EDGE ") for _,i,*v in [line.split()]}
    if len(rows) != (len(source)-1)//2 or "Error," in result.stdout+result.stderr:
        raise ValueError(result.stdout+result.stderr)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slice", type=Path, required=True, help="Reviewed slice JSON containing the solid Maple probe")
    parser.add_argument("--xy", type=float, nargs=2, default=(-.90625,.1875))
    parser.add_argument("--term", choices=("Lxy","Lxz","Lyz"), default="Lxz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--original-winding", action="store_true",
                        help="Replay the pre-canonicalization tetrahedron source")
    args = parser.parse_args()
    data = json.loads(args.slice.read_text())
    q = [*args.xy, data["z"]]
    profile = KernelFunctions[data["kernel"]].value
    component = MOMENTS.index(args.term)
    solid_ref = next(v["maple"][component] for v in data["probes"] if list(args.xy)==v["xy"])
    faces = oriented_faces()
    winding = np.ones(len(faces))
    if not args.original_winding:
        for idx,(x,y,z) in enumerate(faces):
            odd = (int(x>y)+int(x>z)+int(y>z)) % 2
            winding[idx] = 1-2*odd
        faces = np.sort(faces,axis=1)
    with wp.ScopedDevice(data["device"]):
        points = wp.array(PARTITION_POINTS,dtype=vec3)
        count = 3*len(faces)
        charts = wp.zeros((count,14),dtype=scalar_t)
        edges = wp.zeros(count,dtype=edge_values)
        wp.launch(chart_probe,count,inputs=[points,wp.array(faces,dtype=wp.vec3i),vec3(*q),
                  profile,component,charts,edges])
        values = wp.empty(1,dtype=moment_values)
        wp.launch(tetrahedron_grid,1,inputs=[points,wp.array(PARTITION,dtype=wp.vec4i),
                  wp.array([q],dtype=vec3),profile,values])
        chart,primitives = charts.numpy().astype(float), edges.numpy().astype(float)
        solid = float(values.numpy()[0,component])
    refs = maple_edges(chart,data["kernel"])
    j,k = ("xyz".index(c) for c in args.term[1:])
    totals = np.zeros(7)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.with_suffix(".csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(["face","start","end","height","w","lo","hi",
                      *["signed error from "+name for name in TERMS["edge"]]])
        for i,ref in refs.items():
            a,w,lo,hi = chart[i,:4]
            n,m,t = chart[i,4:13].reshape(3,3)
            nm = n[j]*m[k]+m[j]*n[k]
            weights = np.array([-a*n[j]*n[k], -a**3*n[j]*n[k],
                                a*w*m[j]*m[k]+a*a*nm,
                                .5*a*(m[j]*t[k]+t[j]*m[k]), -nm, 0, 0])
            face,side = divmod(i,3)
            change = winding[face]*weights*(primitives[i]-ref)
            out.writerow([face,faces[face,side],faces[face,(side+1)%3],a,w,lo,hi,*change])
            totals += change
    summary = dict(query=q,term=args.term,device=data["device"],precision=scalar_t.__name__,
                   solid=solid,maple=solid_ref,signed_error=solid-solid_ref,
                   sum_faces_minus_solid=float(winding @ chart[::3,13]-solid),
                   signed_primitive_errors=dict(zip(TERMS["edge"],totals)),
                   chart_and_assembly_residual=solid-solid_ref-float(totals.sum()))
    args.output.with_suffix(".json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
