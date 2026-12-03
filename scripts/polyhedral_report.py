"""Build a portable HTML atlas from the measured face and tetrahedron slices."""
import argparse
import base64
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from matplotlib import colormaps

from plot_polyhedral_face import EDGE, FACE, TET, OUT, KERNELS, MOMENTS, PREFIX, FACE_VISITS

KINDS = {prefix:kind for kind,prefix in PREFIX.items()}
PATTERN = re.compile(r"("+"|".join(map(re.escape,KINDS))+r")(\w+)-(cpu|cuda-\d+)-float32-n(\d+)-z(-?[\d.]+)\.npz")
LABELS = {kind:kind.capitalize() for kind in PREFIX}
VOLUME = {"Tetrahedron","Partition","Closed mesh"}


def encode_png(indices):
    stream = io.BytesIO()
    Image.fromarray(indices[::-1]).save(stream, format="PNG", compress_level=7)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def build(folder, edge_only=False, tet_only=False):
    # Store display intensities for every grid cell. Only the marked numerical
    # probes carry original scalar values; raster colors never serve as an oracle.
    images = {}
    slices = []
    for path in sorted(folder.glob("*-float32-*.npz")):
        match = PATTERN.fullmatch(path.name)
        if not match:
            continue
        prefix, kernel, device, size, height = match.groups()
        geom = LABELS[KINDS[prefix]]
        if (edge_only and geom!="Edge") or (tet_only and geom not in VOLUME):
            continue
        high_path = path.with_name(path.name.replace("-float32-", "-float64-"))
        with np.load(path) as lo, np.load(high_path) as hi:
            coords = hi["coords"]
            if not np.array_equal(coords, lo["coords"]):
                raise ValueError(f"Different sample coordinates in {path.name}")
            a, b = lo["grid"], hi["grid"]
            rates = [json.loads(z["timings"].item()) for z in (lo, hi)]
        probes = {}
        # Maple is device independent on identical representable coordinates.
        for saved in folder.glob(f"slice-{prefix or ''}{kernel}-*-n{size}-z{height}.json"):
            for row in json.loads(saved.read_text())["probes"]:
                probes[tuple(row["xy"])] = row["maple"]
        terms = []
        for k in range(a.shape[2] + int(geom in VOLUME)):
            vector = k == a.shape[2]
            if vector:
                fp32_vector, fp64_vector = a[:,:,4:7].astype(float), b[:,:,4:7]
                x, y = (np.linalg.norm(v,axis=2) for v in (fp32_vector,fp64_vector))
                gap = np.linalg.norm(fp32_vector-fp64_vector,axis=2)
            else:
                x, y = a[:,:,k].astype(float), b[:,:,k]
                gap = np.abs(x-y)
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError(f"Nonfinite value in {path.name}, component {k}")
            local = np.divide(100*gap, abs(y), out=np.full_like(y,np.nan), where=y!=0)
            peak = float(np.abs(y).max())
            bound = max(peak, float(np.abs(x).max()))
            low = -bound if prefix and not vector else min(0., float(x.min()), float(y.min()))
            maxgap = float(gap.max())
            def raster(values, lower, upper, log=False):
                normalized = np.clip((values-lower)/(upper-lower),0,1) if upper>lower else np.zeros_like(values)
                if log:
                    normalized = np.clip((np.log10(np.maximum(values,1e-6))+6)/10,0,1)
                indices = np.rint(np.nan_to_num(normalized)*254).astype("uint8")
                indices[~np.isfinite(values)] = 255
                encoded = encode_png(indices)
                if encoded not in images:
                    images[encoded] = len(images)
                return images[encoded]
            rasters = [raster(x,low,bound), raster(y,low,bound), raster(gap,0,maxgap), raster(local,0,0,True)]
            j,i = np.unravel_index(gap.argmax(),gap.shape)
            worst = (float(coords[i]),float(coords[j]))
            if geom != "Face" and worst not in probes:
                raise ValueError(f"Missing Maple check at maximum precision gap in {path.name}, component {k}")
            samples = []
            for xy in dict.fromkeys([worst,*probes]):
                i,j = [int(np.argmin(abs(coords-val))) for val in xy]
                if tuple(map(float,(coords[i],coords[j])))!=xy:
                    raise ValueError("Maple probe lies off grid")
                if vector:
                    reference = np.asarray(probes[xy][4:7])
                    samples.append([*xy,float(x[j,i]),float(y[j,i]),float(np.linalg.norm(reference)),
                                    float(np.linalg.norm(fp32_vector[j,i]-reference)),
                                    float(np.linalg.norm(fp64_vector[j,i]-reference)),float(gap[j,i])])
                else:
                    ref = probes[xy][k] if xy in probes else None
                    samples.append([*xy,float(x[j,i]),float(y[j,i]),ref])
            wrong_sign = None
            if geom == "Edge":
                # W and K1 are nonnegative, J and the compact volume flux
                # are nonpositive. The odd line moment is oriented along +x.
                offset = np.sign(coords)[:,None]
                signs = (offset, offset, 1, np.sign(.5-coords), -1, -offset, np.sign(float(height))*offset)
                wrong_sign = int((signs[k]*x < 0).sum())
            terms.append(dict(images=rasters,low=low,high=bound,peak=peak,gap=maxgap,samples=samples,
                              wrong_edge_sign=wrong_sign,
                              negatives=int((x<0).sum()),minimum=float(x.min())))
        slices.append(dict(g=geom,k=kernel,d=device,n=int(size),z=float(height),terms=terms,rates=rates,
                           visits=FACE_VISITS[KINDS[prefix]]))
    if not slices:
        raise ValueError(f"No measured grids in {folder}")
    resources = {}
    for prefix, key in KINDS.items():
        kind = LABELS[key]
        resources[kind] = []
        for precision in ("float32","float64"):
            resource_prefix = PREFIX["tetrahedron"] if kind == "Partition" else prefix
            f = folder / f"resources-{resource_prefix}{precision}/inventory-resources.json"
            resources[kind].append(json.loads(f.read_text()) if f.is_file() else {})
    palettes = {name:(colormaps[name](np.linspace(0,1,255))[:,:3]*255).round().astype(int).tolist()
                for name in ("magma","viridis","RdBu_r")}
    timings = [json.loads(path.read_text()) for path in sorted(folder.glob("edge-wall-timings-*-z0.25.json"))]
    matrix_timings = [json.loads(path.read_text()) for path in sorted(folder.glob("matrix-local-timings-*.json"))]
    data = dict(edgeTimings=timings,matrixTimings=matrix_timings,kernels=KERNELS,slices=slices,
                edge=EDGE.tolist(),face=FACE.tolist(),tet=TET.tolist(),pal=palettes,resources=resources,
                moments=MOMENTS,kinds=list(LABELS.values()))
    template = Path(__file__).with_suffix(".html.in").read_text()
    encoded_images = "\n".join(f'<script type="text/plain" id="r{i}">{png}</script>' for png,i in images.items())
    output = folder / ("edge-fields.html" if edge_only else "tet-local-moments.html" if tet_only else "tetrahedral-local-fields.html")
    output.write_text(template.replace("{{OVERVIEW}}",Path(__file__).with_name("polyhedral_overview.js").read_text())
                      .replace("{{DATA}}",json.dumps(data,separators=(",",":"),allow_nan=False))
                      .replace("{{IMAGES}}",encoded_images))
    with zipfile.ZipFile(output.with_suffix(".zip"),"w",compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(output,output.name)
    print(f"{output} · {len(slices)} measured slices · {output.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=OUT)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--tet-only",action="store_true",help="Package the three assembled solid representations")
    scope.add_argument("--edge-only",action="store_true",help="Package only the isolated edge fields")
    args = parser.parse_args()
    build(args.results,args.edge_only,args.tet_only)
