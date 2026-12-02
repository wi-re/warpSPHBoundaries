"""Build a portable matrix of disc fields with sampled Maple errors and kernel costs."""
import base64
import csv
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from check_disc_inventory import FIELDS, KERNELS, OUT, ROOT, reference, reference_rows
from check_disc_moments import GAPS, RADII

DEVICES = ("cuda-0", "cpu")
PRECISIONS = ("float32", "float64")
VALID = RADII[:,None] + GAPS >= 0
FLUX = ("Radial gradient", "Direct Laplacian")
FACTORED = ROOT / "results/disc-factored"
# Sign of these particular chart components follows directly from their integrands
# or angular symmetry. Leave sign-changing components unrestricted.
NONNEGATIVE = {"Occupancy","Morris scalar","Gradient moment xx","Gradient moment yy",
               "Exposed angle","Exposed length","Exposed first moment y","Exposed W",
               "Exposed yW","Exposed cone","Lens area","Half-plane area","Cutoff length",
               "Cutoff W","Cutoff K1"}
NONPOSITIVE = {"Radial gradient","First mass moment x","Cone gradient x",
               "Projected xx","Projected yy","Approach projected xx","Approach projected yy"}
ZERO = {"Projected xy","Radial Hessian xy","Cone gradient y"}


def sign_check(label, values):
    if label in NONNEGATIVE:
        violation = -values
    elif label in NONPOSITIVE:
        violation = values
    elif label in ZERO:
        violation = abs(values)
    else:
        return None
    wrong=violation[violation>0]
    return [int(wrong.size),float(wrong.max()) if wrong.size else 0.]



def location(i,j):
    return float(RADII[i]),float(RADII[i]+GAPS[j])


def extrema(name):
    """Take each family's largest peak-scaled discrepancy, plus every nonfinite onset."""
    selected = set()
    for dev in DEVICES:
        for group in FIELDS:
            path = OUT/group/dev
            with (np.load(path/"float32"/(name+".npz")) as f,
                  np.load(path/"float64"/(name+".npz")) as g):
                a,b = f["fields"], g["fields"]
                low = dict(zip(map(tuple,f["tests"]),f["values"]))
                high = dict(zip(map(tuple,g["tests"]),g["values"]))
            invalid = ~np.isfinite(a+b) & VALID[:,:,None]
            for slot in range(a.shape[-1]):
                where = np.argwhere(invalid[:,:,slot])
                if len(where):
                    selected.add(location(*where[0]))
            peak = np.nanmax(abs(b),axis=(0,1))
            gap = abs(a.astype(float)-b)/np.where(peak>0,peak,1)
            gap[~np.isfinite(gap)] = -1
            i,j,_ = np.unravel_index(np.argmax(gap),gap.shape)
            selected.add(location(i,j))
            # Exact dyadic probes shared by both precisions, including nearby
            # tangencies that do not land on the regular grid.
            shared = sorted(high.keys() & low.keys())
            diff = np.array([abs(low[p].astype(float)-high[p]) for p in shared])
            scaled = diff/np.where(peak>0,peak,1)
            scaled[~np.isfinite(scaled)] = np.inf
            selected.add(shared[np.unravel_index(np.argmax(scaled),scaled.shape)[0]])
    return sorted(selected-set(reference_rows(name,name)))


def image(grid, scale, signed):
    """Encode every grid cell as one palette index; keep scalar metrics unquantized."""
    v = np.nan_to_num(grid,posinf=0,neginf=0)
    if scale:
        v = v/scale
    if signed:
        level = 1 + np.rint(125*(np.clip(v,-1,1)+1))
        stops = [[37,65,144],[100,161,204],[243,245,238],[236,147,96],[156,43,48]]
    else:
        # Linear colour steps in log10(1+999*x); defined at zero.
        level = 1+np.rint(250*np.log10(1+999*np.clip(v,0,1))/3)
        stops = [[250,247,235],[252,201,112],[222,115,91],[137,55,130],[54,29,92]]
    q = level.astype(np.uint8)
    q[~VALID] = 0
    q[VALID & ~np.isfinite(grid)] = 252
    palette = np.zeros((256,3),dtype='uint8')
    palette[0]=[197,205,209]
    palette[252]=[0,201,126]
    palette[1:252]=np.stack([np.interp(np.linspace(0,len(stops)-1,251),
                          np.arange(len(stops)),np.array(stops)[:,i]) for i in range(3)],axis=1)
    img = Image.frombytes('P',(len(RADII),len(GAPS)),q.T[::-1].copy().tobytes())
    img.putpalette(palette.ravel())
    buf=io.BytesIO()
    img.save(buf,format='PNG',optimize=False)
    return base64.b64encode(buf.getvalue()).decode()


@lru_cache(maxsize=None)
def read_cost(path, kernel, dev):
    with (path/kernel/"throughput.csv").open() as f:
        timing = list(csv.DictReader(f))
    attr = json.loads((path/"inventory-resources.json").read_text()) if dev=="cuda-0" else {}
    spill = attr.get("offline_ptxas",{})
    return dict(rate=[float(row["million_endpoints_per_s"]) for row in timing],
                batch=[int(row["endpoint_evaluations"]) for row in timing],
                regs=attr.get("registers_per_thread"),local=attr.get("local_bytes_per_thread"),
                occupancy=attr.get("theoretical_occupancy_percent"),
                spillLoad=spill.get("spill_load_bytes"),spillStore=spill.get("spill_store_bytes"))


def read_fields(group,kernel,dev):
    source = FACTORED/kernel if group=="flux" else OUT/group
    runs = []
    attrs = []
    for precision in PRECISIONS:
        path = source/dev/precision
        with np.load(path/(kernel+".npz")) as f:
            runs.append((f["fields"],dict(zip(map(tuple,f["tests"]),f["values"]))))
        attrs.append(read_cost(path,kernel,dev))
    return runs,attrs


def finite_max(a):
    vals=a[np.isfinite(a)]
    return float(np.max(vals)) if vals.size else 0.


def grid_index(r,d):
    i,j=round(r*32)-1,round((d-r)*256)+256
    if 0<=i<len(RADII) and 0<=j<len(GAPS) and location(i,j)==(r,d):
        return i,j
    return None


def report():
    table={}
    image_ids={}
    images=[]
    def intern(encoded):
        if encoded not in image_ids:
            image_ids[encoded]=len(images)
            images.append(encoded)
        return image_ids[encoded]
    for kernel in KERNELS:
        refs=reference(kernel)
        missing=set(extrema(kernel))-refs.keys()
        if missing:
            raise ValueError(f"Run the extrema reference pass for {kernel}: {len(missing)} missing probes")
        with (FACTORED/kernel/("reference-"+kernel+".csv")).open() as f:
            flux_refs={(float(row["rho"]),float(row["d"])):[float(row["gradient"]),float(row["laplacian"])]
                       for row in csv.DictReader(f)}
        for dev in DEVICES:
            data={}
            for group,labels in {"flux":FLUX,**FIELDS}.items():
                runs,attrs=read_fields(group,kernel,dev)
                for j,label in enumerate(labels):
                    grids=[run[0][:,:,j] for run in runs]
                    peak=finite_max(abs(grids[1]))
                    delta=abs(grids[0].astype(float)-grids[1])
                    gap_peak=finite_max(delta)
                    where=np.unravel_index(np.argmax(np.where(np.isfinite(delta),delta,-1)),delta.shape)
                    gap_point=[*location(*where),float(grids[0][where]),float(grids[1][where])]
                    m=[]
                    for p,grid in enumerate(grids):
                        rows=[]
                        for (r,d),row in (flux_refs if group=="flux" else refs).items():
                            idx=grid_index(r,d)
                            if (r,d) in runs[p][1]:
                                val=runs[p][1][r,d][j]
                            elif idx is not None:
                                val=grid[idx]
                            else:
                                # Other precision's representable neighbour in old flux probes.
                                continue
                            ref=row[j] if group=="flux" else row[group,j]
                            rows.append([r,d,(float(val) if np.isfinite(val) else None),ref])
                        rows.sort(key=lambda row: float("inf") if row[2] is None else abs(row[2]-row[3]),reverse=True)
                        separate=None
                        if group=="surface":
                            part="arc" if j<10 else "coverage" if j<12 else "cutoff"
                            part_path=OUT/"surface-parts"/part/dev/PRECISIONS[p]
                            cost_file=part_path/kernel/"throughput.csv"
                            if cost_file.exists() and (dev=="cpu" or (part_path/"inventory-resources.json").exists()):
                                separate=dict(entry=part,**read_cost(part_path,kernel,dev))
                        m.append(dict(rows=rows,separate=separate,sign=sign_check(label,grid[VALID]),nonfinite=int(np.count_nonzero(~np.isfinite(grid[VALID]))),
                                      probesNonfinite=sum(int(not np.isfinite(v[j])) for v in runs[p][1].values()),
                                      **attrs[p]))
                    data[label]=dict(group=group,peak=peak,gapPeak=gap_peak,gapPoint=gap_point,metrics=m,
                      img=[intern(image(grid,peak,True)) for grid in grids]+[intern(image(delta,gap_peak,False))])
            table[dev+"/"+kernel]=data
    template=Path(__file__).with_suffix(".html.in").read_text()
    def write_page(path, data, pictures):
        payload=json.dumps(data,separators=(",",":"),allow_nan=False)
        path.write_text(template.replace("DISC_INVENTORY_VALUES",payload)
                         .replace("DISC_INVENTORY_IMAGES",json.dumps(pictures,separators=(",",":"))))
        print(f"{path} ({path.stat().st_size/1e6:.1f} MB)")

    write_page(OUT/"disc-inventory.html",table,images)
    for kernel in KERNELS:
        subset={key:rows for key,rows in table.items() if key.endswith("/"+kernel)}
        ids=sorted({index for rows in subset.values() for row in rows.values() for index in row["img"]})
        index={old:new for new,old in enumerate(ids)}
        subset={key:{label:{**row,"img":[index[j] for j in row["img"]]} for label,row in rows.items()}
                for key,rows in subset.items()}
        write_page(OUT/f"disc-inventory-{kernel}.html",subset,[images[i] for i in ids])
