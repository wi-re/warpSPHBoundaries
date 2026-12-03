"""Publish the finite-cylinder capability, signed controls and measured fields."""

import csv
from fractions import Fraction
from functools import lru_cache
from html import escape
import json
from pathlib import Path

from matplotlib import colormaps
from matplotlib.colors import to_hex
import numpy as np

from capped_cylinder_report import references as capped_field_references
from check_capped_cylinder_rim import HALF_LENGTH, OFFSETS, POSITIONS, RADIUS
from check_straight_moments import ROOT
from disc_inventory_report import DEVICES, PRECISIONS, metric_definitions, port_field, timing_rows
from straight_moments.edge_report import standalone_report


RESULTS = ROOT / "results"
OUTPUT = RESULTS / "capped-cylinder" / "capped-cylinder-capabilities.html"
SOURCES = {
    "surface": "capped-cylinder-surface",
    "stress": "capped-cylinder-stress",
    "rim": "capped-cylinder-rim",
    "wendland2-bulk": "capped-wendland2",
    "bulk": "capped-cylinder-bulk",
    "hessian": "capped-cylinder-hessian",
    "additional": "capped-cylinder-additional",
    "cone-gradient": "capped-cylinder-cone-z",
    "horizontal": "cylinder-horizontal-pressure",
    "cuts": "capped-cylinder-cuts",
    "restrictions": "capped-axial-restrictions",
    "coaxial": "capped-coaxial-moments",
    "coaxial-weighted": "capped-coaxial-moments/weighted",
    "sector": "capped-coaxial-sector",
}
SOURCE_NAMES = {
    "surface": "Side and end caps",
    "stress": "Surface lever-by-normal moments",
    "rim": "Off-axis axial gradient",
    "wendland2-bulk": "Wendland2 finite-solid occupancy, transverse gradient and Laplacian",
    "bulk": "Axial-odd bulk contractions",
    "hessian": "Hessian components from cap traces",
    "additional": "Additional off-axis axial contractions",
    "cone-gradient": "Linear-cone axial gradient",
    "horizontal": "Pressure plane perpendicular to axis",
    "cuts": "Support, cone and axis-parallel pressure plane",
    "restrictions": "Axial pressure and approach restrictions",
    "coaxial": "Coaxial bulk",
    "coaxial-weighted": "Expanded coaxial bulk and weighted Hessian",
    "sector": "Coaxial sectors and transverse approach",
}
DOMAINS = {
    "surface": "Finite filled cylinder and unit support, with arbitrary transverse distance and signed axial caps. Unweighted side and cap geometry plus scalar and first W moments on each cap.",
    "stress": "Unweighted constant-stress lever-by-normal tensor ∫ q⊗n dS. The side evaluates XX, YY and ZX together. Each cap evaluates XZ and ZZ together with its outward normal. Transverse reflection gives the omitted zero components.",
    "rim": "Off-axis finite cylinder with arbitrary ordered fixed caps. The axial gradient is the lower minus upper W cap trace. The dense report uses radius 0.75 h and length 1.25 h.",
    "wendland2-bulk": "Ungated Wendland2 integrals over the filled cylinder. The chart uses radius 0.75 h and length 1.25 h. Positive X points towards the cylinder axis. Cap-clipped logarithmic prefixes limit the finite domain.",
    "bulk": "Off-axis, ungated finite cylinder. Only the axial-odd components mass z, Laplacian z and gradient xz reduced to cap traces.",
    "hessian": "Off-axis, ungated finite cylinder with arbitrary ordered signed caps. The assembled XZ and ZZ components reduce to the two cap traces. General weighted Hessian and independent transverse components remain open.",
    "additional": "Off-axis, ungated finite cylinder with ordered signed caps. Selected mass XZ, direct Laplacian XZ, radial second Z and XZ, and the assembled Hessian components XZ tested by Z² and ZZ tested by Z.",
    "cone-gradient": "Off-axis finite cylinder with ordered signed caps. Axial gradient of the normalized linear radial cone over the solid. This is separate from unweighted axial cone intersection volume.",
    "horizontal": "A moving plane z = c within the two signed caps, including coincidence with either cap. Outside planes give zero. Raw xK₁ and zK₁ area traces before the pressure caller divides by |∇p|.",
    "cuts": "Off-axis filled-cylinder support volume, support intersected with an axial cone through the query, and a pressure plane parallel to the cylinder axis. Plane output is the three raw components of the surface integral of qK₁.",
    "restrictions": "Coaxial axial-pressure Z and projected axial-strain approach Z. Off-axis positive axial pressure has two separately measured contributions, the slope contribution to X and constant contribution to Z. General pressure vectors and off-axis projected approach remain open.",
    "coaxial": "Query on the axis, ungated, signed planar caps. The measured 26 requests cover specified even transverse powers and axial factors through total degree four. Constant Hessian diagonal only.",
    "coaxial-weighted": "Query on the axis, ungated, signed planar caps. The 45-request sweep adds selected even-transverse weighted Hessian components and higher projected, angular, and radial second-derivative moments through degree four. This timing sweep covers the 19 additions; the earlier 26 appear under Coaxial bulk.",
    "sector": "Query on the axis. Fixed azimuth sectors about the cylinder axis and rigid approach half-spaces with transverse normal. Selected odd components through degree four.",
}
NAMES = {
    "side-area": "Side area",
    "side-normal-x": "Side integrated normal X",
    "side-first-x": "Side first X",
    "side-first-z": "Side first Z",
    "side-xx": "Side lever-by-normal XX",
    "side-yy": "Side lever-by-normal YY",
    "side-zx": "Side lever-by-normal ZX",
    "lower-xz": "Lower cap lever-by-normal XZ",
    "lower-zz": "Lower cap lever-by-normal ZZ",
    "upper-xz": "Upper cap lever-by-normal XZ",
    "upper-zz": "Upper cap lever-by-normal ZZ",
    "axial-gradient": "Axial gradient Gz",
    "occupancy": "Finite-solid occupancy λ",
    "gradient-x": "Finite-solid transverse query gradient hGx",
    "laplacian": "Finite-solid direct Laplacian h²L₀",
    "mass-z": "Bulk first mass Z",
    "laplacian-z": "Bulk first Laplacian Z",
    "gradient-xz": "Bulk affine gradient XZ",
    "hessian-xz": "Hessian XZ",
    "hessian-zz": "Hessian ZZ",
    "mass-xz": "Bulk mass XZ",
    "laplacian-xz": "Bulk Laplacian XZ",
    "radial-second-z": "Radial second-derivative moment Z",
    "radial-second-xz": "Radial second-derivative moment XZ",
    "hessian-xz-z2": "Hessian XZ with Z² test",
    "hessian-zz-z": "Hessian ZZ with Z test",
    "cone-z": "Linear-cone gradient Z",
    "pressure-x": "Horizontal plane X trace",
    "pressure-z": "Horizontal plane Z trace",
    "volume": "Support volume",
    "axial-cone": "Axial cone coverage volume",
    "plane-normal": "Parallel plane normal component",
    "plane-tangent": "Parallel plane tangent component",
    "plane-axial": "Parallel plane axial component",
    "pressure-coaxial-z": "Coaxial positive axial pressure Z",
    "approach-coaxial-z": "Coaxial projected approach Z",
    "pressure-offset-x-slope": "Off-axis positive axial pressure X · slope contribution",
    "pressure-offset-z-constant": "Off-axis positive axial pressure Z · constant contribution",
}
OPEN = (
    ("Off-axis weighted bulk", "The mixed off-axis geometry has high-precision references for all 66 independent ungated bulk components and 34 assembled Hessian components per profile. The three assembled Wendland2 scalars have partial primitive coverage. Completing the cap-prefix domain and extending the assembly to other profiles and weighted requests remain open."),
    ("Kernel-weighted lateral trace", "High-precision references cover scalar, first and second weighted surface moments on each face for all seven profiles at the mixed cap and sphere geometry. The Warp side evaluator measures unweighted geometry."),
    ("Tilted moving pressure plane", "The geometry reduces to a quartic elliptic curve. High-precision references cover the three oriented components for seven profiles. General Warp evaluation remains open."),
    ("General pressure and approach gates", "The exact meridian reduction applies at fixed azimuth to general affine pressure and approach gates. Evaluation of the general outer azimuth integral remains open."),
    ("General oblique cone and sectors", "Oblique-cone volume has high-precision geometric controls. Measured Warp coverage includes the off-axis axial cone and the listed coaxial sectors."),
)
NONNEGATIVE = {"occupancy","side-area","side-yy","lower-cap-area","upper-cap-area","lower-cap-W","upper-cap-W",
               "lower-cap-xW","upper-cap-xW","volume","axial-cone"}
COAXIAL_RESTRICTIONS = {"pressure-coaxial-z","approach-coaxial-z"}
STRESS_ENTRIES = {
    "side-stress-tensor":("Side",("side-",),3),
    "cap-stress-tensor":("One cap",("lower-","upper-"),2),
}


def term_name(term):
    if term in NAMES:
        return NAMES[term]
    for cap in ("lower", "upper"):
        prefix = cap + "-cap-"
        if term.startswith(prefix):
            item = {"W": "W", "xW": "XW", "zW": "ZW", "normal-z": "integrated normal Z"}.get(
                term[len(prefix):], term[len(prefix):].replace("-", " "))
            return cap.capitalize() + " cap " + item
    return term.replace("-", " ").capitalize()


@lru_cache(maxsize=None)
def read_csv(path):
    if not path.is_file():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def folder(family, device, precision):
    return RESULTS / SOURCES[family] / device / precision


@lru_cache(maxsize=None)
def wendland2_coverage(directory):
    path = directory / "coverage.json"
    return json.loads(path.read_text()) if path.is_file() else {}


@lru_cache(maxsize=None)
def cut_coordinates():
    path = RESULTS / SOURCES["cuts"] / "maple.log"
    if not path.is_file():
        return {}
    grid, probes, planes = [], [], {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "FIELD":
            i,j = map(int,fields[1:3])
            grid.append(dict(radius=.75,distance=i/16,lower=-.625-j/16,upper=.625-j/16,cone_cos=.5))
        elif fields[0] == "VOLUME":
            probes.append(dict(zip(("radius","distance","lower","upper","cone_cos"),fields[1:6],strict=True)))
        elif fields[0] == "PLANE":
            planes.setdefault(fields[1],[]).append(dict(zip(
                ("radius","normal_center","tangent_center","lower","upper","plane_height"),fields[2:8],strict=True)))
    return {"geometry":grid+probes,**planes}


def cases(device, precision):
    grouped = {}
    for family in SOURCES:
        run = folder(family, device, precision)
        if family in ("surface", "stress", "cuts", "coaxial", "coaxial-weighted", "sector"):
            name = {"surface": "controls.csv", "stress": "controls.csv", "cuts": "comparisons.csv",
                    "coaxial": "signed-errors.csv", "coaxial-weighted": "signed-errors.csv",
                    "sector": "signed-errors.csv"}[family]
            inputs = [(None, run / name)]
        else:
            inputs = [(path.parent.name, path) for path in sorted(run.glob("*/controls.csv"))]
        for kernel, csv_path in inputs:
            for row in read_csv(csv_path):
                if family == "rim" and row["term"] != "axial-gradient":
                    continue
                key = family, row["term"], kernel or row["kernel"]
                if family == "cuts":
                    index = int(row["sample"])
                    coordinates = cut_coordinates().get(key[2],[])
                    if index < len(coordinates):
                        row = dict(row,**coordinates[index])
                if family == "restrictions" and row["term"] in COAXIAL_RESTRICTIONS:
                    row = dict(row,distance="0")
                grouped.setdefault(key, []).append(row)
    return grouped


def sampled_peak(rows):
    return max((abs(float(row.get("reference") or row["maple"])) for row in rows), default=0.)


def errors(row):
    ref = float(row.get("reference") or row["maple"])
    value = float(row["value"])
    return value, ref, value-ref


def worst_sample(rows):
    finite = [row for row in rows if np.isfinite(errors(row)[2])]
    return max(finite, key=lambda row: abs(errors(row)[2]), default=None)


def evidence_status(rows, worst, peak, family):
    if not rows:
        return "Unavailable"
    values = np.asarray([errors(row)[0] for row in rows])
    coverage_gap = family == "wendland2-bulk" and np.isnan(values).any()
    if coverage_gap and np.isinf(values).any():
        return "Review · infinite result and incomplete coverage"
    if not coverage_gap and not np.isfinite(values).all():
        return "Review · nonfinite result"
    if worst is None:
        return "Incomplete coverage · no finite controls" if coverage_gap else "Unavailable"
    error = abs(errors(worst)[2])
    status = "Incomplete coverage" if coverage_gap else "Review"
    if peak == 0 and error:
        return status + " · nonzero result at zero sampled peak"
    if peak and error > 0.001*peak:
        return status + " · finite error exceeds 0.1% of sampled peak"
    return status if coverage_gap else "Measured"


def stress_entry(term):
    return next(name for name,(_,prefix,_) in STRESS_ENTRIES.items()
                if term == name or term.startswith(prefix))


def scalar_scale_rows(path, term):
    return {int(r["endpoint_evaluations"]): (float(r["million_endpoints_per_s"]),
            float(r["cuda_event_ms"] or r["wall_ms"])) for r in read_csv(path) if r["function"] == term}


def scale_rows(family, term, kernel, device, precision):
    run = folder(family, device, precision)
    if family in ("coaxial", "coaxial-weighted"):
        rows = read_csv(RESULTS / SOURCES[family] / "operator-throughput.csv")
        merged = {int(r["rows"]): (float(r["million_interactions_per_s"]), float(r["cuda_event_ms"] or r["host_wall_ms"]))
                  for r in rows if r["device_precision"].replace("/", "-").replace(":", "-") == device+"-"+precision
                  and r["term"] == term and r["kernel"] == kernel}
        if merged:
            return merged
    timed_term = term
    if family == "surface":
        timed_term = term.replace("lower-cap-", "upper-cap-")
    if family == "stress":
        timed_term = stress_entry(term)
        path = run / timed_term / "throughput.csv"
    elif family in ("wendland2-bulk", "bulk", "horizontal", "hessian", "rim", "additional", "cone-gradient"):
        path = run / kernel / "throughput.csv"
    else:
        path = run / kernel / timed_term / "throughput.csv"
    return scalar_scale_rows(path,timed_term)


def wendland2_common_scaling(family, term, kernel, device):
    dirs = [folder(family,device,p)/kernel/"common-finite" for p in PRECISIONS]
    rates = [scalar_scale_rows(path/"throughput.csv",term) for path in dirs]
    if not all(rates):
        return {}
    pools = [np.load(path/"chart-pool.npy",allow_pickle=False) for path in dirs]
    if not np.array_equal(*pools):
        raise ValueError(f"Unmatched common-finite timing workloads for {term}")
    timing = timing_rows(*rates)
    for row in timing:
        row.extend([row[0],row[0]])
    count = np.count_nonzero(pools[0])
    return dict(partTitle="CUDA batch scaling on common finite inputs",partTimings=timing,partResources={},
                partNote=f"The matched pool has {count:,} active side-and-cap chart inputs. All three outputs are "
                         "finite in both precisions, with occupancy in [0, 1] and hGx in [0, 1.5]. "
                         "Rates count sampled repetitions over synchronized wall time. See the Maple controls "
                         "above for accuracy evidence.")


def allocation(family, term, kernel, device, precision):
    if device != "cuda-0":
        return {}
    run = folder(family, device, precision)
    timed_term = term.replace("lower-cap-", "upper-cap-") if family == "surface" else term
    if family == "stress":
        timed_term = stress_entry(term)
    timed_dir = run / timed_term if family == "stress" else run / kernel
    if family in ("surface", "cuts", "sector", "coaxial", "coaxial-weighted", "restrictions"):
        timed_dir /= timed_term
    timed_path = timed_dir / "resources.json"
    timed = json.loads(timed_path.read_text()).get(timed_term,{}) if timed_path.is_file() else {}
    if family == "stress":
        path = timed_dir / "inventory-resources.json"
    elif family == "surface":
        path = run / "inventory-resources.json"
    else:
        directory = {"axial-cone": "cone", "volume": "volume"}.get(term, term)
        if family == "cuts" and term.startswith("plane-"):
            directory = "plane"
        if family == "restrictions":
            directory = {"pressure-coaxial-z":"pressure_coaxial", "approach-coaxial-z":"approach_coaxial"}.get(term,"pressure_offset")
        path = run / directory / "inventory-resources.json"
    if not path.is_file():
        path = run / "inventory-resources.json"
    receipt = json.loads(path.read_text()) if path.is_file() else {}
    if "compiled_sha256" in timed and "compiled_sha256" in receipt and timed["compiled_sha256"] != receipt["compiled_sha256"]:
        # A newer capture for another request cannot supply compiler
        # measurements for the timed binary.
        return timed
    return receipt or timed


def geometry_term(family, term, kernel):
    return kernel in ("geometry","LinearCone") or (family == "surface" and not term.endswith(("-W", "-xW", "-zW")))


@lru_cache(maxsize=None)
def surface_fields(path):
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as archive:
        if not (np.array_equal(archive["offsets"], OFFSETS) and np.array_equal(archive["positions"], POSITIONS)):
            raise ValueError(f"Surface field axes disagree with the meridional chart in {path}")
        return dict(zip(archive["terms"], np.moveaxis(archive["values"], -1, 0), strict=True))


def field_grid(family, term, kernel, device, precision):
    run = folder(family, device, precision)
    if family == "stress":
        return surface_fields(run/"field.npz").get(term)
    if family == "surface":
        return surface_fields(run/kernel/"field.npz").get(term)
    path = (run if family == "cuts" else run/kernel)/(term+".npy")
    return np.load(path, allow_pickle=False) if path.is_file() else None


@lru_cache(maxsize=1)
def rim_references():
    directory = RESULTS / SOURCES["rim"]
    if not (directory / "maple.log").is_file():
        return {}
    return capped_field_references(directory,(len(OFFSETS),len(POSITIONS),2),
                                   "PASS capped-cylinder off-axis gradient")


def exact_position(row, family, x, y):
    if family == "cuts":
        index = int(row["sample"])
        if index < len(x)*len(y):
            i,j = divmod(index,len(x))
            return (float(x[j]), float(y[i]))
        return None
    parse = Fraction if family == "wendland2-bulk" else float
    lo,hi = map(parse,(row["lower"],row["upper"]))
    height = -(lo+hi)/2
    distance,radius = map(parse,(row["distance"],row["radius"]))
    coaxial = row["term"] in COAXIAL_RESTRICTIONS
    if family == "restrictions":
        coefficients = (float(row["constant"]),float(row["slope"]))
        if coefficients != restriction_coefficients(row["term"]):
            return None
    if family == "horizontal" and float(row.get("height") or hi) != hi:
        return None
    ordinate = radius if coaxial else distance
    if (coaxial or radius == RADIUS) and hi-lo == 2*HALF_LENGTH:
        if height in x and ordinate in y:
            return float(height),float(ordinate)
    return None


def restriction_coefficients(term):
    return (0.25,-1.) if term == "approach-coaxial-z" else (0.125,0.75)


def describe(row):
    label = row.get("case", "Sample "+row.get("sample", ""))
    geometry = [f"{tag}={row[key]}" for tag,key in (
        ("R","radius"),("d","distance"),("c₋","lower"),("c₊","upper"),("cone cos","cone_cos"),
        ("axis N","normal_center"),("axis T","tangent_center"),("plane c","plane_height"),
        ("plane c","height"),("approach","approach"),("u","u"),("v","v")) if key in row]
    if "constant" in row and "slope" in row:
        tags = ("bZ","SZZ") if row["term"] == "approach-coaxial-z" else ("p₀","gZ")
        geometry.extend(f"{tag}={row[key]}" for tag,key in zip(tags,("constant","slope"),strict=True))
    return " · ".join((label,*geometry))


def detail_rows(rows, family, x, y):
    reference = np.full((len(y),len(x)), np.nan)
    samples, probes = {}, {}
    for precision, readings in zip(("fp32","fp64"), rows, strict=True):
        worst = worst_sample(readings)
        selected = readings if family == "wendland2-bulk" or len(readings) <= 30 else [worst,*readings[len(x)*len(y):]]
        for row in readings:
            position = exact_position(row,family,x,y)
            if position is not None:
                j = int(np.searchsorted(x,position[0]))
                i = int(np.searchsorted(y,position[1]))
                reference[i,j] = errors(row)[1]
            if row is worst or any(row is candidate for candidate in selected):
                label = describe(row)
                tbl = samples if position is not None else probes
                value, exact, delta = errors(row)
                entry = tbl.setdefault(label, {"sample":escape(label),"position":[None,None],"maple":exact})
                if position is not None:
                    entry["position"] = position
                elif family != "cuts" and "distance" in row:
                    ordinate = "radius" if row["term"] in COAXIAL_RESTRICTIONS else "distance"
                    parse = Fraction if family == "wendland2-bulk" else float
                    lo,hi,value_at_axis = map(parse,(row["lower"],row["upper"],row[ordinate]))
                    entry["position"] = [float(-(lo+hi)/2),float(value_at_axis)]
                entry[precision] = value if np.isfinite(value) else None
                entry[precision+"_error"] = abs(delta) if np.isfinite(delta) else None
                if not np.isfinite(value):
                    entry[precision+"_status"] = (
                        "Incomplete coverage (NaN)" if family == "wendland2-bulk" and np.isnan(value)
                        else "Nonfinite"
                    )
    return reference, list(samples.values()), list(probes.values())


def build_field(bundle, metrics, device, family, term, kernel, rows, key):
    grids = [field_grid(family,term,kernel,device,p) for p in PRECISIONS]
    if any(grid is None for grid in grids):
        return None
    x,y = (np.arange(-20,21)/16,np.arange(33)/16) if family == "cuts" else (POSITIONS,OFFSETS)
    if any(grid.shape != (len(y),len(x)) for grid in grids):
        raise ValueError(f"Unexpected {family}/{term}/{kernel} field dimensions")
    reference,samples,probes = detail_rows(rows,family,x,y)
    if family == "rim" and kernel in rim_references():
        reference = rim_references()[kernel][:,:,1]
    arrays = [np.asarray(grid,dtype=dtype) for grid,dtype in zip(grids,("<f4","<f8"),strict=True)]
    if family != "wendland2-bulk" and np.isfinite(reference).any():
        arrays.append(reference.astype("<f8"))
    peak = max(sampled_peak(r) for r in rows)
    comparable = np.isfinite(grids[0]) & np.isfinite(grids[1])
    gap_point = None
    if comparable.any():
        difference = np.full(grids[0].shape, -1.)
        difference[comparable] = abs(grids[0][comparable].astype(float)-grids[1][comparable])
        i,j = np.unravel_index(np.argmax(difference),difference.shape)
        gap_point = [int(j),int(i)]
        if peak:
            metrics["precision-gap"]["values"][key] = float(100*difference[i,j]/peak)
    rates,resources,diagnostics,review = [],{},[],[]
    for prec,short,suffix,r,grid in zip(PRECISIONS,("fp32","fp64"),("","-64"),rows,grids,strict=True):
        worst = worst_sample(r)
        error = abs(errors(worst)[2]) if worst else None
        local = abs(errors(worst)[1]) if worst else 0.
        status = evidence_status(r,worst,sampled_peak(r),family)
        if status.startswith(("Review", "Incomplete coverage")):
            review.append(prec.replace("float","FP")+" "+status.lower())
        for metric,value in (("maple-error",error),("maple-peak",100*error/peak if error is not None and peak else None),
                             ("maple-local",100*error/local if local else None),
                             ("nonfinite",int(np.count_nonzero(~np.isfinite(grid))))):
            metrics[metric+suffix]["values"][key] = value
        if term in NONNEGATIVE:
            negative = grid[np.isfinite(grid) & (grid < 0)]
            magnitude = float(np.max(-negative,initial=0))
            diagnostics.append([int(negative.size),magnitude])
            metrics["sign"+suffix]["values"][key] = 100*magnitude/peak if peak else None
        rates.append(scale_rows(family,term,kernel,device,prec))
        receipt = allocation(family,term,kernel,device,prec)
        if receipt:
            resources[prec] = receipt
            metrics["registers"+suffix]["values"][key] = receipt.get("registers_per_thread")
            metrics["local-memory"+suffix]["values"][key] = receipt.get("local_bytes_per_thread")
    timing = []
    if all(rates) and rates[0].keys() == rates[1].keys():
        timing = timing_rows(*rates)
        for short,col in (("fp32",1),("fp64",2)):
            metrics["throughput-"+short]["values"][key] = timing[-1][col]
        metrics["speed-ratio"]["values"][key] = timing[-1][3]
    extra = " Plane height c/h = 0.625 − the displayed axial coordinate." if family == "horizontal" else ""
    axes = {}
    if family == "restrictions":
        a,b = restriction_coefficients(term)
        labels = ("bZ","SZZ") if term == "approach-coaxial-z" else ("p₀","gZ")
        extra += f" Chart coefficients are {labels[0]} = {a:g} and {labels[1]} = {b:g}."
        if term in COAXIAL_RESTRICTIONS:
            axes = dict(axes=["Axial query position / h","Cylinder radius / h"],
                        sampleColumns=["Query z / h","Cylinder radius / h"],
                        cylinderOutline=None,gridNote=" · on-axis radius sweep · cap planes at z/h = ±0.625")
    if review:
        extra += " " + ". ".join(review) + "."
    timing_note = ("Warmed CUDA batch sweep, with one selected scalar per interaction." if device=="cuda-0"
                   else "Single-threaded Warp CPU timings for diagnostic comparison.")
    timing_columns = ["Interactions","FP32 M/s","FP64 M/s","Speed ratio ×",
                      "FP32 event ms" if device=="cuda-0" else "FP32 wall ms",
                      "FP64 event ms" if device=="cuda-0" else "FP64 wall ms"]
    reference_note = (f"Signed error is Warp minus Maple. The sampled peak {peak:.8g} is the largest absolute "
                      "Maple control for this term and kernel. Spatial reference errors appear at matched inputs.")
    if family == "wendland2-bulk":
        coverage, batch_finite = [], []
        for precision,grid in zip(PRECISIONS,grids,strict=True):
            directory = folder(family,device,precision)/kernel
            path = directory/"chart-intersects.npy"
            intersects = np.load(path, allow_pickle=False)
            if intersects.shape != grid.shape or intersects.dtype != bool:
                raise ValueError(f"Invalid intersection mask in {path}")
            active = int(np.count_nonzero(intersects))
            finite = int(np.count_nonzero(intersects & np.isfinite(grid)))
            receipt = wendland2_coverage(directory)
            label = precision.replace("float","FP")
            coverage.append(f"{label} has {finite:,}/{active:,} finite support-intersecting grid cells")
            outside = receipt.get("terms",{}).get(term,{}).get("outside_physical_range")
            if outside:
                coverage.append(f"{label} has {outside:,} finite values outside the expected range")
            batch_finite.append(dict(zip(receipt.get("timing_sizes",[]),
                                         receipt.get("timing_sample_finite",{}).get(term,[]),strict=True)))
        extra += " " + ". ".join(coverage) + "."
        reference_note += (" The dense grid contains Warp outputs. Maple checks are sparse. The error statistics use finite "
                           "Warp values and the reference peak includes every control.")
        if device == "cuda-0":
            timing_note += (" Batches repeat a fixed pool of off-axis, support-intersecting chart inputs "
                            "with an active cap and side. Rates count all interactions over synchronized wall time. "
                            "The latency columns show CUDA event times. Finite counts report the portion returning "
                            "a value at each precision.")
            timing_columns += ["FP32 finite results","FP64 finite results"]
            for row in timing:
                row.extend(counts.get(row[0]) for counts in batch_finite)
            axes["timingCountColumns"] = [6,7]
            axes.update(wendland2_common_scaling(family,term,kernel,device))
        else:
            timing_note = "CPU runs measure fields and controls. Batch throughput is reported on CUDA."
        axes["nonfiniteLabel"] = "Incomplete coverage (NaN)"
    if family == "stress":
        face,_,count = STRESS_ENTRIES[stress_entry(term)]
        timing_note = f"{face} evaluates {count} tensor components together per query–surface interaction."
        if device != "cuda-0":
            timing_note += " Single-threaded Warp CPU timings are diagnostic."
        if not np.isfinite(reference).any():
            reference_note += " The independent Maple controls for this tensor component appear in the probe table."
    return dict(label=term_name(term),kernel="" if geometry_term(family,term,kernel) else kernel,
                asset=port_field(bundle,device,key,arrays),x=x.tolist(),y=y.tolist(),
                note=DOMAINS[family]+extra,peak=peak,gap_point=gap_point,samples=samples,probes=probes,
                probeNote="Exact Maple controls at additional geometry inputs. Labels include their physical cap heights.",
                referenceNote=reference_note,
                signedErrors=True,diagnostics=diagnostics,timings=timing,resources=resources,
                timingColumns=timing_columns,
                timingNote=timing_note,
                resourceNote="CUDA allocation and available offline compiler data on the recorded entry.",**axes)


def table(headers, rows):
    header = "".join(f"<th scope='col'>{escape(item)}</th>" for item in headers)
    cells = "".join("<tr>"+"".join(f"<td>{escape(str(item))}</td>" for item in row)+"</tr>" for row in rows)
    return f"<div class='scroll'><table><thead><tr>{header}</tr></thead><tbody>{cells}</tbody></table></div>"


def number(value):
    return "—" if value is None else f"{value:.8g}"


def reference_section():
    mixed = "Mixed cap and sphere · R = 1/2, d = 3/4, caps [0, 1/2]"
    side_geometry = {
        "mixed":mixed,
        "cap-plus":"Raised cap · R = 1/2, d = 3/4, caps [0, 1/2 + 2⁻³⁰]",
        "cap-minus":"Lowered cap · R = 1/2, d = 3/4, caps [0, 1/2 − 2⁻³⁰]",
        "no-caps":"Caps beyond support · R = 1/2, d = 3/4, caps [−2, 2]",
        "on-side":"Query on side · R = 3/4, d = 3/4, caps [0, 1/4]",
        "coalesced":"Coalesced roots · R = 1/2, d = 1/2, caps [−2, 2]",
        "whole-rim":"Whole rim · R = 1/4, d = 1/8, caps [−1/4, 3/8]",
    }
    tilted_geometry = {
        "mixed":"Mixed section · R = 1/2, axis (1/4, −1/8), caps [−1/4, 3/8], a = 1/8",
        "reflected":"Reflected section · R = 1/2, axis (1/4, 1/8), caps [−1/4, 3/8], a = 1/8",
        "full-footprint":"Full footprint · R = 2, axis (0, 0), caps [−3, 3], a = 1/4",
    }
    cone_geometry = {
        "mixed":"Mixed side and cap · R = 3/8, d = 1/8, caps [−1/8, 5/8], n = (2/3, 2/3, 1/3), μ = 1/2",
        "reflected":"Reflected · R = 3/8, d = 1/8, caps [−5/8, 1/8], n = (2/3, 2/3, −1/3), μ = 1/2",
        "complement":"Complement · R = 3/8, d = 1/8, caps [−1/8, 5/8], n = (−2/3, −2/3, −1/3), μ = −1/2",
        "elliptic-cap":"Elliptic cap · R = 2, d = 1/4, caps [−1/4, 1/8], n = (3/5, 0, 4/5), μ = 4/5",
        "tilted-halfspace":"Tilted half-space · R = 3/8, d = 1/8, caps [−1/8, 1/8], n = (0, 3/5, 4/5), μ = 0",
        "tilted-sphere-slab":"Tilted sphere slab · R = 2, d = 1/4, caps [−1/2, 1/2], n = (0, 3/5, 4/5), μ = 0",
        "rim-sector":"Rim sector · R = d = 1/2, caps [0, 1], n = (0, 1, 0), μ = 0",
        "wide-contained":"Wide cone in a contained support · R = 2, d = 1/4, caps [−2, 2], n = (2/3, 2/3, 1/3), μ = −1/3",
    }
    normal = " · n = (3/5, 0, 4/5)"
    side_terms = {"gradient-x":"Transverse gradient hGx", "side-W":"Weighted lateral area h ∫ W dS"}
    plane_terms = {"0":"Tilted plane normal", "1":"Tilted plane Y tangent", "2":"Tilted plane XZ tangent"}
    bulk = read_csv(RESULTS/"capped-flux-euler"/"bulk-values.csv")
    rows = [
        [f"Bulk · {row['term']}",row["kernel"],mixed,row["reference"]]
        for row in bulk if row["geometry"] == "mixed"
    ]
    rows.extend(
        [side_terms[row["term"]],row["kernel"],side_geometry[row["geometry"]],row["reference"]]
        for row in read_csv(RESULTS/"capped-cylinder-euler"/"side-values.csv")
    )
    face_names = {"side":"Side", "lower":"Lower cap", "upper":"Upper cap"}
    surface = read_csv(RESULTS/"capped-surface-euler"/"surface.csv")
    for row in surface:
        face, index = row["term"].split("-")
        rows.append([f"{face_names[face]} · W moment {index}", row["kernel"], mixed, row["reference"]])
    gated = read_csv(RESULTS/"capped-offset-axial-restrictions"/"mixed-vectors.csv")
    for row in gated:
        gate, component = row["term"].split("-")
        rows.append([f"Offset axial {gate} {component.upper()}", row["kernel"],row["geometry"],row["reference"]])
    rows.extend(
        [plane_terms[row["component"]],row["kernel"],tilted_geometry[row["geometry"]]+normal,row["reference"]]
        for row in read_csv(RESULTS/"capped-cylinder-tilted"/"plane-values.csv")
    )
    cone = read_csv(RESULTS/"capped-oblique-cone"/"euler.csv")
    rows.extend(
        ["Oblique cone volume", row["kernel"], cone_geometry[row["geometry"]], row["reference"]]
        for row in cone
    )
    payload = json.dumps(rows,separators=(",",":")).replace("<","\\u003c")
    pending = "" if any(row["geometry"] == "mixed" for row in bulk) else (
        '<p>The mixed off-axis bulk reference file is pending.</p>'
    )
    if not surface:
        pending += '<p>The weighted face moment reference file is pending.</p>'
    return (
        '<section id="offline-reference"><h2>Offline analytic reference values</h2>'
        '<p>Unit-support values from Maple-derived formulas evaluated at high precision. The device and precision '
        'controls above apply only to the measured Warp fields. In the tilted-plane rows, <i>a</i> is the signed plane offset. '
        'Surface moment indices are powers of X, Y and Z in spatial order. In offset axial pressure and '
        'approach rows, “bands” lists the signed intervals retained by the positive gate. For the oblique cone, '
        'the cylinder axis passes through (d, 0) and the gate is n·q ≥ μ|q|.</p>'
        + pending +
        '<div class="controls"><label>Reference term<select id="offline-term"></select></label>'
        '<label>Kernel<select id="offline-kernel"></select></label></div>'
        '<p id="offline-status" role="status"></p><div class="scroll"><table><thead><tr>'
        '<th scope="col">Exact geometry</th><th scope="col">Signed reference</th></tr></thead>'
        '<tbody id="offline-values"></tbody></table></div>'
        f'<script type="application/json" id="offline-data">{payload}</script>'
        """<script>
(() => {
  const rows = JSON.parse(document.getElementById("offline-data").textContent);
  const term = document.getElementById("offline-term");
  const kernel = document.getElementById("offline-kernel");
  const body = document.getElementById("offline-values");
  const status = document.getElementById("offline-status");
  for (const name of new Set(rows.map(row => row[0]))) term.add(new Option(name));
  function render() {
    const selected = rows.filter(row => row[0] === term.value && row[1] === kernel.value);
    body.replaceChildren(...selected.map(([, , geometry, value]) => {
      const row = document.createElement("tr");
      row.insertCell().textContent = geometry;
      row.insertCell().textContent = value;
      return row;
    }));
    status.textContent = selected.length === 1 ? "1 reference value" :
      selected.length ? selected.length + " reference values" : "No reference values available";
  }
  function updateKernels() {
    const previous = kernel.value;
    const choices = [...new Set(rows.filter(row => row[0] === term.value).map(row => row[1]))];
    kernel.replaceChildren(...choices.map(name => new Option(name === "geometry" ? "Unweighted geometry" : name, name)));
    if (choices.includes(previous)) kernel.value = previous;
    render();
  }
  term.addEventListener("change", updateKernels);
  kernel.addEventListener("change", render);
  updateKernels();
})();
</script>"""
        '</section>'
    )


def stress_scaling(configurations):
    rows = []
    for term,(face,_,count) in STRESS_ENTRIES.items():
        for device,precision in configurations:
            timing = scale_rows("stress",term,"geometry",device,precision)
            resource = allocation("stress",term,"geometry",device,precision)
            spill = resource.get("offline_ptxas",{})
            for batch,(rate,latency) in sorted(timing.items()):
                rows.append((f"{face} · {count} tensor components",device.upper(),precision.replace("float","FP"),f"{batch:,}",
                             number(rate),number(latency),number(resource.get("registers_per_thread")),
                             number(resource.get("local_bytes_per_thread")),
                             number(resource.get("theoretical_occupancy_percent")),
                             number(spill.get("spill_load_bytes")),number(spill.get("spill_store_bytes"))))
    if not rows:
        return ""
    return (
        "<h4>Tensor batch scaling</h4><p>Each interaction evaluates three components for the side or "
        "two for one signed cap. Rates count interactions; CPU timings are wall latency and CUDA latencies "
        "are device events. CUDA resource values describe the whole tensor entry.</p>"
        + table(("Tensor request","Device","Precision","Interactions","Million interactions/s","Latency (ms)",
                 "CUDA registers/thread","CUDA local B/thread","Occupancy ceiling (%)",
                 "Offline spill load B","Offline spill store B"),rows)
    )


def capability_section(all_cases):
    sources = []
    details = []
    for family in SOURCES:
        keys = sorted(set().union(*(set(group) for group in all_cases.values())))
        keys = [key for key in keys if key[0] == family]
        pairs = [f"{device.upper()} {precision.replace('float','FP')}" for (device,precision), data in all_cases.items()
                 if any(key in data for key in keys)]
        sources.append((SOURCE_NAMES[family],DOMAINS[family],", ".join(pairs) or "No measurements available"))
        if not keys:
            continue
        rows = []
        for key in keys:
            _, term, kernel = key
            if geometry_term(family,term,kernel) and family == "surface" and kernel != "Wendland2":
                continue
            for (device,precision), data in all_cases.items():
                readings = data.get(key,())
                worst = worst_sample(readings)
                peak = sampled_peak(readings)
                value, reference, signed = errors(worst) if worst else (None,None,None)
                timing = {} if family == "stress" else scale_rows(family,term,kernel,device,precision)
                resource = {} if family == "stress" else allocation(family,term,kernel,device,precision)
                spill = resource.get("offline_ptxas",{})
                profile = "Linear cone" if kernel == "LinearCone" else ("Geometry" if geometry_term(family,term,kernel) else kernel)
                status = evidence_status(readings,worst,peak,family)
                row = (term_name(term),profile,device.upper(),precision.replace("float","FP"),
                       status,len(readings),sum(not np.isfinite(errors(row)[0]) for row in readings),
                       describe(worst) if worst else "—",number(value),number(reference),number(signed),
                       number(100*abs(signed)/peak if signed is not None and peak else None))
                if family != "stress":
                    row += (f"{number(timing[max(timing)][0])} at {max(timing):,}" if timing else "—",
                            number(resource.get("registers_per_thread")),number(resource.get("local_bytes_per_thread")),
                            number(resource.get("theoretical_occupancy_percent")),
                            number(spill.get("spill_load_bytes")),number(spill.get("spill_store_bytes")))
                rows.append(row)
        columns = ("Scalar request","Kernel","Device","Precision","Evidence status","References","Nonfinite","Worst sampled input",
                   "Warp","Maple","Warp − Maple","|Error| / sampled peak (%)")
        if family != "stress":
            columns += ("M/s at largest batch","CUDA registers/thread","CUDA local B/thread","Occupancy ceiling (%)",
                        "Offline spill load B","Offline spill store B")
        details.append("<details><summary>"+escape(SOURCE_NAMES[family])+"</summary>"+table(columns,rows)
                       +(stress_scaling(all_cases) if family == "stress" else "")+"</details>")
    links = [
        ("Coaxial occupancy and axial gradient fields","capped-cylinder/capped-cylinder.html"),
        ("Off-axis cap and axial gradient fields","capped-cylinder-rim/capped-cylinder-rim.html"),
        ("Coaxial moments and timings","capped-coaxial-moments/README.md"),
        ("Surface derivation and checks","../docs/derivations/capped-cylinder-surface.md"),
        ("Surface lever-by-normal derivation","../docs/derivations/capped-cylinder-stress.md"),
        ("Axial-odd bulk derivation","../docs/derivations/capped-cylinder-bulk.md"),
        ("Horizontal pressure plane derivation","../docs/derivations/cylinder-horizontal-pressure.md"),
        ("Original finite-cylinder derivation","../docs/derivations/capped-cylinder-and-one-sided-moments.md"),
        ("Support and cut derivations","../docs/derivations/capped-cylinder-cuts.md"),
        ("Ungated radial-flux derivation","../docs/derivations/capped-ungated-radial-flux.md"),
        ("Wendland2 side-period derivation","../docs/derivations/capped-cylinder-side-period.md"),
        ("Wendland2 finite-solid Warp evaluator","../scripts/cylinder_moments/capped_wendland2.py"),
        ("Wendland2 finite-solid Maple controls","../maple/capped_wendland2_reference.mpl"),
        ("Wendland2 measurement driver","../scripts/check_capped_wendland2.py"),
        ("Warp capped logarithmic period · coverage and timings","capped-cylinder-log-warp/index.html"),
        ("Reference-only radial Gx and weighted side W","../docs/derivations/capped-side-euler.md"),
        ("Symbolic constructor for ungated bulk moments","../docs/derivations/capped-flux-reference.md"),
        ("Full bulk Euler reference derivation","../docs/derivations/capped-flux-euler-export.md"),
        ("Additional axial contractions","../docs/derivations/capped-cylinder-additional.md"),
        ("Axial pressure and approach restrictions","../docs/derivations/capped-cylinder-axial-restrictions.md"),
        ("Radial and side Euler reference values (CSV)","capped-cylinder-euler/side-values.csv"),
        ("Tilted plane reference values (CSV)","capped-cylinder-tilted/plane-values.csv"),
        ("Full off-axis bulk reference values (CSV)","capped-flux-euler/bulk-values.csv"),
        ("Weighted face moment reference values (CSV)","capped-surface-euler/surface.csv"),
        ("Offset axial gate reference vectors (CSV)","capped-offset-axial-restrictions/mixed-vectors.csv"),
        ("Oblique cone volume reference values (CSV)","capped-oblique-cone/euler.csv"),
    ]
    links = " · ".join(f"<a href='../{escape(path)}'>{escape(label)}</a>" for label,path in links
                       if (RESULTS/path).is_file())
    open_links = (("Tilted pressure plane quartic (Maple)", "capped_oblique_plane.mpl"),
                  ("Tilted plane Euler reference (Maple)", "capped_tilted_pressure_reference.mpl"),
                  ("Oblique cone contour reference (Maple)", "capped_oblique_cone.mpl"),
                  ("General gated meridian (Maple)", "capped_gated_meridian.mpl"),
                  ("Ungated radial flux (Maple)", "capped_ungated_radial_flux.mpl"),
                  ("Exact bulk residual constructor (Maple)", "capped_flux_reference.mpl"))
    open_evidence = " · ".join(f"<a href='../../maple/{path}'>{escape(label)}</a>" for label,path in open_links
                               if (ROOT/"maple"/path).is_file())
    archive = "capped-cylinder-additional/width17/cuda-0/float64"
    archived_note = (
        f"<p>The <a href='../{archive}'>archived width-17 CUDA FP64 trial</a> lost the resolved Hessian XZ signal "
        "with the Z² test across all seven profiles. The current measurements use the repaired capture.</p>"
        if (RESULTS/archive).is_dir() else ""
    )
    return ("<section id='capability'><h2>Capability and exact domain</h2>"
            "<p>These are standalone Warp measurements at unit support. Generic solver use remains open.</p>"
            + table(("Family","Measured scope","Captured devices and precisions"),sources)
            + "<h3>Open requests</h3>" + table(("Request","Status"),OPEN)
            + (f"<p>Reference-only reductions · {open_evidence}</p>" if open_evidence else "")
            + "<p>At fixed azimuth, Maple integrates the radius analytically and constructs exact rational meridian cells. "
              "On-axis axial pressure, axial relative velocity, transverse-isotropic strain and an axial cone share a closed azimuthal moment, "
              "giving exact full-volume moments. For general affine gates, evaluation of the outer azimuth integral remains open.</p>"
            + "<h3>Detailed field reports and derivations</h3><p>"+links+"</p></section>"
            + "<section id='sampled'><h2>Signed sampled errors and throughput</h2>"
            "<p>The worst sample maximizes absolute error. The denominator is the maximum absolute Maple value "
            "over the controls for that exact term and kernel. Absolute errors above 0.1% of that peak and nonfinite "
            "samples are flagged for review. Solver qualification remains open. CPU timing is diagnostic. An em dash marks unavailable "
            "data or an undefined percentage. CUDA resource columns show allocations and static compiler results. "
            "Entire control sets remain in their measurement folders.</p>"
            + archived_note + "".join(details) + "</section>")


def report():
    bundle = OUTPUT.parent / "capability"
    configurations = [(d,p) for d in DEVICES for p in PRECISIONS]
    all_cases = {(d,p):cases(d,p) for d,p in configurations}
    palettes = {p:[to_hex(colormaps[p](i/63)) for i in range(64)] for p in ("viridis","magma")}
    chart = dict(title="Finite cylinder capability and measurements",termHeading="Measured spatial field",
                 axes=["Axial query position / h","Distance to axis / h"],
                 sampleColumns=["Query z / h","Distance to axis / h"],
                 defaultField="surface-side-area",defaultMetric="maple-peak",defaultQuantity="signed",
                 geometryRows=True,
                 peakLabel="sampled Maple peak",cylinderOutline=dict(lower=-HALF_LENGTH,upper=HALF_LENGTH,radius=RADIUS),
                 gridNote=" · dashed outline gives the physical side and both caps",
                 timingTitle="Standalone batch scaling",batchHeading="Interactions",
                 extraMetrics=[("local-memory","CUDA local bytes / thread"),("nonfinite","Nonfinite values"),
                               ("sign","Wrong-sign magnitude / sampled Maple peak (%)")],
                 cudaMetrics=["registers","local-memory"])
    devices = []
    for device in DEVICES:
        (bundle/"fields"/device).mkdir(parents=True,exist_ok=True)
        data = [all_cases[(device,p)] for p in PRECISIONS]
        fields,profiles,geometry = {},{},{}
        metrics = metric_definitions()
        for m in metrics.values():
            m["title"] = m["title"].replace("the FP64 grid peak","sampled Maple peak")
            m["unit"] = m["unit"].replace("the FP64 grid peak","sampled Maple peak").replace("disc interactions","query–cylinder interactions")
        metrics["precision-gap"]["description"] = "Maximum over dense grid cells finite in both precisions."
        for metric in ("nonfinite","nonfinite-64"):
            metrics[metric]["description"] = "Dense grid cells with NaN or infinite Warp values."
        for family,term,kernel in sorted(set(data[0])|set(data[1])):
            if family not in ("surface","stress","rim","wendland2-bulk","bulk","horizontal","hessian","additional","cone-gradient","cuts","restrictions"):
                continue
            plain = geometry_term(family,term,kernel)
            if plain and family=="surface" and kernel!="Wendland2":
                continue
            profile = family+"-"+term
            key = profile if plain else profile+"-"+kernel
            info = build_field(bundle,metrics,device,family,term,kernel,
                               [d.get((family,term,kernel),[]) for d in data],key)
            if info is not None:
                fields[key] = info
                (geometry if plain else profiles).setdefault(key if plain else profile,term_name(term))
        if fields:
            kernels = list(dict.fromkeys(k for _,_,k in sorted(set(data[0])|set(data[1])) if k not in ("geometry","LinearCone")))
            devices.append(dict(device=device.replace("-",":"),chart=chart,fields=fields,metrics=metrics,palettes=palettes,
                                profiles=list(profiles.items()),geometry=list(geometry.items()),kernels=kernels,
                                context="Unit-support spatial fields, signed independent controls, and explicit domain limits",
                                x=POSITIONS.tolist(),y=OFFSETS.tolist(),
                                resources=("<section id='resources'><h2>CUDA resource scope</h2>"
                                           "<p>Per-entry driver allocation appears with the measured field when available.</p></section>"
                                           if device=="cuda-0" else "")))
    if not devices:
        raise ValueError("No paired finite-cylinder fields available")
    template = (Path(__file__).parent/"straight_moments"/"edge_report.html").read_text()
    navigation = ('<p><a href="#capability">Capability and open requests</a> · '
                  '<a href="#sampled">Signed controls and throughput</a> · '
                  '<a href="#offline-reference">Offline analytic reference values</a></p>')
    template = template.replace('<p id="context"></p>','<p id="context"></p>'+navigation)
    return standalone_report(bundle,template.replace("</main>",capability_section(all_cases)+reference_section()+"</main>"),
                             devices,path=OUTPUT)


if __name__ == "__main__":
    print(report())
