"""Offline Wendland6 interval-residual and wide-arithmetic conditioning study."""

import argparse
import csv
import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/straight-moments"


def product(factors, dtype):
    """Coefficients of (1-v)^(n-k) v^k, including their binomial factors."""
    row = np.ones(1, dtype=dtype)
    for factor in factors:
        row = np.convolve(row, np.asarray(factor, dtype=dtype))
    return row


def appell_moment(k, x, y):
    """High-precision library control for F1(k+1;13,1;28;x,y).

    Partial fractions in w=1-x*v reduce the two denominators to Gauss
    functions, avoiding very slow nested Appell summation near x=1.
    """
    x, y = mp.mpf(x), mp.mpc(y)
    slope = y/x
    intercept = 1-slope
    ratio = -slope/intercept
    real_poles = mp.fsum(ratio**j * mp.hyp2f1(k+1, 13-j, 28, x)
                         for j in range(13))
    return real_poles/intercept + ratio**13 * mp.hyp2f1(k+1, 1, 28, y)


def residual_side(a, near, far, dtype):
    """Euler interval, factored Wendland6 numerator, rounded Appell moments."""
    c = np.sqrt((dtype(1)-a)*(dtype(1)+a))
    far = min(far, c)
    if near >= far:
        return dtype(0)
    s = np.array([far, near], dtype=dtype)
    r = np.hypot(a, s)
    e = r+s
    width = (far-near)*(dtype(1)+(far+near)/(r[0]+r[1]))
    emin = a*a/(dtype(1)+c)
    left = (c-s)*(dtype(1)+(c+s)/(dtype(1)+r))/dtype(2)
    right = (c+s)*(emin+e)/((dtype(1)+r)*e[0])
    linear = e/e[0]
    one = [1, 1]
    radial = (product([e, e], dtype)+a*a*product([one, one], dtype))/(dtype(2)*e[0])
    cap = product([left, right]*9, dtype)
    numerator = np.zeros(27, dtype=dtype)
    for j, weight in enumerate([7, 63, 237, 453, 384]):
        factor = product([radial]*j + [linear, one]*(4-j), dtype)
        numerator += dtype(weight/156)*np.convolve(cap, factor)
    real_argument = float(dtype(width/e[0]))
    # Keep the complex argument and final projection at the tested precision.
    complex_type = np.complex64 if dtype == np.float32 else np.complex128
    pole = complex_type(complex(e[0], a))
    complex_argument = complex(complex_type(width/pole))
    total = dtype(0)
    with mp.workdps(65):
        for k, coefficient in enumerate(numerator):
            if coefficient == 0:
                continue
            moment = appell_moment(k, real_argument, complex_argument)
            projected = -(complex_type(complex(moment))/pole).imag
            total += coefficient/dtype(27*math.comb(26,k))*projected
    return dtype(2)*width*dtype(78/(7*math.pi))*total


def flux(d, lo, hi, dtype):
    a, lo, hi = map(dtype, (abs(d), lo, hi))
    if a == 0 or a >= 1:
        return dtype(0)
    val = residual_side(a, max(dtype(0), lo), hi, dtype)
    val += residual_side(a, max(dtype(0), -hi), -lo, dtype)
    return -val if d < 0 else val


def paired_control(d, lo, hi, word):
    """Ideal two-word arithmetic. Round each indicated operation back to hi+lo."""
    # High precision supplies the arithmetic and elementary functions under
    # test. Each returned number is the sum of two representable IEEE words.
    def rnd(value):
        high = mp.mpf(float(word(float(value))))
        low = mp.mpf(float(word(float(value-high))))
        return high+low

    with mp.workprec(256):
        d = mp.mpf(float(d))
        a = abs(d)
        chord = rnd(mp.sqrt(rnd((1-a)*(1+a))))
        l, u = max(-chord, mp.mpf(float(lo))), min(chord, mp.mpf(float(hi)))
        if l >= u or a == 0:
            return 0.
        a2 = rnd(a*a)
        rl = rnd(mp.sqrt(rnd(a2+rnd(l*l))))
        ru = rnd(mp.sqrt(rnd(a2+rnd(u*u))))
        dl = rnd(rnd(rnd(chord-l)*rnd(chord+l))/rnd(1+rl))
        du = rnd(rnd(rnd(chord-u)*rnd(chord+u))/rnd(1+ru))
        trace = rnd(u-l)
        inverse = rnd(rnd(mp.asinh(rnd(u/a)))-rnd(mp.asinh(rnd(l/a))))
        angle = rnd(rnd(mp.atan(rnd(u/d)))-rnd(mp.atan(rnd(l/d))))
        endpoint_l, endpoint_u = l, u
        traces = []
        for k in range(1,12):
            endpoint_l = rnd(endpoint_l*dl)
            endpoint_u = rnd(endpoint_u*du)
            next_trace = rnd(rnd(rnd(endpoint_u-endpoint_l)+rnd(k*rnd(trace-rnd(a2*inverse))))/(k+1))
            angle = rnd(angle-rnd(d*inverse))
            inverse = rnd(inverse-trace)
            trace = next_trace
            if k == 9:
                v9, u9 = angle, inverse
            if k >= 9:
                traces.append(trace)
        t9,t10,t11 = traces
        rt = rnd(t9-t10)
        rrt = rnd(rt-rnd(t10-t11))
        polynomial = rnd(rnd(rnd(rnd(63*u9)+rnd(237*t9))+rnd(453*rt))+rnd(384*rrt))
        return float(rnd(rnd(78/(7*mp.pi))*rnd(rnd(rnd(7*v9)+rnd(d*polynomial))/156)))


def loop_mass(case, dtype):
    value = dtype(case["base"])
    for loop in case["loops"]:
        vertices = (np.asarray(loop, dtype=dtype)-np.array(case["query"], dtype=dtype))/dtype(case["h"])
        for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
            tangent = end-start
            tangent /= np.linalg.norm(tangent)
            height = start[0]*tangent[1]-start[1]*tangent[0]
            value -= flux(height, start@tangent, end@tangent, dtype)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=RESULTS/"occupancy-precision/interval")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = {}
    practical = []
    for precision in ("float32", "float64"):
        path = RESULTS/f"elementary-occupancy/cuda-0-{precision}-sweep.csv"
        with path.open() as stream:
            registered = [r for r in csv.DictReader(stream)
                          if r["case"].startswith("drivenSquare") and r["geometry"] == "polygon"]
            for row in registered:
                error = abs(float(np.float32(row["observed_unit"])) - float(row["maple_unit"]))
                practical.append((precision, row["case"], row["kernel"], error, 1e6*error))
            rows[precision] = {r["case"]: r for r in registered if r["kernel"] == "Wendland6"}
    with (args.output/"density-closure.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["warp_precision","case","kernel","abs_error_in_rho0","ppm_of_rho0"])
        writer.writerows(practical)
    with (args.output/"registered.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case","maple","warp32","warp64_to_32","warp64","residual32","residual64"])
        for case in json.loads(args.cases.read_text())["cases"]:
            key = case["id"]
            if key in rows["float32"]:
                a, b = (rows[p][key] for p in ("float32","float64"))
                assert a["maple_unit"] == b["maple_unit"] or float(a["maple_unit"]) == float(b["maple_unit"])
                writer.writerow([key,a["maple_unit"],a["observed_unit"],float(np.float32(b["observed_unit"])),
                                 b["observed_unit"],float(loop_mass(case,np.float32)),float(loop_mass(case,np.float64))])
                stream.flush()

    fields = np.load(RESULTS/"occupancy-cap/domain-cuda-0-float32-length-8/domain.npz")
    wide = np.load(RESULTS/"occupancy-fields/cuda-0-float64/length-8.npz")
    for key in ("x","y","upper"):
        assert np.array_equal(fields[key],wide[key])
    reference = fields["maple"]
    with (args.output/"cuts.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x","height","maple","warp32","warp64_to_32","residual32","residual64","ideal_pair32","ideal_pair64"])
        for x, d in [(6.625,-.875),(-.125,-.875),(-.1875,-.875),(-.86328125,-.5),(4.,-.96875)]:
            i, = np.flatnonzero(fields["y"] == d)
            j, = np.flatnonzero(fields["x"] == x)
            writer.writerow([x,d,reference[i,j],fields["recurrence"][i,j],
                             float(np.float32(wide["occupancy-Wendland6"][i,j])),
                             *[float(flux(d,-x,fields["upper"][j],t)) for t in (np.float32,np.float64)],
                             *[paired_control(d,-x,fields["upper"][j],t) for t in (np.float32,np.float64)]])

    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    fig, axes = plt.subplots(2,1,figsize=(10,4.7),layout="constrained",sharex=True,sharey=True)
    for ax, value, title in zip(axes,(fields["recurrence"],wide["occupancy-Wendland6"].astype(np.float32)),
                                ("CUDA FP32","CUDA FP64 rounded to FP32")):
        err = abs(value.astype(float)-reference)
        flipped = value*reference < 0
        print(title, "max abs", err.max(), "wrong signs", flipped.sum(),
              "largest sign-flipped reference", abs(reference[flipped]).max(initial=0))
        im = ax.pcolormesh(fields["x"],fields["y"],np.ma.masked_equal(err,0),norm=LogNorm(1e-16,1e-5),
                           shading="nearest",rasterized=True)
        ax.set(ylabel="height / h",title=title,aspect="equal")
    axes[-1].set_xlabel("query x / h")
    fig.colorbar(im,ax=axes,label="absolute Wendland6 edge occupancy error",extend="both")
    fig.savefig(args.output/"width.png",dpi=150)


if __name__ == "__main__":
    main()
