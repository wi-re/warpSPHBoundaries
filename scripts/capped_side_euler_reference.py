"""Offline Lauricella F_D and parameter-derivative reference for finite cylinder side periods.

Consumes Maple-exported polynomial differentials. Never imported by Warp evaluators.
"""
import argparse
import csv
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from math import comb
from pathlib import Path

import mpmath as mp

OUT = Path(__file__).resolve().parents[1]/"results/capped-cylinder-euler"


def multiply_linear(poly, x):
    return [poly[0], *(poly[i]-x*poly[i-1] for i in range(1,len(poly))), -x*poly[-1]]


def euler_panel(left, right, powers, logs, degree, anchor=None, local_weight=None):
    """Integrate monomials against the Euler density, with and without the log ratio."""
    has_log = any(logs.values())
    width = right-left
    a, b = 1+powers[left], 1+powers[right]
    if a<=0 or b<=0:
        raise ArithmeticError("uncombined singularity in the side differential")
    prefactor = width**(a+b-1)
    log0 = (logs[left]+logs[right])*mp.log(width)
    if anchor is not None:
        for endpoint in (left,right):
            if logs[endpoint]:
                log0 -= logs[endpoint]*mp.log(abs(anchor-endpoint))
    factors = []
    for root in powers.keys() | logs.keys():
        if root == left or root == right:
            continue
        power, weight = powers[root], logs[root]
        if power==0 and weight==0:
            continue
        x = width/(root-left)
        if abs(x) > mp.mpf('.45'):
            # Analytically continue the same Euler function on two overlapping convergence domains.
            mid = (left+right)/2
            if mid==left or mid==right:
                raise ArithmeticError(f"coincident Euler endpoint {left} {right} {root} {x}")
            first = euler_panel(left,mid,powers,logs,degree,anchor,local_weight)
            second = euler_panel(mid,right,powers,logs,degree,anchor,local_weight)
            return tuple([u+v for u,v in zip(f,g)] for f,g in zip(first,second))
        factors.append((x,power,weight))
        prefactor *= abs(root-left)**power
        if weight:
            log0 += weight*(mp.log(abs(root-left)) if anchor is None else
                            mp.log((left-root)/(anchor-root)))

    # D(s) f'(s)=T(s)f(s); its exponent derivative yields f times the log ratio.
    den = [mp.mpf(1)]
    for x,_,_ in factors:
        den = multiply_linear(den,x)
    order = len(factors)
    t = [mp.mpf(0)]*order
    dt = t.copy()
    for x,power,weight in factors:
        quotient = mp.mpf(0)
        for j in range(order):
            quotient = den[j]+x*quotient
            t[j] -= power*x*quotient
            dt[j] -= weight*x*quotient

    # Exact beta moments integrate each Taylor coefficient, including logarithms
    # at either endpoint. Only the independent arbitrary-precision reference uses this series.
    terms = 3*mp.mp.dps+24
    beta = [mp.beta(a,b)]
    left_log = [mp.digamma(a)-mp.digamma(a+b)] if has_log else []
    right_log = [mp.digamma(b)-mp.digamma(a+b)] if has_log else []
    for j in range(terms+degree):
        beta.append(beta[-1]*(a+j)/(a+b+j))
        if has_log:
            left_log.append(left_log[-1]+1/(a+j)-1/(a+b+j))
            right_log.append(right_log[-1]-1/(a+b+j))
    f, df = [mp.mpf(1)], [mp.mpf(0)]
    # With all conjugate roots present the coefficient recurrences are real.
    den,t,dt = ([mp.chop(v) for v in poly] for poly in (den,t,dt))
    for n in range(1,terms):
        normal = mp.mpf(0)
        derivative = mp.mpf(0)
        for j in range(1,min(order,n)+1):
            scale = t[j-1]-(n-j)*den[j]
            normal += scale*f[n-j]
            if has_log:
                derivative += scale*df[n-j]+dt[j-1]*f[n-j]
        f.append(normal/n)
        df.append(derivative/n)
    plain, logged = [], []
    for j in range(degree+1):
        plain.append(prefactor*mp.fdot(f,beta[j:j+terms]))
        if has_log:
            logged.append(prefactor*mp.fsum(beta[n+j]*(df[n]+f[n]*(
                log0+logs[left]*left_log[n+j]+logs[right]*right_log[n+j])) for n in range(terms)))
        else:
            logged.append(mp.mpf(0))
    if local_weight is not None:
        weight = local_weight(left,width)
        return [mp.fdot(weight,plain)], [mp.fdot(weight,logged)]

    # Return physical t^j moments so adjacent continuations add with the same basis.
    def unscale(series):
        return [mp.fsum(comb(k,j)*left**(k-j)*width**j*series[j] for j in range(k+1))
                for k in range(degree+1)]
    return unscale(plain),unscale(logged)


@lru_cache(maxsize=None)
def periods(spec, digits):
    lo2,hi2,b0,b1 = map(mp.mpf,spec[:4])
    # Construct coincident algebraic endpoints by the same operation at this precision.
    c = mp.sqrt(mp.mpf(str(Fraction(spec[4])**2)))
    powers = defaultdict(lambda:mp.mpf(0))
    logs = defaultdict(int)
    powers[mp.mpf(0)] += 1
    for value in (b0,b1):
        root = mp.sqrt(value)
        powers[root] -= mp.mpf('.5')
        powers[-root] -= mp.mpf('.5')
    logs[-c] += 1
    logs[c] -= 1
    weight = None
    if len(spec) == 9:
        span, upper, eta2 = map(mp.mpf,spec[5:8])
        cap = spec[8] == "cap"
        near = mp.sqrt(b0 if cap else b1)
        orientation = 1 if cap else -1
        scale = upper/mp.sqrt(eta2)

        def weight(left, width):
            affine = [orientation*(left-near)*(left+near)/span,
                      orientation*2*left*width/span, orientation*width**2/span]
            powers = [scale]
            for _ in range(7):
                terms = [mp.mpf(0)]*(len(powers)+2)
                for j, value in enumerate(powers):
                    for k, factor in enumerate(affine):
                        terms[j+k] += value*factor
                powers = terms
            return powers
    return euler_panel(mp.sqrt(lo2),mp.sqrt(hi2),powers,logs,14,local_weight=weight)


def values(digits):
    mp.mp.dps = digits
    log = (OUT/"maple.log").read_text()
    if "PASS finite solid lateral Euler periods" not in log or "Error," in log:
        raise ValueError("Incomplete Maple derivation")
    sums = defaultdict(list)
    for line in log.splitlines():
        if not line.startswith("ATOM "):
            continue
        header,poly,logpoly = line.split("|")
        _,case,kernel,term,*spec = header.split()
        try:
            regular,logarithmic = periods(tuple(spec),digits)
        except ArithmeticError as exc:
            raise ValueError(f"unresolved roots for {spec}") from exc
        a,b = [list(map(mp.mpf,v.split())) for v in (poly,logpoly)]
        if max(len(a),len(b))>len(regular):
            raise ValueError("polynomial degree exceeds exported physical profile")
        sums[case,kernel,term].append(mp.fdot(a,regular[:len(a)])+mp.fdot(b,logarithmic[:len(b)]))
    return {key:mp.fsum(parts) for key,parts in sums.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--digits",type=int,default=50)
    digits = parser.parse_args().digits
    low = values(digits-15)
    high = values(digits)
    if len(high)!=7*7*2 or low.keys()!=high.keys():
        raise ValueError("missing solid, kernel or term")
    worst = max(abs(v-low[k]) for k,v in high.items())
    if worst>mp.power(10,12-digits+15):
        raise ArithmeticError(f"inconsistent reference precisions: {worst}")
    from cylinder_gradient_reference import clipped_value
    for label,r,d in (("no-caps",.5,.75),("coalesced",.5,.5)):
        other = clipped_value(r,d)[1]
        if abs(high[label,"Wendland2","gradient-x"]-other)>mp.mpf("3e-18"):
            raise ArithmeticError(f"Wendland2 infinite-cylinder F3 mismatch at {label}: {other}")
    derivatives = [r.split()[1:] for r in (OUT/"maple.log").read_text().splitlines() if r.startswith("DERIV ")]
    if len(derivatives)!=7:
        raise ValueError("missing independent cap derivatives")
    cap_error = mp.mpf(0)
    for kernel,side,gradient in derivatives:
        for term,exact in (("side-W",side),("gradient-x",gradient)):
            difference = (high["cap-plus",kernel,term]-high["cap-minus",kernel,term])*2**29
            cap_error = max(cap_error,abs(difference-mp.mpf(exact)))
    if cap_error>mp.mpf("4e-17"):
        raise ArithmeticError(f"mixed-cap derivative mismatch: {cap_error}")
    print("Largest mixed-cap derivative discrepancy",mp.nstr(cap_error,5))
    with (OUT/"side-values.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("geometry","kernel","term","reference"))
        for key,value in high.items():
            writer.writerow((*key,mp.nstr(mp.chop(value),digits-8)))
    print(f"{len(high)} signed references; largest precision change {mp.nstr(worst,5)}")
    print("Wendland2 mixed cap/sphere Gx =",mp.nstr(high["mixed","Wendland2","gradient-x"],30))


if __name__ == "__main__":
    main()
