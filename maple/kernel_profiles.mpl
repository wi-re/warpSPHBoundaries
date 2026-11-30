# Core's clamped powers: cpow(x, p) = clamp(x, 0, 1)^p and
# bpow(x, p) = min(x, 0)^p, with the branch fixed by the value xm of x at
# the midpoint of a knot interval (x <= 1 for every profile term).
cpow := (x,xm,p) -> `if`(xm > 0, x^p, 0):
bpow := (x,xm,p) -> `if`(xm < 0, x^p, 0):
# [normalization C, knots in (0, 1], profile k(q) on the interval with midpoint m].
profiles := table([
    "Wendland2" = [7/Pi, [1], (q,m) -> cpow(1-q,1-m,4)*(1+4*q)],
    "Wendland4" = [9/Pi, [1], (q,m) -> cpow(1-q,1-m,6)*(1+6*q+35/3*q^2)],
    "Wendland6" = [78/(7*Pi), [1], (q,m) -> cpow(1-q,1-m,8)*(1+8*q+25*q^2+32*q^3)],
    "CubicSpline" = [80/(7*Pi), [1/2,1],
                     (q,m) -> cpow(1-q,1-m,3) - 4*cpow(1/2-q,1/2-m,3)],
    "QuarticSpline" = [46875/(2398*Pi), [1/5,3/5,1],
                       (q,m) -> cpow(1-q,1-m,4) - 5*cpow(3/5-q,3/5-m,4) + 10*cpow(1/5-q,1/5-m,4)],
    "QuinticSpline" = [15309/(478*Pi), [1/3,2/3,1],
                       (q,m) -> cpow(1-q,1-m,5) - 6*cpow(2/3-q,2/3-m,5) + 15*cpow(1/3-q,1/3-m,5)],
    "B7" = [5764801/(113149*Pi), [1/7,3/7,5/7,1],
            (q,m) -> `if`(m < 1/7, 3364/16807 - 660/343*q^2 + 60/7*q^4 - 20*q^6,
                          bpow(q-1,m-1,6) - 7*bpow(q-5/7,m-5/7,6) + 21*bpow(q-3/7,m-3/7,6)
                          - 35*bpow(q-1/7,m-1/7,6))]
]):
kernelNames := ["Wendland2","Wendland4","Wendland6","CubicSpline","QuarticSpline",
                "QuinticSpline","B7"]:
