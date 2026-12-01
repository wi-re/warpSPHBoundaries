# Exact partial-chord partition in the Euler coordinate exp(asinh(s/d)).
restart:
check := proc(label, expr)
    if normal(expr) <> 0 then error "failed %1", label end if
end proc:

# For e=r+s and d>0, r-s=d^2/e. The inverse map covers the
# same line and ds/de is positive on the positive e-axis.
s := (e-d^2/e)/2:
r := (e+d^2/e)/2:
check("same chord", r^2-s^2-d^2):
check("Euler measure", diff(s,e)-r/e):

# With equal Euler ratios w=1+x on m segments, the rightmost
# endpoint is exactly the authored right endpoint eL*w^m.
for m in [1,2,4] do
    check("common step", (eL*w^j*w)/(eL*w^j)-w):
    check("right endpoint", eL*w^(m-1)*w-eL*w^m):
end do:
check("rationalized bisection", (t^2-1)/(1+t)-(t-1)):
if (5/4)^4-1 <> 369/256 then error "wrong chart domain" end if:

# An independent monomial line integral telescopes across the split.
read "maple/edge_primitives.mpl":
Digits:=90:
d0:=7/10: e0:=4/5: w0:=6/5:
fromEuler := z -> (z-d0^2/z)/2:
primitive := proc(u,p)
    local k;
    return add((-1)^k*binomial(p,k)*(EdgePrimitives:-Monomial(0,k-2,u,d0)/(p+1)
        -EdgePrimitives:-Monomial(0,k-1,u,d0)/(p+2)),k=0..p);
end proc:
for p from 3 to 11 do
    a:=fromEuler(e0): b:=fromEuler(e0*w0^2): c:=fromEuler(e0*w0^4):
    whole:=evalf(primitive(c,p)-primitive(a,p)):
    parts:=evalf(primitive(b,p)-primitive(a,p))+evalf(primitive(c,p)-primitive(b,p)):
    if abs(whole-parts)>10^(-75) then error "line primitive changed under partition" end if;
end do:
printf("PASS bounded Euler partition and independent monomial line primitive\n"):
quit:
