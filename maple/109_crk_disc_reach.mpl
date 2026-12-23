# A radial image on a circular obstacle. Geometry only, no flow solve.
restart:
Digits := 32:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_interval_terms.mpl"]):
# A is the radial coordinate of an exterior query, c the angular cosine.
dist2 := s -> A^2+(R+s)^2-2*A*(R+s)*c:
check("real minus image",expand(dist2(d)-dist2(-d)-4*d*(R-A*c)),0):
check("exterior bound for a contributing image",
    normal(dist2(d)-dist2(-d)-2*d/(R-d)*(dist2(-d)-d^2-(A^2-R^2))),0):
check("converse for an omitted gas pair",
    normal(dist2(d)-dist2(-d)-2*d/(R+d)*(dist2(d)-d^2-(A^2-R^2))),0):
# eta=H/R, t=d/H. Plus sign gives the excess in real squared radius
# at an image rim. Minus sign gives the deficit in image squared radius
# at a real rim. The maximum in either case is at the sole interior root.
B := (t,s) -> 2*eta*t*(1-t^2)/(1-s*eta*t):
P := (t,s) -> 1-3*t^2+2*s*eta*t^3:
for s in [-1,1] do
    check("stationarity",normal(diff(B(t,s),t)-2*eta*P(t,s)/(1-s*eta*t)^2),0):
    check("unique root",expand(diff(P(t,s),t)+6*t*(1-s*eta*t)),0):
end do:
# Nonnegative certificates on 0<=t<=1 and 0<=eta<1 for the two
# algebraic reach bounds. The second also uses 1-eta*t >= 1-eta.
check("reach bound 4 eta certificate",
      expand(2*(1-eta*t)-t*(1-t^2)-(1-t)^2*(2+t)-2*t*(1-eta)),0):
tc := 1/sqrt(3):
check("reach bound from cubic maximum",
      simplify(2/(3*sqrt(3))-t*(1-t^2)-(t-tc)^2*(t+2*tc)),0):
eta := 13/50:
for s in [-1,1] do
    lo := 0: hi := 1:
    for j to 48 do
        mid := (lo+hi)/2:
        if P(mid,s)>0 then lo := mid else hi := mid end if:
    end do:
    check("root bracket",evalb(P(lo,s)>0 and P(hi,s)<0),true):
    # All factors are positive. Bound each separately on the bracket.
    upper[s] := 2*eta*hi*(1-lo^2)/min(1-s*eta*lo,1-s*eta*hi):
    check("tight upper bound",evalb(0<upper[s]-B(lo,s) and upper[s]-B(lo,s)<1/10^13),true):
end do:
reach := sqrt(1+upper[1]):
qmin := sqrt(1-upper[-1]):
check("fresh Verlet reach",evalb(upper[1]<1),true):
check("outer B7 panel",evalb(1-upper[-1]>(5/7)^2),true):
check("last panel",expand(bandProfile(q,6/7)-(1-q)^6),0):
w0 := bandProfile(0,0):
printf("H/R=%g, real/H at most %.13g, reserved fraction %.13g, omitted image/H at least %.13g\n",
  evalf(eta),evalf(reach),evalf((reach-1)/(sqrt(2)-1)),evalf(qmin)):
printf("per omitted pair W/W0 <= %.13g, H*abs(grad W)/W0 <= %.13g\n",
  evalf((1-qmin)^6/w0),evalf(6*(1-qmin)^5/w0)):
# Jacobian of y = (2R-|x|)x/|x| in Cartesian coordinates at (r,0).
r0 := sqrt(xx^2+yy^2):
Y := [(2*R/r0-1)*xx,(2*R/r0-1)*yy]:
J := Matrix(2,2):
for i to 2 do
    for j to 2 do
        entry := subs({xx=r,yy=0},diff(Y[i],[xx,yy][j])):
        J[i,j] := simplify(entry) assuming r::real, r>0:
    end do:
end do:
check("radial eigenvalue",J[1,1],-1):
check("tangential eigenvalue",normal(J[2,2]-(2*R-r)/r),0):
check("area",normal(subs(r=R+d,LinearAlgebra:-Determinant(J))+(R-d)/(R+d)),0):
check("image speeds decouple",simplify(subs(r=R+d,J[2,2])-1+2*d/(R+d)),0):
printf("PASS radial reach, missing B7 tail, moving image velocity and area distortion\n"):
