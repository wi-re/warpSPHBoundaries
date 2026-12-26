# Reflected CRK wake. Cartesian derivative, polar divergence and independent
# constant-velocity responses for the fixed-geometry scatter diagnostic.
restart:
check := proc(expr, msg)
    local e;
    e := simplify(expr);
    if e <> 0 then error "%1: %2", msg, e end if
end proc:

# Disc centred at the origin in a translating frame. Differentiate the
# position directly, independently of the normal and tangent split below.
r := sqrt(x^2+y^2):
J := (2*R-r)/r:
xn := [x,y]:
v := [u,w]:
advect := f -> u*diff(f,x) + w*diff(f,y):
ndot := (x*u+y*w)/r:
for a to 2 do
    tang := v[a]-xn[a]*ndot/r:
    slip := v[a]-2*xn[a]*ndot/r:
    check(advect(J*xn[a])-slip-(J-1)*tang, "donor image velocity"):
od:
check(advect(J)+2*R*ndot/r^2, "area rate"):
check(diff(J*x,x)*diff(J*y,y)-diff(J*x,y)*diff(J*y,x)+J, "signed determinant"):

# Compare divergence on the image side and the gas side. Here z is the
# image radius and d is the corresponding gas radius. f,g are arbitrary
# radial and azimuthal velocity components measured in the translating frame.
d := 2*R-z:
ur := f(d,theta):
ut := g(d,theta):
gas := ur/d + D[1](f)(d,theta) + D[2](g)(d,theta)/d:
imageDiv := vt -> diff(-z*ur,z)/z + diff(vt,theta)/z:
check(imageDiv(ut)-gas+(1/z+1/d)*ur-(1/z-1/d)*diff(ut,theta), "slip divergence"):
check(imageDiv(z/d*ut)-gas+(1/z+1/d)*ur, "motion divergence"):
check(subs(q=d, diff(log((2*R-q)/q),q))*ur+(1/z+1/d)*ur, "mass measure"):

# Let the i,j normals differ. P_j is the free-slip reflection. Compute
# the receiver trace of the velocity response for each donor.
P := proc(a,b)
    local n;
    n := a^2+b^2;
    return Matrix([[1-2*a^2/n,-2*a*b/n],[-2*a*b/n,1-2*b^2/n]])
end proc:
Pr := P(xi,yi):
Pj := P(xj,yj):
Id := LinearAlgebra:-IdentityMatrix(2):
tr := A -> A[1,1]+A[2,2]:
check(tr(Pj-Id)+2, "constant probes"):
check(tr((Pj . Pj)-Pr)-2, "reflected constant probes"):
Tj := (Id+Pj)/2:
for a to 2 do
    for b to 2 do
        check((Pj . Tj)[a,b]-Tj[a,b], "tangential response"):
    od:
od:

# A translating flat face has no image slip/transport mismatch. At a
# 60-degree obstacle vertex, mirror the equal-distance point (sqrt(3),1)
# across the x axis and the line y=sqrt(3)*x. Both inverse donors are
# exterior. A divergence-free linear field tangent to both faces still
# gives two different reflected velocities at the same image point.
plane := P(nx,ny):
for a to 2 do
    check(advect((plane . Vector([x,y]))[a])-(plane . Vector(v))[a], "flat face"):
od:
p := Vector([sqrt(3),1]):
A := P(0,1):
B := P(-sqrt(3),1):
pa := A . p:
pb := B . p:
check(pa[2]+1,"lower donor"):
check(pb[1],"upper donor abscissa"):
check(pb[2]-2,"upper donor ordinate"):
flow := (x,y) -> Vector([2*y-sqrt(3)*x,sqrt(3)*y]):
check(diff(flow(x,y)[1],x)+diff(flow(x,y)[2],y),"gas divergence"):
check(flow(x,0)[2],"lower slip"):
check(flow(x,sqrt(3)*x)[2]-sqrt(3)*flow(x,sqrt(3)*x)[1],"upper slip"):
jump := A . flow(pa[1],pa[2]) - B . flow(pb[1],pb[2]):
check(jump[1]+6,"x jump"):
check(jump[2]+2*sqrt(3),"y jump"):
check((A . B)[1,2]+(B . A)[1,2],"opposite composition signs"):
check(((A . B)[1,2]-(B . A)[1,2])^2-3,"noncommuting wedge maps"):
# Illustrative wedge at the disc width and length. Base x=0, half-width
# a, apex (2a,0). The distance from the base midpoint to the bisector
# x=(2a-x-2y)/sqrt(5) sets the face-only neighbourhood radius.
a := 1/10:
nx0 := 1+sqrt(5):
ny0 := 2:
den := nx0^2+ny0^2:
foot := [2*a*nx0/den, 2*a*ny0/den]:
check(foot[1]-(2*a-foot[1]-2*foot[2])/sqrt(5), "equal face distance"):
check(foot[1]^2+foot[2]^2-a^2*(1-1/sqrt(5))/2,"bisector reach"):
# A donor in that support is reflected from only one face if the whole
# missing region lies on that face's side of the medial axis.
printf("Base midpoint to medial axis for length=width=0.2: %.10f\n",evalf(2*a/sqrt(den))):
printf("PASS CRK disc image velocity, divergence, scatter responses, flat motion and wedge witness\n"):
