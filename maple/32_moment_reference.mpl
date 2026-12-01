# Run from the checkout root: bash maple/verify_scripts.sh 32_moment_reference
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "moment_reference.mpl"]):
check := proc(label,actual,expected)
    local err;
    if has([actual,expected],Int) or indets([actual,expected],float)<>{} then
        error "%1: expected exact closed expressions before evaluation",label
    end if;
    err := simplify(actual-expected);
    if err<>0 and not evalb(abs(evalf[90](err))<10^(-75)) then
        error "%1: got %2, expected %3",label,evalf(actual),evalf(expected)
    end if;
end proc:

# Upper half-support of physical radius 2, translated to a nonzero query.
# Direct polar integration of normalized Wendland C2 gives G_y and K1.
query := [1,-1]: h := 2: V := [[-3,-1],[5,-1],[1,3]]:
tri := ["triangle",V]: poly := ["polygon",[V]]:
k := "Wendland2":
for geom in [tri,["triangle",ListTools:-Reverse(V)],poly] do
    check("half-disc mass",MomentReference:-Moment(geom,query,h,k,"W",[0,0]),1/2);
    g := MomentReference:-Gradient(geom,query,h,k);
    check("half-disc gradient x",g[1],0);
    check("half-disc gradient y",g[2],14/(3*Pi*h));
    check("half-disc K1",MomentReference:-Moment(geom,query,h,k,"K1",[0,0]),7/h^2);
    check("half-disc Laplacian",MomentReference:-Laplacian(geom,query,h,k,[0,0]),0);
end do:
edge := MomentReference:-EdgeGradient(V[1],V[2],query,h,k):
check("oriented edge",edge[2],14/(3*Pi*h)):
check("edge reversal",MomentReference:-EdgeGradient(V[2],V[1],query,h,k)[2],-edge[2]):

# Outside the solid, only the bottom edge of this rectangle meets support.
# The full-domain area moment gives an independent check on the compact sign
# and on the lower and upper clipping bounds of the edge reference.
capDomain := ["polygon",[[[-2,7/8],[2,7/8],[2,2],[-2,2]]]]:
for kernel in kernelNames do
    capFlux := MomentReference:-OccupancyFlux(-7/8,-2,2,kernel);
    check("compact edge supplies outside cap",-capFlux,
          MomentReference:-Moment(capDomain,[0,0],1,kernel,"W",[0,0]));
    check("compact edge reflection",MomentReference:-OccupancyFlux(7/8,-2,2,kernel),-capFlux);
    check("compact edge subdivision",MomentReference:-OccupancyFlux(-7/8,-2,1/10,kernel)
          +MomentReference:-OccupancyFlux(-7/8,1/10,2,kernel),capFlux);
end do:

# Analytic cubic-spline mass using radial columns of angle 2*arccos(r).
# The physical boundary passes through the query and crosses the kernel knot.
cubicMass := 160/(7*Pi)*(int(arccos(r)*r*((1-r)^3-4*(1/2-r)^3),r=0..1/2)
                         +int(arccos(r)*r*(1-r)^3,r=1/2..1)):
discMass := MomentReference:-Moment(["disc",[1/2,0],1/2],[0,0],1,"CubicSpline","W",[0,0]):
check("on-contour disc",discMass,cubicMass):

# A clipped unequal-radius lens. Its area follows from two circular segments.
lens := ["disc",[2,0],1]:
hLens := 3/2:
expectedArea := hLens^2*arccos(7/8)+arccos(11/16)-3*sqrt(15)/8:
# cos(theta_query)=(d^2+h^2-R^2)/(2dh)=7/8,
# cos(theta_disc)=(d^2+R^2-h^2)/(2dR)=11/16.
check("offset lens area",MomentReference:-Moment(lens,[0,0],hLens,k,"unit",[0,0]),expectedArea):

# Independent cone gradient on a complete offset circle, traced directly
# as -int W_cone*n ds. For m=8/9, the two complete sine integrals are
# int sqrt(1-m*sin(v)^2) and int (1-m*sin(v)^2)^(3/2).
parameter := 8/9: modulus := sqrt(parameter):
first := EllipticE(modulus):
third := (2*(2-parameter)*first-(1-parameter)*EllipticK(modulus))/3:
cosineTrace := 6*(2*(first-third)/parameter-first):
check("off-centre elliptic cone gradient",
      MomentReference:-Moment(lens,[0,0],4,k,"coneK1",[1,0]),-6*cosineTrace/(Pi*4^3)):

# The clipped cone gradient has an independent query-centred shell integral
# 3/(Pi*h^3*d) * int sqrt((r^2-1)*(9-r^2)) dr, r=1..h, d=2.
# r^2=9-8*t^2 converts this to 64/3 times the difference of the two
# Legendre moments with numerators t^2 and t^4. The latter follows by
# differentiating t*sqrt((1-t^2)*(1-m*t^2)).
shellPrimitive := proc(t)
    local f,e,u2,u4;
    f := EllipticF(t,modulus); e := EllipticE(t,modulus);
    u2 := (f-e)/parameter;
    u4 := (t*sqrt((1-t^2)*(1-parameter*t^2))-f+2*(1+parameter)*u2)/(3*parameter);
    return 64/3*(u2-u4);
end proc:
expectedCone := 3/(2*Pi*hLens^3)*(shellPrimitive(1)-shellPrimitive(sqrt((9-hLens^2)/8))):
check("incomplete elliptic cone gradient",MomentReference:-Moment(lens,[0,0],hLens,k,"coneK1",[1,0]),expectedCone):

# On the symmetric square subtract the clockwise inner square. The outer boundary
# lies outside support and the hole lies inside. The outer flux still carries
# the full occupied area before the hole is subtracted.
square := [[-2,-2],[2,-2],[2,2],[-2,2]]:
hole := [[-1/4,-1/4],[-1/4,1/4],[1/4,1/4],[1/4,-1/4]]:
check("area with clockwise hole",MomentReference:-Moment(["polygon",[square,hole]],[0,0],1,k,"unit",[0,0]),Pi-1/4):
check("empty tangent disc",MomentReference:-Moment(lens,[0,0],1,k,"W",[0,0]),0):
# The complete support integrates each normalized simulation profile to one.
for kernel in kernelNames do
    check("full mass",MomentReference:-Moment(["disc",[0,0],2],[0,0],1,kernel,"W",[0,0]),1);
end do:
# A fully contained disc on B7's even centre piece. The Cartesian reference integrates value,
# radial derivatives and the combined mixed Hessian directly on a unit disc map.
centre := [1/16,3/32]: radius := 1/64:
small := ["disc",centre,radius]:
w := profiles["B7"][1]*profiles["B7"][3](r,0):
areaPolynomial := proc(f)
    local x,y,u,theta;
    x := centre[1]+radius*u*cos(theta); y := centre[2]+radius*u*sin(theta);
    return int(int(expand(subs(X=x,Y=y,f))*radius^2*u,u=0..1),theta=0..2*Pi);
end proc:
for family in ["W","K1","Wrr"] do
    fp := table(["W"=w,"K1"=-diff(w,r)/r,"Wrr"=diff(w,r$2)])[family];
    f := X*Y*expand(subs(r=sqrt(X^2+Y^2),fp));
    check("rotated mixed monomial",MomentReference:-Moment(small,[0,0],1,"B7",family,[1,1]),
          areaPolynomial(f));
end do:
for axes in [[1,2],[2,2]] do
    xy := [X,Y];
    hess := MomentReference:-HessianComponent(small,[0,0],1,"B7",op(axes));
    direct := diff(subs(r=sqrt(X^2+Y^2),w),xy[axes[1]],xy[axes[2]]);
    check("split kernel Hessian",hess,areaPolynomial(direct));
end do:
printf("On-contour CubicSpline disc, occupancy = %.30g\n",evalf[40](discMass)):
printf("Directed Wendland2 edge, query gradient = (0, %.30g)\n",evalf[40](edge[2])):
printf("PASS assembled Maple moment references\n"):
