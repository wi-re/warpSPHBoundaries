# Exact reductions for docs/derivations/disc-moments.md.
# From the checkout root: bash maple/verify_scripts.sh 31_disc_moment_basis
restart:
check := proc(label, residual)
    local v;
    v := simplify(residual);
    if not evalb(v=0) then error "%1: residual %2",label,v end if;
end proc:

# Euler area flux for all five rows, including singular scalar factors whose
# full tensor integrand is integrable. Physical lengths X,Y.
for row in [[0,0,3],[1,0,-1],[2,1,1],[1,1,-3],[2,0,-2],[4,5,11]] do
    i,j,p := op(row);
    density := X^i*Y^j*(X^2+Y^2)^(p/2);
    check("homogeneous flux",(diff(X*density,X)+diff(Y*density,Y))/(i+j+p+2)-density);
end do:

# Use the upper physical arc at angle phi; c,s represent its cosine and sine.
zz := d^2+R^2-2*d*R*c:
aa := (d-R)^2: bb := (d+R)^2:
check("circle radicand",(zz-aa)*(bb-zz)-4*d^2*R^2*(1-c^2)):
check("longitudinal coordinate",(zz+d^2-R^2)/(2*d)-(d-R*c)):
check("normal times radius",(zz+R^2-d^2)/2-R*(R-d*c)):
# The cubically rooted differential for any integer power reduces by one row.
curvePoly := z*(z-a)*(b-z):
check("Laurent reduction",expand(k*curvePoly+z*diff(curvePoly,z)/2)
      -(-(k+3/2)*z^3+(k+1)*(a+b)*z^2-(k+1/2)*a*b*z)):

deltaR := R^2-d^2:
check("two independent coefficient rows",deltaR*(2*(aa+bb)/3+deltaR)+aa*bb/3-8*deltaR*R^2/3):

# Construct antiderivatives from the two Legendre seeds (Maple takes the sine
# of the amplitude and the modulus). Verify positive AND negative reductions.
# Generic off-centre example d=2, R=1, hence a=1,b=9.
zT := 9-8*t^2: yT := 8*t*sqrt(1-t^2)*sqrt(zT):
kappa := sqrt(8)/3:
J[0] := -2/3*EllipticF(t,kappa):
J[1] := -6*EllipticE(t,kappa):
for k from 0 to 5 do
    J[k+2] := ((k+1)*10*J[k+1]-(k+1/2)*9*J[k]-zT^k*yT)/(k+3/2);
end do:
for k from -1 by -1 to -3 do
    J[k] := ((k+1)*10*J[k+1]-(k+3/2)*J[k+2]-zT^k*yT)/((k+1/2)*9);
end do:
for k from -3 to 7 do
    delta := diff(J[k],t)-zT^k*diff(zT,t)/yT;
    check("Legendre endpoint",simplify(delta) assuming t>0,t<1);
end do:

# Independent area check for a clipped lens with K=r. Grow support from the
# nearest contact h=1. Its radial shell has angle 2*theta, hence I'(h)=2*h^2*theta.
# Express h by t to check the full elliptic expression, including the support
# arc and the signs of both reflected disc arcs.
hT := sqrt(zT):
theta := arccos((zT+3)/(4*hT)):
discTerm := (J[2]-3*J[1])/3:
lens := discTerm-limit(discTerm,t=1,left)+2*hT^3*theta/3:
check("externally tangent lens",limit(lens,t=1,left)):
res := diff(lens,t)-2*hT^2*theta*diff(hT,t):
check("clipped odd radial moment",simplify(res) assuming t>0,t<1):

# A conic through the query is radial at a rational distance in tan(theta/2).
# Test its oriented flux for a nonsymmetric weighted singular radial power.
ex := (1-u^2)/(1+u^2): ey := 2*u/(1+u^2):
cut := (2*ex-ey)/(3*ex^2+ex*ey+2*ey^2):
xx := cut*ex: yy := cut*ey:
check("affine gate intersection",2*xx-yy-3*xx^2-xx*yy-2*yy^2):
cross := xx*diff(yy,u)-yy*diff(xx,u):
check("oriented conic flux",xx^2*yy*cut^(-3)*cross
      -ex^2*ey*cut^2*2/(1+u^2)):
# Rigid gate Y>0 on a complete offset disc d=2,R=1. For P=XY, p=-1,
# the physical arc has odd transverse degree. The closing diameter has zero
# radial flux. Independently integrate in Cartesian columns, doing Y first.
fromArc := int((z+3)*(z-3)/(96*sqrt(z)),z=1..9):
fromColumns := int(x*(sqrt(4*x-3)-x),x=1..3):
check("asymmetric projected component",fromArc-fromColumns):
# Surface query d=R=1. Isolate the upper half of the disc using a rigid gate.
# For K=r and P=Y, polar bounds are 0<theta<Pi/2 and 0<r<2*cos(theta).
# Independently integrate the physical semicircle by its half angle v.
polarValue := int(sin(theta0)*(2*cos(theta0))^4/4,theta0=0..Pi/2):
arc := int(sin(2*v)*(2*sin(v))*(1-cos(2*v))/2,v=0..Pi/2):
check("on-contour gated odd moment",arc-polarValue):
# Actual normalized cubic spline, unit support and d=R=1/2. In query polar
# coordinates the occupied angle at radius r is 2*arccos(r). Integrate that
# independently. The boundary calculation includes both sides of the knot.
fromShells := 0: fromBoundary := 0:
for piece in [[0,1/2,(1-r)^3-4*(1/2-r)^3],[1/2,1,(1-r)^3]] do
    lo,hi,w := op(piece);
    w := expand(80/(7*Pi)*w);
    fromShells := fromShells + int(2*arccos(r)*r*w,r=lo..hi);
    for p from 0 to degree(w,r) do
        discArc := 2*int(sin(v)^(p+2),v=arcsin(lo)..arcsin(hi));
        knotArcs := 2*(arccos(hi)*hi^(p+2)-arccos(lo)*lo^(p+2));
        fromBoundary := fromBoundary + coeff(w,r,p)*(discArc+knotArcs)/(p+2);
    end do;
end do:
check("cubic spline across its internal knot",fromBoundary-fromShells):
printf("PASS exact disc moment basis and clipped lens\n"):
