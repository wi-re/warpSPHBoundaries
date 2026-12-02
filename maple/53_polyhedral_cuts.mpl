# Unit support. All checks compare exact expressions.
restart:
check := proc(name,actual,expected)
    local d;
    d := simplify(actual-expected);
    if has(actual,{int,Int}) or not evalb(d=0) then error "%1: %2",name,d end if;
    printf("PASS %s\n",name);
end proc:

# Boundary curvature with increasing azimuth, e . n = k, kept cap on left.
e := Vector([sqrt(1-k^2)*cos(phi),sqrt(1-k^2)*sin(phi),k]):
T := Vector([-sin(phi),cos(phi),0]):
left := LinearAlgebra:-CrossProduct(e,T):
check("small-circle signed curvature times arclength",
      add(left[i]*diff(T[i],phi),i=1..3),k):

# A unit sphere, z/r >= k, z <= c with k < c < 1. The side flux vanishes.
sliced := Pi*(int(z^2*(1-k^2)/k^2,z=0..k)+int(1-z^2,z=k..c)):
check("sphere patch plus plane against horizontal disk sections",
    (2*Pi*(c-k)+c*Pi*(1-c^2))/3,sliced):

# An oblique plane through the query cuts the spherical patch at two
# corners. Keep e_z >= 3/5 and e_x >= 3*e_z/4. Independently integrate
# the azimuthal width on each latitude between z=3/5 and z=4/5.
azimuth := arccos(3*z/(4*sqrt(1-z^2))):
latitudePrimitive := z*azimuth-arctan(sqrt(16-25*z^2)/3):
residual := simplify(diff(latitudePrimitive,z)-azimuth) assuming z>3/5,z<4/5:
check("oblique spherical lens latitude primitive",residual,0):
lens := 2*arctan(sqrt(7)/3)-6/5*arccos(9/16):
check("oblique spherical lens, latitude endpoints",
      2*(subs(z=4/5,latitudePrimitive)-subs(z=3/5,latitudePrimitive)),lens):
# Angle between inward tangential normals has cos = -3/4. Thus pi
# minus each turn has tangent sqrt(7)/3 and lies in (0,pi/2).
check("oblique spherical lens, corner complement",cos(arctan(sqrt(7)/3)),3/4):

# Oblique plane z-q*x=c on a circular cone of slope m. Projection onto xy
# is an ellipse with area Pi*c^2*m^2/(1-m^2*q^2)^(3/2). Independently
# slice at fixed x and integrate the y,z triangular/curved section by rays:
# coordinates (x,y)=z*(u,v), Jacobian z^2. Integrate z, then integrate
# disk density (1-q*u)^(-3) over u,v with a planar divergence.
fac := 1-q^2*m^2:
Fx := (u-q*m^2)/(2*fac*(1-q*u)^2):
Fy := v/(2*fac*(1-q*u)^2):
check("oblique cone ray integral, disk divergence",diff(Fx,u)+diff(Fy,v),1/(1-q*u)^3):
# On the circle, F.n ds = m^2/[2*fac*(1-q*m*cos(phi))] dphi.
check("oblique cone ray boundary",subs({u=m*cos(phi),v=m*sin(phi)},m*(Fx*cos(phi)+Fy*sin(phi))),
      m^2/(2*fac*(1-q*m*cos(phi)))):
# Split tan(phi/2) at pi. Full circle integral = 2*pi/sqrt(1-(q*m)^2).
rationalCircle := 2/((1-q*m)+(1+q*m)*v^2):
check("oblique cone half-angle primitive",diff(2*arctan(v*sqrt((1+q*m)/(1-q*m)))/sqrt((1+q*m)/(1-q*m))/(1-q*m),v),rationalCircle):
check("oblique truncated cone planar flux and rays",
      c/3*Pi*c^2*m^2/fac^(3/2),c^3/3*m^2/(2*fac)*2*Pi/sqrt(fac)):

# Gate z > x^2+y^2+2*z^2, z >= 1/8. Other polyhedral faces are outside
# the active region. r upper = mu/(1+mu^2), lower = d/mu. mu = cos(theta).
d := 1/8: bottom := 1/sqrt(7): hi := mu/(1+mu^2): lo := d/mu:
check("affine gate at the plane",subs(mu=bottom,hi-lo),0):
check("axisymmetric affine gate volume",2*Pi/3*int(hi^3-lo^3,mu=bottom..1),
      Pi*int(z-2*z^2,z=d..1/2)):
# W=r^4/4 makes W_r/r^3=1; check the z component of the contraction.
check("affine projected force, quartic kernel monomial",
      2*Pi*int(mu^2*(hi^5-lo^5)/5-mu*(1+mu^2)*(hi^6-lo^6)/6,mu=bottom..1),
      Pi/2*int(z*(z-2*z^2)^2,z=d..1/2)):

# Normalized Wendland C2, W_r/r^3 = -20*C3*(1-r)^3/r^2. Check all
# four radial powers against horizontal rings (rho*d(rho)=r*dr).
weightedForce := 0:
for j from 0 to 3 do
    ray := int(mu^2*(hi^(3+j)-lo^(3+j))/(3+j)-
               mu*(1+mu^2)*(hi^(4+j)-lo^(4+j))/(4+j),mu=bottom..1);
    primitive := int(r^(j-1)*(z-z^2-r^2),r);
    rings := int(z*(subs(r=sqrt(z-z^2),primitive)-subs(r=z,primitive)),z=d..1/2);
    check(cat("Wendland2 projected force, radial power ",j),ray,rings);
    weightedForce := weightedForce - 420*(-1)^j*binomial(3,j)*ray;
end do:
printf("Wendland2 normalized axial force %.15g\n",evalf[20](weightedForce)):

# Triaxial gate z = x^2/4+y^2/2+3*z^2/4 restricted to the unit knot sphere.
X := 2-4*z+z^2: Y := 4*z-1-2*z^2:
check("triaxial knot intersection",X+Y,1-z^2):
check("triaxial gate intersection",X/4+Y/2+3*z^2/4,z):
check("quartic square-free",gcd(X*Y,diff(X*Y,z)),1):
quit:
